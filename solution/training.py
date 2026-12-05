"""One active adapter per resident base; resumable at micro-batch boundaries."""
from __future__ import annotations

import contextlib
import gc
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM

from solution.contracts import ALL_TARGETS
from solution.export import export_adapter


def autocast_for(device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else contextlib.nullcontext()


def collate(rows, pad_id, device):
    length = max(len(r["input_ids"]) for r in rows)
    ids = torch.full((len(rows), length), pad_id, dtype=torch.long, device=device)
    att = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for i, row in enumerate(rows):
        size = len(row["input_ids"])
        ids[i, :size] = torch.tensor(row["input_ids"], device=device)
        att[i, :size] = torch.tensor(row["attention_mask"], device=device)
        labels[i, :size] = torch.tensor(row["labels"], device=device)
    return ids, att, labels


def backward_answer_loss(causal_model, ids, attention_mask, labels, step_tokens, scaler, chunk_size=64):
    """Exact token-weighted CE, bounded logits memory, a single decoder backward.

    Project detached answer hidden states in chunks, then propagate their summed
    (already scaled) gradient through the decoder. The frozen head needs no
    weight gradient. No [B,L,V] tensor or retained list of chunk logits exists.
    """
    device = ids.device
    with autocast_for(device):
        hidden = causal_model.model(input_ids=ids, attention_mask=attention_mask,
                                    use_cache=False).last_hidden_state
    targets = labels[:, 1:]
    mask = targets.ne(-100)
    selected = hidden[:, :-1][mask]
    targets = targets[mask]
    if not len(targets):
        raise ValueError("micro-batch has no shifted answer tokens")
    leaf = selected.detach().requires_grad_(True)
    loss_sum = 0.0
    for start in range(0, len(targets), chunk_size):
        with autocast_for(device):
            logits = causal_model.lm_head(leaf[start:start + chunk_size])
        loss = F.cross_entropy(logits.float(), targets[start:start + chunk_size], reduction="sum")
        loss_sum += loss.detach().item()
        scaler.scale(loss / step_tokens).backward()
        del logits, loss
    selected.backward(leaf.grad)
    return loss_sum


def lora_config(spec):
    return LoraConfig(r=spec["r"], lora_alpha=spec["alpha"], target_modules=spec["targets"],
                      lora_dropout=0.0, bias="none", task_type=TaskType.CAUSAL_LM,
                      init_lora_weights=True, use_rslora=False)


@dataclass
class Session:
    name: str
    spec: dict
    rows: list
    params: list
    optimizer: object
    scaler: object
    micro_size: int
    epoch: int = 0
    cursor: int = 0
    micro_cursor: int = 0
    done_steps: int = 0
    loss: float | None = None
    loss_sum: float = 0.0
    batch: list = field(default_factory=list)
    step_tokens: int = 0
    overflow_retries: int = 0
    phase: str = "idle"

    def begin_step(self):
        tr = self.spec["train"]
        order = torch.randperm(len(self.rows), generator=torch.Generator().manual_seed(tr["seed"] + self.epoch)).tolist()
        self.batch = [self.rows[i] for i in order[self.cursor:self.cursor + tr["batch_size"]]]
        self.step_tokens = sum(r["answer_tokens"] for r in self.batch)
        self.micro_cursor = 0
        self.loss_sum = 0.0
        self.optimizer.zero_grad(set_to_none=True)


class TrainingEngine:
    def __init__(self, base, device, pad_id, artifact_dir, micro_tokens=512, head_chunk=64, checkpointing=True, memory_export=False):
        self.device = torch.device(device)
        self.base = base.requires_grad_(False)
        self.base.config.use_cache = False
        if checkpointing:
            self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.base.train()
        self.model = None
        self.pad_id = pad_id
        self.artifact_dir = Path(artifact_dir)
        self.micro_tokens, self.head_chunk = micro_tokens, head_chunk
        self.sessions = {}
        self.active = None
        self.memory_export = memory_export

    @classmethod
    def load(cls, model_path, device, **kwargs):
        dev = torch.device(device)
        base = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=torch.float16 if dev.type == "cuda" else torch.float32,
            attn_implementation="sdpa",
        ).to(dev)
        return cls(base, dev, **kwargs)

    def move_session(self, session, destination):
        for p in session.params:
            data=p.data.to(device=destination,dtype=torch.float32)
            gradient=p.grad.to(destination) if p.grad is not None else None
            state={key:value.to(destination) if torch.is_tensor(value) and key!='step' else value
                   for key,value in session.optimizer.state.get(p,{}).items()}
            p.grad=None; p.data=data; p.grad=gradient
            session.optimizer.state[p].update(state)

    def activate(self, name, payload=None):
        if self.active == name:
            return self.sessions[name]
        if self.active is not None:
            self.move_session(self.sessions[self.active], "cpu")
        if name not in self.sessions:
            if payload is None:
                raise ValueError("new session requires a payload")
            spec, rows = payload["spec"], payload["rows"]
            devices = [self.device.index or 0] if self.device.type == "cuda" else []
            # Adapter initialization never depends on previous users or jobs.
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(spec["train"]["seed"])
                config = lora_config(spec["lora"])
                if self.model is None:
                    self.model = get_peft_model(self.base, config, adapter_name=name)
                else:
                    self.model.add_adapter(name, config)
            self.model.set_adapter(name)
            params = [p for n, p in self.model.named_parameters() if f".{name}." in n]
            if not params:
                raise RuntimeError("PEFT created no adapter parameters")
            for p in params:
                p.data = p.data.to(device=self.device, dtype=torch.float32)
            optimizer = torch.optim.AdamW(params, lr=spec["train"]["lr"], betas=(0.9, 0.999),
                                          eps=1e-8, weight_decay=0.01, foreach=False)
            scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda")
            micro = max(1, min(spec["train"]["batch_size"], self.micro_tokens // spec["train"]["max_len"]))
            session = Session(name, spec, rows, params, optimizer, scaler, micro)
            self.sessions[name] = session
        else:
            session = self.sessions[name]
            self.move_session(session, self.device)
            self.model.set_adapter(name)
        self.model.train()
        self.active = name
        return session

    def advance(self, name, payload=None):
        session = self.activate(name, payload)
        if not session.batch:
            session.begin_step()
        rows = session.batch[session.micro_cursor:session.micro_cursor + session.micro_size]
        session.phase = "backward"
        ids, att, labels = collate(rows, self.pad_id, self.device)
        session.loss_sum += backward_answer_loss(self.base, ids, att, labels, session.step_tokens,
                                                session.scaler, self.head_chunk)
        session.micro_cursor += len(rows)
        if session.micro_cursor < len(session.batch):
            return {"done_steps": session.done_steps, "loss": session.loss, "finished": False}

        session.phase = "optimizer"
        session.scaler.unscale_(session.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(session.params, 1.0)
        if not session.scaler.is_enabled() and not torch.isfinite(norm):
            raise FloatingPointError("non-finite adapter gradient")
        previous_scale = session.scaler.get_scale()
        session.scaler.step(session.optimizer)
        session.scaler.update()
        if session.scaler.get_scale() < previous_scale:
            # Retry the SAME mathematical step: an fp16 overflow is no step.
            session.overflow_retries += 1
            if session.overflow_retries > 32:
                raise FloatingPointError("persistent fp16 overflow")
            session.begin_step()
            return {"done_steps": session.done_steps, "loss": session.loss, "finished": False}

        session.overflow_retries = 0
        session.done_steps += 1
        session.phase = "idle"
        session.loss = session.loss_sum / session.step_tokens
        if not math.isfinite(session.loss):
            raise FloatingPointError("non-finite loss")
        session.cursor += len(session.batch)
        session.batch = []
        if session.cursor >= len(session.rows):
            session.epoch += 1
            session.cursor = 0
        finished = session.epoch == session.spec["train"]["epochs"]
        result = {"done_steps": session.done_steps, "loss": session.loss, "finished": finished}
        if finished:
            directory = self.artifact_dir / name
            if self.memory_export:
                from peft import get_peft_model_state_dict
                from solution.export import render_snapshot
                state=get_peft_model_state_dict(self.model,adapter_name=name,save_embedding_layers=False)
                state={k:v.detach().cpu().float().contiguous().clone() for k,v in state.items()}
                config=self.model.peft_config[name].to_dict()
                config.update(base_model_name_or_path='Qwen/Qwen3-0.6B',inference_mode=True)
                result['artifact_bytes']=render_snapshot(config,state)
            else:
                export_adapter(self.model, name, directory)
                result["adapter_dir"] = str(directory)
            self.release(name)
        return result

    def release(self, name):
        if name in self.sessions:
            session = self.sessions.pop(name)
            session.optimizer.zero_grad(set_to_none=True)
            self.model.delete_adapter(name)
            if self.active == name:
                self.active = None

    def retry_with_less_memory(self, name):
        session = self.sessions.get(name)
        if session is None or session.phase != "backward":
            return False
        if session.micro_size > 1:
            session.micro_size = max(1, session.micro_size // 2)
        elif self.head_chunk > 1:
            self.head_chunk = max(1, self.head_chunk // 2)
        else:
            return False
        # Discard all partial gradients and replay the unchanged logical step.
        session.begin_step()
        return True

    def warmup(self):
        rows = [{"input_ids": [1] * 16, "attention_mask": [1] * 16,
                 "labels": [-100] * 8 + [1] * 8, "answer_tokens": 8}]
        spec = {"lora": {"r": 8, "alpha": 16, "targets": sorted(ALL_TARGETS)},
                "train": {"lr": 1e-4, "epochs": 1, "batch_size": 1, "max_len": 16, "seed": 0}}
        # Exercise all target paths, CE, backward, AdamW, and export before ready.
        import tempfile
        previous_dir = self.artifact_dir
        with (contextlib.nullcontext(str(previous_dir)) if self.memory_export else tempfile.TemporaryDirectory()) as directory:
            self.artifact_dir = Path(directory)
            try:
                result = self.advance("warmup", {"spec": spec, "rows": rows})
                while not result["finished"]:
                    result = self.advance("warmup")
            finally:
                self.artifact_dir = previous_dir
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()


def worker_main(index, device, model_path, pad_id, artifact_dir, commands, events):
    """Spawn entrypoint; no HTTP/harness imports or network operations."""
    import traceback
    try:
        torch.set_num_threads(int(os.getenv("SOUP_CPU_THREADS", "4")))
        if device.startswith("cuda"):
            torch.cuda.set_device(torch.device(device))
        engine = TrainingEngine.load(model_path, device, pad_id=pad_id, artifact_dir=artifact_dir,
                                     micro_tokens=int(os.getenv("SOUP_MICRO_TOKENS", "2048")),
                                     head_chunk=int(os.getenv("SOUP_HEAD_CHUNK", "64")),
                                     checkpointing=os.getenv("SOUP_CHECKPOINTING", "1") != "0", memory_export=True)
        engine.warmup()
        events.put({"kind": "ready", "worker": index})
    except Exception:
        events.put({"kind": "startup_error", "worker": index, "error": traceback.format_exc()})
        return
    while True:
        command = commands.get()
        if command is None:
            return
        name, payload = command
        try:
            result = engine.advance(name, payload)
            if 'artifact_bytes' in result:
                data=result.pop('artifact_bytes')
                events.put({'kind':'batch','worker':index,'results':[{'job_id':name,**result}],
                            'metrics':{},'token_budget':engine.micro_tokens,'shared_jobs':{}})
                events.put({'kind':'artifact','worker':index,'job_id':name,'data':data})
            else:
                events.put({"kind": "progress", "worker": index, "job_id": name, **result})
        except torch.OutOfMemoryError:
            if engine.retry_with_less_memory(name):
                gc.collect()
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
                session = engine.sessions[name]
                events.put({"kind": "progress", "worker": index, "job_id": name,
                            "done_steps": session.done_steps, "loss": session.loss, "finished": False})
            else:
                events.put({"kind": "job_error", "worker": index, "job_id": name, "error": traceback.format_exc()})
                engine.release(name)
        except Exception:
            events.put({"kind": "job_error", "worker": index, "job_id": name, "error": traceback.format_exc()})
            engine.release(name)
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
