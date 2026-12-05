import copy
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel, get_peft_model
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from solution.contracts import ALL_TARGETS
from solution.training import TrainingEngine, backward_answer_loss, collate, lora_config


def tiny_base():
    torch.manual_seed(100)
    config = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         max_position_embeddings=128, attention_dropout=0.0, tie_word_embeddings=False)
    config._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(config)


ROWS = [
    {"input_ids": [2, 8, 3, 9, 10, 11], "attention_mask": [1] * 6,
     "labels": [-100, -100, -100, 9, 10, 11], "answer_tokens": 3},
    {"input_ids": [2, 4, 3, 7], "attention_mask": [1] * 4,
     "labels": [-100, -100, -100, 7], "answer_tokens": 1},
    {"input_ids": [2, 5, 3, 6, 12], "attention_mask": [1] * 5,
     "labels": [-100, -100, -100, 6, 12], "answer_tokens": 2},
]


def work_payload(seed=17, targets=None, r=4):
    return {"spec": {"tier": "batch", "lora": {"r": r, "alpha": 2 * r, "targets": targets or ["q_proj", "v_proj"]},
                     "train": {"lr": 2e-4, "epochs": 2, "batch_size": 2, "max_len": 16, "seed": seed}},
            "rows": copy.deepcopy(ROWS)}


def finish(engine, name, first=None):
    result = engine.advance(name, first)
    for _ in range(100):
        if result["finished"]:
            return result
        result = engine.advance(name)
    raise AssertionError("job never finished")


class TrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_answer_only_projection_and_weighted_micro_gradients(self):
        base = tiny_base().requires_grad_(False)
        get_peft_model(base, lora_config(work_payload()["spec"]["lora"]))
        params = [p for p in base.parameters() if p.requires_grad]
        # Nonzero B makes this test exercise gradients of A as well as B.
        with torch.no_grad():
            for name, p in base.named_parameters():
                if "lora_B" in name:
                    p.normal_(std=0.02)
        ids, att, lab = collate(ROWS[:2], 0, torch.device("cpu"))
        logits = base(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1]
        dense = F.cross_entropy(logits.reshape(-1, 128), lab[:, 1:].reshape(-1), reduction="sum") / 4
        dense.backward()
        expected = [p.grad.clone() for p in params]
        for p in params:
            p.grad = None
        projected_shapes = []
        handle = base.lm_head.register_forward_pre_hook(lambda module, args: projected_shapes.append(tuple(args[0].shape)))
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        measured = 0.0
        for row in ROWS[:2]:
            ids, att, lab = collate([row], 0, torch.device("cpu"))
            measured += backward_answer_loss(base, ids, att, lab, 4, scaler, chunk_size=2)
        handle.remove()
        self.assertAlmostEqual(measured / 4, dense.item(), places=6)
        self.assertTrue(all(len(shape) == 2 and shape[0] <= 2 for shape in projected_shapes))
        max_delta = max((p.grad - e).abs().max().item() for p, e in zip(params, expected))
        print(f"\nweighted micro vs dense: loss={measured / 4:.9f}, max_gradient_delta={max_delta:.3g}")
        for p, e in zip(params, expected):
            torch.testing.assert_close(p.grad, e, atol=3e-7, rtol=3e-5)

    def test_preemption_freshness_freezing_remainder_and_peft_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            base = tiny_base()
            original = {n: p.detach().clone() for n, p in base.named_parameters()}
            engine = TrainingEngine(base, "cpu", 0, directory, micro_tokens=16, head_chunk=2)
            first = engine.advance("target", work_payload())  # one of two micro-batches
            self.assertEqual(first["done_steps"], 0)
            target = engine.sessions["target"]
            self.assertTrue(all(p.dtype == torch.float32 for p in target.params))
            garbage = work_payload(91, sorted(ALL_TARGETS), r=8)
            for row in garbage["rows"]:
                row["input_ids"] = [i + 30 for i in row["input_ids"]]
                row["labels"] = [i + 30 if i != -100 else i for i in row["labels"]]
            finish(engine, "neighbour", garbage)
            self.assertEqual(engine.advance("target")["done_steps"], 1)
            self.assertEqual(engine.advance("target")["done_steps"], 2)
            self.assertEqual(engine.advance("target")["done_steps"], 2)
            self.assertTrue(target.optimizer.state)
            self.assertTrue(any(p.grad is not None for p in target.params))
            for state in target.optimizer.state.values():
                self.assertEqual(state["exp_avg"].dtype, torch.float32)
                self.assertEqual(state["exp_avg_sq"].dtype, torch.float32)
            finish(engine, "second_neighbour", work_payload(92, sorted(ALL_TARGETS), r=16))
            result = finish(engine, "target")
            self.assertEqual(result["done_steps"], 4)  # ceil(3/2) * 2
            self.assertFalse(engine.sessions)
            first_state = load_file(str(Path(directory) / "target" / "adapter_model.safetensors"))
            finish(engine, "fresh", work_payload())
            second_state = load_file(str(Path(directory) / "fresh" / "adapter_model.safetensors"))
            for key in first_state:
                torch.testing.assert_close(first_state[key], second_state[key], rtol=0, atol=0)
            # The exact original base parameters survive; PEFT wrappers rename paths.
            restored = engine.model.unload()
            for name, p in restored.named_parameters():
                torch.testing.assert_close(p, original[name], rtol=0, atol=0)
                self.assertFalse(p.requires_grad)
            reloaded = PeftModel.from_pretrained(tiny_base(), str(Path(directory) / "target"), local_files_only=True)
            ids, att, _ = collate(ROWS, 0, torch.device("cpu"))
            self.assertTrue(torch.isfinite(reloaded(input_ids=ids, attention_mask=att).logits).all())

    def test_warmup_leaves_no_adapter_or_state(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = TrainingEngine(tiny_base(), "cpu", 0, directory, micro_tokens=32)
            engine.warmup()
            self.assertEqual(engine.sessions, {})
            self.assertEqual(engine.model.peft_config, {})
            result = finish(engine, "after_warmup", work_payload())
            self.assertEqual(result["done_steps"], 4)

    def test_memory_retry_replays_step_with_same_token_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = TrainingEngine(tiny_base(), "cpu", 0, directory, micro_tokens=16, head_chunk=4)
            engine.advance("retried", work_payload())
            self.assertTrue(engine.retry_with_less_memory("retried"))
            self.assertTrue(all(p.grad is None for p in engine.sessions["retried"].params))
            self.assertEqual(engine.sessions["retried"].done_steps, 0)
            finish(engine, "retried")
            finish(engine, "fresh", work_payload())
            a = load_file(str(Path(directory) / "retried" / "adapter_model.safetensors"))
            b = load_file(str(Path(directory) / "fresh" / "adapter_model.safetensors"))
            for key in a:
                torch.testing.assert_close(a[key], b[key], atol=3e-7, rtol=3e-5)

    def test_legacy_worker_can_export_without_any_adapter_files(self):
        with tempfile.TemporaryDirectory() as directory:
            engine=TrainingEngine(tiny_base(),'cpu',0,directory,memory_export=True)
            engine.warmup()
            result=finish(engine,'diskless',work_payload())
            self.assertIsInstance(result['artifact_bytes'],bytes)
            self.assertFalse(list(Path(directory).iterdir()))


if __name__ == "__main__":
    unittest.main()
