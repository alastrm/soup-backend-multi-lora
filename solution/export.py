"""Portable PEFT files and an archive with exactly two regular root members."""
import io
import json
import os
import tarfile
from pathlib import Path

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def render_snapshot(config, state, dtype=None):
    """No filesystem operations, including when the destination filesystem is full."""
    import torch
    from safetensors.torch import save
    dtype = dtype or os.getenv('SOUP_EXPORT_DTYPE','fp16')
    if dtype not in {'fp16','fp32'}: raise ValueError('SOUP_EXPORT_DTYPE must be fp16 or fp32')
    data = {k:v.to(dtype=torch.float16 if dtype=='fp16' else torch.float32).contiguous() for k,v in state.items()}
    config = json.loads(json.dumps(config,default=lambda x: sorted(x) if isinstance(x,set) else x.value))
    parts = (json.dumps(config,indent=2).encode(),save(data,metadata={'format':'pt'}))
    output = io.BytesIO()
    with tarfile.open(fileobj=output,mode='w',format=tarfile.USTAR_FORMAT) as archive:
        for name,blob in zip(ADAPTER_FILES,parts):
            member = tarfile.TarInfo(name); member.size=len(blob); member.mode=0o644
            archive.addfile(member,io.BytesIO(blob))
    return output.getvalue()


def save_snapshot(config, state, directory):
    """CPU-only export thread; the training worker has already detached a snapshot."""
    from safetensors.torch import save_file
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = json.loads(json.dumps(config, default=lambda x: sorted(x) if isinstance(x,set) else x.value))
    (directory / ADAPTER_FILES[0]).write_text(json.dumps(config,indent=2),encoding='utf-8')
    save_file(state,str(directory / ADAPTER_FILES[1]),metadata={'format':'pt'})
    data = archive_adapter(directory)
    tmp = directory / 'adapter.tar.tmp'
    tmp.write_bytes(data)
    os.replace(tmp,directory / 'adapter.tar')
    return str(directory)


def archive_adapter(directory):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for name in ADAPTER_FILES:
            payload = (Path(directory) / name).read_bytes()
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            member.mode = 0o644
            tf.addfile(member, io.BytesIO(payload))
    return data.getvalue()


def export_adapter(model, adapter_name, directory, base_id="Qwen/Qwen3-0.6B"):
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = model.peft_config[adapter_name].to_dict()
    config.update(base_model_name_or_path=base_id, inference_mode=True)
    # JSON supports PEFT's str-enums but its target_modules is a set.
    config = json.loads(json.dumps(config, default=lambda x: sorted(x) if isinstance(x, set) else x.value))
    (directory / ADAPTER_FILES[0]).write_text(json.dumps(config, indent=2), encoding="utf-8")
    state = get_peft_model_state_dict(model, adapter_name=adapter_name, save_embedding_layers=False)
    state = {k: v.detach().to(device="cpu").float().contiguous().clone() for k, v in state.items()}
    tmp = directory / "adapter.tmp"
    save_file(state, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, directory / ADAPTER_FILES[1])
    return str(directory)
