"""Portable PEFT files and an archive with exactly two regular root members."""
import io
import json
import os
import tarfile
from pathlib import Path

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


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
