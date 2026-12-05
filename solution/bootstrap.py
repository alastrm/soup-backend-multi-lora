"""The only place the service is allowed to fetch remote model files."""
import os
import time
import logging
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def enable_offline():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false")
    # huggingface_hub was imported by the download; it caches this at import.
    import huggingface_hub.constants
    huggingface_hub.constants.HF_HUB_OFFLINE = True


def prepare_model():
    started = time.monotonic()
    local = os.getenv("SOUP_MODEL_PATH")
    if local:
        model_path = str(Path(local).resolve(strict=True))
    else:
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(
            MODEL_ID, revision=os.getenv("SOUP_MODEL_REVISION", MODEL_REVISION),
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"],
            max_workers=4,
        )
    enable_offline()
    logging.getLogger(__name__).info('model assets ready in %.3fs (offline enabled)',time.monotonic()-started)
    return model_path
