"""Small real-model HTTP smoke test, independent of the harness.

Run from the repository root: python -m solution.verify_live --device cpu
The process starts/stops its own server and checks PEFT reload after shutdown.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8000"


def http(method, path, body=None, token=None, raw=False):
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = "Bearer " + token
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(URL + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            result = response.read()
            return response.status, result if raw else json.loads(result)
    except urllib.error.HTTPError as error:
        return error.code, None
    except (OSError, urllib.error.URLError):
        return 0, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report", default="quick/live-smoke.json")
    args = parser.parse_args()
    if http("GET", "/v1/stats")[0] != 0:
        raise SystemExit("Port 8000 is already occupied. Stop the existing server first.")
    root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as directory:
        env = {**os.environ, "SOUP_DEVICES": args.device, "SOUP_ARTIFACT_DIR": directory,
               "SOUP_MICRO_TOKENS": "32", "PYTHONUNBUFFERED": "1"}
        logfile = Path(directory) / "server.log"
        with logfile.open("w", encoding="utf-8") as log:
            started = time.monotonic()
            process = subprocess.Popen([sys.executable, "-m", "solution.server"], cwd=root, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            try:
                while http("GET", "/v1/stats")[0] != 200:
                    if process.poll() is not None or time.monotonic() - started > 300:
                        raise RuntimeError("server did not start")
                    time.sleep(0.5)
                ready_s = time.monotonic() - started
                body = {"job_id": "same-client-id", "tier": "batch",
                        "lora": {"r": 4, "alpha": 8, "targets": ["q_proj", "v_proj"]},
                        "train": {"lr": 2e-4, "epochs": 1, "batch_size": 2, "max_len": 64, "seed": 17},
                        "examples": [{"instruction": "Say hello.", "output": "Hello."}] * 3}
                code, first = http("POST", "/v1/jobs", body)
                assert code == 200, code
                path = "/v1/jobs/" + first["job_id"]
                assert http("GET", path + "/adapter", token=first["token"], raw=True)[0] == 409
                code, second = http("POST", "/v1/jobs", {**body, "tier": "fast"})
                assert code == 200 and second["job_id"] != first["job_id"]
                for suffix in ["", "/adapter"]:
                    for wrong in [None, "", "broken", second["token"]]:
                        assert http("GET", path + suffix, token=wrong)[0] == 404
                assert http("POST", "/v1/jobs", {**body, "tier": "premium"})[0] == 400
                paths = []
                jobs = [first, second]
                until = time.monotonic() + 300
                for job in jobs:
                    status_path = "/v1/jobs/" + job["job_id"]
                    while True:
                        code, status = http("GET", status_path, token=job["token"])
                        assert code == 200 and status["status"] != "failed", status
                        if status["status"] == "done":
                            break
                        if time.monotonic() > until:
                            raise TimeoutError(status)
                        time.sleep(0.1)
                    assert status["done_steps"] == status["total_steps"] == 2
                    code, archive = http("GET", status_path + "/adapter", token=job["token"], raw=True)
                    assert code == 200
                    saved = Path(directory) / ("download-" + job["job_id"])
                    saved.mkdir()
                    with tarfile.open(fileobj=io.BytesIO(archive)) as tf:
                        assert tf.getnames() == ["adapter_config.json", "adapter_model.safetensors"]
                        for member in tf.getmembers():
                            assert member.isfile()
                            (saved / member.name).write_bytes(tf.extractfile(member).read())
                    paths.append(saved)
                stats = http("GET", "/v1/stats")[1]
                elapsed_s = time.monotonic() - started
            except BaseException:
                log.flush()
                print(logfile.read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
                raise
            finally:
                # SIGTERM on Windows skips lifespan cleanup. First terminate
                # only descendants of the exact Popen process via psutil.
                import psutil
                if process.poll() is None:
                    for child in psutil.Process(process.pid).children(recursive=True):
                        try:
                            child.terminate()
                        except psutil.NoSuchProcess:
                            pass
                    process.terminate()
                process.wait(timeout=15)
        from solution.bootstrap import enable_offline, MODEL_ID, MODEL_REVISION
        enable_offline()
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM
        from peft import PeftModel
        from safetensors.torch import load_file
        import torch
        torch.set_num_threads(4)
        model_path = os.getenv("SOUP_MODEL_PATH") or snapshot_download(
            MODEL_ID, revision=MODEL_REVISION, local_files_only=True,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"],
        )
        base = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.float32)
        model = PeftModel.from_pretrained(base, str(paths[0]), local_files_only=True).eval()
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([[1, 2, 3]]), logits_to_keep=1).logits
        assert torch.isfinite(logits).all()
        first_state = load_file(str(paths[0] / "adapter_model.safetensors"))
        second_state = load_file(str(paths[1] / "adapter_model.safetensors"))
        delta = max((first_state[k] - second_state[k]).abs().max().item() for k in first_state)
        assert delta < 3e-5, delta  # shared/solo GEMM shapes may round differently
        report = {"pass": True, "device": args.device, "ready_s": ready_s, "through_download_s": elapsed_s,
                  "jobs_completed": 2, "same_seed_fresh_training_max_delta": delta, "peft_reload": True, "stats": stats}
        output = Path(args.report)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
