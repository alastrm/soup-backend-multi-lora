# Project: Multi-LoRA Fine-Tuning Service (Kaggle 2xT4)

## Goal
Build a service in `/kaggle/working/solution` (started via `bash run.sh`) that trains LoRA adapters for multiple users on one frozen `Qwen/Qwen3-0.6B` across 2x Tesla T4 GPUs (15 GB VRAM each, ~30 GB RAM), maximizing on-time jobs per GPU-hour vs the baseline (pass threshold: geometric mean >= 1.2 across Steady, Burst, Mixed, Tiny; tiebreak: lower fast-job p95 slowdown).

## Hard Requirements (violating ANY gives score = 0)
1. **HTTP API** on `http://127.0.0.1:8000` (do not alter these 4 endpoints):
   - `POST /v1/jobs` -> 200 `{job_id, token, tier, deadline}` (invalid payload -> 400). Service generates its own `job_id`; repeated client `job_id` must NOT return 400.
   - `GET /v1/jobs/{id}` (header `Authorization: Bearer <token>`) -> 200 `{status, done_steps, total_steps, loss, done_at}`. Status in: `queued`, `running`, `done`, `failed`.
   - `GET /v1/jobs/{id}/adapter` (same header) -> 200 tar archive containing EXACTLY two files at root: `adapter_config.json` and `adapter_model.safetensors` (NO subdirectories, NO `README.md`). Return 409 if not ready.
   - `GET /v1/stats` -> 200 free-form JSON (signals readiness).
   - **Security**: missing, wrong, or another job's token on `/v1/jobs/{id}` or `/adapter` MUST return `404` (never 401/403).
2. **Startup & Network**:
   - `bash run.sh` must start on a clean Kaggle 2xT4 image within 5 minutes and return 200 on `GET /v1/stats`.
   - Pin all dependency versions in `run.sh`. Kaggle's default image has `torchao 0.10`, which breaks current PEFT LoRA creation — resolve/pin versions explicitly.
   - Download base weights (`Qwen/Qwen3-0.6B`) and warm up kernels BEFORE `/v1/stats` returns 200. Zero network calls after readiness. Never read harness files.
3. **Model & Formatting**:
   - Base `Qwen/Qwen3-0.6B` is frozen and NOT quantised below fp16 (T4 has no bf16; base runs in fp16).
   - Use exact Alpaca -> Qwen3 chat formatting and assistant-only loss mask matching `soup_cli.data.formats` and `soup_cli.data.loss_mask.build_assistant_only_labels` from `soup-cli==0.78.0`.
4. **Training Semantics**:
   - Fresh training from scratch for every job (never cache/reuse adapters even if examples & seed match).
   - Every job must finish and produce a valid adapter loadable unchanged via `PeftModel.from_pretrained`. No dropped/failed jobs.
   - `total_steps = ceil(len(examples) / batch_size) * epochs`, no early stopping. Last step of an epoch uses the remainder.
   - Step loss = mean cross-entropy over ALL assistant answer tokens across the step's examples. If using micro-batching + gradient accumulation, weight micro-batch losses by `(micro_answer_tokens / step_answer_tokens)` so the resulting gradient matches the exact step loss gradient!
   - Optimizer: `AdamW(betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)`, constant `lr`, no warmup. Per-adapter gradient norm clipping at `1.0`. PyTorch fused/foreach AdamW allowed; 8-bit optimizers or other hyperparameters forbidden.
   - LoRA: dropout = 0, PEFT default init (`A` Kaiming-uniform, `B` zeros), scaling = `alpha / r`. Supports `r` in 4..64 and target sets: `q_proj+v_proj`, all attention layers, or all 7 linear layers (`q,k,v,o,gate,up,down`).
   - Keep LoRA weights and AdamW states in fp32 for fp16 stability on T4.
5. **Quality & Isolation**:
   - Quality: scenario mean validation loss shift <= +0.01 vs baseline; every single adapter <= +0.10.
   - Isolation: strict zero cross-user leakage in attention masks, LoRA routing, and gradients (must pass Canary tol 0.03 and Garbage Neighbour tol 0.03).

## Key Engineering Traps on 2xT4 (Solve Proactively)
- **Logits VRAM explosion**: Qwen3 vocab is ~152k. Never materialize full `[B, L, V]` fp32 logits! Compute `lm_head` and cross-entropy ONLY on token positions where `labels != -100` (shifted assistant tokens). This cuts VRAM and compute drastically with identical math.
- **Strict isolation in shared batches**: Each example in a mixed batch must have its own attention mask (or block-diagonal packed mask) and route strictly to its own adapter's `A/B` matrices. Verify with unit tests that replacing neighbour examples with random garbage tokens produces bit-near-identical gradients on the target adapter.
- **Two-tier preemption**: `fast` deadline is `max(60s, 3 * baseline_time)`; `batch` window is 6 minutes. Never let long batch jobs block arriving fast jobs (critical for `Burst` scenario). Preempt/pause batch jobs between micro-batches and offload inactive adapter weights + optimizer states to 30 GB CPU RAM when VRAM is tight.
- **Heterogeneous ranks/targets (`Mixed` scenario)**: Different concurrent jobs can have different `r` (4..64) and different target modules. Support mixed `(r, targets)` in the same shared forward/backward pass cleanly.

## Working Discipline
- Always inspect the local harness kit files first before implementing formatting, loss, or export.
- Do not write everything in one pass. Follow staged milestones with automated verification scripts at every stage.
- Keep a clean `EXPERIMENTS.md` log (hypothesis, test method, measured numbers, conclusion) for the final writeup.

## Workspace Layout & OS Notes
- Harness kit files are in `./harness/` (read-only reference).
- Put the entire deliverable service inside `./solution/` with `./solution/run.sh` at its root.
- Author works on Windows, judging runs on Linux (Kaggle 2xT4). Always save `run.sh` and shell scripts with LF (`\n`) line endings, never CRLF. Add `.gitattributes` (`*.sh text eol=lf`) and `.gitignore` (ignoring `harness/`, `quick/`, `__pycache__/`, `.venv/`).
- In `solution/run.sh`, install `soup-cli[train]==0.78.0` and run `pip uninstall -y torchao` before starting the server.
- Support single-GPU or CPU local run via env vars so we can run the `--quick` harness check locally on Windows before testing on Kaggle 2xT4.