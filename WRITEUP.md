# Shared Multi-LoRA Training on Two Tesla T4 GPUs

## Final result and reproducibility

My final choice is **native, default token budget 2560**. The computational
implementation is frozen at commit
`312ed9edee2c17af1a6ba694fa160bafcb7528a7`. The submission wrapper adds only an
explicit native default to `run.sh`; Python implementation and Linux dependency
locks are unchanged. The attached notebook clones a full pinned submission commit,
builds `/kaggle/working/solution`, and runs the official kit into
`/kaggle/working/stand-out` without tuning environment variables.

I obtained the following results from my full official harness run on Kaggle
2×Tesla T4. I distinguish these measurements from my local development tests.

| Scenario | In SLA / delivered | GPU-hours | Ratio | Fast p50 / p95 | Batch maximum latency, s | Mean / maximum validation-loss shift |
|---|---:|---:|---:|---:|---:|---:|
| Steady | 40/40 | 0.1385 | 1.5865 | 0.81 / 1.30 | 43 | -0.000318 / +0.020626 |
| Burst | 56/56 | 0.1557 | 3.1305 | 1.23 / 1.90 | 245 | +0.000995 / +0.023402 |
| Heterogeneous | 30/30 | 0.1924 | 1.2132 | 1.17 / 1.47 | 132 | -0.002991 / +0.010392 |
| Tiny | 60/60 | 0.0963 | 2.0571 | 0.89 / 1.24 | 52 | -0.000902 / +0.042170 |

**Score: 1.8763. Mean fast p95: 1.477. Startup: 69 seconds.** All 186 adapters
were delivered and scored; API, quality and isolation passed. Canary neighbor
loss changes were at most 0.001178, the owner learned its phrase, and garbage
neighbor loss changed by 0.000136. These are open-seed results, not a hidden-seed
guarantee. The harness's batch maximum latency includes service time, not just
time waiting in the queue.

The previous official checkpoint scored 1.7018 with fast p95 2.173. The final
result is a 10.25% score increase and a 32.03% reduction in that tiebreak metric.
In my later full Kaggle run with `SOUP_MICRO_TOKENS=3840`, I obtained score
**1.8677**, fast p95 **1.609**, **SLA 186/186**, **API/quality/isolation PASS**,
and startup **59 seconds**. I rejected this configuration and kept default 2560.
I do not give per-scenario ratios or loss shifts for this run here.

## Architecture

One worker process owns one frozen FP16 `Qwen/Qwen3-0.6B` on each GPU. The model
is downloaded at revision `c1899de289a04d12100db370d81485cdf75e47ca`, loaded once,
and warmed before HTTP readiness. The coordinator handles admission, authentication,
tokenization and scheduling. Export runs in a separate worker thread. No model
weights, datasets, adapters or compiled binaries are included in the service ZIP.

Each example occupies its own padded batch row, with the usual causal/padding
attention mask and Qwen position handling. There is no cross-example sequence
packing. A row routes exclusively to its owner's LoRA parameters. Different ranks
4–64 and different target sets can share a decoder forward/backward. Missing
targets contribute zero; rank padding does not create trainable parameters.

Each user has one contiguous FP32 parameter vector, gradient vector and independent
FP32 AdamW moments. Leaf A/B tensors remain views of that vector. Explicit LoRA
derivatives use PyTorch/cuBLAS GEMM or batched GEMM. Small header-free NVRTC kernels
pack FP16 working weights and reduce gradients into the owner's FP32 buffer,
without cross-user atomics. A single-user path avoids per-example replication.
Routing metadata expires when an adapter is removed; weights/results are never
reused between jobs.

Frozen RMSNorm forward/backward is fused, with FP32 statistics and FP16 rounding
boundaries. On Turing, explicitly repeated KV heads keep memory-efficient SDPA
eligible without requiring FlashAttention. Lengths are padded to multiples of
eight. Kernels target PTX `compute_75`, compile before readiness, and do not
require nvcc or compiler downloads. Exactly-zero initial B allows a first-step
shortcut: compute gB while omitting zero delta/gA/gX work. Every optimizer step,
including weight decay, still executes.

## Training semantics and scheduling

Formatting calls `format_to_messages(..., "alpaca")` and
`build_assistant_only_labels` directly from Soup 0.78.0. The mask therefore
includes precisely the reference template's assistant targets. After the causal
shift, only positions whose label is not `-100` are projected through `lm_head`.
The default head chunk is 256; full `[batch, length, vocabulary]` FP32 logits are
never materialized.

For user j with N_j answer tokens in its current logical step, each microbatch
contributes `sum(answer-token cross-entropies) / N_j`. Accumulation therefore
implements the mean over all answer tokens, including uneven remainders. The
decoder receives the accumulated answer-hidden-state gradient once per shared
microbatch. Each epoch has exactly `ceil(examples / batch_size)` optimizer steps.
Length reordering occurs only inside a logical step. Initialization is PEFT's
default A Kaiming-uniform/B zero, dropout zero, scaling alpha/r. AdamW uses
betas (0.9, 0.999), eps 1e-8, weight decay 0.01, constant requested learning rate,
and separate clipping at 1.0 per adapter. No steps are skipped on overflow.

The retained scheduler prioritizes fast jobs at microbatch boundaries and assigns
new work using outstanding work on the two GPUs. Jobs remain owned by their GPU;
inactive weights, accumulated gradients and optimizer states can move to CPU RAM.
Length buckets have aging protection. Shared batches admit up to 16 rows using
padded token cost. T4's default budget is 2560, with a conservative 2048-token cap
for long, high-rank rows. A bounded hot set avoids unnecessary state migration.
OOM retries reduce admission and replay uncommitted steps; checkpointing is a
recovery mechanism, not the default. Existing dispatch and row selection were
retained after alternatives failed controlled tests.

## Export, startup and isolation

The API assigns fresh UUIDs and independent bearer tokens, ignores repeated client
IDs for identity, and returns 404 for unknown jobs or missing/wrong/foreign tokens.
An unfinished authenticated adapter returns 409. A finished tar contains exactly
`adapter_config.json` and `adapter_model.safetensors` at its root. Adapters load
unchanged through PEFT. Only the exported tensors default to FP16; training and
optimizer state stay FP32.

Serialization is in RAM. Retention is memory-first with physical-RAM reserves,
bounded export queues, pressure compression and disk fallback outside the solution
directory. `/tmp` is not assumed to be a separate filesystem. ENOSPC does not
discard a finished adapter. If both finite capacities are exhausted, completed
bytes remain downloadable while admission/dispatch pauses with an explicit
recoverable fault. Artifacts are not deleted after the first download or by TTL.

`run.sh` removes incompatible torchao, installs missing/incompatible packages at
explicit pins, and retains compatible Kaggle image packages, including Torch,
instead of downloading a second CUDA stack. Retained versions are recorded in
`/tmp/soup-startup.json`; this is image-compatible installation, not a hermetic
environment. Downloading and installation finish before readiness. Hugging Face
offline flags and local-only model loads apply to all workers afterward. The
production import closure contains no harness, reference data or public seed.
Request seeds are used only for that job's initialization and epoch order.

## Hypothesis table

Local measurements below used one RTX 4060 Laptop, 8 GiB, Windows WDDM,
PyTorch 2.6.0+cu124. They are not T4 timings. Unless specified otherwise, A/B
numbers are medians of alternating trials with identical data/steps. Accepted
components were not individually ablated on Kaggle.

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | Persistent shared training beats serial loading/training. | Early local stages, then official T4 runs. | First Stage 2 geometric mean 1.3074; later full pass 1.7018. First Stage 2 score was zero because export filled disk. | Confirmed architecture; fix retention before relying on throughput. |
| 2 | Larger microbatches and removing default checkpointing reduce duplicated work. | Early controlled local tiny-model ablation. | 512-token/checkpoint/head64: 4.796 s; 1024/no checkpoint/head64: 1.695 s. | Confirmed locally; retain memory recovery. |
| 3 | Routing, fewer synchronizations and fused AdamW reduce overhead. | Same early local fixture. | Head256: 1.623 s; revised routing/foreach: 1.147 s; fused: 1.078 s. | Confirmed locally; optimizer hyperparameters unchanged. |
| 4 | Memory-first retention survives a full shared filesystem. | ENOSPC at create/write/fsync/rename, recovery and repeated downloads. | 205 retained exports; bounded exhaustion test <0.5 s; recovery/24 concurrent GETs passed. | Confirmed; finite capacity remains explicit. |
| 5 | Bounded queues/reserves prevent unbounded export buffering. | Real-Qwen stress with forced disk-first ENOSPC. | 24/24 jobs; 24 faults; 72 identical reads; 459,264,000 bytes retained; zero disk files. | Confirmed. |
| 6 | FP16 export preserves quality and halves adapter storage. | Same four full FP32 adapters evaluated before/after FP16 conversion. | Maximum loss shift 0.0; example tensor file 40,422,168 → 20,236,864 bytes. | Confirmed; export precision only. |
| 7 | Per-user grouped GEMMs outperform padded batched GEMMs. | Three alternating uniform/mixed trials. | Uniform 8.325 → 14.857 s; mixed 10.890 → 13.149 s, despite lower memory. | Rejected; extra launches cost more. |
| 8 | Increasing head chunks from 256 to 512 improves throughput. | Three alternating trials. | Uniform 8.691 → 8.933 s; mixed 11.405 → 11.233 s; peak +0.50/+0.31 GiB. | Rejected; inconsistent gain, higher VRAM. |
| 9 | Bulk norm/loss host synchronization gives a useful win. | Three alternating trials. | Median reductions 0.33% / 0.55%. | Rejected and reverted. |
| 10 | Defer AdamW states for partial steps, preallocate before commits. | Exact CPU/CUDA state comparisons and migration OOM injection. | Exact final weights; earlier fixture peak 7.22255 → 6.58076 GiB. | Confirmed; safe commits without eager-all residency. |
| 11 | Tokenizer transactions need serialization. | Sixteen concurrent submissions with overlap instrumentation. | Peak encoding transactions 1; 16 distinct accepted jobs. | Confirmed; GPU work remains independent. |
| 12 | Retain compatible image packages for faster cold startup. | Dependency metadata/installation planning and official runs. | Initial cold start 246 s; later official 62 s and final 69 s. | Confirmed end-to-end; not an isolated dependency-only speedup. |
| 13 | Flatten FP32 LoRA parameters/state to reduce small operations. | Exact optimizer/offload tests and real-Qwen profile. | Uniform clip host time 0.0647 → 0.0092 s; optimizer 0.0409 → 0.0063 s. | Confirmed locally. |
| 14 | Explicit batched derivatives remove routing autograd overhead. | Odd/mixed ranks, missing targets, unequal scales, real-Qwen A/B. | Final real-data fixture 11.8927 → 8.6204 s (1.38×); mixed synthetic 2.9602 → 2.0551 s (1.44×). | Confirmed combined native path. |
| 15 | Fuse frozen RMSNorm without harmful numerical drift. | Widths 32/128/1024 forward/gradient oracle and real quality. | Unit gates passed; final combined quality mean -0.002941, max +0.000701 on four full tasks. | Confirmed as part of accepted path, no individual T4 attribution. |
| 16 | Explicit KV expansion enables efficient attention on Turing. | Forced backend eligibility and isolated length-1024 attention probe. | Local forward/backward ~20.25 → 4.02 ms; efficient GQA rejected, expanded heads accepted. | Confirmed eligibility; retain. |
| 17 | Exact-zero initial B permits a cheaper first step. | Five alternating matched trials and optimizer equivalence. | Uniform 1.4748 → 1.4099 s; mixed 2.1391 → 2.1415; small qv 0.6962 → 0.7079. | Retained as exact shortcut; no general speedup claimed. |
| 18 | Step-dense row selection improves real throughput. | Synthetic trials, then three alternating real-data trials. | Synthetic mixed 2.1023 → 1.9998 s, but real data 8.6220 → 8.9660 s; padding 38,984 → 40,200. | Rejected; removed from production. |
| 19 | Variable-length packing plus grouped LoRA beats padded batches. | Complete prototype, hard isolation, safe 1536-token trials. | Uniform 1.5298 → 1.6491 s; mixed 2.0955 → 2.1952 s; small qv 0.7109 → 0.7183 s. | Rejected; gather/launch costs outweighed savings. |
| 20 | Cost-aware LPT reservations improve two-worker makespan. | Actual Qwen quanta replayed on two virtual workers, one physical GPU. | Stable 5.4007/5.6147/6.5613 s; candidate 6.3388/6.0752/6.2038 s. | Rejected; this was not a physical dual-GPU experiment. |
| 21 | A 3072-token local budget gives reliable improvement. | Initial 8 GiB WDDM runs. | Allocations exceeded VRAM and silently paged into host memory. | Inconclusive; discard contaminated timings. |
| 22 | Safe larger budgets justify changing defaults. | Three alternating 1024/1536/2048 trials. | Uniform 1.5198/1.4429/1.3917 s; mixed 2.1156/2.0738/2.0913 s; mixed peak 4.399/5.325/6.252 GiB. | Rejected as a default change: workload-dependent benefit and memory cost. |
| 23 | torch.compile/CUDA graphs are needed for further launch reduction. | Feasibility review of dynamic shapes, residency and startup. | No controlled benchmark or speedup established. | Not implemented; no fabricated measurement. |
| 24 | Shared derivatives preserve mathematical isolation. | CPU/CUDA garbage-neighbor and learned-canary tests. | Neighbor gradient, validation and leakage deltas 0.0; CUDA owner improvement 2.37366 nats. Official isolation also passed. | Confirmed. |
| 25 | The native package improves the actual T4 score. | Complete official harness, default 2560. | 1.7018 → 1.8763; fast p95 2.173 → 1.477; 186/186 delivered, all gates pass. | Confirmed end-to-end. |
| 26 | T4 budget 3840 improves the final default. | My subsequent full Kaggle harness run. | Score 1.8677; fast p95 1.609; SLA 186/186; API/quality/isolation PASS; startup 59 s, versus default 1.8763/1.477. | Rejected; retain 2560. One run per configuration is not a significance test. |

## Validation and limits

The frozen implementation passed 43 local unit tests, CPU/CUDA hard isolation,
offload/OOM recovery, real-reference quality, FP16-export comparison and export
stress. The final strengthened r64/1024 memory fixture completed four users with
remainders, peak 5.025 GiB, zero OOM/overflow. A separate complete 56-job local Burst
quality test passed. An earlier one-job Burst subset failed its conservative
mean +0.01 gate (~+0.012); it is retained in the experiment log, and the complete
Burst mean passed locally and on Kaggle. No failed trial was silently removed.

CUDA trace events were unavailable in the Windows profiler. Its CPU operator
counts (330,656 → 141,304) are not CUDA launch counts. Public arrival schedules
also limit the score: their zero-training geometric ceiling is approximately
2.009. This explains diminishing returns, not a guarantee for hidden workloads.
I checked the final launch-only default change locally. I have not rerun the full
Kaggle harness after that launcher change. My attached notebook contains no
pre-filled results; I will execute and save its outputs for submission. I use the
earlier deadline displayed in the Kaggle interface: **5 December 2026, 21:00
UTC+5**, rather than the later 6 December date in the PDF brief.

## Third-party code, links and licenses

Core dependencies are [PyTorch](https://pytorch.org/) (BSD-3-Clause),
[Transformers](https://huggingface.co/docs/transformers/),
[PEFT](https://huggingface.co/docs/peft/),
[Accelerate](https://huggingface.co/docs/accelerate/),
[Safetensors](https://huggingface.co/docs/safetensors/),
[Hugging Face Hub](https://huggingface.co/docs/huggingface_hub/), Tokenizers and
[Soup 0.78.0](https://pypi.org/project/soup-cli/0.78.0/) (Apache-2.0).
FastAPI is MIT; Uvicorn and Starlette are BSD-3-Clause. The
[Qwen model license at the pinned revision](https://huggingface.co/Qwen/Qwen3-0.6B/raw/c1899de289a04d12100db370d81485cdf75e47ca/LICENSE)
is Apache-2.0. CUDA driver/cuBLAS/NVRTC remain subject to the
[NVIDIA CUDA terms](https://docs.nvidia.com/cuda/eula/index.html).
The official harness uses [Databricks Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k),
CC-BY-SA-3.0; neither dataset nor harness is redistributed in the service ZIP.

The complete package-declaration inventory, including support libraries and
provenance limits, is in [THIRD_PARTY_LICENSES.md](https://github.com/alastrm/soup-backend-multi-lora/blob/final-submission/submission/THIRD_PARTY_LICENSES.md).
My repository currently has no project-wide open-source license for my original
code. I list third-party licenses without assigning a new license to my code.
I do not vendor third-party binaries.
