# Final compliance audit

Scope: `harness/backend-brief-en.pdf`, version 2026-11-29, all seven pages;
local AGENTS.md; official kit contract; runtime implementation frozen at
`312ed9edee2c17af1a6ba694fa160bafcb7528a7`. Evidence is source inspection,
the retained 43-test local regression and the participant's official 1.8763 run.
The audit does not replace hidden-seed judging.

| Brief requirement | Implementation / evidence | Finding |
|---|---|---|
| В§1 shared base and user adapters | `shared.py`, `native.py`: one frozen decoder pass for independently routed rows. Mixed-rank/target math tests. | Satisfied. |
| В§1 tiers and deadlines | `scheduler.py`: fast-first admission, preemption at microbatch boundaries, batch filling and aging. Harness owns scoring deadlines. | 186/186 in SLA in reported run. |
| В§1.1/1.2 HTTP host, port, four endpoints | `server.py`: 127.0.0.1:8000, exactly the four contracted routes. | Official API PASS. |
| POST 200 and response fields; malformed request 400 | Pydantic validation mapped to 400; fresh server UUID, token, tier, Unix deadline. | Unit and official API checks pass. |
| Repeated client job_id accepted | UUID identity is generated server-side; client ID excluded from stored training spec. | Contract tests pass; no result reuse. |
| Status fields and status vocabulary | Coordinator publishes queued/running/done/failed, step counts, loss and done_at. | API and step/remainder tests pass. |
| Missing/wrong/foreign token and unknown job all 404 | `scheduler.authorize`, `server.authorized`; constant-time token comparison. | API/security tests and official access gate pass. |
| Authenticated unfinished adapter 409 | `server.adapter`, readiness checked after authorization. | Official API PASS. |
| Adapter tar exactly two root files, no README/directories | `export.py`: explicit names, regular tar members. | Tar unit tests; all 186 official exports evaluated. |
| Base Qwen3-0.6B unchanged, frozen, not below FP16 | `bootstrap.py` pinned model revision; `SharedEngine.load` FP16 CUDA; `requires_grad_(False)`. | Frozen-base tests; official quality PASS. |
| Both GPUs, each charged by scorer | `server.select_devices` enumerates CUDA devices; spawned worker per GPU. No tensor/model parallel copy per user. | Reported full 2Г—T4 run. |
| Every job finishes and delivers unchanged PEFT-loadable adapter | Completion waits for retained serialized artifact. No TTL/download eviction or job dropping. | 186/186 delivered; official PEFT quality evaluation PASS. |
| Fresh training despite matching examples/seed | New A/B, optimizer and UUID per request. Cached metadata/FP16 shadows are session-local, not trained results. | Freshness tests; official isolation PASS. |
| В§1.3 exact Alpaca/chat formatting and loss mask | `data.py` calls Soup 0.78.0 formatting and assistant-label functions directly. | Shared reference dependency; official quality PASS. |
| Assistant-only shifted labels including reference template tokens | `labels[1:] != -100`; no hand-written mask approximation. | Weighted-loss oracle and official validation. |
| В§1.4 exact batch membership, remainders, total_steps, no early stop | Current logical-step slices only, `ceil(N/batch_size)*epochs`, remainder retained. | Step, remainder and checkpointing tests pass. |
| Step loss mean over all answer tokens | Each CE term divided by that user's entire logical-step target count, including accumulation. | Dense-gradient oracle and isolation tests pass. |
| AdamW, betas/eps/decay/lr, no warmup or 8-bit states | `flat.py` / `shared.py`: (.9,.999), 1e-8, .01, constant requested lr, independent FP32 states. | Exact optimizer/offload tests pass. |
| Per-adapter clipping 1.0 | One independent parameter vector/norm per user. | Unit/math tests; no global cross-user norm. |
| LoRA init, dropout, alpha/r, rank/targets | A Kaiming-uniform, B zero, no dropout; mixed/odd ranks and missing-target routing. | Odd-rank, scale, mixed-target and r64 tests pass. |
| FP16 base, FP32 LoRA/moments under AGENTS.md | FP16 working GEMMs, FP32 master weights/gradients/states. FP16 export only. | Precision assertions and FP16-export comparison pass. |
| В§2 startup в‰¤300 s, all workers/kernels warm first | Model download, offline switch, load and forward/backward/AdamW/NVRTC warmup before HTTP startup completes. | Reported official readiness 69 s. |
| Dependency pins and torchao issue | `run.sh` uninstalls torchao; installer pins newly installed wheels and retains compatible image packages with a report. | Official startup succeeded; not a fully hermetic lock of retained image packages. |
| Normal launch selects native without tuning environment | Final run.sh defaults SOUP_COMPUTE_BACKEND to native; T4 auto budget remains 2560, head 256, max rows 16, checkpointing off. | Launcher-only clarification; no Python/lock changes from 312ed9e. |
| Zero network after readiness | Sole model download in bootstrap before startup; worker loads local-only; HF offline/telemetry flags. Installer completes before server. | Source call-path audit; no separate Kaggle packet trace claimed. |
| В§2.1 validation data never reaches service | HTTP body contains training examples only; no harness/validation import, file path or public seed in runtime. | Static import/literal audit, archive allowlist and source review. |
| В§3 custom CUDA permitted | Header-free NVRTC pack/reduce/RMS kernels; cuBLAS through Torch; no unsupported optimizer/precision substitution. | Explicitly allowed by brief; local kernels/math tests pass. |
| В§4 score, deadlines, GPU-hours not manipulated | Ordinary API completion after export; scorer unchanged, both GPUs charged. Response deadline not used to influence scoring. | Official score 1.8763, all gates pass. |
| В§4.5 scenario mean в‰¤+.01, each adapter в‰¤+.10 | Full official 186-adapter quality evaluation. | All four scenarios pass; largest individual shift +.042170. |
| В§4.6 canary, owner learning, garbage neighbor, access | Row attention/routing/gradients isolated; fresh repeated jobs and independent tokens. | Official PASS; maximum canary neighbor change .001178, garbage .000136; owner learned. |
| В§4.7 all deliveries required | No deadline-based cancellation or dropping. | Zero missing adapters in official report. |
| В§4.8/4.9 threshold/tiebreak | Score 1.8763 >1.2; tiebreak mean fast p95 1.477. | Reported official result, not predicted ranking. |
| В§5.1 notebook, T4Г—2, Internet, attached official kit | Prepared notebook clones a full pinned commit, builds clean solution and runs full kit to `/kaggle/working/stand-out`. | Prepared and locally syntax-checked; user must execute/save on Kaggle. |
| В§5.1 writeup, full hypothesis table, third-party links/licenses | Root WRITEUP.md, license inventory, results with provenance and rejected trials. | Prepared. |
| В§5.2 hidden seed, clean judging image | No public-seed/ID branches or reference reads; no changes to official kit. | Source audit; hidden-seed outcome cannot be certified in advance. |
| В§5.3 all jobs treated the same, no harness detection | Admission uses request tier, length and remaining work; IDs are server UUIDs. Tests/benchmarks absent from service ZIP. | Static/manual source audit. |
| В§5.3 one participant | No participant identity or authorship attestation is inferred from code. | Participant's submission responsibility. |
| В§6 timing: use earlier Kaggle interface deadline, 5 Dec 2026 21:00 UTC+5 | Instructions identify the deadline and require retained outputs. No upload/login performed by agent. | User action remains. |

## Frozen implementation boundary

All packaged Python modules and dependency locks must match commit 312ed9e
(line-ending-normalized for Git cross-platform checkouts). `run.sh` differs only
by `export SOUP_COMPUTE_BACKEND="${SOUP_COMPUTE_BACKEND:-native}"`.
Documentation and packaging/provenance files may differ. The original confirmed
archive remains `solution-stable-1.8763.zip`, SHA256
`a48ab8c79422a6febf08172b465545390536beea27fd216ead48a747d60764ef`.
The launcher clarification is not represented as a new full official run.

`3840` is rejected (score 1.8677, fast p95 1.609). No production tuning, new
kernel, scheduler change or optimizer change is part of final preparation.

Final deadline clarification: Kaggle displays **5 December 2026, 21:00 UTC+5**. This earlier interface deadline takes precedence for submission planning over the PDF's 6 December date. The full 3840 run also passed SLA 186/186, API/quality/isolation, with startup 59 s; default is still retained.
