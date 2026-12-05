# Final submission instructions

No production optimization remains. Use native default, T4 token budget 2560.
Confirmed compute revision: `312ed9edee2c17af1a6ba694fa160bafcb7528a7`.
Pinned notebook source revision: **`5e43b0be8146637404a7cc49f7930ac42b5c6d61`**.
The latter contains the same Python/lock files, one explicit native-default line
in run.sh, final documentation and the clean service packager.

The attachment is [submission/kaggle_final.ipynb](submission/kaggle_final.ipynb).
Its GitHub/Kaggle cells have not been executed by the agent. Its JSON/code syntax,
source pin and local preparation path were checked. Actual run results must be
produced by Kaggle, not pre-filled from historical reports.

## 1. Push from PowerShell

The existing origin is `https://github.com/alastrm/soup-backend-multi-lora.git`.
Run these commands yourself. Authentication, if needed, stays with you. Do not
force-push or replace the confirmed rollback tags.

```powershell
Set-Location C:\AGp\soup-backend-multi-lora

.\.venv\Scripts\python.exe -B submission\verify.py
if ($LASTEXITCODE -ne 0) { throw 'Frozen-source verification failed' }
if (git status --porcelain) { throw 'Working tree must be clean before publication' }

git remote get-url origin
git push origin HEAD:refs/heads/final-submission
if ($LASTEXITCODE -ne 0) { throw 'Branch push failed' }
git push origin refs/tags/passed-1.7018 refs/tags/passed-1.8763 refs/tags/final-submission
if ($LASTEXITCODE -ne 0) { throw 'Tag push failed' }
```

The `final-submission` branch contains the pinned ancestor commit. Make the
repository readable without credentials so a fresh Kaggle session can clone it.
The pinned commit, not the branch tip or a mutable tag, selects executed code.
No harness, `.venv`, model, adapter or `quick/` artifacts are added by these steps.

## 2. Kaggle settings and cells

Upload `submission/kaggle_final.ipynb` as a notebook, select **GPU T4 Г—2**, enable
**Internet**, attach exactly one complete official harness-kit dataset, and start
a **fresh session**. Then choose **Run All**. No placeholder commit or dataset
slug needs editing. The cells:

1. Check two T4 GPUs and an empty final solution/output destination.
2. Clone the repository at the full pinned SHA, verify unchanged compute code,
   and build/extract the 22-file service into `/kaggle/working/solution`.
3. Locate the attached official kit, copy it outside solution/, and record its
   file hashes without changing it.
4. Run exactly the official full command below, clearing stale `SOUP_*` development
   overrides. The harness starts `run.sh`; do not run a separate server.
5. Read actual score/quality/isolation JSON, check delivery/gates and both observed
   NativeEngine workers, and retain `/kaggle/working/stand-out`.

```bash
bash /kaggle/working/harness/run_stand.sh \
  /kaggle/working/solution \
  /kaggle/working/stand-out
```

This command needs no `SOUP_COMPUTE_BACKEND` or `SOUP_MICRO_TOKENS` assignment.
`run.sh` defaults to strict native. Explicit diagnostic overrides still exist in
source, but the notebook supplies none. Effective token budgets may adapt after
an OOM; the configured initial T4 budget is 2560.

## 3. Save and submit

Save a notebook version **with outputs**, keeping at least:

- `/kaggle/working/solution/` вЂ” the actual service extracted from the pinned source;
- `/kaggle/working/stand-out/` вЂ” logs, drive/quality/score JSON, isolation and adapters;
- `harness-console.log`, `provenance.json`, `implementation-check.json`;
- the copied English writeup, license inventory and brief audit.

The canonical score is `stand-out/drive/score.json`; a convenience copy also
appears at `stand-out/score.json`. Do not require an exact repeat of 1.8763, and
do not fabricate outputs: session/seed variation is possible. The notebook
requires all deliveries and official pass gates, not an invented timing target.
Do not zip the entire adapter output tree on the limited working filesystem.

Paste [WRITEUP.md](WRITEUP.md) into the competition writeup and attach the executed
notebook. License links already point to upstream sources and the published
`final-submission` branch. Check that the published repository/notebook links
open for judges. Use the earlier Kaggle-interface deadline: **5 December 2026, 21:00 UTC+5**; the PDF's 6 December date is later.

## Audit and rollback

- [Requirement-by-requirement audit](submission/BRIEF_AUDIT.md).
- [Third-party license declarations](submission/THIRD_PARTY_LICENSES.md).
- [Machine-readable frozen-code provenance](submission/provenance.json).
- `solution-final.zip` is the final service-only archive, without tests/data/cache.
- `solution-stable-1.8763.zip` remains the exact 70,507-byte confirmed archive,
  SHA256 `a48ab8c79422a6febf08172b465545390536beea27fd216ead48a747d60764ef`.
- The older 1.7018 archive/tag is unchanged. No agent login, push or new Kaggle run
  is part of this preparation.
