# Third-party license inventory

Package declarations were read from the locally installed distribution metadata
on 2026-12-05. Versions below describe the local evidence environment and exact
fallback pins, not an assertion that every retained Kaggle image version matched.
`install_runtime.py` records retained versions in `/tmp/soup-startup.json`.

No third-party wheels, CUDA binaries, model weights, dataset or harness are bundled
in the service ZIP. Binary wheel notices may cover additional components (for
example NumPy BLAS libraries and PyTorch's bundled dependencies); their upstream
LICENSE/NOTICE files remain authoritative. This is a declaration inventory, not
an exhaustive binary SBOM or a new license grant for original project code.
The repository has no project-wide open-source license; no license is invented here.

| Component | Local/fallback version | Declared license | Scope |
|---|---|---|---|
| [soup-cli](https://pypi.org/project/soup-cli/0.78.0/) | 0.78.0 | Apache-2.0 | runtime |
| [transformers](https://pypi.org/project/transformers/5.16.1/) | 5.16.1 | Apache-2.0 | runtime |
| [peft](https://pypi.org/project/peft/0.20.0/) | 0.20.0 | Apache-2.0 | runtime |
| [accelerate](https://pypi.org/project/accelerate/1.16.0/) | 1.16.0 | Apache-2.0 | runtime |
| [safetensors](https://pypi.org/project/safetensors/0.8.0/) | 0.8.0 | Apache-2.0 | runtime |
| [huggingface-hub](https://pypi.org/project/huggingface-hub/1.33.0/) | 1.33.0 | Apache-2.0 | runtime |
| [tokenizers](https://pypi.org/project/tokenizers/0.23.3/) | 0.23.3 | Apache-2.0 | runtime |
| [fastapi](https://pypi.org/project/fastapi/0.115.12/) | 0.115.12 | MIT | runtime |
| [starlette](https://pypi.org/project/starlette/0.46.2/) | 0.46.2 | BSD-3-Clause | runtime |
| [uvicorn](https://pypi.org/project/uvicorn/0.34.2/) | 0.34.2 | BSD-3-Clause | runtime |
| [pydantic](https://pypi.org/project/pydantic/2.14.4/) | 2.14.4 | MIT | runtime |
| [httpx](https://pypi.org/project/httpx/0.28.1/) | 0.28.1 | BSD-3-Clause | runtime |
| [httpcore](https://pypi.org/project/httpcore/1.0.9/) | 1.0.9 | BSD-3-Clause | runtime |
| [numpy](https://pypi.org/project/numpy/2.2.6/) | 2.2.6 | BSD-3-Clause (see wheel notices) | runtime |
| [psutil](https://pypi.org/project/psutil/7.2.2/) | 7.2.2 | BSD-3-Clause | runtime |
| [packaging](https://pypi.org/project/packaging/26.4/) | 26.4 | Apache-2.0 OR BSD-2-Clause | runtime |
| [PyYAML](https://pypi.org/project/PyYAML/6.0.4/) | 6.0.4 | MIT | runtime |
| [regex](https://pypi.org/project/regex/2026.11.30/) | 2026.11.30 | Apache-2.0 AND CNRI-Python | runtime |
| [tqdm](https://pypi.org/project/tqdm/4.70.1/) | 4.70.1 | MPL-2.0 AND MIT | runtime |
| [Jinja2](https://pypi.org/project/Jinja2/3.1.6/) | 3.1.6 | BSD-3-Clause (see wheel notices) | runtime |
| [MarkupSafe](https://pypi.org/project/MarkupSafe/3.0.3/) | 3.0.3 | BSD-3-Clause | runtime |
| [filelock](https://pypi.org/project/filelock/4.2.4/) | 4.2.4 | MIT | runtime |
| [fsspec](https://pypi.org/project/fsspec/2026.9.0/) | 2026.9.0 | BSD-3-Clause | runtime |
| [typing-extensions](https://pypi.org/project/typing-extensions/4.16.0/) | 4.16.0 | PSF-2.0 | runtime |
| [typing-inspection](https://pypi.org/project/typing-inspection/0.4.5/) | 0.4.5 | MIT | runtime |
| [annotated-types](https://pypi.org/project/annotated-types/0.8.0/) | 0.8.0 | MIT | runtime |
| [annotated-doc](https://pypi.org/project/annotated-doc/0.0.7/) | 0.0.7 | MIT | runtime |
| [anyio](https://pypi.org/project/anyio/4.16.0/) | 4.16.0 | MIT | runtime |
| [h11](https://pypi.org/project/h11/0.16.0/) | 0.16.0 | MIT | runtime |
| [idna](https://pypi.org/project/idna/3.20/) | 3.20 | BSD-3-Clause | runtime |
| [certifi](https://pypi.org/project/certifi/2026.11.20/) | 2026.11.20 | MPL-2.0 | runtime |
| [click](https://pypi.org/project/click/8.4.2/) | 8.4.2 | BSD-3-Clause | runtime |
| [typer](https://pypi.org/project/typer/0.27.3/) | 0.27.3 | MIT | runtime |
| [rich](https://pypi.org/project/rich/15.0.0/) | 15.0.0 | MIT | runtime |
| [plotext](https://pypi.org/project/plotext/6.1.0/) | 6.1.0 | MIT | runtime |
| [markdown-it-py](https://pypi.org/project/markdown-it-py/4.3.0/) | 4.3.0 | MIT | runtime |
| [mdurl](https://pypi.org/project/mdurl/0.1.2/) | 0.1.2 | MIT | runtime |
| [Pygments](https://pypi.org/project/Pygments/2.21.0/) | 2.21.0 | BSD-2-Clause | runtime |
| [shellingham](https://pypi.org/project/shellingham/1.5.4/) | 1.5.4 | ISC | runtime |
| [hf-xet](https://pypi.org/project/hf-xet/1.8.0/) | 1.8.0 | Apache-2.0 | runtime |
| [requests](https://pypi.org/project/requests/2.34.2/) | 2.34.2 | Apache-2.0 | runtime |
| [urllib3](https://pypi.org/project/urllib3/2.8.0/) | 2.8.0 | MIT | runtime |
| [charset-normalizer](https://pypi.org/project/charset-normalizer/3.5.3/) | 3.5.3 | MIT | runtime |
| [pydantic-core](https://pypi.org/project/pydantic-core/2.50.5/) | 2.50.5 | MIT | runtime |
| [torch](https://pytorch.org/) | 2.6.0+cu124 | BSD-3-Clause | runtime |
| [networkx](https://pypi.org/project/networkx/3.4.2/) | 3.4.2 | BSD-3-Clause (see wheel notices) | Torch fallback/support |
| [sympy](https://pypi.org/project/sympy/1.13.1/) | 1.13.1 | BSD-3-Clause (see wheel notices) | Torch fallback/support |
| [mpmath](https://pypi.org/project/mpmath/1.3.0/) | 1.3.0 | BSD-3-Clause (see wheel notices) | Torch fallback/support |
| [setuptools](https://pypi.org/project/setuptools/78.1.0/) | 78.1.0 | MIT (see wheel notices) | Torch fallback/support |

## Model, hardware libraries and evaluation data

- **Qwen/Qwen3-0.6B**, revision `c1899de289a04d12100db370d81485cdf75e47ca`:
  [Apache-2.0 model license](https://huggingface.co/Qwen/Qwen3-0.6B/raw/c1899de289a04d12100db370d81485cdf75e47ca/LICENSE).
  Downloaded at startup; not vendored.
- **NVIDIA CUDA driver, NVRTC and cuBLAS**: governed by
  [NVIDIA's CUDA SDK agreement and supplement](https://docs.nvidia.com/cuda/eula/index.html).
  System/Torch-provided libraries, not redistributed in the solution archive.
- **databricks/databricks-dolly-15k**, owned by Databricks, Inc.:
  [dataset card and CC-BY-SA-3.0 declaration](https://huggingface.co/datasets/databricks/databricks-dolly-15k).
  Used by the official harness; production receives only submitted examples.
  Dataset, validation records and trained adapters are not part of the ZIP.
- **Official harness kit**: supplied by competition organizers as notebook input.
  No separate license is asserted without an explicit license in that kit; it is
  not published or vendored by this repository.
- **Python**: [PSF license](https://docs.python.org/3/license.html), environment dependency.

The CUDA lock file also records upstream Torch CUDA dependencies (NVIDIA libraries
and Triton). They are not a custom vendored runtime. Consult the installed wheels'
licenses if redistributing those wheels; the service archive contains none of them.
Custom packing/reduction/RMSNorm kernels are project source, not copied NVIDIA
sample files. Qwen RMSNorm behavior is implemented against Transformers' public
module interface and tested against its Apache-2.0 implementation.
