"""Install only missing/incompatible runtime wheels; never replace working torch.

All newly installed versions are pinned. Kept image versions are written to the
startup report. Soup's training CLI extras are declared but unused dependencies
(TRL/datasets/pyarrow/bitsandbytes) are not downloaded for this HTTP service.
"""
import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

# name, known fallback pin, minimum compatible version, exclusive upper bound
RUNTIME = [
 ('soup-cli','0.78.0','0.78.0','0.78.1'),
 ('transformers','5.16.1','5.16.1','5.17'),('peft','0.20.0','0.20.0','0.21'),
 ('accelerate','1.16.0','1.4','2'),('safetensors','0.8.0','0.8','1'),
 ('huggingface-hub','1.33.0','1.5','2'),('tokenizers','0.23.3','0.23.1','0.24'),
 ('fastapi','0.115.12','0.115.12','0.116'),('starlette','0.46.2','0.40','0.47'),
 ('uvicorn','0.34.2','0.24','1'),('pydantic','2.14.4','2.10','3'),
 ('httpx','0.28.1','0.28','0.29'),('httpcore','1.0.9','1','2'),
 ('numpy','2.2.6','1.26','3'),('psutil','7.2.2','5.9','8'),
 ('packaging','26.4','24','27'),('PyYAML','6.0.4','6','7'),
 ('regex','2026.11.30','2025.10.22','2027'),('tqdm','4.70.1','4.60','5'),
 ('Jinja2','3.1.6','3.1.6','4'),('MarkupSafe','3.0.3','2.1','4'),
 ('filelock','4.2.4','3.13','5'),('fsspec','2026.9.0','2024','2027'),
 ('typing-extensions','4.16.0','4.16.0','5'),('typing-inspection','0.4.5','0.4.4','0.5'),
 ('annotated-types','0.8.0','0.6','1'),('annotated-doc','0.0.7','0.0.2','1'),
 ('anyio','4.16.0','4.8','5'),('h11','0.16.0','0.16','1'),
 ('idna','3.20','3.10','4'),('certifi','2026.11.20','2025','2027'),
 ('click','8.4.2','8.4.2','8.5'),('typer','0.27.3','0.27.3','0.28'),
 ('rich','15.0.0','13.8','16'),('plotext','6.1.0','5.2','7'),
 ('markdown-it-py','4.3.0','2.2','5'),('mdurl','0.1.2','0.1','1'),
 ('Pygments','2.21.0','2.15','3'),('shellingham','1.5.4','1.5','2'),
 ('hf-xet','1.8.0','1.6','2'),('requests','2.34.2','2.32.2','3'),
 ('urllib3','2.8.0','2.2','3'),('charset-normalizer','3.5.3','3','4'),
]


def make_plan(version_of=md.version):
    from packaging.version import Version
    keep, install = {}, []
    for name,pin,lower,upper in RUNTIME:
        try: current = version_of(name)
        except md.PackageNotFoundError: current = None
        if current and Version(lower)<=Version(current)<Version(upper): keep[name]=current
        else: install.append(f'{name}=={pin}')
    # Pydantic-core is ABI-coupled, not a broadly interchangeable dependency.
    parent = 'pydantic==2.14.4' in install
    requirements = ['pydantic_core==2.50.5'] if parent else (
        [r.split(';')[0].replace(' ','') for r in md.requires('pydantic') or [] if r.lower().replace('_','-').startswith('pydantic-core==')])
    for requirement in requirements:
        name,version = requirement.split('==')
        try: current = version_of(name)
        except md.PackageNotFoundError: current = None
        if current != version: install.append(requirement)
        else: keep[name]=current
    try: torch_version = version_of('torch')
    except md.PackageNotFoundError: torch_version = None
    if torch_version is None or not Version('2.6')<=Version(torch_version)<Version('3'):
        install.append('torch==2.6.0')
    else: keep['torch']=torch_version
    return keep,install


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--dry-run',action='store_true'); args=parser.parse_args()
    start=time.monotonic()
    # packaging exists in Kaggle; install a single pinned tiny bootstrap if absent.
    try: import packaging
    except ImportError:
        subprocess.run([sys.executable,'-m','pip','install','--no-cache-dir','--no-deps','packaging==26.4'],check=True)
    keep,install=make_plan()
    print(json.dumps({'kept':keep,'install':install},indent=2),flush=True)
    if not args.dry_run and install:
        # Torch fallback uses normal dependency resolution only on a machine
        # without a compatible torch. Kaggle normally never takes this path.
        if 'torch==2.6.0' in install:
            cmd=[sys.executable,'-m','pip','install','--no-cache-dir','--prefer-binary','torch==2.6.0',
                 'networkx==3.4.2','sympy==1.13.1','mpmath==1.3.0','setuptools==78.1.0']
            if os.getenv('SOUP_DEVICES')=='cpu': cmd += ['--index-url','https://download.pytorch.org/whl/cpu']
            subprocess.run(cmd,check=True); install.remove('torch==2.6.0')
        if install:
            # No resolver can silently pull a second CUDA stack or large train extras.
            install=[s.replace('soup-cli==','soup-cli[train]==') for s in install]
            subprocess.run([sys.executable,'-m','pip','install','--no-cache-dir','--no-compile','--only-binary=:all:',
                            '--no-deps',*install],check=True)
    report={'kept':keep,'installed':install,'dependency_seconds':time.monotonic()-start,'dry_run':args.dry_run}
    path=Path(os.getenv('SOUP_STARTUP_REPORT',str(Path(tempfile.gettempdir())/'soup-startup.json')))
    try: path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    except OSError: pass
    print(f'dependency phase: {report["dependency_seconds"]:.3f}s',flush=True)


if __name__=='__main__': main()
