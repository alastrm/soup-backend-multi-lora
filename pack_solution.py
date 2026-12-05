#!/usr/bin/env python3
"""Build a small Linux service package from an explicit, reviewed allowlist.

Run: python pack_solution.py
Works from any directory. No third-party dependencies, model imports or downloads.
Tests, benchmarks, Windows tools and every unlisted file stay outside the ZIP.
"""
from __future__ import annotations

import ast
import argparse
import os
from pathlib import Path
import stat
import zipfile

PROJECT = Path(__file__).resolve().parent
SOURCE = PROJECT / "solution"
OUTPUT = PROJECT / "solution.zip"
FILES = (
    "__init__.py",
    "bootstrap.py",
    "artifacts.py",
    "install_runtime.py",
    "contracts.py",
    "data.py",
    "export.py",
    "scheduler.py",
    "server.py",
    "shared.py",
    "attention.py",
    "cuda_kernels.py",
    "cuda_math.py",
    "flat.py",
    "fused_norm.py",
    "native.py",
    "training.py",
    "run.sh",
    "requirements-linux.lock",
    "requirements-cuda.lock",
    "README.md",
    "EXPERIMENTS.md",
)


def collect_files() -> dict[str, bytes]:
    root = SOURCE.resolve(strict=True)
    payloads = {}
    for name in FILES:
        path = SOURCE / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Required regular file is missing or a symlink: {path}")
        if not path.resolve(strict=True).is_relative_to(root):
            raise ValueError(f"File escapes the solution directory: {path}")
        data = path.read_bytes()
        if path.suffix == ".sh" and b"\r" in data:
            raise ValueError(f"Shell script must use LF line endings: {path}")
        if path.suffix == ".py":
            tree = ast.parse(data, filename=str(path))
            # Refuse an incomplete package if a future service change introduces
            # a local module that was not added to the allowlist.
            for node in ast.walk(tree):
                modules = ([node.module] if isinstance(node, ast.ImportFrom) and node.module
                           else [a.name for a in node.names] if isinstance(node, ast.Import) else [])
                for module in modules:
                    if module.startswith("solution."):
                        dependency = module.removeprefix("solution.").replace(".", "/") + ".py"
                        if dependency not in FILES:
                            raise ValueError(f"Missing packaged dependency: {module} imported by {name}")
        payloads["solution/" + name] = data
    return payloads


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    output=parser.parse_args().output.resolve()
    if output.suffix.lower()!='.zip':
        raise ValueError('Output must be a .zip archive')
    if output.name.casefold().startswith('solution-stable-'):
        raise ValueError('The passed rollback archive is immutable')
    payloads = collect_files()
    temporary = output.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name, data in payloads.items():
                # Stable metadata gives byte-for-byte reproducible packages.
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                mode = 0o755 if name.endswith(".sh") else 0o644
                info.external_attr = (stat.S_IFREG | mode) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, data, compresslevel=9)
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None or archive.namelist() != list(payloads):
                raise ValueError("Archive integrity or allowlist verification failed")
            for name, data in payloads.items():
                if archive.read(name) != data:
                    raise ValueError(f"Archive content verification failed: {name}")
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f"{output}\n{output.stat().st_size:,} bytes ({output.stat().st_size / 1024:.2f} KiB)")
    print(f"{len(payloads)} files; {sum(map(len, payloads.values())):,} bytes before compression")
    for name in payloads:
        print(name)


if __name__ == "__main__":
    main()
