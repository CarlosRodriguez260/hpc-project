"""One-time CUDA toolchain setup for numba CUDA on Windows (Python 3.14/CUDA 13.x).

numba >= 0.65 Windows wheels no longer bundle the CUDA compiler pieces, so on
a machine with only the NVIDIA display driver we fetch them from conda-forge:

- ``cuda-nvvm-tools``  -> ``<venv>/nvvm/bin/nvvm.dll`` +
                          ``<venv>/nvvm/libdevice/libdevice.*.bc``
- ``cuda-cudart``      -> ``<venv>/bin/cudart64_*.dll``

numba auto-discovers this conda-style layout once ``<venv>/conda-meta``
exists, so no environment variables are needed afterwards.

Usage (once, after `uv sync`):
    uv run python setup_nvvm.py [--nvvm-version 13.5.79] [--cudart-version 13.5.76]
"""

import argparse
import json
import re
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

CONDA_BASE = "https://conda.anaconda.org/conda-forge"
NVVM_PKG = "cuda-nvvm-tools"  # nvvm64_*.dll + libdevice.*.bc for win-64
CUDART_PKG = "cuda-cudart"    # cudart64_*.dll for win-64


def _version_of(basename: str) -> str:
    m = re.search(r"(\d+\.\d+\.\d+)", basename)
    if not m:
        raise SystemExit(f"cannot parse version from {basename}")
    return m.group(1)


def _api_files(pkg_name: str) -> list[str]:
    with urllib.request.urlopen(
        f"https://api.anaconda.org/package/conda-forge/{pkg_name}", timeout=30
    ) as resp:
        data = json.loads(resp.read().decode())
    return [
        f["basename"].rsplit("/", 1)[-1]
        for f in data.get("files", [])
        if f.get("attrs", {}).get("subdir") == "win-64"
    ]


def pick_version(pkg_name: str, default: str | None = None) -> str:
    names = _api_files(pkg_name)
    versions = sorted(
        {_version_of(b) for b in names if b.startswith(f"{pkg_name}-")},
        key=lambda v: [int(x) for x in v.split(".")],
    )
    if default and default in versions:
        return default
    return versions[-1]


def find_build(pkg_name: str, version: str) -> str:
    candidates = [
        b for b in _api_files(pkg_name)
        if b.startswith(f"{pkg_name}-{version}-")
    ]
    if not candidates:
        raise SystemExit(f"no win-64 {pkg_name} build for version {version}")
    return sorted(candidates)[-1]


def download_pkg(pkg_name: str, version: str) -> Path:
    pkg = find_build(pkg_name, version)
    url = f"{CONDA_BASE}/win-64/{pkg}"
    print(f"Downloading {url}")
    tmp = Path(sys.prefix) / f".tmp_{pkg}"
    with urllib.request.urlopen(url, timeout=600) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    return tmp


def extract_members(conda_pkg: Path, predicate, install_dir: Path,
                    rename: str | None = None) -> list[Path]:
    """Extract matching payload files into `install_dir`."""
    inner_tar = Path(sys.prefix) / f".tmp_{conda_pkg.name}.tar.zst"
    installed: list[Path] = []
    try:
        with zipfile.ZipFile(conda_pkg) as zf:
            pkg_tar = next(n for n in zf.namelist()
                           if n.startswith("pkg-") and n.endswith(".tar.zst"))
            with zf.open(pkg_tar) as src, open(inner_tar, "wb") as dst:
                shutil.copyfileobj(src, dst)

        install_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(inner_tar, "r:zst") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not predicate(m.name):
                    continue
                target = install_dir / (rename or Path(m.name).name)
                with tf.extractfile(m) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                installed.append(target)
    finally:
        conda_pkg.unlink(missing_ok=True)
        inner_tar.unlink(missing_ok=True)
    return installed


def install_nvvm(version: str) -> list[Path]:
    venv = Path(sys.prefix)
    pkg = download_pkg(NVVM_PKG, version)
    dll = extract_members(
        pkg,
        lambda n: n.endswith(".dll") and "nvvm" in n,
        venv / "nvvm" / "bin",
        rename="nvvm.dll",
    )
    bc = extract_members(
        pkg,
        lambda n: n.endswith(".bc"),
        venv / "nvvm" / "libdevice",
    )
    return dll + bc


def install_cudart(version: str) -> list[Path]:
    venv = Path(sys.prefix)
    pkg = download_pkg(CUDART_PKG, version)
    return extract_members(
        pkg,
        lambda n: n.endswith(".dll") and "cudart" in n.lower(),
        venv / "bin",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nvvm-version", default=None)
    parser.add_argument("--cudart-version", default=None)
    args = parser.parse_args()

    venv = Path(sys.prefix)
    nvvm_dll = venv / "nvvm" / "bin" / "nvvm.dll"

    nvvm_version = pick_version(NVVM_PKG, args.nvvm_version)
    if not (nvvm_dll.exists()
            and any((venv / "nvvm" / "libdevice").glob("libdevice*.bc"))):
        for f in install_nvvm(nvvm_version):
            print(f"Installed: {f}")
    else:
        print(f"NVVM already installed: {nvvm_dll}")

    cudart_version = pick_version(CUDART_PKG, args.cudart_version)
    if not any((venv / "bin").glob("cudart64_*.dll")):
        for f in install_cudart(cudart_version):
            print(f"Installed: {f}")
    else:
        print("cudart already installed under <venv>/bin")

    # numba only probes the conda-style layout when `conda-meta` exists
    (venv / "conda-meta").mkdir(parents=True, exist_ok=True)
    print("numba will now auto-discover NVVM/cudart under sys.prefix.")


if __name__ == "__main__":
    main()
