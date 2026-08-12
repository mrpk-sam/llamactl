"""
Hardware & environment detection for llamactl.

Everything here is best-effort and degrades gracefully: on a box without a GPU,
without nvidia-smi, or without CUDA, detection returns None/unknown rather than
crashing, so the TUI can prompt the user to fill values in manually.

No hard dependency on nvidia-smi / dmidecode being present.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field, asdict
from pathlib import Path


# --- CUDA compute-capability -> nvcc arch number -----------------------------
# We map the marketing name / detected compute capability to the sm_XX number
# used by -DCMAKE_CUDA_ARCHITECTURES. This is the value that bit us during the
# original build (Pascal=61, Ada/4070=89).
COMPUTE_CAP_TO_ARCH = {
    "6.1": "61",   # Pascal (P2000, 1080)
    "7.0": "70",   # Volta
    "7.5": "75",   # Turing (2080, T4)
    "8.0": "80",   # Ampere (A100)
    "8.6": "86",   # Ampere (3090, 3080)
    "8.9": "89",   # Ada Lovelace (4070, 4090)
    "9.0": "90",   # Hopper (H100)
    "12.0": "120", # Blackwell (5090) - best-effort
}


def _run(cmd: list[str], timeout: int = 10) -> str | None:
    """Run a command, return stdout stripped, or None on any failure."""
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        if out.returncode != 0:
            return None
        return out.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


@dataclass
class GPUInfo:
    present: bool = False
    name: str | None = None
    vram_mb: int | None = None
    compute_cap: str | None = None      # e.g. "8.9"
    cuda_arch: str | None = None        # e.g. "89"
    driver_version: str | None = None
    cuda_umd_version: str | None = None  # CUDA version the driver supports
    count: int = 0


@dataclass
class CUDAToolkit:
    nvcc_present: bool = False
    nvcc_version: str | None = None     # e.g. "13.3"
    nvcc_path: str | None = None


@dataclass
class SystemInfo:
    cpu_model: str | None = None
    cpu_cores: int | None = None
    ram_total_mb: int | None = None
    ram_available_mb: int | None = None


@dataclass
class BuildEnv:
    gcc_version: str | None = None
    cmake_present: bool = False
    git_present: bool = False
    openssl_dev: bool | None = None     # libssl-dev present (needed for -hf over https)
    curl_dev: bool | None = None


@dataclass
class Detected:
    gpu: GPUInfo = field(default_factory=GPUInfo)
    cuda: CUDAToolkit = field(default_factory=CUDAToolkit)
    system: SystemInfo = field(default_factory=SystemInfo)
    build: BuildEnv = field(default_factory=BuildEnv)

    def to_dict(self) -> dict:
        return asdict(self)


# --- GPU ---------------------------------------------------------------------
def detect_gpu() -> GPUInfo:
    info = GPUInfo()
    if not shutil.which("nvidia-smi"):
        return info

    # name, memory, driver in one query
    q = _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    if not q:
        return info

    lines = [l for l in q.splitlines() if l.strip()]
    if not lines:
        return info

    info.present = True
    info.count = len(lines)
    # use first GPU for arch/vram decisions
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) >= 4:
        info.name = parts[0]
        try:
            info.vram_mb = int(float(parts[1]))
        except ValueError:
            pass
        info.driver_version = parts[2]
        info.compute_cap = parts[3]
        info.cuda_arch = COMPUTE_CAP_TO_ARCH.get(parts[3])
        # If compute_cap not in our table, derive: "8.9" -> "89"
        if info.cuda_arch is None and re.match(r"^\d+\.\d+$", parts[3]):
            info.cuda_arch = parts[3].replace(".", "")

    # CUDA version the driver supports (from nvidia-smi header)
    smi = _run(["nvidia-smi"])
    if smi:
        m = re.search(r"CUDA Version:\s*([\d.]+)", smi)
        if m:
            info.cuda_umd_version = m.group(1)

    return info


# --- CUDA toolkit ------------------------------------------------------------
def detect_cuda_toolkit() -> CUDAToolkit:
    ck = CUDAToolkit()
    # Prefer /usr/local/cuda/bin/nvcc over a system one (the dual-toolkit trap)
    candidates = ["/usr/local/cuda/bin/nvcc"]
    which = shutil.which("nvcc")
    if which:
        candidates.append(which)

    for path in candidates:
        if Path(path).exists():
            v = _run([path, "--version"])
            if v:
                ck.nvcc_present = True
                ck.nvcc_path = path
                m = re.search(r"release\s+([\d.]+)", v)
                if m:
                    ck.nvcc_version = m.group(1)
                break
    return ck


# --- System (CPU/RAM) --------------------------------------------------------
def detect_system() -> SystemInfo:
    si = SystemInfo()

    # CPU model + cores from /proc/cpuinfo (portable, no deps)
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        m = re.search(r"model name\s*:\s*(.+)", cpuinfo)
        if m:
            si.cpu_model = m.group(1).strip()
        si.cpu_cores = os.cpu_count()
    except OSError:
        pass

    # RAM from /proc/meminfo (kB -> MB)
    try:
        meminfo = Path("/proc/meminfo").read_text()
        mt = re.search(r"MemTotal:\s*(\d+)\s*kB", meminfo)
        ma = re.search(r"MemAvailable:\s*(\d+)\s*kB", meminfo)
        if mt:
            si.ram_total_mb = int(mt.group(1)) // 1024
        if ma:
            si.ram_available_mb = int(ma.group(1)) // 1024
    except OSError:
        pass

    return si


# --- Build environment -------------------------------------------------------
def _dpkg_installed(pkg: str) -> bool | None:
    """True/False if dpkg can answer, None if dpkg absent (non-Debian)."""
    if not shutil.which("dpkg"):
        return None
    out = _run(["dpkg", "-s", pkg])
    return out is not None and "install ok installed" in out


def detect_build_env() -> BuildEnv:
    be = BuildEnv()
    gcc = _run(["gcc", "--version"])
    if gcc:
        m = re.search(r"\b(\d+\.\d+\.\d+)\b", gcc.splitlines()[0])
        if m:
            be.gcc_version = m.group(1)
    be.cmake_present = shutil.which("cmake") is not None
    be.git_present = shutil.which("git") is not None
    be.openssl_dev = _dpkg_installed("libssl-dev")
    be.curl_dev = _dpkg_installed("libcurl4-openssl-dev")
    return be


def detect_all() -> Detected:
    return Detected(
        gpu=detect_gpu(),
        cuda=detect_cuda_toolkit(),
        system=detect_system(),
        build=detect_build_env(),
    )


if __name__ == "__main__":
    import json
    d = detect_all()
    print(json.dumps(d.to_dict(), indent=2))
