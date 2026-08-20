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
class GPUDevice:
    index: int
    name: str | None = None
    vram_mb: int | None = None
    compute_cap: str | None = None
    cuda_arch: str | None = None
    driver_version: str | None = None


@dataclass
class GPUInfo:
    """GPU inventory with first-card compatibility fields for swap mode."""
    present: bool = False
    name: str | None = None
    vram_mb: int | None = None
    compute_cap: str | None = None      # e.g. "8.9"
    cuda_arch: str | None = None        # e.g. "89"
    driver_version: str | None = None
    cuda_umd_version: str | None = None  # CUDA version the driver supports
    count: int = 0
    devices: list[GPUDevice] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def primary(self) -> GPUDevice | None:
        return self.devices[0] if self.devices else None

    @property
    def mixed_architectures(self) -> bool:
        return len({gpu.cuda_arch for gpu in self.devices if gpu.cuda_arch}) > 1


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

    @property
    def gpus(self) -> list[GPUDevice]:
        return self.gpu.devices

    @property
    def primary_gpu(self) -> GPUDevice | None:
        return self.gpu.primary


# --- GPU ---------------------------------------------------------------------
def _cuda_arch(compute_cap: str) -> str | None:
    arch = COMPUTE_CAP_TO_ARCH.get(compute_cap)
    if arch is None and re.match(r"^\d+\.\d+$", compute_cap):
        arch = compute_cap.replace(".", "")
    return arch


def detect_gpu() -> GPUInfo:
    info = GPUInfo()
    if not shutil.which("nvidia-smi"):
        return info

    # Keep every card separate. Concurrency mode must never use aggregate VRAM.
    q = _run([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    if not q:
        return info

    lines = [l for l in q.splitlines() if l.strip()]
    if not lines:
        return info

    info.present = True
    info.count = len(lines)
    for fallback_index, line in enumerate(lines):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            index = fallback_index
        try:
            vram_mb = int(float(parts[2]))
        except ValueError:
            vram_mb = None
        info.devices.append(GPUDevice(
            index=index,
            name=parts[1] or None,
            vram_mb=vram_mb,
            driver_version=parts[3] or None,
            compute_cap=parts[4] or None,
            cuda_arch=_cuda_arch(parts[4]),
        ))

    info.count = len(info.devices)
    info.present = bool(info.devices)
    primary = info.primary
    if primary:
        info.name = primary.name
        info.vram_mb = primary.vram_mb
        info.driver_version = primary.driver_version
        info.compute_cap = primary.compute_cap
        info.cuda_arch = primary.cuda_arch
    if info.mixed_architectures:
        arches = ", ".join(f"sm_{arch}" for arch in sorted(
            {gpu.cuda_arch for gpu in info.devices if gpu.cuda_arch}
        ))
        info.warnings.append(f"mixed GPU architectures detected ({arches}); build for all")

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
