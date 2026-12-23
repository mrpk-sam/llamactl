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
from collections import Counter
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
    supports_gpus: bool | None = None   # can this nvcc build for every GPU here?
    rejected: list[str] = field(default_factory=list)  # toolkits that cannot


@dataclass
class ExistingStack:
    """A llama-swap that is already on this machine. llamactl adopts it as is."""
    unit: str | None = None             # e.g. "llama-swap.service"
    active: bool = False
    container: bool = False             # runs in Docker/Podman: API use only
    pid: int | None = None
    swap_bin: str | None = None
    config_path: str | None = None
    env_file: str | None = None
    listen: str | None = None
    watch_config: bool = False
    server_bin: str | None = None       # the llama-server most entries use
    models: int = 0

    @property
    def present(self) -> bool:
        return bool(self.unit or self.pid)


@dataclass
class GPUProcess:
    pid: int
    name: str
    used_mb: int | None = None


@dataclass
class SystemInfo:
    cpu_model: str | None = None
    cpu_cores: int | None = None
    ram_total_mb: int | None = None
    ram_available_mb: int | None = None
    os_id: str | None = None
    os_name: str | None = None
    machine: str | None = None
    systemd: bool = False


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
    stack: ExistingStack = field(default_factory=ExistingStack)
    gpu_processes: list[GPUProcess] = field(default_factory=list)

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
        m = re.search(r"CUDA(?: UMD)? Version:\s*([\d.]+)", smi)
        if m:
            info.cuda_umd_version = m.group(1)

    return info


# --- CUDA toolkit ------------------------------------------------------------
def nvcc_candidates() -> list[str]:
    """Every nvcc worth trying, in order of preference, without duplicates."""
    found = ["/usr/local/cuda/bin/nvcc"]
    found += sorted((str(p) for p in Path("/usr/local").glob("cuda-*/bin/nvcc")), reverse=True)
    which = shutil.which("nvcc")
    if which:
        found.append(which)
    found.append("/usr/bin/nvcc")
    found += sorted(str(p) for p in Path("/usr/local/lib/llama.cpp").glob("cuda-*/bin/nvcc"))  # llamactl's own
    result, seen = [], set()
    for path in found:
        if not Path(path).exists():
            continue
        real = os.path.realpath(path)
        if real not in seen:
            seen.add(real)
            result.append(path)
    return result


def nvcc_supports(path: str, arches: list[str]) -> bool | None:
    """Can this nvcc compile for all of these architectures? None if it won't say."""
    listed = _run([path, "--list-gpu-arch"])
    if not listed:
        return None
    known = set(re.findall(r"compute_(\d+)", listed))
    return all(arch in known for arch in arches)


def detect_cuda_toolkit(arches: list[str] | None = None) -> CUDAToolkit:
    """
    Pick an nvcc that can build for the GPUs in this machine. A box can have two
    toolkits (CUDA 13 cannot build for Pascal, CUDA 12 can), so the first one
    found is not always the right one.
    """
    arches = [arch for arch in (arches or []) if arch]
    fallback: CUDAToolkit | None = None
    rejected: list[str] = []
    for path in nvcc_candidates():
        out = _run([path, "--version"])
        if not out:
            continue
        match = re.search(r"release\s+([\d.]+)", out)
        toolkit = CUDAToolkit(True, match.group(1) if match else None, path)
        toolkit.supports_gpus = nvcc_supports(path, arches) if arches else None
        if toolkit.supports_gpus is not False:
            toolkit.rejected = rejected
            return toolkit
        rejected.append(f"{path} ({toolkit.nvcc_version})")
        fallback = fallback or toolkit
    if fallback:
        fallback.rejected = rejected
        return fallback
    return CUDAToolkit()


# --- Existing llama-swap -----------------------------------------------------
def parse_swap_args(argv: list[str]) -> dict:
    """Pull the settings llamactl needs out of a llama-swap command line."""
    found: dict = {"watch_config": False}
    i = 0
    while i < len(argv):
        arg = argv[i]
        name, eq, value = arg.lstrip("-").partition("=")
        if arg.startswith("-") and name in ("config", "listen"):
            if not eq and i + 1 < len(argv):
                i += 1
                value = argv[i]
            found[name] = value
        elif arg.startswith("-") and name == "watch-config":
            found["watch_config"] = value.lower() not in ("false", "0")
        i += 1
    return found


def server_bin_from_config(text: str) -> tuple[str | None, int]:
    """(most used llama-server path, number of models) in a llama-swap config."""
    servers = Counter(re.findall(r"(/[^\s'\"]*/llama-server)(?=[\s'\"]|$)", text))
    try:
        from ruamel.yaml import YAML
        document = YAML(typ="safe").load(text) or {}
        models = len(document.get("models") or {})
    except Exception:
        models = 0
    return (servers.most_common(1)[0][0] if servers else None), models


def _unit_properties(unit: str) -> dict[str, str]:
    out = _run(["systemctl", "show", unit, "--property",
                "LoadState,ActiveState,ExecStart,EnvironmentFiles,MainPID"]) or ""
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def _swap_units() -> list[str]:
    out = _run(["systemctl", "list-unit-files", "--type=service", "--no-legend", "--plain"]) or ""
    names = [line.split()[0] for line in out.splitlines() if line.strip()]
    return sorted((n for n in names if re.search(r"llama-?swap", n) and "@" not in n),
                  key=lambda n: n != "llama-swap.service")


def _swap_process() -> tuple[int, list[str], bool] | None:
    """A running llama-swap: (pid, argv, in a container). Never reads its environment."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = [a for a in (entry / "cmdline").read_bytes().decode(errors="replace").split("\0") if a]
            if not argv or os.path.basename(argv[0]) != "llama-swap":
                continue
            cgroup = (entry / "cgroup").read_text()
        except OSError:
            continue
        ours = Path("/proc/self/cgroup").read_text()
        contained = bool(re.search(r"docker|libpod|containerd|kubepods", cgroup)) and cgroup != ours
        return int(entry.name), argv, contained
    return None


def detect_stack() -> ExistingStack:
    stack = ExistingStack()
    argv: list[str] = []
    if shutil.which("systemctl"):
        for unit in _swap_units():
            props = _unit_properties(unit)
            match = re.search(r"argv\[\]=(.*?) ;", props.get("ExecStart", ""))
            if props.get("LoadState") != "loaded" or not match:
                continue
            argv = match.group(1).split()
            stack.unit = unit
            stack.active = props.get("ActiveState") == "active"
            stack.pid = int(props.get("MainPID") or 0) or None
            env = re.match(r"(\S+)", props.get("EnvironmentFiles", ""))
            stack.env_file = env.group(1) if env else None
            break
    if not argv:
        running = _swap_process()
        if running:
            stack.pid, argv, stack.container = running
            stack.active = True
    if not argv:
        return stack
    found = parse_swap_args(argv)
    stack.swap_bin = next((a for a in argv if os.path.basename(a) == "llama-swap"), argv[0])
    stack.config_path = found.get("config")
    stack.listen = found.get("listen")
    stack.watch_config = found["watch_config"]
    if stack.config_path and not stack.container:
        try:
            stack.server_bin, stack.models = server_bin_from_config(Path(stack.config_path).read_text())
        except OSError:
            pass
    return stack


def detect_gpu_processes() -> list[GPUProcess]:
    out = _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits"])
    result = []
    for line in (out or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            result.append(GPUProcess(int(parts[0]), os.path.basename(parts[1]),
                                     int(parts[2]) if parts[2].isdigit() else None))
    return result


def port_in_use(port: int) -> bool:
    """Is anything listening on this TCP port? Read from the kernel, no connection made."""
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            rows = Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()
            if fields[3] == "0A" and int(fields[1].rsplit(":", 1)[1], 16) == port:
                return True
    return False


# --- System (CPU/RAM) --------------------------------------------------------
def detect_system() -> SystemInfo:
    si = SystemInfo()

    si.machine = os.uname().machine
    si.systemd = Path("/run/systemd/system").is_dir()
    try:
        release = dict(line.split("=", 1) for line in Path("/etc/os-release").read_text().splitlines()
                       if "=" in line)
        si.os_id = release.get("ID", "").strip('"') or None
        si.os_name = release.get("PRETTY_NAME", "").strip('"') or None
    except OSError:
        pass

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
    gpu = detect_gpu()
    arches = list(dict.fromkeys(g.cuda_arch for g in gpu.devices if g.cuda_arch))
    return Detected(
        gpu=gpu,
        cuda=detect_cuda_toolkit(arches),
        system=detect_system(),
        build=detect_build_env(),
        stack=detect_stack(),
        gpu_processes=detect_gpu_processes(),
    )


if __name__ == "__main__":
    import json
    d = detect_all()
    print(json.dumps(d.to_dict(), indent=2))
