"""
Installer for llamactl: with manage.py, the only code that changes the system.

It is written for machines that are already doing a job:

  * What exists is kept. A llama-swap that is already installed is adopted with
    its own paths, config, API key and service. Nothing of it is rewritten.
  * Checks come first. Problems are reported before anything has been changed.
  * It never installs or replaces a GPU driver, never reboots, and refuses an apt
    install that would remove packages or touch the driver.
  * llama.cpp is built in its own folder per version, away from any other copy.
  * Every file and service it changes is recorded, so `llamactl rollback` undoes it.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import re
import shlex
import shutil
import signal
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import config as cfg
from . import detect, manage, progress, state, swapconfig

ENGINES_DIR = "/usr/local/lib/llama.cpp"
LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp"
FALLBACK_REF = "v1.2.0"             # used when GitHub can't be asked for the newest release
SYSTEMD_DIR = "/etc/systemd/system"
BUILD_DISK_GB = 12
CUDA_ARCHES = {"50", "52", "53", "60", "61", "62", "70", "72", "75", "80", "86", "87", "89", "90",
               "100", "101", "103", "120", "121"}      # what CUDA_VERSION can build for
CUDA_VERSION = "12.9.1"             # the last CUDA series that builds for GTX 10xx and older
CUDA_REDIST = "https://developer.download.nvidia.com/compute/cuda/redist/"
CUDA_PARTS = ("cuda_nvcc", "cuda_cudart", "cuda_cccl", "cuda_nvml_dev", "libcublas", "cuda_profiler_api")
NEWEST_GCC = {12: 14, 13: 15}       # newest gcc each CUDA series accepts
DEFAULT_UNIT = "llama-swap.service"


# ----------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------
@dataclass
class StepResult:
    name: str
    ok: bool
    skipped: bool = False
    message: str = ""
    detail: str = ""


def default_models_dir() -> str:
    return next((p for p in ("/srv/models", "/mnt/data/models") if Path(p).is_dir()), "/srv/models")


@dataclass
class InstallPlan:
    """Everything the installer needs; from detection, saved settings and options."""
    server_bin: str = f"{ENGINES_DIR}/current/build/bin/llama-server"
    engine_ref: str = "latest"        # llama.cpp release tag, branch or commit
    swap_dir: str = "/root/llama-swap"
    swap_bin: str = "/root/llama-swap/llama-swap"
    config_path: str = "/root/llama-swap/config.yaml"
    env_file: str = "/root/llama-swap/llama-swap.env"
    server_env_file: str = "/etc/llamactl/llama-server.env"   # concurrency mode
    models_dir: str = field(default_factory=default_models_dir)
    swap_unit: str = DEFAULT_UNIT
    cuda_arch: str = "89"
    cuda_arches: list[str] = field(default_factory=list)
    nvcc_path: str = "/usr/local/cuda/bin/nvcc"
    gcc_compat: str | None = None
    listen: str = "0.0.0.0:8080"
    user: str = "root"
    use_api_key: bool = True
    models: list[cfg.ModelSpec] = field(default_factory=list)
    mode: cfg.DeploymentMode = cfg.DeploymentMode.SWAP
    instances: list[cfg.ConcurrencyInstance] = field(default_factory=list)
    idle_cleanup: bool = False        # optional unload timer; ttl already unloads idle models
    cleanup_minutes: int = 15
    adopted: bool = False             # an existing llama-swap is being used as is
    adding: str = ""                  # a model file about to be added; it may need its own llama.cpp

    @property
    def swap_url(self) -> str:
        return url_for(self.listen)

    @property
    def port(self) -> int:
        return port_of(self.listen)


def port_of(listen: str) -> int:
    match = re.search(r":(\d+)$", listen or "")
    return int(match.group(1)) if match else 8080


def url_for(listen: str) -> str:
    """The address to reach a listener from this machine."""
    host = (listen or "").rsplit(":", 1)[0].strip("[]")
    if host in ("", "0.0.0.0", "::", "*"):
        host = "127.0.0.1"
    return f"http://{host}:{port_of(listen)}"


SAVED = ("server_bin", "swap_dir", "swap_bin", "config_path", "env_file", "models_dir",
         "swap_unit", "listen", "use_api_key")


def build_plan(det: detect.Detected, **overrides) -> InstallPlan:
    """Defaults, then saved settings, then what is really running, then explicit options."""
    plan = InstallPlan()
    saved = state.load_settings()
    for name in SAVED:
        if saved.get(name) is not None:
            setattr(plan, name, saved[name])
    try:
        plan.mode = cfg.DeploymentMode(saved.get("mode", "swap"))
        plan.instances = [cfg.instance_from_dict(item) for item in saved.get("instances", [])]
    except (ValueError, KeyError, TypeError):
        pass
    stack = det.stack
    if stack.present and not stack.container:
        plan.adopted = True
        plan.swap_unit = stack.unit or plan.swap_unit
        plan.swap_bin = stack.swap_bin or plan.swap_bin
        plan.swap_dir = str(Path(plan.swap_bin).parent)
        plan.config_path = stack.config_path or plan.config_path
        plan.listen = stack.listen or ":8080"
        plan.server_bin = stack.server_bin or plan.server_bin
        plan.env_file = stack.env_file or plan.env_file
        try:
            plan.use_api_key = bool(swapconfig.load(plan.config_path).get("apiKeys"))
        except (OSError, ValueError):
            pass
    arches = list(dict.fromkeys(g.cuda_arch for g in det.gpus if g.cuda_arch))
    if arches:
        plan.cuda_arches, plan.cuda_arch = arches, arches[0]
    if det.cuda.nvcc_path:
        plan.nvcc_path = det.cuda.nvcc_path
    for name, value in overrides.items():
        if value is not None:
            setattr(plan, name, value)
    vram = {gpu.index: gpu.vram_mb for gpu in det.gpus}
    for instance in plan.instances:
        instance.gpu_vram_mb = vram.get(instance.gpu_index, instance.gpu_vram_mb)
    return plan


def settings_text(plan: InstallPlan) -> str:
    data = {name: getattr(plan, name) for name in SAVED}
    data["mode"] = plan.mode.value
    data["instances"] = [cfg.instance_to_dict(item) for item in plan.instances]
    return json.dumps(data, indent=2) + "\n"


# ----------------------------------------------------------------------------
# Running commands
# ----------------------------------------------------------------------------
_KEY = re.compile(r"sk-[A-Za-z0-9_-]{8,}|(?<=LLAMA_SWAP_API_KEY=)\S+|(?<=LLAMA_API_KEY=)\S+")


class Runner:
    """Runs commands and writes files, or only says what it would do."""

    def __init__(self, dry_run: bool = True, log: Callable[[str], None] | None = None,
                 title: str = "install", report: progress.Report | None = None):
        self.dry_run = dry_run
        self.report = report or progress.log_lines(self.log)      # download progress
        self._out = log or print
        self.run = state.Run(title)
        self.logfile: Path | None = None
        if not dry_run:
            state.LOGS.mkdir(parents=True, exist_ok=True)
            self.logfile = state.LOGS / f"{self.run.id}.log"
            self.logfile.touch(mode=0o600)

    def _file(self, text: str) -> None:
        if self.logfile:
            with self.logfile.open("a") as handle:
                handle.write(_KEY.sub("[key]", text) + "\n")

    def log(self, text: str) -> None:
        self._file(text)
        try:
            self._out(_KEY.sub("[key]", text))
        except OSError:
            pass        # the SSH session is gone; the log file carries on

    def sh(self, cmd: str, timeout: int = 7200, env: dict | None = None) -> tuple[bool, str]:
        if self.dry_run:
            self.log(f"[DRY] $ {cmd}")
            return True, ""
        self.log(f"$ {cmd}")
        process = subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], text=True, errors="replace",
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                                   stdin=subprocess.DEVNULL, env={**os.environ, **(env or {})})
        started = shown = time.monotonic()
        tail: list[str] = []
        errors: list[str] = []               # parallel builds bury these far above the end
        assert process.stdout
        for line in process.stdout:          # ends when the command does
            line = line.rstrip()
            self._file(line)
            tail = (tail + [line])[-40:]
            if len(errors) < 6 and re.search(r"\berror\b[^/]*:|^E: |cannot find", line, re.I) and "warning" not in line.lower():
                errors.append(line[:400])
            now = time.monotonic()
            if now - shown > 10 and line:
                shown = now
                self.log(f"  … {line[:150]}")
            if now - started > timeout:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait()
                return False, f"stopped after {timeout} s"
        process.stdout.close()
        if process.wait() == 0:
            return True, "\n".join(tail)
        return False, "\n".join(tail[-8:] + (["first errors:"] + errors if errors else []))

    def write(self, path: str, content: str, mode: int | None = None) -> None:
        if self.dry_run:
            verb = "update" if Path(path).exists() else "create"
            self.log(f"[DRY] {verb} {path}" + (f" (mode {mode:o})" if mode else ""))
            return
        backup = self.run.write(path, content, mode)
        self.log(f"  wrote {path}" + (f" (previous version kept in {backup})" if backup else ""))


# ----------------------------------------------------------------------------
# Checks: read only, reported before anything is changed
# ----------------------------------------------------------------------------
@dataclass
class Checks:
    problems: list[str] = field(default_factory=list)   # stop the install
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def can_load(server_bin: str, architecture: str) -> bool:
    """Does this llama.cpp know this kind of model? The program or its library lists them all by name."""
    server = Path(os.path.realpath(server_bin))
    for path in {server, *(Path(os.path.realpath(p)) for folder in (server.parent, server.parent.parent / "lib")
                           for p in folder.glob("libllama.so*"))}:
        try:
            with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as content:
                if content.find(architecture.encode()) >= 0:
                    return True
        except (OSError, ValueError):
            continue
    return False


def engine_folder(plan: InstallPlan, ref: str) -> Path:
    return Path(ENGINES_DIR) / f"{ref.replace('/', '-')}-cuda{'-'.join(plan.cuda_arches or [plan.cuda_arch])}"


def special_folder(plan: InstallPlan, engine: cfg.SpecialEngine) -> Path:
    return engine_folder(plan, f"{engine.architecture}-{engine.commit[:9]}")


def server_for(plan: InstallPlan, path: str) -> str:
    """The llama-server that runs this model file: the usual one, unless it can't load this kind."""
    engine = cfg.special_engine(path)
    if not engine or can_load(plan.server_bin, engine.architecture):
        return plan.server_bin
    return str(special_folder(plan, engine) / "build/bin/llama-server")


def missing_engines(plan: InstallPlan) -> list[cfg.SpecialEngine]:
    """Special llama.cpp versions that this plan's models need and that are not built yet."""
    paths = [i.model.path for i in plan.instances] if plan.mode == cfg.DeploymentMode.CONCURRENCY else []
    found = {}
    for path in [*paths, *([plan.adding] if plan.adding else [])]:
        engine = cfg.special_engine(path)
        if engine and server_for(plan, path) != plan.server_bin and not (special_folder(plan, engine) / ".llamactl-ok").exists():
            found[engine.architecture] = engine
    return list(found.values())


def needs_build(plan: InstallPlan) -> bool:
    return not os.access(plan.server_bin, os.X_OK) or bool(missing_engines(plan))


def unsupported_arches(plan: InstallPlan) -> list[str]:
    """The GPU architectures that the CUDA compiler llamactl downloads can't build for."""
    return [arch for arch in plan.cuda_arches if arch not in CUDA_ARCHES]


def _free_gb(path: str) -> int:
    probe = Path(path)
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free // 1024 ** 3


def check_build(plan: InstallPlan, det: detect.Detected, c: Checks) -> None:
    """Can this machine compile what is missing, and with what?"""
    if not os.access(plan.server_bin, os.X_OK) and not plan.server_bin.startswith(ENGINES_DIR):
        c.problems.append(f"the llama-server in use, {plan.server_bin}, is missing or not executable")
        return
    for engine in missing_engines(plan):
        c.notes.append(f"{engine.model} models need their own llama.cpp, {engine.about}. It is built from "
                       f"{engine.repo.removeprefix('https://')} next to the usual one, and only they use it")
    if det.cuda.nvcc_present and det.cuda.supports_gpus is not False:
        c.notes.append(f"will build llama.cpp with CUDA {det.cuda.nvcc_version} ({det.cuda.nvcc_path})")
    else:
        why = (f"CUDA {det.cuda.nvcc_version} can't build for these GPUs"
               if det.cuda.nvcc_present else "no CUDA compiler found")
        unsupported = unsupported_arches(plan)
        if unsupported:
            c.problems.append(f"{why}, and CUDA {CUDA_VERSION}, which llamactl can download, can't build for "
                              f"architecture {', '.join(unsupported)} either")
        else:
            c.notes.append(f"{why}: llamactl will download NVIDIA's CUDA {CUDA_VERSION} compiler (about 1 GB) into "
                           f"{ENGINES_DIR}; the driver and other CUDA versions are left alone")
    free = _free_gb(ENGINES_DIR)
    if free < BUILD_DISK_GB:
        c.problems.append(f"only {free} GB free for the llama.cpp build; it needs about {BUILD_DISK_GB} GB")
    if not shutil.which("apt-get") and not all(shutil.which(t) for t in ("git", "cmake", "g++")):
        c.problems.append(f"llamactl installs build tools with apt; on {det.system.os_name or 'this system'} "
                          "install git, cmake, a C++ compiler and OpenSSL headers yourself")
    if (det.system.ram_available_mb or 99999) < 3000:
        c.warnings.append("less than 3 GB of RAM is free; the build may be slow or run out of memory")


def check(plan: InstallPlan, det: detect.Detected) -> Checks:
    c = Checks()
    stack = det.stack
    concurrent = plan.mode == cfg.DeploymentMode.CONCURRENCY

    if stack.container and not concurrent:
        c.problems.append("llama-swap already runs here in a container. llamactl can't manage that one's "
                          "files; stop the container first if you want llamactl to install its own")
    elif stack.present:
        c.notes.append(f"found llama-swap ({stack.unit or 'started by hand'}, {'running' if stack.active else 'stopped'}, "
                       f"{stack.models} models): keeping its config, API key and service as they are")
        if not Path(plan.config_path).exists():
            c.problems.append(f"the installed llama-swap uses {plan.config_path}, which does not exist")
    if not det.system.systemd:
        c.problems.append("systemd is not running; llamactl installs systemd services")

    # GPU and driver
    if not det.gpu.present:
        c.problems.append("no working NVIDIA GPU (nvidia-smi is missing or failed). Install the driver yourself "
                          "first; on a remote machine llamactl deliberately won't do it")
    pascal = any((g.cuda_arch or "") in ("52", "60", "61", "62", "70") for g in det.gpus)
    for warning in det.gpu.warnings:
        c.warnings.append(warning)
    if pascal:
        c.notes.append(cfg.pascal_quant_advisory("61") or "")
        driver = int((det.gpu.driver_version or "0").split(".")[0] or 0)
        if driver:
            c.warnings.append(f"keep this machine on NVIDIA driver 580 or older (now {det.gpu.driver_version}): "
                              "later drivers dropped these GPUs")

    # Compiler, only if something has to be built
    if needs_build(plan):
        check_build(plan, det, c)
    else:
        c.notes.append(f"using the existing {plan.server_bin}")
    if det.system.machine not in (None, "x86_64", "aarch64"):
        c.problems.append(f"unsupported processor type {det.system.machine}")

    # Ports and other GPU users
    if concurrent:
        if not plan.instances:
            c.problems.append("choose a model for at least one GPU (on the command line: --instance GPU:PORT:NAME:FILE)")
        c.problems += cfg.validate_concurrency_instances(plan.instances)
        known = {gpu.index for gpu in det.gpus}
        for instance in plan.instances:
            if det.gpu.present and instance.gpu_index not in known:
                c.problems.append(f"there is no GPU {instance.gpu_index}")
            if not Path(instance.model.path).is_file():
                c.problems.append(f"model file not found: {instance.model.path}")
            if detect.port_in_use(instance.port) and not Path(SYSTEMD_DIR, instance.unit_name).exists():
                c.problems.append(f"port {instance.port} is already in use")
        if stack.active and (stack.container or not stack.unit):
            c.problems.append("llama-swap is running and would compete for the same GPUs. It was not started as a "
                              "service, so llamactl can't stop it; stop it yourself first")
        elif stack.active:
            c.warnings.append(f"this stops llama-swap ({stack.unit}), because both need the same GPU memory. Its config "
                              "and models stay; undo, or going back to loading on demand, starts it again")
    elif not stack.present and detect.port_in_use(plan.port):
        c.problems.append(f"port {plan.port} is already used by another program; choose one with --listen 0.0.0.0:PORT")
    busy = [p for p in det.gpu_processes if p.name not in ("llama-server",)]
    if busy:
        users = ", ".join(sorted({f"{p.name} ({p.used_mb or '?'} MiB)" for p in busy}))
        c.warnings.append(f"other programs are using the GPU: {users}. Models get less memory than the card has")
    if not plan.adopted and not concurrent and plan.listen.startswith(("0.0.0.0", ":")):
        c.notes.append(f"llama-swap will be reachable from the network on port {plan.port}, protected by its API key; "
                       f"use --listen 127.0.0.1:{plan.port} to keep it local")
    c.notes = [n for n in c.notes if n]
    return c


# ----------------------------------------------------------------------------
# Steps
# ----------------------------------------------------------------------------
BUILD_PACKAGES = ("build-essential", "cmake", "git", "libssl-dev", "ca-certificates")
APT_ENV = {"DEBIAN_FRONTEND": "noninteractive", "NEEDRESTART_MODE": "l", "NEEDRESTART_SUSPEND": "1"}
_DRIVER_PACKAGE = re.compile(r"^Inst ((?:lib)?nvidia-(?!cuda-|profiler|opencl|visual|ml-dev)\S+|linux-(?:image|modules|headers|generic|signed|nvidia|oem|hwe)\S*)", re.M)


def missing_packages() -> list[str]:
    return [p for p in BUILD_PACKAGES if detect._dpkg_installed(p) is False]


def unsafe_apt_plan(simulation: str) -> list[str]:
    """What in an `apt-get install -s` plan must not happen on a machine in use."""
    removed = [f"removes {name}" for name in re.findall(r"^Remv (\S+)", simulation, re.M)]
    return removed + [f"changes the GPU driver or kernel: {name}" for name in _DRIVER_PACKAGE.findall(simulation)]


def host_compiler(cuda_version: str | None, gcc_version: str | None) -> tuple[str | None, str | None]:
    """(older g++ to use, package that provides it) when the system gcc is too new for this CUDA."""
    try:
        newest = NEWEST_GCC[int((cuda_version or "").split(".")[0])]
    except (ValueError, KeyError):
        return None, None
    if not gcc_version or int(gcc_version.split(".")[0]) <= newest:
        return None, None
    for major in range(newest, 10, -1):
        path = shutil.which(f"g++-{major}")
        if path:
            return path, None
    return f"/usr/bin/g++-{newest}", f"g++-{newest}"


def _apt_gcc_version() -> str | None:
    """The gcc that build-essential would install."""
    match = re.search(r"Candidate: (?:\d+:)?(\d+[\d.]*)", detect._run(["apt-cache", "policy", "gcc"]) or "")
    return match.group(1) if match else None


def step_packages(plan: InstallPlan, r: Runner) -> StepResult:
    if not needs_build(plan):
        return StepResult("packages", True, True, "nothing to build")
    packages = missing_packages()
    toolkit = detect.detect_cuda_toolkit(plan.cuda_arches)
    version = CUDA_VERSION if not toolkit.nvcc_present or toolkit.supports_gpus is False else toolkit.nvcc_version
    gcc = detect.detect_build_env().gcc_version or _apt_gcc_version()
    compiler, package = host_compiler(version, gcc)
    plan.gcc_compat = plan.gcc_compat or compiler
    if package:
        packages.append(package)
    if not packages:
        return StepResult("packages", True, True, "build tools already installed")
    names = " ".join(packages)
    if r.dry_run:
        r.sh(f"apt-get install --no-install-recommends {names}")
        return StepResult("packages", True, message=f"would install {names}, after checking it leaves the driver alone")
    ok, out = r.sh("apt-get update", env=APT_ENV)
    if not ok:
        return StepResult("packages", False, message="apt-get update failed", detail=out)
    # Not through sh(): its output is trimmed, and this needs every line.
    simulation = subprocess.run(["apt-get", "install", "-s", "--no-install-recommends", *packages], check=False,
                                capture_output=True, text=True, env={**os.environ, **APT_ENV, "LC_ALL": "C"})
    if simulation.returncode != 0:
        return StepResult("packages", False, message=f"apt can't install {names}", detail=simulation.stderr[-800:])
    unsafe = unsafe_apt_plan(simulation.stdout)
    if unsafe:
        return StepResult("packages", False, message=f"not installing {names}, because apt "
                          + "; ".join(unsafe[:6]) + ". Install them by hand")
    ok, out = r.sh(f"apt-get install -y --no-install-recommends {names}", env=APT_ENV)
    return StepResult("packages", ok, message=f"installed {names}" if ok else "apt-get install failed", detail=out)


_NEW_IN_GLIBC = {"sinpi": (2, 41), "cospi": (2, 41), "rsqrt": (2, 42)}


def adapt_cuda_headers(root: Path, libc: str | None = None) -> int:
    """
    CUDA 12 declares a few math functions that newer C libraries now declare too, and
    the two disagree on `noexcept`, which stops every build. Correct llamactl's own
    copy of the header; returns the number of lines changed.
    """
    try:
        version = tuple(int(n) for n in (libc or os.confstr("CS_GNU_LIBC_VERSION") or "").split()[-1].split(".")[:2])
    except (ValueError, IndexError, OSError):
        return 0
    names = "|".join(name for name, since in _NEW_IN_GLIBC.items() if version >= since)
    header = root / "include/crt/math_functions.h"
    if not names or not header.exists():
        return 0
    pattern = rf"^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (?:double|float) +(?:{names})f?\((?:double|float) x\));"
    text, count = re.subn(pattern, r"\1 noexcept(true);", header.read_text(errors="surrogateescape"), flags=re.M)
    if count:
        header.write_text(text, errors="surrogateescape")
    return count


def step_cuda(plan: InstallPlan, r: Runner) -> StepResult:
    if not needs_build(plan):
        return StepResult("cuda", True, True, "nothing to build")
    return ensure_cuda(plan, r)


def ensure_cuda(plan: InstallPlan, r: Runner) -> StepResult:
    """
    Use a compiler that can build for these GPUs. If there is none, download NVIDIA's own
    archives, check them and unpack them in a folder of their own.
    """
    toolkit = detect.detect_cuda_toolkit(plan.cuda_arches)
    if toolkit.nvcc_path and toolkit.supports_gpus is not False:
        plan.nvcc_path = toolkit.nvcc_path
        return StepResult("cuda", True, True, f"using CUDA {toolkit.nvcc_version} at {toolkit.nvcc_path}")
    target = Path(ENGINES_DIR) / f"cuda-{CUDA_VERSION}"
    if r.dry_run:
        r.log(f"[DRY] download CUDA {CUDA_VERSION} ({', '.join(CUDA_PARTS)}) into {target}")
        plan.nvcc_path = str(target / "bin/nvcc")
        return StepResult("cuda", True, message="would download the CUDA compiler")
    platform = "linux-sbsa" if os.uname().machine == "aarch64" else "linux-x86_64"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".cuda-") as directory:
        work = Path(directory)
        fetch(f"{CUDA_REDIST}redistrib_{CUDA_VERSION}.json", work / "index.json")
        index = json.loads((work / "index.json").read_text())
        for part in CUDA_PARTS:
            entry = index[part][platform]
            r.log(f"  downloading {part} ({int(entry['size']) // 1024 ** 2} MB)")
            archive = work / "part.tar.xz"
            fetch(CUDA_REDIST + entry["relative_path"], archive, r.report, part)
            if manage.sha256(archive) != entry["sha256"]:
                return StepResult("cuda", False, message=f"{part} does not match NVIDIA's checksum")
            ok, out = r.sh(f"mkdir -p {shlex.quote(directory)}/cuda && tar -xJf {shlex.quote(str(archive))} "
                           f"-C {shlex.quote(directory)}/cuda --strip-components=1")
            if not ok:
                return StepResult("cuda", False, message=f"could not unpack {part}", detail=out)
        adapt_cuda_headers(work / "cuda")
        if target.exists():
            shutil.rmtree(target)
        (work / "cuda").chmod(0o755)
        (work / "cuda/lib64").symlink_to("lib")      # where nvcc looks; the archives say lib
        os.replace(work / "cuda", target)
    plan.nvcc_path = str(target / "bin/nvcc")
    if detect.nvcc_supports(plan.nvcc_path, plan.cuda_arches) is not True:
        return StepResult("cuda", False, message=f"CUDA {CUDA_VERSION} can't build for architecture "
                          + ", ".join(plan.cuda_arches))
    return StepResult("cuda", True, message=f"CUDA {CUDA_VERSION} compiler ready in {target}")


def _github(path: str):
    request = urllib.request.Request(f"https://api.github.com/repos/{path}", headers={"User-Agent": "llamactl"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


def resolve_engine_ref(ref: str) -> str:
    if ref != "latest":
        return ref
    try:
        tag = _github("ggml-org/llama.cpp/releases/latest").get("tag_name", "")
        return tag if re.fullmatch(r"[A-Za-z0-9._-]+", tag) else FALLBACK_REF
    except (OSError, ValueError):
        return FALLBACK_REF


def build_jobs() -> int:
    """CUDA files need about 2 GB each to compile; leave the machine usable."""
    ram = detect.detect_system().ram_available_mb or 4096
    return max(1, min((os.cpu_count() or 2) - 1, ram // 2048))


def build_engine(plan: InstallPlan, r: Runner, special: cfg.SpecialEngine | None = None) -> StepResult:
    """
    Build one llama.cpp version in its own folder and test it. The usual one then becomes
    `current`; a special one never does, so only the models that need it use it.
    """
    ref, repo = (special.commit, special.repo) if special else (resolve_engine_ref(plan.engine_ref), LLAMA_CPP_REPO)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", ref):
        return StepResult("engine", False, message=f"not a valid llama.cpp version: {ref}")
    name = f"for {special.model}" if special else ref
    folder = special_folder(plan, special) if special else engine_folder(plan, ref)
    server = folder / "build/bin/llama-server"
    if not (folder / ".llamactl-ok").exists():
        if folder.exists() and not r.dry_run:
            shutil.rmtree(folder)            # left over from a build that did not finish
        q = shlex.quote(str(folder))
        commands = [f"git init -q {q}", f"git -C {q} fetch -q --depth 1 {repo} {shlex.quote(ref)}",
                    f"git -C {q} checkout -q FETCH_HEAD"]
        commands += [f"nice -n 10 {c}" for c in cfg.render_build_commands(
            plan.cuda_arches or [plan.cuda_arch], plan.nvcc_path, str(folder), plan.gcc_compat, build_jobs())]
        for command in commands:
            ok, out = r.sh(command)
            if not ok:
                return StepResult("engine", False, message=f"building llama.cpp {name} failed", detail=out)
    if not r.dry_run:
        ok, out = r.sh(f"{shlex.quote(str(server))} --list-devices")
        if not ok or "CUDA" not in out:
            return StepResult("engine", False, message="the new llama-server starts but finds no GPU"
                              if ok else "the new llama-server does not start", detail=out)
        if special and not can_load(str(server), special.architecture):
            return StepResult("engine", False, message=f"the new llama-server can't load {special.model} models")
        (folder / ".llamactl-ok").touch()
        if not special:
            r.run.link(Path(ENGINES_DIR) / "current", folder.name)
    elif not special:
        r.log(f"[DRY] test it, then point {ENGINES_DIR}/current at {folder.name}")
    return StepResult("engine", True, message=f"llama.cpp {name} ready at {server}")


def step_engine(plan: InstallPlan, r: Runner) -> StepResult:
    result = StepResult("engine", True, True, f"keeping {plan.server_bin}")
    if not os.access(plan.server_bin, os.X_OK):
        if not plan.server_bin.startswith(ENGINES_DIR):
            return StepResult("engine", False, message=f"{plan.server_bin} is used by the config but does not exist")
        result = build_engine(plan, r)
    for special in missing_engines(plan):
        if result.ok:
            result = build_engine(plan, r, special)
    return result


def build_missing(plan: InstallPlan, r: Runner) -> StepResult:
    """Everything needed to build what is missing, without the rest of an install."""
    result = StepResult("engine", True, True, "nothing to build")
    for step in (step_packages, step_cuda, step_engine):
        try:
            result = step(plan, r)
        except (OSError, ValueError, KeyError) as error:
            result = StepResult("engine", False, message=str(error) or type(error).__name__)
        r.log(result.message)
        if not result.ok:
            if result.detail:
                r.log(result.detail[-1500:])
            break
    return result


def fetch(url: str, dest: Path, report: progress.Report | None = None, label: str = "", timeout: int = 60) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "llamactl"})
    with urllib.request.urlopen(request, timeout=timeout) as response, dest.open("wb") as out:
        size = response.headers.get("Content-Length") or ""
        meter = progress.Meter(label or dest.name, int(size) if size.isdigit() else None, report or (lambda p: None))
        done = 0
        try:
            while chunk := response.read(1 << 18):
                out.write(chunk)
                done += len(chunk)
                meter.update(done)
        finally:
            meter.close()
    if size.isdigit() and done != int(size):
        raise OSError(f"incomplete download of {label or url}: {done} of {size} bytes")


def step_install_swap(plan: InstallPlan, r: Runner) -> StepResult:
    if Path(plan.swap_bin).exists():
        return StepResult("llama-swap", True, True, f"keeping {plan.swap_bin}")
    if r.dry_run:
        r.log(f"[DRY] download the newest llama-swap, check its checksum, install it as {plan.swap_bin}")
        return StepResult("llama-swap", True, message="would install llama-swap")
    suffix = "_linux_arm64.tar.gz" if os.uname().machine == "aarch64" else "_linux_amd64.tar.gz"
    try:
        release = _github("mostlygeek/llama-swap/releases/latest")
        assets = {a["name"]: a["browser_download_url"] for a in release["assets"]}
        archive = next(name for name in assets if name.endswith(suffix))
        sums = next(name for name in assets if name.endswith("checksums.txt"))
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            fetch(assets[archive], work / "swap.tar.gz", r.report, "llama-swap")
            fetch(assets[sums], work / "sums.txt")
            expected = dict(reversed(line.split()) for line in (work / "sums.txt").read_text().splitlines()
                            if len(line.split()) == 2)
            if hashlib.sha256((work / "swap.tar.gz").read_bytes()).hexdigest() != expected.get(archive):
                return StepResult("llama-swap", False, message=f"{archive} does not match its published checksum")
            with tarfile.open(work / "swap.tar.gz") as tar:
                member = tar.extractfile("llama-swap")
                if member is None:
                    raise ValueError("no llama-swap in the download")
                (work / "llama-swap").write_bytes(member.read())
            Path(plan.swap_bin).parent.mkdir(parents=True, exist_ok=True)
            temp = Path(plan.swap_bin).with_name(".llama-swap.new")
            shutil.copyfile(work / "llama-swap", temp)
            temp.chmod(0o755)
            os.replace(temp, plan.swap_bin)
    except (OSError, ValueError, KeyError, StopIteration, tarfile.TarError) as error:
        return StepResult("llama-swap", False, message=f"could not install llama-swap: {error or type(error).__name__}")
    return StepResult("llama-swap", True, message=f"llama-swap {release.get('tag_name')} installed (checksum verified)")


def step_key(plan: InstallPlan, r: Runner) -> StepResult:
    if not plan.use_api_key:
        return StepResult("api-key", True, True, "no API key in use")
    if Path(plan.env_file).exists():
        return StepResult("api-key", True, True, f"keeping the key in {plan.env_file}")
    if plan.adopted:
        return StepResult("api-key", True, True, "the existing config handles its own key")
    r.write(plan.env_file, cfg.render_env_file(cfg.gen_api_key()), 0o600)
    return StepResult("api-key", True, message=f"new API key saved in {plan.env_file} (readable by root only)")


def step_config(plan: InstallPlan, r: Runner) -> StepResult:
    if Path(plan.config_path).exists():
        return StepResult("config", True, True, f"keeping {plan.config_path}")
    text = cfg.render_config_yaml(plan.models, plan.server_bin, plan.use_api_key,
                                  features=cfg.server_features(plan.server_bin))
    if not r.dry_run:
        problem = swapconfig.validate(text, plan.swap_bin, plan.env_file)
        if problem:
            return StepResult("config", False, message=f"generated config is invalid: {problem}")
    r.write(plan.config_path, text)
    if not r.dry_run:
        Path(plan.models_dir).mkdir(parents=True, exist_ok=True)
    return StepResult("config", True, message=f"config created with {len(plan.models)} model(s)")


def _start(units: list[str], r: Runner) -> tuple[bool, str]:
    ok, detail = r.sh("systemctl daemon-reload")
    for unit in units:
        if not r.dry_run:
            r.run.unit(unit)
        good, out = r.sh(f"systemctl enable --now {shlex.quote(unit)}")
        ok, detail = ok and good, detail + out
    return ok, detail


def _stop(units: list[str], r: Runner) -> None:
    for unit in units:
        if not r.dry_run:
            r.run.stopping(unit)
        r.sh(f"systemctl disable --now {shlex.quote(unit)}")


def _is_on(unit: str) -> bool:
    """Running, or set to start with the machine."""
    return any(subprocess.run(["systemctl", verb, "--quiet", unit], check=False, capture_output=True).returncode == 0
               for verb in ("is-active", "is-enabled"))


def step_service(plan: InstallPlan, r: Runner) -> StepResult:
    path = Path(SYSTEMD_DIR, plan.swap_unit)
    replaced = unused_instances([])          # going back from one model per GPU
    if replaced:
        _stop(replaced, r)
        if plan.adopted or path.exists():
            ok, detail = _start([plan.swap_unit], r)
            if ok and not r.dry_run:
                wait_for(f"{plan.swap_url}/v1/models", api_key(plan), 30)
            return StepResult("service", ok, message=f"{plan.swap_unit} takes over from {', '.join(replaced)}"
                              if ok else "llama-swap did not start", detail=detail)
    if plan.adopted or path.exists():
        return StepResult("service", True, True, f"keeping {plan.swap_unit}; it is not restarted")
    r.write(str(path), cfg.render_llamaswap_unit(
        plan.swap_bin, plan.config_path, plan.env_file if plan.use_api_key else None, plan.listen, plan.user))
    ok, detail = _start([plan.swap_unit], r)
    return StepResult("service", ok, message="llama-swap service started" if ok else "llama-swap did not start",
                      detail=detail)


def step_cleanup(plan: InstallPlan, r: Runner) -> StepResult:
    if not plan.idle_cleanup:
        return StepResult("idle-cleanup", True, True, "not requested; each model's ttl unloads it when idle")
    script = "/usr/local/bin/llamactl-idle-cleanup.sh"
    r.write(script, cfg.render_cleanup_script(plan.swap_url, plan.use_api_key), 0o755)
    r.write(f"{SYSTEMD_DIR}/llamactl-idle-cleanup.service",
            cfg.render_cleanup_service(script, plan.env_file if plan.use_api_key else None))
    r.write(f"{SYSTEMD_DIR}/llamactl-idle-cleanup.timer", cfg.render_cleanup_timer(plan.cleanup_minutes))
    ok, detail = _start(["llamactl-idle-cleanup.timer"], r)
    return StepResult("idle-cleanup", ok, message="idle cleanup timer started", detail=detail)


def unused_instances(instances: list[cfg.ConcurrencyInstance]) -> list[str]:
    """One-model-per-GPU services that are still on, for GPUs without a model in this setup."""
    wanted = {i.unit_name for i in instances}
    return [path.name for path in sorted(Path(SYSTEMD_DIR).glob("llamactl-server-gpu*.service"))
            if path.name not in wanted and _is_on(path.name)]


def step_instances(plan: InstallPlan, r: Runner) -> StepResult:
    if plan.use_api_key and not Path(plan.server_env_file).exists():
        key = swapconfig.read_env_file(plan.env_file).get("LLAMA_SWAP_API_KEY") or cfg.gen_api_key()
        r.write(plan.server_env_file, cfg.render_env_file(key, "LLAMA_API_KEY"), 0o600)
    changed = []                             # running units that need a restart
    for instance in plan.instances:
        path = Path(SYSTEMD_DIR, instance.unit_name)
        server = server_for(plan, instance.model.path)
        text = cfg.render_concurrency_unit(instance, server, plan.server_env_file, plan.user,
                                           instance.gpu_vram_mb, plan.use_api_key, cfg.server_features(server))
        if path.exists() and path.read_text() == text:
            continue
        if path.exists():
            changed.append(instance.unit_name)
        r.write(str(path), text)
    _stop(unused_instances(plan.instances) + ([plan.swap_unit] if plan.adopted and _is_on(plan.swap_unit) else []), r)
    ok, detail = _start([i.unit_name for i in plan.instances], r)
    for unit in changed:                     # enable --now leaves a running unit on its old command
        good, out = r.sh(f"systemctl restart {shlex.quote(unit)}")
        ok, detail = ok and good, detail + out
    return StepResult("instances", ok, message=f"{len(plan.instances)} llama-server instance(s) started"
                      if ok else "an instance did not start", detail=detail)


def http_status(url: str, key: str = "", timeout: int = 5) -> int:
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code
    except (OSError, ValueError):
        return 0


def wait_for(url: str, key: str, seconds: int) -> int:
    deadline = time.monotonic() + seconds
    while True:
        status = http_status(url, key)
        if status == 200 or time.monotonic() > deadline:
            return status
        time.sleep(1)


def api_key(plan: InstallPlan) -> str:
    if plan.mode == cfg.DeploymentMode.CONCURRENCY:
        return swapconfig.read_env_file(plan.server_env_file).get("LLAMA_API_KEY", "")
    return swapconfig.read_env_file(plan.env_file).get("LLAMA_SWAP_API_KEY", "")


def step_verify(plan: InstallPlan, r: Runner) -> StepResult:
    if r.dry_run:
        return StepResult("verify", True, True, "would check that it answers, and only with the key")
    if plan.adopted and not detect.port_in_use(plan.port):
        return StepResult("verify", True, True, f"{plan.swap_unit} is stopped; left that way")
    key = api_key(plan)
    if plan.mode == cfg.DeploymentMode.CONCURRENCY:
        # /health needs no key, and answers 200 once the model is loaded
        status = {i.unit_name: wait_for(f"{i.base_url}/health", key, 600) for i in plan.instances}
        bad = [name for name, code in status.items() if code != 200]
        return StepResult("verify", not bad, message="all instances answer" if not bad
                          else f"not answering: {', '.join(bad)} (see: journalctl -u {bad[0]} -n 50)")
    url = f"{plan.swap_url}/v1/models"
    status = wait_for(url, key, 30)
    if status != 200:
        if plan.adopted and status in (401, 403):
            return StepResult("verify", True, message="llama-swap answers, but llamactl doesn't know its API key; "
                              f"it looks for LLAMA_SWAP_API_KEY in {plan.env_file}")
        return StepResult("verify", False, message=f"llama-swap is not answering on {plan.swap_url} "
                          f"(HTTP {status}; see: journalctl -u {plan.swap_unit} -n 50)")
    if plan.use_api_key and http_status(url) == 200:
        return StepResult("verify", False, message="llama-swap answers without the API key")
    return StepResult("verify", True, message=f"llama-swap answers on {plan.swap_url}"
                      + (" and requires the key" if plan.use_api_key else ""))


def step_settings(plan: InstallPlan, r: Runner) -> StepResult:
    path, text = state.ETC / "settings.json", settings_text(plan)
    if path.exists() and path.read_text() == text:
        return StepResult("settings", True, True, "unchanged")
    r.write(str(path), text)
    return StepResult("settings", True, message=f"settings in {path}")


SWAP_STEPS = [
    ("Packages", step_packages), ("CUDA", step_cuda), ("llama.cpp", step_engine), ("llama-swap", step_install_swap),
    ("API key", step_key), ("Config", step_config), ("Service", step_service),
    ("Idle cleanup", step_cleanup), ("Settings", step_settings), ("Verify", step_verify),
]
CONCURRENCY_STEPS = [
    ("Packages", step_packages), ("CUDA", step_cuda), ("llama.cpp", step_engine), ("Instances", step_instances),
    ("Settings", step_settings), ("Verify", step_verify),
]


def report_checks(c: Checks, log: Callable[[str], None]) -> None:
    for label, items in (("ok", c.notes), ("WARNING", c.warnings), ("PROBLEM", c.problems)):
        for item in items:
            log(f"  [{label}] {item}")


def run_install(plan: InstallPlan, det: detect.Detected | None = None, dry_run: bool = True,
                log: Callable[[str], None] | None = None,
                report: progress.Report | None = None) -> list[StepResult]:
    det = det or detect.detect_all()
    if not dry_run and os.geteuid() != 0:
        (log or print)("Run this with sudo: it installs services.")
        return [StepResult("root", False, message="not running as root")]
    r = Runner(dry_run, log, f"install ({plan.mode.value})", report)
    r.log("=== Checks ===")
    checks = check(plan, det)
    report_checks(checks, r.log)
    if checks.problems:
        r.log("Nothing was changed. Fix the problems above and run it again."
              if not dry_run else "A real install would stop here, before changing anything.")
        return [StepResult("checks", False, message="; ".join(checks.problems))]
    results = [StepResult("checks", True, message="ok")]
    for label, step in CONCURRENCY_STEPS if plan.mode == cfg.DeploymentMode.CONCURRENCY else SWAP_STEPS:
        r.log(f"\n=== {label} ===")
        try:
            result = step(plan, r)
        except (OSError, ValueError, KeyError) as error:
            result = StepResult(label, False, message=str(error) or type(error).__name__)
        results.append(result)
        label = 'keep' if result.skipped else 'FAILED' if not result.ok else 'plan' if dry_run else 'ok'
        r.log(f"  [{label}] {result.message}")
        if not result.ok:
            if result.detail:
                r.log("\n".join("    " + line for line in result.detail.splitlines()[-15:]))
            r.log("Stopped. Run it again after fixing this, or undo this run with: sudo llamactl rollback")
            break
    if r.logfile:
        r.log(f"\nFull log: {r.logfile}")
    return results
