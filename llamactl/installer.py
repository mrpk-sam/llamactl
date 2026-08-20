"""
Installer for llamactl — the only module that touches the system.

Design rules (all learned the hard way in this build):
  - DRY-RUN FIRST: every step can print instead of execute. `llamactl install
    --dry-run` shows the full plan before anything runs.
  - IDEMPOTENT: re-running is safe. Steps check current state and skip/refresh
    rather than blindly redoing or duplicating.
  - BACK UP BEFORE OVERWRITE: any file we replace is copied to .bak-<timestamp>
    first (the habit that saved the config more than once).
  - VERIFY: after wiring auth, actually test 401-without-key / 200-with-key
    locally before declaring success.

Nothing here is GPU- or systemd-specific enough to fail catastrophically in a
dry run, so the plan can be reviewed on any box. Real execution is gated behind
dry_run=False and obviously needs the real hardware/root on the target.
"""
from __future__ import annotations

import datetime
import os
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import config as cfg
from . import detect


# ----------------------------------------------------------------------------
# Step result plumbing
# ----------------------------------------------------------------------------
@dataclass
class StepResult:
    name: str
    ok: bool
    skipped: bool = False
    message: str = ""
    detail: str = ""


@dataclass
class InstallPlan:
    """Everything the installer needs; produced from detection + user choices."""
    # paths
    llamacpp_src: str = "/root/llama.cpp"
    server_bin: str = "/root/llama.cpp/build/bin/llama-server"
    swap_dir: str = "/root/llama-swap"
    swap_bin: str = "/root/llama-swap/llama-swap"
    config_path: str = "/root/llama-swap/config.yaml"
    env_file: str = "/root/llama-swap/llama-swap.env"
    models_dir: str = "/mnt/data/models"
    cleanup_script: str = "/usr/local/bin/llamactl-idle-cleanup.sh"
    # unit paths
    swap_unit: str = "/etc/systemd/system/llama-swap.service"
    cleanup_service: str = "/etc/systemd/system/llamactl-idle-cleanup.service"
    cleanup_timer: str = "/etc/systemd/system/llamactl-idle-cleanup.timer"
    # config
    cuda_arch: str = "89"
    nvcc_path: str = "/usr/local/cuda/bin/nvcc"
    gcc_compat: str | None = None
    listen: str = "0.0.0.0:8080"
    swap_url: str = "http://localhost:8080"
    user: str = "root"
    cleanup_minutes: int = 15
    use_api_key: bool = True
    api_key: str = ""                 # generated if empty
    models: list[cfg.ModelSpec] = field(default_factory=list)
    mode: cfg.DeploymentMode = cfg.DeploymentMode.SWAP
    instances: list[cfg.ConcurrencyInstance] = field(default_factory=list)
    cuda_arches: list[str] = field(default_factory=list)
    # llama-swap release
    swap_version: str = "latest"      # or pinned like "v240"


class Runner:
    """Wraps command execution with dry-run + logging."""
    def __init__(self, dry_run: bool = True, log: Callable[[str], None] | None = None):
        self.dry_run = dry_run
        self.log = log or print

    def sh(self, cmd: str, timeout: int = 3600) -> tuple[bool, str]:
        if self.dry_run:
            self.log(f"[DRY] $ {cmd}")
            return True, ""
        self.log(f"$ {cmd}")
        try:
            out = subprocess.run(
                cmd, shell=True, capture_output=True, text=True,
                timeout=timeout, check=False,
            )
            combined = (out.stdout or "") + (out.stderr or "")
            return out.returncode == 0, combined
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout}s"

    def write_file(self, path: str, content: str, mode: int | None = None, backup: bool = True):
        p = Path(path)
        if self.dry_run:
            self.log(f"[DRY] write {path} ({len(content)} bytes"
                     + (f", chmod {oct(mode)}" if mode else "") + ")")
            if backup and p.exists():
                self.log(f"[DRY]   would back up existing {path}")
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        if backup and p.exists():
            ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            bak = f"{path}.bak-{ts}"
            shutil.copy2(path, bak)
            self.log(f"  backed up existing -> {bak}")
        p.write_text(content)
        if mode is not None:
            os.chmod(path, mode)
        self.log(f"  wrote {path}")


# ----------------------------------------------------------------------------
# Individual steps — each returns a StepResult
# ----------------------------------------------------------------------------
def step_check_prereqs(plan: InstallPlan, det: detect.Detected, r: Runner) -> StepResult:
    problems = []
    if not det.gpu.present:
        problems.append("no NVIDIA GPU detected (nvidia-smi missing/failed)")
    if not det.cuda.nvcc_present and not r.dry_run:
        problems.append("nvcc not found — install CUDA toolkit and set nvcc path")
    pascal = (det.gpu.cuda_arch == "61" or (det.gpu.compute_cap or "").startswith("6.")
              or any(
        gpu.cuda_arch == "61" or (gpu.compute_cap or "").startswith("6.")
        for gpu in det.gpus
    ))
    try:
        cuda_major = int((det.cuda.nvcc_version or "0").split(".", 1)[0])
    except ValueError:
        cuda_major = 0
    if pascal and cuda_major >= 13:
        problems.append(
            f"Pascal GPU detected with CUDA toolkit {det.cuda.nvcc_version}; CUDA 13+ "
            "dropped Pascal support — install CUDA 12.x and point nvcc_path at it"
        )
    if plan.mode == cfg.DeploymentMode.CONCURRENCY:
        if not plan.instances:
            problems.append("concurrency mode needs at least one GPU/model instance assignment")
        problems.extend(cfg.validate_concurrency_instances(plan.instances))
        detected_indexes = {gpu.index for gpu in det.gpus}
        unknown = sorted({instance.gpu_index for instance in plan.instances} - detected_indexes)
        if unknown and det.gpu.present:
            problems.append(f"assigned GPU indexes not detected: {', '.join(map(str, unknown))}")
    if det.gpu.present and det.gpu.cuda_arch and det.gpu.cuda_arch != plan.cuda_arch:
        # not fatal; just informative — user may have overridden
        pass
    if problems:
        return StepResult("prereqs", ok=False, message="; ".join(problems))
    notes = list(det.gpu.warnings)
    for gpu in det.gpus:
        advisory = cfg.pascal_quant_advisory(gpu.cuda_arch)
        if advisory and advisory not in notes:
            notes.append(advisory)
    message = "prereqs look OK"
    if notes:
        message += "; " + "; ".join(notes)
    return StepResult("prereqs", ok=True, message=message)


def step_apt_deps(plan: InstallPlan, r: Runner) -> StepResult:
    ok, out = r.sh("sudo apt-get update && sudo apt-get install -y "
                   "build-essential cmake git libssl-dev libcurl4-openssl-dev")
    return StepResult("apt-deps", ok=ok, message="build deps installed" if ok else "apt failed",
                      detail=out[-500:])


def step_build_llamacpp(plan: InstallPlan, r: Runner) -> StepResult:
    # idempotent-ish: if the binary already exists, we still rebuild only when asked.
    if Path(plan.server_bin).exists() and not r.dry_run:
        r.log(f"  {plan.server_bin} exists — rebuilding to pick up flags")
    if not Path(plan.llamacpp_src).exists():
        ok, out = r.sh(f"git clone https://github.com/ggml-org/llama.cpp {plan.llamacpp_src}")
        if not ok:
            return StepResult("build", ok=False, message="git clone failed", detail=out[-500:])
    arches: str | list[str] = plan.cuda_arches or plan.cuda_arch
    cmds = cfg.render_build_commands(
        cuda_arch=arches, nvcc_path=plan.nvcc_path,
        src_dir=plan.llamacpp_src, gcc_compat=plan.gcc_compat,
    )
    # skip the apt line here (handled in step_apt_deps); run cmake+build
    build_cmds = [c for c in cmds if c.startswith(("cmake", "cd"))]
    joined = " && ".join(build_cmds)
    ok, out = r.sh(joined, timeout=7200)
    return StepResult("build", ok=ok,
                      message="llama.cpp built with CUDA+OpenSSL" if ok else "build failed",
                      detail=out[-800:])


def _latest_swap_asset_url() -> str | None:
    """Best-effort resolve the linux amd64 llama-swap release asset."""
    api = "https://api.github.com/repos/mostlygeek/llama-swap/releases/latest"
    try:
        with urllib.request.urlopen(api, timeout=15) as resp:
            import json
            data = json.load(resp)
        for asset in data.get("assets", []):
            n = asset.get("name", "")
            if "linux" in n and "amd64" in n and n.endswith(".tar.gz"):
                return asset.get("browser_download_url")
    except Exception:
        return None
    return None


def step_install_swap(plan: InstallPlan, r: Runner) -> StepResult:
    if Path(plan.swap_bin).exists() and not r.dry_run:
        return StepResult("llama-swap", ok=True, skipped=True,
                          message="llama-swap binary already present")
    url = None
    if plan.swap_version == "latest":
        url = _latest_swap_asset_url()
    if not url:
        # dry-run or resolution failed: show the intent, let user pin a version
        r.log("[DRY] would resolve latest llama-swap linux_amd64 asset from GitHub API")
        if r.dry_run:
            return StepResult("llama-swap", ok=True,
                              message="(dry-run) would download+extract llama-swap")
        return StepResult("llama-swap", ok=False,
                          message="could not resolve release asset; pin swap_version")
    r.sh(f"mkdir -p {plan.swap_dir}")
    tar = f"{plan.swap_dir}/llama-swap.tar.gz"
    ok, out = r.sh(f"wget -O {tar} '{url}' && tar -xzf {tar} -C {plan.swap_dir}")
    return StepResult("llama-swap", ok=ok,
                      message="llama-swap installed" if ok else "download/extract failed",
                      detail=out[-500:])


def step_write_config(plan: InstallPlan, r: Runner) -> StepResult:
    yaml = cfg.render_config_yaml(
        plan.models, plan.server_bin, use_api_key=plan.use_api_key,
    )
    r.write_file(plan.config_path, yaml, backup=True)
    return StepResult("config", ok=True, message=f"config.yaml ({len(plan.models)} models)")


def step_write_env(plan: InstallPlan, r: Runner) -> StepResult:
    if not plan.use_api_key:
        return StepResult("env-key", ok=True, skipped=True, message="api key disabled")
    if not plan.api_key:
        plan.api_key = cfg.gen_api_key()
        r.log(f"  generated API key: {plan.api_key[:12]}… (full key saved to env file)")
    r.write_file(plan.env_file, cfg.render_env_file(plan.api_key), mode=0o600, backup=True)
    return StepResult("env-key", ok=True, message="env file written (600)")


def step_write_units(plan: InstallPlan, r: Runner) -> StepResult:
    unit = cfg.render_llamaswap_unit(
        plan.swap_bin, plan.config_path, plan.env_file if plan.use_api_key else None,
        listen=plan.listen, user=plan.user,
    )
    r.write_file(plan.swap_unit, unit, backup=True)

    # idle-cleanup script + service + timer
    r.write_file(plan.cleanup_script, cfg.render_cleanup_script(
                     plan.swap_url, use_api_key=plan.use_api_key),
                 mode=0o755, backup=True)
    r.write_file(plan.cleanup_service, cfg.render_cleanup_service(
                     plan.cleanup_script, plan.env_file if plan.use_api_key else None),
                 backup=True)
    r.write_file(plan.cleanup_timer, cfg.render_cleanup_timer(plan.cleanup_minutes),
                 backup=True)
    return StepResult("units", ok=True, message="systemd units + cleanup timer written")


def step_enable_services(plan: InstallPlan, r: Runner) -> StepResult:
    ok1, _ = r.sh("sudo systemctl daemon-reload")
    ok2, o2 = r.sh("sudo systemctl enable --now llama-swap")
    ok3, o3 = r.sh("sudo systemctl enable --now llamactl-idle-cleanup.timer")
    ok = ok1 and ok2 and ok3
    return StepResult("services", ok=ok,
                      message="services enabled" if ok else "systemctl failed",
                      detail=(o2 + o3)[-500:])


def step_verify_auth(plan: InstallPlan, r: Runner) -> StepResult:
    """The 401/200 gate. In dry-run, describe; else actually curl."""
    if r.dry_run:
        r.log(f"[DRY] would GET {plan.swap_url}/v1/models with & without key (expect 401 then 200)")
        return StepResult("verify", ok=True, message="(dry-run) auth check skipped")
    if not plan.use_api_key:
        # just confirm it serves
        ok, out = r.sh(f"curl -s -o /dev/null -w '%{{http_code}}' {plan.swap_url}/v1/models")
        return StepResult("verify", ok=("200" in out), message=f"no-auth serve check: {out}")
    # give the service a moment to come up
    time.sleep(2)
    _, no_key = r.sh(f"curl -s -o /dev/null -w '%{{http_code}}' {plan.swap_url}/v1/models")
    _, with_key = r.sh(
        f"curl -s -o /dev/null -w '%{{http_code}}' {plan.swap_url}/v1/models "
        f"-H 'Authorization: Bearer {plan.api_key}'"
    )
    ok = ("401" in no_key) and ("200" in with_key)
    return StepResult("verify", ok=ok,
                      message=f"auth: no-key={no_key.strip()} with-key={with_key.strip()} "
                              + ("(PASS)" if ok else "(FAIL)"))


def _gpu_vram(det: detect.Detected, gpu_index: int) -> int | None:
    return next((gpu.vram_mb for gpu in det.gpus if gpu.index == gpu_index), None)


def step_write_concurrency_units(
    plan: InstallPlan, det: detect.Detected, r: Runner,
) -> StepResult:
    for instance in plan.instances:
        path = f"/etc/systemd/system/{instance.unit_name}"
        unit = cfg.render_concurrency_unit(
            instance, plan.server_bin, plan.env_file, user=plan.user,
            gpu_vram_mb=_gpu_vram(det, instance.gpu_index),
            use_api_key=plan.use_api_key,
        )
        r.write_file(path, unit, backup=True)
    return StepResult(
        "concurrency-units", ok=True,
        message=f"wrote {len(plan.instances)} pinned llama-server units",
    )


def step_enable_concurrency(plan: InstallPlan, r: Runner) -> StepResult:
    ok, detail = r.sh("sudo systemctl daemon-reload")
    for instance in plan.instances:
        enabled, output = r.sh(f"sudo systemctl enable --now {instance.unit_name}")
        ok = ok and enabled
        detail += output
    return StepResult(
        "concurrency-services", ok=ok,
        message="concurrency instances enabled" if ok else "systemctl failed",
        detail=detail[-800:],
    )


def step_verify_concurrency(plan: InstallPlan, r: Runner) -> StepResult:
    if r.dry_run:
        for instance in plan.instances:
            r.log(f"[DRY] would GET {instance.base_url}/health with Bearer auth (expect 200)")
        return StepResult("concurrency-verify", ok=True,
                          message="(dry-run) instance health checks skipped")
    time.sleep(2)
    failures: list[str] = []
    statuses: list[str] = []
    for instance in plan.instances:
        auth = (f" -H 'Authorization: Bearer {plan.api_key}'"
                if plan.use_api_key else "")
        _, output = r.sh(
            f"curl -s -o /dev/null -w '%{{http_code}}'{auth} "
            f"{instance.base_url}/health"
        )
        status = output.strip()
        statuses.append(f"gpu{instance.gpu_index}:{status}")
        if "200" not in status:
            failures.append(f"gpu{instance.gpu_index}")
    return StepResult(
        "concurrency-verify", ok=not failures,
        message="health: " + " ".join(statuses),
    )


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
INSTALL_STEPS = [
    ("Check prerequisites", step_check_prereqs, True),   # needs detection
    ("Install build deps",  step_apt_deps, False),
    ("Build llama.cpp",     step_build_llamacpp, False),
    ("Install llama-swap",  step_install_swap, False),
    ("Write config.yaml",   step_write_config, False),
    ("Write env/API key",   step_write_env, False),
    ("Write systemd units", step_write_units, False),
    ("Enable services",     step_enable_services, False),
    ("Verify auth (401/200)", step_verify_auth, False),
]

CONCURRENCY_STEPS = [
    ("Check prerequisites", step_check_prereqs, True),
    ("Install build deps", step_apt_deps, False),
    ("Build llama.cpp", step_build_llamacpp, False),
    ("Write env/API key", step_write_env, False),
    ("Write concurrency units", step_write_concurrency_units, True),
    ("Enable concurrency services", step_enable_concurrency, False),
    ("Verify instance health", step_verify_concurrency, False),
]


def run_install(plan: InstallPlan, det: detect.Detected | None = None,
                dry_run: bool = True, log: Callable[[str], None] | None = None,
                stop_on_error: bool = True) -> list[StepResult]:
    r = Runner(dry_run=dry_run, log=log)
    if det is None:
        det = detect.detect_all()
    if plan.mode == cfg.DeploymentMode.CONCURRENCY and not plan.cuda_arches:
        plan.cuda_arches = list(dict.fromkeys(
            gpu.cuda_arch for gpu in det.gpus if gpu.cuda_arch
        ))
    steps = CONCURRENCY_STEPS if plan.mode == cfg.DeploymentMode.CONCURRENCY else INSTALL_STEPS
    results: list[StepResult] = []
    for label, fn, needs_det in steps:
        r.log(f"\n=== {label} ===")
        res = fn(plan, det, r) if needs_det else fn(plan, r)
        results.append(res)
        status = "SKIP" if res.skipped else ("OK" if res.ok else "FAIL")
        r.log(f"  [{status}] {res.message}")
        if not res.ok and stop_on_error and not res.skipped:
            r.log("  stopping (stop_on_error). Fix and re-run — installer is idempotent.")
            break
    return results
