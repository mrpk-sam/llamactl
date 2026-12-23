"""Model operations shared by the command line and the terminal interface."""
from __future__ import annotations

import os
import socket
from dataclasses import dataclass
from pathlib import Path

from . import config as cfg
from . import detect, gguf, installer, manage, swapconfig


@dataclass
class ModelRow:
    """One configured model, as shown in a list."""
    name: str
    size_bytes: int | None = None
    ctx: str = ""
    n_cpu_moe: str = ""
    gpu: str = ""
    path: str = ""
    server: bool = True             # runs llama-server, so llamactl can tune it


def client_for(plan: installer.InstallPlan) -> manage.SwapClient | manage.ServerPool:
    key = installer.api_key(plan)
    if plan.mode == cfg.DeploymentMode.CONCURRENCY:
        return manage.ServerPool.from_specs(plan.instances, key)
    return manage.SwapClient(plan.swap_url, key)


def network_address(plan: installer.InstallPlan) -> str:
    """The address other machines use, or this machine's own if llama-swap only listens here."""
    host = (plan.listen or "").rsplit(":", 1)[0].strip("[]")
    if host in ("", "0.0.0.0", "::", "*"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(("192.0.2.1", 9))      # sends nothing; only picks the network card
                host = sock.getsockname()[0]
        except OSError:
            host = "127.0.0.1"
    return f"http://{host}:{plan.port}"


def loaded_models(plan: installer.InstallPlan) -> list[str]:
    client = client_for(plan)
    if isinstance(client, manage.ServerPool):
        return [i.name for i, code in client.health() if code == 200]
    return [str(m.get("model")) for m in client.running() or []]


def reload_warning(plan: installer.InstallPlan, det: detect.Detected) -> str | None:
    """What saving the config will interrupt: a llama-swap that watches its config
    reloads on every change, and that unloads whatever is running."""
    if not (det.stack.active and det.stack.watch_config):
        return None
    loaded = loaded_models(plan)
    if not loaded:
        return None
    return (f"{', '.join(loaded)} is loaded. Changing the config makes llama-swap reload, which unloads it "
            "and cuts off any answer in progress.")


def _option(words: list[str], *names: str) -> str:
    for i, word in enumerate(words):
        name, eq, value = word.partition("=")
        if name in names:
            return value if eq else (words[i + 1] if i + 1 < len(words) else "")
    return ""


def model_rows(plan: installer.InstallPlan) -> list[ModelRow]:
    """Every configured model with the facts worth seeing. Reads files only."""
    if plan.mode == cfg.DeploymentMode.CONCURRENCY:
        return [ModelRow(i.name, (i.estimated_model_mb or 0) * 1024 ** 2 or None, str(i.model.ctx),
                         str(i.resolved_n_cpu_moe() or ""), str(i.gpu_index), i.model.path) for i in plan.instances]
    rows = []
    for name, entry in (swapconfig.load(plan.config_path).get("models") or {}).items():
        row = ModelRow(str(name))
        rows.append(row)
        cmd = str(entry.get("cmd", "")) if isinstance(entry, dict) else ""
        words, row.path = manage.server_command(cmd)
        if not words:
            row.server, row.path = False, ""
            continue
        server = next(i for i, w in enumerate(words) if os.path.basename(w) == "llama-server")
        row.ctx = _option(words[server:], "-c", "--ctx-size")
        row.n_cpu_moe = _option(cmd.split(), "--n-cpu-moe", "-ncmoe")
        env = dict(str(e).split("=", 1) for e in entry.get("env") or [] if "=" in str(e))
        row.gpu = env.get("CUDA_VISIBLE_DEVICES", "")
        try:
            row.size_bytes = gguf.split_size(Path(row.path))
        except OSError:
            pass
    return rows


def make_spec(det: detect.Detected, path: str, name: str = "", ctx: int = cfg.DEFAULT_CTX, gpu: int | None = None,
              **options) -> cfg.ModelSpec:
    """Settings for a model file on this machine's GPUs, or on one of them."""
    gpus = [g for g in det.gpus if gpu is None or g.index == gpu]
    if gpu is not None and not gpus:
        raise ValueError(f"there is no GPU {gpu}")
    filename = Path(path).name
    spec = cfg.ModelSpec(name=name or manage.derive_model_name(filename), path=path,
                         mtype=cfg.guess_model_type(filename), ctx=ctx, gpu=gpu, **options)
    return cfg.apply_type_defaults(spec, sum(g.vram_mb or 0 for g in gpus) or None, max(1, len(gpus)))


def context_note(row: ModelRow, ctx: int, det: detect.Detected) -> tuple[bool, str]:
    """(is it fine, what this context means) for a configured model: its limit and the memory it takes."""
    if ctx < 512:
        return False, "Use at least 512."
    try:
        info = gguf.model_info(row.path)
    except (OSError, ValueError):
        return True, ""
    if info.context_length and ctx > info.context_length:
        return False, f"This model goes up to {info.context_length}."
    gpus = [g for g in det.gpus if not row.gpu.isdigit() or g.index == int(row.gpu)]
    if not gpus:
        return True, ""
    need = info.file_bytes // 1024 ** 2 + cfg.COMPUTE_MB * len(gpus) + cfg.estimate_kv_mb(info, ctx)
    have = sum(g.vram_mb or 0 for g in gpus)
    text = f"Needs up to about {need / 1024:.1f} GB; the GPU memory is {have / 1024:.1f} GB."
    if need <= have - cfg.HEADROOM_MB * len(gpus):
        return True, text
    return True, text + (" Tune it afterwards (t) to find what must stay in RAM." if info.is_moe else
                         " It may not start; if so, choose a smaller context.")


def fit_note(size_bytes: int | None, det: detect.Detected) -> str:
    """Where a model of this size would go: shown before downloading it."""
    if not size_bytes or not det.gpus:
        return ""
    size = size_bytes / 1024 ** 2 + cfg.COMPUTE_MB + 700        # buffers and a modest context
    vram = sum(g.vram_mb or 0 for g in det.gpus) - cfg.HEADROOM_MB * len(det.gpus)
    ram = (det.system.ram_total_mb or 0) * 0.8
    return "GPU" if size <= vram else "GPU + RAM" if size <= vram + ram else "too large"
