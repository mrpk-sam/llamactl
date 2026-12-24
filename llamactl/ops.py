"""Model operations shared by the command line and the terminal interface."""
from __future__ import annotations

import os
import shlex
import socket
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import config as cfg
from . import detect, gguf, installer, manage, progress, swapconfig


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
    thinking: bool = True           # not switched off
    helper: bool = False            # a draft model is in use
    loops: int | None = None        # set in its command; None: ordinary model, or the file decides
    keep: bool = False              # loaded at the start and never unloaded for being idle
    flags: list[str] = field(default_factory=list)      # its choices to keep on another server, quoted
    configured: bool = True         # False: only a file in the models folder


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


# What makes a model answer the way its owner set it up; placement and ports are not part of that.
_KEPT_FLAGS = ("--mmproj", "--chat-template-kwargs", "--spec-type", *swapconfig.OVERRIDE,
               *swapconfig.THINKING, *swapconfig.HELPER, *swapconfig.HELPER_LAYERS)


def _kept_flags(words: list[str]) -> list[str]:
    kept = []
    for i, word in enumerate(words):
        name, eq, value = word.partition("=")
        if name in _KEPT_FLAGS and (eq or i + 1 < len(words)):
            name = "-md" if name in swapconfig.HELPER else name
            kept += [name, shlex.quote(value if eq else words[i + 1])]
    return kept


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
    document = swapconfig.load(plan.config_path)
    for name, entry in (document.get("models") or {}).items():
        row = ModelRow(str(name))
        rows.append(row)
        cmd = str(entry.get("cmd", "")) if isinstance(entry, dict) else ""
        words, row.path = manage.server_command(cmd)
        if not words:
            row.server, row.path = False, ""
            continue
        server = next(i for i, w in enumerate(words) if os.path.basename(w) == "llama-server")
        row.ctx = _option(words[server:], "-c", "--ctx-size")
        flags = (swapconfig.split_command(cmd) or ("", ""))[1]
        row.thinking, row.helper = not swapconfig.thinking_off(flags), swapconfig.uses_helper(flags)
        row.loops, row.keep = swapconfig.loops(flags), swapconfig.kept_loaded(document, name)
        row.flags = _kept_flags(words[server:])
        row.n_cpu_moe = _option(cmd.split(), "--n-cpu-moe", "-ncmoe")
        env = dict(str(e).split("=", 1) for e in entry.get("env") or [] if "=" in str(e))
        row.gpu = env.get("CUDA_VISIBLE_DEVICES", "")
        try:
            row.size_bytes = gguf.split_size(Path(row.path))
        except OSError:
            pass
    return rows


def special_no_more(plan: installer.InstallPlan, server_bin: str) -> list[str]:
    """Models still on a llama.cpp of their own although this one can load them too."""
    names = []
    try:
        for name, entry in (swapconfig.load(plan.config_path).get("models") or {}).items():
            words, path = manage.server_command(str(entry.get("cmd", "")) if isinstance(entry, dict) else "")
            engine = cfg.special_engine(path) if words else None
            if engine and str(installer.special_folder(plan, engine)) in " ".join(words) \
                    and installer.can_load(server_bin, engine.architecture):
                names.append(str(name))
    except (OSError, ValueError):
        pass
    return names


def available_models(plan: installer.InstallPlan) -> list[ModelRow]:
    """Every model on this machine: those in llama-swap's config, then other files in the models folder."""
    try:
        rows = [r for r in model_rows(replace(plan, mode=cfg.DeploymentMode.SWAP)) if r.server and Path(r.path).is_file()]
    except (OSError, ValueError):
        rows = []
    used = {os.path.realpath(path) for row in rows for path in [row.path, *shlex.split(" ".join(row.flags))]}
    folder = Path(plan.models_dir)
    names = {str(path.relative_to(folder)) for path in folder.rglob("*.gguf")} if folder.is_dir() else set()
    for name in sorted(names, key=str.lower):
        path = folder / name
        if manage._is_model_gguf(name, names) and os.path.realpath(path) not in used:
            try:
                rows.append(ModelRow(manage.derive_model_name(path.name), gguf.split_size(path), path=str(path),
                                     configured=False))
            except OSError:
                continue
    return rows


def keep_loaded(instances: list[cfg.ConcurrencyInstance], det: detect.Detected, gpu: int,
                row: ModelRow | None) -> list[cfg.ConcurrencyInstance]:
    """The same setup with this model, or none, kept on this GPU. The installer carries it out."""
    old = next((i for i in instances if i.gpu_index == gpu), None)
    others = [i for i in instances if i.gpu_index != gpu]
    if not row:
        return others
    port = old.port if old else 8081 + gpu
    while port in {i.port for i in others}:
        port += 1
    name = f"{row.name}-gpu{gpu}" if row.name in {i.name for i in others} else row.name
    item = cfg.make_instance(gpu, port, name, row.path, int(row.ctx) if row.ctx.isdigit() and int(row.ctx) else
                             cfg.DEFAULT_CTX, flags=row.flags)
    item.gpu_vram_mb = next((g.vram_mb for g in det.gpus if g.index == gpu), None)
    return sorted([*others, item], key=lambda i: i.gpu_index)


def instance_note(item: cfg.ConcurrencyInstance) -> tuple[bool, str]:
    """(does it fit on its GPU, what it will run with)."""
    model = cfg.placed_model(item)
    flags = " ".join(model.extra_flags)
    text = f"Context {model.ctx}" + (", helper model" if swapconfig.uses_helper(flags) else "") \
        + (", thinking off" if swapconfig.thinking_off(flags) else "") + f", port {item.port}. "
    if not Path(model.path).is_file():
        return False, f"The file is gone: {model.path}"
    if model.ngl is None or model.n_cpu_moe:
        return False, text + "Too big for this GPU alone: part of it runs from RAM, which is slower."
    return True, text + "Fits on this GPU."


def engine_question(plan: installer.InstallPlan, det: detect.Detected, path: str) -> tuple[bool, str]:
    """(can this model run, what to ask before building the llama.cpp it needs); no text if it needs none."""
    plan.adding = path
    if not installer.missing_engines(plan):
        return True, ""
    checks = installer.Checks()
    installer.check_build(plan, det, checks)
    if checks.problems:
        return False, "This model needs its own llama.cpp, which can't be built here: " + "; ".join(checks.problems)
    return True, "\n".join([*checks.notes, *checks.warnings, "Compiling takes 5 to 30 minutes."])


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


def context_note(row: ModelRow, ctx: int, det: detect.Detected, loops: int | None = None) -> tuple[bool, str]:
    """(is it fine, what this context means) for a configured model: its limit and the memory it takes."""
    if ctx < 512:
        return False, "Use at least 512."
    try:
        info = gguf.cached_info(row.path)
    except (OSError, ValueError):
        return True, ""
    if info.context_length and ctx > info.context_length:
        return False, f"This model goes up to {info.context_length}."
    gpus = [g for g in det.gpus if not row.gpu.isdigit() or g.index == int(row.gpu)]
    if not gpus:
        return True, ""
    need = info.file_bytes // 1024 ** 2 + cfg.COMPUTE_MB * len(gpus) + cfg.estimate_kv_mb(info, ctx, loops=loops or (loop_range(row) or (None,))[0])
    have = sum(g.vram_mb or 0 for g in gpus)
    text = f"Needs up to about {need / 1024:.1f} GB; the GPU memory is {have / 1024:.1f} GB."
    if need <= have - cfg.HEADROOM_MB * len(gpus):
        return True, text
    return True, text + (" Tune it afterwards (t) to find what must stay in RAM." if info.is_moe else
                         " It may not start; if so, choose a smaller context.")


def can_tune(row: ModelRow) -> bool:
    """Tuning finds how many layers' experts stay in RAM, so it needs a mixture of experts."""
    try:
        return gguf.cached_info(row.path).is_moe
    except (OSError, ValueError):
        return True                 # can't tell; tuning itself says what is wrong


def can_think(row: ModelRow) -> bool:
    try:
        return gguf.cached_info(row.path).can_think
    except (OSError, ValueError):
        return False


def loop_range(row: ModelRow) -> tuple[int, int] | None:
    """(loops now, most possible) for a looped model such as Dory, or None."""
    try:
        info = gguf.cached_info(row.path)
    except (OSError, ValueError):
        return None
    now = row.loops or info.metadata.get(f"{info.architecture}.num_loops") or info.max_loops
    return (int(now), info.max_loops) if info.max_loops else None


def loops_setting(row: ModelRow, loops: int) -> str:
    """How llama-server wants it. ValueError if the model can't do that."""
    allowed = loop_range(row)
    if not allowed:
        raise ValueError(f"{row.name} is not a looped model")
    if not 1 <= loops <= allowed[1]:
        raise ValueError(f"{row.name} can do 1 to {allowed[1]} loops")
    return f"{gguf.cached_info(row.path).architecture}.num_loops=int:{loops}"


@dataclass
class Helper:
    """A draft model that makes this one faster."""
    file: manage.HFGGUFFile | None = None       # None: it is inside the model file

    @property
    def label(self) -> str:
        return f"{manage.format_file_size(self.file.size_bytes)} download" if self.file else "built in"


def find_helper(row: ModelRow) -> Helper | None:
    """Looks inside the model file first, then on Hugging Face (RuntimeError if that fails)."""
    try:
        if gguf.cached_info(row.path).nextn_layers:
            return Helper()
    except (OSError, ValueError):
        return None
    found = manage.find_helper(row.path)
    return Helper(found) if found else None


def try_helper(plan: installer.InstallPlan, row: ModelRow, changes: dict, log, report: progress.Report | None,
               ask: Callable[[str], bool]) -> str | None:
    """
    Get the helper and compare the model's speed with and without it, on this machine.
    Returns what to put in the config, or None if it should stay as it was.
    """
    if not cfg.server_features(plan.server_bin).draft_mtp:
        log("this llama.cpp is too old for helper models; update it with: llamactl engine")
        return None
    helper = find_helper(row)
    if not helper:
        log(f"nobody has published a helper for {Path(row.path).name}")
        return None
    entry = swapconfig.load(plan.config_path)["models"][row.name]
    cmd = swapconfig.change_command(str(entry["cmd"]), helper="", **changes)
    words, problem = manage.server_command(cmd, keep_moe=True)
    if not words:
        log(problem)
        return None
    loaded = loaded_models(plan)
    if loaded and not ask(f"Testing the helper needs the GPU for a few minutes. This unloads {', '.join(loaded)} "
                          "and cuts off any answer in progress."):
        log("the helper was not tested, so it stays off")
        return None
    value = "built-in"
    if helper.file:
        path = manage.download_gguf(helper.file.url, plan.models_dir, log=log, report=report)
        if not path:
            return None
        value = path
    if loaded:
        manage.freegpu(client_for(plan))
    env = dict(str(e).split("=", 1) for e in entry.get("env") or [] if "=" in str(e))
    try:
        log("testing without the helper…")
        before = manage.measure_speed(words, env)
        log(f"  {before:.1f} tokens/s")
        log("testing with the helper…")
        faster, _ = manage.server_command(swapconfig.change_command(cmd, helper=value), keep_moe=True)
        after = manage.measure_speed(faster or words, env)
    except RuntimeError as error:
        log(f"the helper does not work here, so it stays off: {error}")
        return None
    log(f"  {after:.1f} tokens/s, {after / before:.1f} times as fast")
    if after < before * 1.05:
        log("that is not worth it on this machine, so the helper stays off")
        return None
    return value


def edit_model(plan: installer.InstallPlan, row: ModelRow, changes: dict, save, log=print,
               report: progress.Report | None = None, ask: Callable[[str], bool] = lambda question: True) -> bool:
    """
    Change a model's settings: `changes` may hold ctx (int), loops (int), thinking (bool),
    helper (bool) and keep (bool: stay loaded). `save` is called with the settings to write.
    """
    values = {key: value for key, value in changes.items() if key != "helper"}
    if "loops" in values:
        values["loops"] = loops_setting(row, values["loops"])
    if changes.get("helper") is False:
        values["helper"] = ""
    elif changes.get("helper"):
        helper = try_helper(plan, row, {k: v for k, v in values.items() if k != "keep"}, log, report, ask)
        if helper:
            values["helper"] = helper
        elif not values:
            return False
    if values.get("keep") and Path(installer.SYSTEMD_DIR, "llamactl-idle-cleanup.timer").exists():
        log("WARNING: the idle cleanup timer still unloads every model; turn it off with: "
            "systemctl disable --now llamactl-idle-cleanup.timer")
    return bool(save(**values))


def fit_note(size_bytes: int | None, det: detect.Detected) -> str:
    """Where a model of this size would go: shown before downloading it."""
    if not size_bytes or not det.gpus:
        return ""
    size = size_bytes / 1024 ** 2 + cfg.COMPUTE_MB + 700        # buffers and a modest context
    vram = sum(g.vram_mb or 0 for g in det.gpus) - cfg.HEADROOM_MB * len(det.gpus)
    ram = (det.system.ram_total_mb or 0) * 0.8
    return "GPU" if size <= vram else "GPU + RAM" if size <= vram + ram else "too large"
