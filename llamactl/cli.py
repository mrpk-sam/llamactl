"""
llamactl: set up and run local models with llama.cpp and llama-swap.

Works over a plain SSH session. Commands that change something say so, ask first
(or take --yes), and can be undone with `llamactl rollback`.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

from . import __version__
from . import config as cfg
from . import detect as detect_mod
from . import installer as inst
from . import manage, ops, progress, state, swapconfig


def _parse_instance(value: str) -> cfg.ConcurrencyInstance:
    try:
        gpu, port, name, path = value.split(":", 3)
        return cfg.make_instance(int(gpu), int(port), name, path)
    except ValueError as error:
        raise argparse.ArgumentTypeError("use GPU:PORT:NAME:PATH, e.g. 0:8081:chat:/srv/models/a.gguf") from error


def _on_off(value: str) -> bool:
    if value not in ("on", "off"):
        raise argparse.ArgumentTypeError("use on or off")
    return value == "on"


def _plan_options(parser, instances: bool = True) -> None:
    parser.add_argument("--mode", choices=[mode.value for mode in cfg.DeploymentMode],
                        help="swap: llama-swap loads models on demand (default); "
                             "concurrency: one llama-server per GPU, always loaded")
    if instances:
        parser.add_argument("--instance", action="append", type=_parse_instance, metavar="GPU:PORT:NAME:PATH",
                            help="concurrency mode: one per GPU")
        parser.add_argument("--cuda-arches", metavar="ARCH[,ARCH]",
                            help="GPU architectures to build for, e.g. 61 for GTX 10xx (default: detected)")
        parser.add_argument("--models-dir", help="where models are stored")
        parser.add_argument("--listen", metavar="ADDRESS:PORT", help="llama-swap address (default 0.0.0.0:8080)")
        parser.add_argument("--engine", metavar="VERSION", dest="engine_ref",
                            help="llama.cpp release to build (default: newest release)")
        # Not needed since 0.2.1: install does this by itself. Still accepted.
        parser.add_argument("--install-cuda", action="store_true", help=argparse.SUPPRESS)
        parser.add_argument("--idle-cleanup", action="store_true",
                            help="also add a timer that unloads models when all GPUs are idle")


def plan_from_args(args, det: detect_mod.Detected) -> inst.InstallPlan:
    values: dict = {name: getattr(args, name, None) for name in ("models_dir", "listen", "engine_ref")}
    if getattr(args, "idle_cleanup", False):
        values["idle_cleanup"] = True
    if getattr(args, "instance", None):
        values["instances"] = args.instance
        values["mode"] = cfg.DeploymentMode.CONCURRENCY
    if getattr(args, "mode", None):
        values["mode"] = cfg.DeploymentMode(args.mode)
    arches = [a.strip() for a in (getattr(args, "cuda_arches", None) or "").split(",") if a.strip()]
    if arches:
        if not all(a.isdigit() for a in arches):
            raise SystemExit("--cuda-arches takes numbers, e.g. 61 or 61,89")
        values.update(cuda_arch=arches[0], cuda_arches=arches)
        det.cuda = detect_mod.detect_cuda_toolkit(arches)
    return inst.build_plan(det, **values)


def confirm(question: str, args) -> bool:
    if getattr(args, "yes", False):
        return True
    if not sys.stdin.isatty():
        print("Not changing anything without a confirmation. Add --yes to go ahead.")
        return False
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def watched() -> progress.Report | None:
    """A progress bar if this is a terminal; otherwise the default, a log line now and then."""
    return progress.terminal() if sys.stdout.isatty() else None


def need_root() -> None:
    if os.geteuid() != 0:
        raise SystemExit("This changes system files; run it with sudo.")


def confirm_reload(plan: inst.InstallPlan, det: detect_mod.Detected, args) -> bool:
    warning = ops.reload_warning(plan, det)
    if not warning:
        return True
    print(warning)
    return confirm("Continue?", args)


def after_config_change(plan: inst.InstallPlan, det: detect_mod.Detected) -> None:
    if not det.stack.active:
        print(f"Start it with: sudo systemctl start {plan.swap_unit}")
    elif not det.stack.watch_config:
        print("This llama-swap doesn't watch its config. When no model is busy, run:\n"
              f"  sudo systemctl restart {plan.swap_unit}")


# ----------------------------------------------------------------------------
def cmd_detect(args) -> int:
    print(json.dumps(detect_mod.detect_all().to_dict(), indent=2))
    return 0


def cmd_doctor(args) -> int:
    det = detect_mod.detect_all()
    plan = plan_from_args(args, det)
    print(f"llamactl {__version__} on {det.system.os_name or 'unknown system'}")
    for gpu in det.gpus:
        print(f"  GPU {gpu.index}: {gpu.name}, {gpu.vram_mb} MiB, architecture {gpu.cuda_arch}, "
              f"driver {gpu.driver_version}")
    print(f"  CPU: {det.system.cpu_model} ({det.system.cpu_cores} threads), "
          f"RAM: {(det.system.ram_available_mb or 0) // 1024} of {(det.system.ram_total_mb or 0) // 1024} GB free")
    checks = inst.check(plan, det)
    inst.report_checks(checks, print)
    if not checks.problems and det.stack.active and not det.stack.container:
        result = inst.step_verify(plan, _ReadOnly())
        print(f"  [{'ok' if result.ok else 'PROBLEM'}] {result.message}")
        return 0 if result.ok else 1
    if checks.problems:
        print("Not ready: fix the problems above first.")
    elif inst.needs_build(plan):
        print("Ready to set up. Next: sudo llamactl install (it shows the plan and asks first)")
    else:
        print("Ready.")
    return 1 if checks.problems else 0


class _ReadOnly:
    """Stands in for a Runner in checks, so that they leave no trace, not even a log."""
    dry_run = False


def cmd_install(args) -> int:
    det = detect_mod.detect_all()
    plan = plan_from_args(args, det)
    if args.cmd == "dry-run" or args.dry_run:
        results = inst.run_install(plan, det, dry_run=True)
        return 0 if all(r.ok for r in results) else 1
    need_root()
    results = inst.run_install(plan, det, dry_run=True)
    if not all(r.ok for r in results):
        return 1
    print("\nThat is the plan; nothing has been changed yet.")
    if not confirm("Go ahead?", args):
        return 1
    # A dropped SSH connection must not stop a half-finished install.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    results = inst.run_install(plan, det, dry_run=False, report=watched())
    if not all(r.ok for r in results):
        return 1
    if plan.mode == cfg.DeploymentMode.SWAP:
        print(f"\nReady at {plan.swap_url}. Add a model with: sudo llamactl models add <file, link or search>")
    return 0


def cmd_engine(args) -> int:
    det = detect_mod.detect_all()
    plan = plan_from_args(args, det)
    plan.engine_ref = args.version
    download = det.cuda.supports_gpus is False or not det.cuda.nvcc_present
    if download and inst.unsupported_arches(plan):
        print(f"no CUDA compiler here can build for these GPUs, and CUDA {inst.CUDA_VERSION} can't either")
        return 1
    cuda_version = inst.CUDA_VERSION if download else det.cuda.nvcc_version
    plan.gcc_compat, package = inst.host_compiler(cuda_version, det.build.gcc_version)
    if package:
        print(f"CUDA {cuda_version} needs an older compiler: sudo apt install {package}")
        return 1
    if download:
        print(f"No CUDA compiler here can build for these GPUs. This also downloads NVIDIA's CUDA {cuda_version} "
              f"compiler (about 1 GB) into {inst.ENGINES_DIR}; the driver is left alone.")
    r = inst.Runner(dry_run=args.dry_run, title=f"engine {args.version}") if args.dry_run else None
    if r is None:
        need_root()
        if not confirm(f"Build llama.cpp {inst.resolve_engine_ref(args.version)} next to the current one?", args):
            return 1
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        r = inst.Runner(dry_run=False, title=f"engine {args.version}", report=watched())
    try:
        result = inst.ensure_cuda(plan, r)
    except (OSError, ValueError, KeyError) as error:
        result = inst.StepResult("cuda", False, message=f"could not download CUDA: {error or type(error).__name__}")
    if result.ok:
        result = inst.build_engine(plan, r)
    print(result.message)
    if not result.ok:
        print(result.detail[-1500:])
        return 1
    current = f"{inst.ENGINES_DIR}/current/build/bin/llama-server"
    if plan.server_bin != current:
        print(f"Your existing models keep using {plan.server_bin}. To use the new engine for a model, "
              f"point its command at {current}")
    else:
        print("Models use it from their next load. Undo with: sudo llamactl rollback")
    for name in [] if args.dry_run else ops.special_no_more(plan, current):
        print(f"This llama.cpp can run {name} by itself now. To switch, point its command at {current}")
    return 0


def cmd_status(args) -> int:
    det = detect_mod.detect_all()
    plan = inst.build_plan(det)
    for stat in manage.gpu_stats():
        print(f"GPU {stat.index}: {stat.used_mb} of {stat.total_mb} MiB used, {stat.utilization}% busy")
    client = ops.client_for(plan)
    if isinstance(client, manage.ServerPool):
        for instance, code in client.health():
            print(f"GPU {instance.gpu_index}: {instance.name} on port {instance.port}: "
                  f"{'ok' if code == 200 else 'loading' if code == 503 else 'down'}")
        return 0
    code, models = client.models_status()
    if code != 200:
        print(f"llama-swap at {plan.swap_url}: " + ("not reachable" if code == 0 else
              "refused the API key" + ("" if os.geteuid() == 0 else " (the key file needs sudo)")
              if code in (401, 403) else f"HTTP {code}"))
        return 1
    loaded = client.running() or []
    print(f"llama-swap at {plan.swap_url}: {len(models)} models, loaded: "
          + (", ".join(f"{m.get('model')} ({m.get('state')})" for m in loaded) or "none"))
    return 0


def _pick_search_result(query: str, args) -> str | None:
    results = manage.search_hf_gguf(query, limit=30)
    if not results:
        print("no GGUF models found")
        return None
    for number, result in enumerate(results, 1):
        print(f"{number:3}  {result.display_label}")
    if args.models_cmd == "search" or not sys.stdin.isatty():
        return None
    choice = input("Number to download (Enter to cancel): ").strip()
    return results[int(choice) - 1].url if choice.isdigit() and 0 < int(choice) <= len(results) else None


def cmd_models(args) -> int:
    if args.models_cmd == "search":
        _pick_search_result(" ".join(args.query), args)
        return 0
    det = detect_mod.detect_all()
    plan = inst.build_plan(det)
    client = ops.client_for(plan)
    if args.models_cmd == "list":
        code, models = (200, [i.name for i in client.instances]) if isinstance(client, manage.ServerPool) \
            else client.models_status()
        if code != 200:
            print(f"can't ask llama-swap (HTTP {code}); reading {plan.config_path}")
            models = swapconfig.model_names(plan.config_path)
        print("\n".join(models) or "no models yet")
        return 0
    if args.models_cmd == "check":
        names = args.names or (client.list_models() if isinstance(client, manage.SwapClient) else [])
        if isinstance(client, manage.ServerPool):
            results = manage.modelcheck(client)
        else:
            if not confirm(f"This loads {len(names)} model(s) one after another and unloads what is running now. "
                           "Continue?", args):
                return 1
            results = []
            for name in names:
                code = client.ping_model(name)
                print(f"  {name}: {'ok' if code == 200 else f'FAILED (HTTP {code})'}", flush=True)
                results.append((name, code))
        return 0 if all(code == 200 for _, code in results) else 1

    if plan.mode == cfg.DeploymentMode.CONCURRENCY:
        print("concurrency mode has no model list; change it with: llamactl install --instance …")
        return 1
    if det.stack.container:
        print("llama-swap runs in a container; edit its config there")
        return 1
    if not args.dry_run:
        need_root()
    common = {"swap_bin": plan.swap_bin, "env_file": plan.env_file, "dry_run": args.dry_run}
    if args.models_cmd == "edit":
        row = next((r for r in ops.model_rows(plan) if r.name == args.name), None)
        if not row:
            print(f"'{args.name}' is not in the config")
            return 1
        changes = {name: value for name, value in (("ctx", args.ctx), ("thinking", args.thinking),
                                                   ("helper", args.helper), ("keep", args.keep_loaded),
                                                   ("loops", args.loops)) if value is not None}
        if not changes:
            print("say what to change: --ctx, --thinking, --helper, --keep-loaded or --loops")
            return 1
        if args.loops is not None:
            ops.loops_setting(row, args.loops)
        ctx = args.ctx if args.ctx is not None else int(row.ctx) if args.loops and row.ctx.isdigit() else None
        if ctx is not None:
            fine, note = ops.context_note(row, ctx, det, args.loops)
            print(note or f"{args.name}: context {row.ctx or 'not set'} -> {ctx}")
            if not fine:
                return 1
        if args.thinking is not None and not ops.can_think(row):
            print(f"{args.name} has no switch for thinking")
            return 1
        if args.dry_run and changes.get("helper"):
            helper = ops.find_helper(row)
            print(f"[DRY] would test a helper model ({helper.label})" if helper else "no helper model found")
            changes.pop("helper")
            if not changes:
                return 0

        def save(**values) -> bool:
            return (args.dry_run or confirm_reload(plan, det, args)) and \
                swapconfig.edit_model(plan.config_path, args.name, **values, **common)
        ok = ops.edit_model(plan, row, changes, save, report=watched(),
                            ask=lambda question: confirm(f"{question} Continue?", args))
        if ok and not args.dry_run:
            after_config_change(plan, det)
        return 0 if ok else 1
    if args.models_cmd == "remove":
        if not args.dry_run and not confirm(f"Remove {args.name} from {plan.config_path}? "
                                            "(The model file is kept.)", args):
            return 1
        if not args.dry_run and not confirm_reload(plan, det, args):
            return 1
        ok = swapconfig.remove_model(plan.config_path, args.name, **common)
        if ok and not args.dry_run:
            after_config_change(plan, det)
        return 0 if ok else 1

    # add
    source = args.source
    if Path(source).is_file():
        path = str(Path(source).resolve())
    else:
        url = source if manage.is_gguf_url(source) else None
        if url is None and source.lower().endswith(".gguf"):
            print(f"file not found: {source}")
            return 1
        url = url or _pick_search_result(source, args)
        if not url:
            return 1
        path = manage.download_gguf(url.replace("/blob/", "/resolve/"), args.models_dir or plan.models_dir,
                                    dry_run=args.dry_run, report=watched())
        if not path:
            return 1
    if args.mmproj and not Path(args.mmproj).is_file():
        print(f"file not found: {args.mmproj}")
        return 1
    spec = ops.make_spec(det, path, args.name or "", args.ctx, args.gpu, ttl=args.ttl, speculative=args.speculative,
                         mmproj=args.mmproj, n_cpu_moe=args.n_cpu_moe, loops=args.loops)
    if args.loops is not None:
        ops.loops_setting(ops.ModelRow(spec.name, path=path), args.loops)
    possible, question = ops.engine_question(plan, det, path)
    if question:
        print(question)
        later = f"The model file is at {path}; add it later with: sudo llamactl models add {path}"
        if not possible or not (args.dry_run or confirm("Build it?", args)):
            print(later)
            return 1
        if not args.dry_run:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        r = inst.Runner(args.dry_run, title=f"engine for {spec.name}", report=watched())
        if not inst.build_missing(plan, r).ok:
            print(later)
            return 1
    if not args.dry_run and not confirm_reload(plan, det, args):
        print(f"The model file is at {path}; add it later with: sudo llamactl models add {path}")
        return 1
    server = inst.server_for(plan, path)
    ok = swapconfig.add_model(plan.config_path, spec, server, cfg.server_features(server), **common)
    if not ok:
        return 1
    if spec.n_cpu_moe and args.n_cpu_moe is None:
        print(f"{spec.n_cpu_moe} layers' experts go to RAM; that is an estimate. For the best speed run:\n"
              f"  sudo llamactl tune {spec.name}")
    if not args.dry_run:
        after_config_change(plan, det)
    return 0


def cmd_tune(args) -> int:
    det = detect_mod.detect_all()
    plan = inst.build_plan(det)
    name = command = None
    env: dict[str, str] = {}
    path, ctx = args.model, args.ctx or cfg.DEFAULT_CTX
    if not Path(path).is_file():
        name = args.model
        entry = (swapconfig.load(plan.config_path).get("models") or {}).get(name)
        if not entry:
            print(f"'{name}' is neither a file nor a model in {plan.config_path}")
            return 1
        command, path = manage.server_command(str(entry.get("cmd", "")), args.ctx)
        env = dict(str(item).split("=", 1) for item in entry.get("env") or [] if "=" in str(item))
        if not command:
            print(path)
            return 1
    if not ops.can_tune(ops.ModelRow(name or path, path=path)):       # say so before unloading anything
        print("Tune is for mixture-of-experts models, and this isn't one. To make it faster, try:\n"
              f"  sudo llamactl models edit {name or '<name>'} --helper on")
        return 1
    if not args.dry_run:
        client = ops.client_for(plan)
        loaded = client.running() if isinstance(client, manage.SwapClient) else None
        others = [p for p in detect_mod.detect_gpu_processes()]
        if loaded:
            if not confirm(f"{', '.join(m.get('model', '?') for m in loaded)} is loaded and must be unloaded "
                           "to measure. Unload it?", args):
                return 1
            client.unload_all()
            for _ in range(30):
                if not client.running():
                    break
                time.sleep(1)
            time.sleep(2)
        elif others:
            print("note: other programs are using the GPU: " + ", ".join(p.name for p in others))
    result = manage.tune_moe(path, plan.server_bin, ctx, args.gpu, args.headroom, dry_run=args.dry_run,
                             command=command, env=env)
    if not result:
        return 1
    if args.dry_run:
        return 0
    print(f"\nBest: --n-cpu-moe {result.n_cpu_moe} ({result.free_mb} MiB free, "
          f"{result.tokens_per_sec or 0:.1f} tokens/s)")
    if name:
        need_root()
        if confirm(f"Save it for {name}?", args):
            if swapconfig.set_n_cpu_moe(plan.config_path, name, result.n_cpu_moe, plan.swap_bin, plan.env_file):
                after_config_change(plan, det)
    return 0


def cmd_free(args) -> int:
    client = ops.client_for(inst.build_plan(detect_mod.detect_all()))
    what = "stops every instance" if isinstance(client, manage.ServerPool) else "unloads every model"
    if not confirm(f"This {what}, even in the middle of an answer. Continue?", args):
        return 1
    print(manage.freegpu(client))
    return 0


def cmd_rollback(args) -> int:
    if args.list:
        for run in state.runs():
            print(f"{run['id']}  {'undone' if run.get('rolled_back') else '      '}  {run['title']} "
                  f"({len(run['changes'])} changes)")
        return 0
    if not args.dry_run:
        need_root()
        if not state.rollback(args.run, dry_run=True, force=args.force):
            return 1
        det = detect_mod.detect_all()
        warning = ops.reload_warning(inst.build_plan(det), det)
        if warning:
            print("If this restores the config: " + warning)
        if not confirm("Undo this?", args):
            return 1
    return 0 if state.rollback(args.run, dry_run=args.dry_run, force=args.force) else 1


def cmd_export(args) -> int:
    from . import export
    plan = plan_from_args(args, detect_mod.detect_all())
    if plan.mode == cfg.DeploymentMode.CONCURRENCY and not plan.instances:
        print("concurrency export needs at least one --instance")
        return 1
    print("wrote:")
    for name in export.export_bundle(plan, args.out_dir):
        print(" ", name)
    return 0


def cmd_tui(args) -> int:
    from .app import main as tui_main
    tui_main(getattr(args, "mode", None))
    return 0


def cmd_screenshot(args) -> int:
    import asyncio

    from .app import screenshot_all
    for name in asyncio.run(screenshot_all(args.out_dir, args.mode)):
        print(name)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llamactl", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"llamactl {__version__}")
    sub = p.add_subparsers(dest="cmd", metavar="command")

    def command(name: str, function, text: str, yes: bool = False, dry: bool = False):
        parser = sub.add_parser(name, help=text, description=text)
        parser.set_defaults(function=function)
        if yes:
            parser.add_argument("-y", "--yes", action="store_true", help="don't ask for confirmation")
        if dry:
            parser.add_argument("--dry-run", action="store_true", help="only show what would happen")
        return parser

    _plan_options(command("doctor", cmd_doctor, "check this machine; changes nothing"))
    _plan_options(command("install", cmd_install, "set up llama.cpp and llama-swap, or adopt what is installed",
                          yes=True, dry=True))
    _plan_options(command("dry-run", cmd_install, "show what install would do; changes nothing"))
    command("status", cmd_status, "GPU use and loaded models")

    models = command("models", cmd_models, "list, find, add, remove and check models")
    ms = models.add_subparsers(dest="models_cmd", required=True, metavar="action")
    ms.add_parser("list", help="configured models")
    search = ms.add_parser("search", help="search Hugging Face for GGUF models")
    search.add_argument("query", nargs="+")
    add = ms.add_parser("add", help="add a model from a file, a link or a Hugging Face search")
    add.add_argument("source", help="path to a .gguf file, a link to one, or words to search for")
    add.add_argument("--name", help="model name for clients (default: from the file name)")
    add.add_argument("--ctx", type=int, default=cfg.DEFAULT_CTX, help=f"context length (default {cfg.DEFAULT_CTX})")
    add.add_argument("--gpu", type=int, help="use only this GPU (default: all)")
    add.add_argument("--ttl", type=int, default=600, help="unload after this many idle seconds (default 600)")
    add.add_argument("--n-cpu-moe", type=int, help="MoE layers whose experts stay in RAM (default: estimated)")
    add.add_argument("--mmproj", help="vision projector file, for image input")
    add.add_argument("--speculative", action="store_true",
                     help="draft from text already seen; faster edits and code, same answers")
    add.add_argument("--loops", type=int, help=f"looped models such as Dory: more is better and slower "
                                               f"(default {cfg.DEFAULT_LOOPS})")
    add.add_argument("--models-dir", help="download here instead")
    add.add_argument("--dry-run", action="store_true")
    add.add_argument("-y", "--yes", action="store_true")
    edit = ms.add_parser("edit", help="change a model's context length, thinking, helper model or idle unloading")
    edit.add_argument("name")
    edit.add_argument("--ctx", type=int, help="new context length")
    on_off = {"type": _on_off, "metavar": "on|off"}
    edit.add_argument("--thinking", help="let the model think before it answers", **on_off)
    edit.add_argument("--keep-loaded", help="load it at startup and never unload it for being idle", **on_off)
    edit.add_argument("--loops", type=int, help="looped models such as Dory: more is better and slower")
    edit.add_argument("--helper", help="draft with a small helper model; tested here first, kept if it is faster",
                      **on_off)
    edit.add_argument("--dry-run", action="store_true")
    edit.add_argument("-y", "--yes", action="store_true")
    remove = ms.add_parser("remove", help="remove a model from the config; its file is kept")
    remove.add_argument("name")
    remove.add_argument("--dry-run", action="store_true")
    remove.add_argument("-y", "--yes", action="store_true")
    chk = ms.add_parser("check", help="load each model and ask it something")
    chk.add_argument("names", nargs="*")
    chk.add_argument("-y", "--yes", action="store_true")

    tune = command("tune", cmd_tune, "find the best --n-cpu-moe for a mixture-of-experts model", yes=True, dry=True)
    tune.add_argument("model", help="a model name from the config, or a .gguf file")
    tune.add_argument("--ctx", type=int, help="context length (default: the model's own setting)")
    tune.add_argument("--gpu", type=int, default=0)
    tune.add_argument("--headroom", type=int, default=cfg.HEADROOM_MB, help="MiB to keep free (default 1024)")

    engine = command("engine", cmd_engine, "build another llama.cpp version and switch to it", yes=True, dry=True)
    engine.add_argument("version", nargs="?", default="latest", help="release tag, e.g. v1.2.0 (default: newest)")
    engine.add_argument("--cuda-arches", metavar="ARCH[,ARCH]")

    command("free", cmd_free, "unload every model from the GPUs", yes=True)
    rb = command("rollback", cmd_rollback, "undo the last change llamactl made", yes=True, dry=True)
    rb.add_argument("run", nargs="?", help="run id (default: the newest)")
    rb.add_argument("--list", action="store_true", help="list recorded runs")
    rb.add_argument("--force", action="store_true", help="undo even if files were edited since")

    command("detect", cmd_detect, "print detected hardware as JSON")
    ex = command("export", cmd_export, "write a setup.sh that sets up a fresh machine without llamactl")
    _plan_options(ex)
    ex.add_argument("out_dir")
    _plan_options(command("tui", cmd_tui, "open the terminal interface (default)"), instances=False)
    ss = command("screenshot", cmd_screenshot, "save the terminal interface as SVG images")
    _plan_options(ss, instances=False)
    ss.add_argument("out_dir", nargs="?", default="./screenshots")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd is None:
        if not sys.stdout.isatty():
            build_parser().print_help()
            return 0
        return cmd_tui(args)
    try:
        return args.function(args)
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    except (RuntimeError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
