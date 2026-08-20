"""
llamactl CLI — thin argparse front door.

  llamactl            -> launch TUI (default)
  llamactl tui        -> launch TUI
  llamactl detect     -> print detected hardware as JSON
  llamactl dry-run    -> print the install plan (touches nothing)
  llamactl export DIR -> write a reproducible setup bundle to DIR
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

from . import config as cfg
from . import detect as detect_mod


def _parse_instance(value: str) -> cfg.ConcurrencyInstance:
    try:
        gpu, port, name, path = value.split(":", 3)
        gpu_index, port_number = int(gpu), int(port)
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError("use GPU:PORT:NAME:PATH") from error
    model = cfg.ModelSpec(name=name, path=path, mtype=cfg.guess_model_type(path))
    cfg.apply_concurrency_model_defaults(model)
    try:
        estimated = (Path(path).stat().st_size + 1024 * 1024 - 1) // (1024 * 1024)
    except OSError:
        estimated = None
    return cfg.ConcurrencyInstance(
        name=name, model=model, gpu_index=gpu_index, port=port_number,
        estimated_model_mb=estimated,
    )


def _add_mode_args(parser, include_instances: bool = False):
    parser.add_argument("--mode", choices=[mode.value for mode in cfg.DeploymentMode],
                        default=cfg.DeploymentMode.SWAP.value)
    if include_instances:
        parser.add_argument(
            "--instance", action="append", type=_parse_instance, default=[],
            metavar="GPU:PORT:NAME:PATH",
            help="repeat once per pinned concurrency instance",
        )
        parser.add_argument(
            "--cuda-arches", default="", metavar="ARCH[,ARCH...]",
            help="override detected build architectures (for offline/mock export)",
        )


def _default_plan(mode: str = "swap", instances=None, cuda_arches: str = ""):
    from . import installer as inst
    d = detect_mod.detect_all()
    plan = inst.InstallPlan(mode=cfg.DeploymentMode(mode), instances=list(instances or []))
    requested_arches = [arch.strip() for arch in cuda_arches.split(",") if arch.strip()]
    if requested_arches:
        plan.cuda_arch = requested_arches[0]
        plan.cuda_arches = list(dict.fromkeys(requested_arches))
    if d.gpu.cuda_arch and not requested_arches:
        plan.cuda_arch = d.gpu.cuda_arch
    if plan.mode == cfg.DeploymentMode.CONCURRENCY and not requested_arches:
        plan.cuda_arches = list(dict.fromkeys(
            gpu.cuda_arch for gpu in d.gpus if gpu.cuda_arch
        ))
        vram_by_gpu = {gpu.index: gpu.vram_mb for gpu in d.gpus}
        for instance in plan.instances:
            instance.gpu_vram_mb = vram_by_gpu.get(instance.gpu_index)
    if d.cuda.nvcc_path:
        plan.nvcc_path = d.cuda.nvcc_path
    return plan, d


def main(argv=None):
    p = argparse.ArgumentParser(prog="llamactl", description="local llama-swap manager")
    sub = p.add_subparsers(dest="cmd")
    tui = sub.add_parser("tui", help="launch the TUI (default)")
    _add_mode_args(tui)
    detect_parser = sub.add_parser("detect", help="print detected hardware")
    _add_mode_args(detect_parser)
    dry = sub.add_parser("dry-run", help="print the install plan")
    _add_mode_args(dry, include_instances=True)
    ex = sub.add_parser("export", help="write reproducible setup bundle")
    _add_mode_args(ex, include_instances=True)
    ex.add_argument("out_dir")
    ss = sub.add_parser("screenshot", help="render each TUI tab to SVG (no live terminal needed)")
    _add_mode_args(ss)
    ss.add_argument("out_dir", nargs="?", default="./screenshots")
    args = p.parse_args(argv)

    if args.cmd in (None, "tui"):
        from .app import main as tui_main
        return tui_main(getattr(args, "mode", "swap"))
    if args.cmd == "detect":
        data = detect_mod.detect_all().to_dict()
        data["deployment_mode"] = args.mode
        print(json.dumps(data, indent=2))
        return
    if args.cmd == "dry-run":
        from . import installer as inst
        plan, d = _default_plan(args.mode, args.instance, args.cuda_arches)
        inst.run_install(plan, det=d, dry_run=True, stop_on_error=False)
        return
    if args.cmd == "export":
        from . import export
        plan, _ = _default_plan(args.mode, args.instance, args.cuda_arches)
        if plan.mode == cfg.DeploymentMode.CONCURRENCY and not plan.instances:
            p.error("concurrency export needs at least one --instance")
        files = export.export_bundle(plan, args.out_dir)
        print("wrote:")
        for f in files:
            print(" ", f)
        return
    if args.cmd == "screenshot":
        import asyncio
        from .app import screenshot_all
        out = asyncio.run(screenshot_all(args.out_dir, args.mode))
        print("wrote:")
        for f in out:
            print(" ", f)
        return


if __name__ == "__main__":
    sys.exit(main())
