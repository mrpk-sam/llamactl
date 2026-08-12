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
from . import detect as detect_mod


def _default_plan():
    from . import installer as inst
    d = detect_mod.detect_all()
    plan = inst.InstallPlan()
    if d.gpu.cuda_arch:
        plan.cuda_arch = d.gpu.cuda_arch
    if d.cuda.nvcc_path:
        plan.nvcc_path = d.cuda.nvcc_path
    return plan, d


def main(argv=None):
    p = argparse.ArgumentParser(prog="llamactl", description="local llama-swap manager")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("tui", help="launch the TUI (default)")
    sub.add_parser("detect", help="print detected hardware")
    sub.add_parser("dry-run", help="print the install plan")
    ex = sub.add_parser("export", help="write reproducible setup bundle")
    ex.add_argument("out_dir")
    ss = sub.add_parser("screenshot", help="render each TUI tab to SVG (no live terminal needed)")
    ss.add_argument("out_dir", nargs="?", default="./screenshots")
    args = p.parse_args(argv)

    if args.cmd in (None, "tui"):
        from .app import main as tui_main
        return tui_main()
    if args.cmd == "detect":
        print(json.dumps(detect_mod.detect_all().to_dict(), indent=2))
        return
    if args.cmd == "dry-run":
        from . import installer as inst
        plan, d = _default_plan()
        inst.run_install(plan, det=d, dry_run=True, stop_on_error=False)
        return
    if args.cmd == "export":
        from . import export
        plan, _ = _default_plan()
        files = export.export_bundle(plan, args.out_dir)
        print("wrote:")
        for f in files:
            print(" ", f)
        return
    if args.cmd == "screenshot":
        import asyncio
        from .app import screenshot_all
        out = asyncio.run(screenshot_all(args.out_dir))
        print("wrote:")
        for f in out:
            print(" ", f)
        return


if __name__ == "__main__":
    sys.exit(main())
