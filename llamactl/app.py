"""
llamactl TUI — Textual app tying together detection, install, and management.

Screens:
  - Dashboard: detected hardware + live GPU/model status (auto-refreshing)
  - Setup:     review the install plan, run dry-run, then real install
  - Models:    list configured models, load/unload, add, remove, health-check
  - Tuner:     run the --n-cpu-moe autotuner for a model

Kept deliberately dependency-light (Textual + our own modules). Every action
routes through the phase 1-3 logic that's already tested; the TUI is a shell.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import (
    Header, Footer, Static, Button, DataTable, Log, Input, Label, TabbedContent,
    TabPane, Select,
)
from textual import work, on

from . import detect as detect_mod
from . import config as cfg
from . import installer as inst
from . import manage


# ----------------------------------------------------------------------------
# Shared app state
# ----------------------------------------------------------------------------
class State:
    def __init__(self):
        self.detected: detect_mod.Detected | None = None
        self.plan = inst.InstallPlan()
        self.client = manage.SwapClient()
        self.pool = manage.ServerPool([])
        # try to load api key from env file if it exists
        self._load_key()

    def _load_key(self):
        p = Path(self.plan.env_file)
        if p.exists():
            try:
                for line in p.read_text().splitlines():
                    if line.startswith("LLAMA_SWAP_API_KEY="):
                        self.client.api_key = line.split("=", 1)[1].strip()
            except OSError:
                pass
        self.refresh_pool()

    def refresh_pool(self):
        self.pool = manage.ServerPool.from_specs(self.plan.instances, self.client.api_key)

    @property
    def manager(self) -> manage.SwapClient | manage.ServerPool:
        return self.pool if self.plan.mode == cfg.DeploymentMode.CONCURRENCY else self.client


STATE = State()


# ----------------------------------------------------------------------------
# Dashboard
# ----------------------------------------------------------------------------
class Dashboard(Static):
    def compose(self) -> ComposeResult:
        yield Static(id="hw")
        yield Static(id="gpu")
        yield Button("Refresh", id="refresh", variant="primary")

    def on_mount(self):
        self.refresh_hw()
        self.set_interval(5, self.refresh_gpu)
        self.refresh_gpu()

    def refresh_hw(self):
        if STATE.detected is None:
            STATE.detected = detect_mod.detect_all()
        d = STATE.detected
        g = d.gpu
        lines = ["[b]Hardware[/b]"]
        if d.gpus:
            for gpu in d.gpus:
                lines.append(
                    f"  GPU {gpu.index}: {gpu.name or '?'}  "
                    f"({gpu.vram_mb or '?'} MiB, sm_{gpu.cuda_arch or '?'})"
                )
        else:
            lines.append("  GPU: none detected")
        lines += [
            f"  Driver: {g.driver_version or '-'}   CUDA(driver): {g.cuda_umd_version or '-'}",
            f"  nvcc: {d.cuda.nvcc_version or 'not found'}  @ {d.cuda.nvcc_path or '-'}",
            f"  CPU: {d.system.cpu_model or '-'}  ({d.system.cpu_cores} cores)",
            f"  RAM: {d.system.ram_available_mb or '?'} / {d.system.ram_total_mb or '?'} MiB avail",
            f"  Build deps: gcc {d.build.gcc_version or '?'}, "
            f"cmake {'y' if d.build.cmake_present else 'n'}, "
            f"openssl-dev {'y' if d.build.openssl_dev else 'n/?'}",
        ] + [f"  WARNING: {warning}" for warning in g.warnings]
        self.query_one("#hw", Static).update("\n".join(lines))

    def refresh_gpu(self):
        stats = manage.gpu_stats()
        lines = ["[b]Live status[/b]"]
        if stats:
            for stat in stats:
                lines.append(
                    f"  GPU {stat.index}: {stat.used_mb}/{stat.total_mb} MiB, "
                    f"util {stat.utilization}%"
                )
        else:
            lines.append("  VRAM: n/a (no nvidia-smi)")
        if STATE.plan.mode == cfg.DeploymentMode.CONCURRENCY:
            STATE.refresh_pool()
            for instance, code in STATE.pool.health():
                lines.append(
                    f"  GPU {instance.gpu_index}: {instance.name} @ :{instance.port} "
                    f"health={'OK' if code == 200 else code or 'down'}"
                )
            if not STATE.pool.instances:
                lines.append("  concurrency pool: no instances assigned")
        else:
            models = STATE.client.list_models()
            lines.append(
                f"  llama-swap: {'reachable' if models else 'unreachable/empty'}"
                f"  ({len(models)} models)"
            )
        self.query_one("#gpu", Static).update("\n".join(lines))

    @on(Button.Pressed, "#refresh")
    def _refresh(self):
        self.refresh_hw()
        self.refresh_gpu()


# ----------------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------------
class SetupScreen(Static):
    def compose(self) -> ComposeResult:
        yield Label("Deployment mode (swap remains the default):")
        yield Select(
            [("Swap — one resident model", cfg.DeploymentMode.SWAP.value),
             ("Concurrency — one server per GPU", cfg.DeploymentMode.CONCURRENCY.value)],
            value=STATE.plan.mode.value, allow_blank=False, id="deploy-mode",
        )
        yield Label("Concurrency assignments (reassigning a GPU replaces its row):")
        yield DataTable(id="instance-table")
        with Horizontal():
            yield Input(placeholder="GPU", id="i-gpu")
            yield Input(placeholder="port (8081)", id="i-port")
            yield Input(placeholder="model name", id="i-name")
            yield Input(placeholder="/path/to/model.gguf", id="i-path")
            yield Button("Assign", id="i-add")
        yield Label("Dry-run touches nothing and prints the full plan.")
        with Horizontal(id="setup-btns"):
            yield Button("Dry-run", id="dry", variant="primary")
            yield Button("INSTALL (live)", id="live", variant="error")
        yield Log(id="setup-log", highlight=True)

    def on_mount(self):
        table = self.query_one("#instance-table", DataTable)
        table.add_columns("GPU", "model", "port", "path")
        self._refresh_instances()

    def _refresh_instances(self):
        table = self.query_one("#instance-table", DataTable)
        table.clear()
        for instance in sorted(STATE.plan.instances, key=lambda item: item.gpu_index):
            table.add_row(str(instance.gpu_index), instance.name, str(instance.port),
                          instance.model.path)

    @on(Select.Changed, "#deploy-mode")
    def _mode_changed(self, event: Select.Changed):
        if event.value is not Select.NULL:
            STATE.plan.mode = cfg.DeploymentMode(str(event.value))
            STATE.refresh_pool()

    @on(Button.Pressed, "#i-add")
    def _assign_instance(self):
        gpu_text = self.query_one("#i-gpu", Input).value.strip()
        path = self.query_one("#i-path", Input).value.strip()
        if not gpu_text.isdigit() or not path:
            self.query_one("#setup-log", Log).write_line("assignment needs a GPU index and model path")
            return
        gpu_index = int(gpu_text)
        port_text = self.query_one("#i-port", Input).value.strip()
        port = int(port_text) if port_text.isdigit() else 8081 + gpu_index
        name = self.query_one("#i-name", Input).value.strip() or manage.derive_model_name(Path(path).name)
        model = cfg.ModelSpec(name=name, path=path, mtype=cfg.guess_model_type(path))
        cfg.apply_concurrency_model_defaults(model)
        try:
            estimated = (Path(path).stat().st_size + 1024 * 1024 - 1) // (1024 * 1024)
        except OSError:
            estimated = None
        gpu_vram = None
        if STATE.detected:
            gpu_vram = next((gpu.vram_mb for gpu in STATE.detected.gpus
                             if gpu.index == gpu_index), None)
        instance = cfg.ConcurrencyInstance(
            name=name, model=model, gpu_index=gpu_index, port=port,
            estimated_model_mb=estimated, gpu_vram_mb=gpu_vram,
        )
        STATE.plan.instances = [item for item in STATE.plan.instances
                                if item.gpu_index != gpu_index]
        STATE.plan.instances.append(instance)
        STATE.plan.mode = cfg.DeploymentMode.CONCURRENCY
        self.query_one("#deploy-mode", Select).value = cfg.DeploymentMode.CONCURRENCY.value
        STATE.refresh_pool()
        self._refresh_instances()

    @on(Button.Pressed, "#dry")
    def _dry(self):
        self._run_install(dry_run=True)

    @on(Button.Pressed, "#live")
    def _live(self):
        self._run_install(dry_run=False)

    @work(thread=True)
    def _run_install(self, dry_run: bool):
        log = self.query_one("#setup-log", Log)
        self.app.call_from_thread(log.clear)
        def emit(msg: str):
            self.app.call_from_thread(log.write_line, msg)
        if STATE.detected is None:
            STATE.detected = detect_mod.detect_all()
        # sync plan from detection
        if STATE.detected.gpu.cuda_arch:
            STATE.plan.cuda_arch = STATE.detected.gpu.cuda_arch
        if STATE.detected.cuda.nvcc_path:
            STATE.plan.nvcc_path = STATE.detected.cuda.nvcc_path
        emit(f"{'DRY-RUN' if dry_run else 'LIVE INSTALL'} — {STATE.plan.mode.value} mode")
        results = inst.run_install(STATE.plan, det=STATE.detected,
                                   dry_run=dry_run, log=emit, stop_on_error=not dry_run)
        emit("\n===== SUMMARY =====")
        for r in results:
            status = "SKIP" if r.skipped else ("OK" if r.ok else "FAIL")
            emit(f"{r.name:18} [{status}] {r.message}")


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class ModelsScreen(Static):
    def compose(self) -> ComposeResult:
        yield Label("Configured models (from live llama-swap /v1/models)")
        yield DataTable(id="model-table")
        with Horizontal():
            yield Button("Refresh", id="m-refresh", variant="primary")
            yield Button("Health-check all", id="m-check")
            yield Button("startpool", id="m-start")
            yield Button("freegpu", id="m-free", variant="warning")
            yield Button("clearvram", id="m-clear", variant="warning")
        yield Label("Search Hugging Face for a model, then choose a GGUF file to download:")
        with Horizontal():
            yield Input(placeholder="Qwen3 4B, Gemma 3… or a direct GGUF URL", id="m-query")
            yield Button("Search HF", id="m-search", variant="success")
        yield Select([], prompt="Choose a GGUF result", id="m-result", disabled=True)
        yield Log(id="m-log", highlight=True)

    def on_mount(self):
        t = self.query_one("#model-table", DataTable)
        t.add_columns("model", "health")
        self.refresh_models()

    def refresh_models(self):
        t = self.query_one("#model-table", DataTable)
        t.clear()
        if STATE.plan.mode == cfg.DeploymentMode.CONCURRENCY:
            STATE.refresh_pool()
            for instance, code in STATE.pool.health():
                t.add_row(f"gpu{instance.gpu_index}: {instance.name} :{instance.port}",
                          "OK" if code == 200 else str(code or "down"))
        else:
            for m in STATE.client.list_models():
                t.add_row(m, "?")

    @on(Button.Pressed, "#m-refresh")
    def _r(self):
        self.refresh_models()

    @on(Button.Pressed, "#m-free")
    def _free(self):
        self.query_one("#m-log", Log).write_line(manage.freegpu(STATE.manager))

    @on(Button.Pressed, "#m-start")
    def _start(self):
        log = self.query_one("#m-log", Log)
        if STATE.plan.mode == cfg.DeploymentMode.CONCURRENCY:
            log.write_line(manage.startpool(STATE.pool))
        else:
            log.write_line("startpool is only used in concurrency mode")

    @on(Button.Pressed, "#m-clear")
    def _clear(self):
        self.query_one("#m-log", Log).write_line(manage.clearvram(STATE.manager))

    @on(Button.Pressed, "#m-check")
    def _check(self):
        self._do_check()

    @work(thread=True)
    def _do_check(self):
        log = self.query_one("#m-log", Log)
        self.app.call_from_thread(log.write_line, "health-checking all models…")
        for name, code in manage.modelcheck(STATE.manager):
            mark = "OK" if code == 200 else f"FAIL({code})"
            self.app.call_from_thread(log.write_line, f"  {name}: {mark}")

    @on(Button.Pressed, "#m-search")
    def _search(self):
        if self.query_one("#m-search", Button).disabled:
            return
        query = self.query_one("#m-query", Input).value.strip()
        if not query:
            return
        if manage.is_gguf_url(query):
            self._do_add(query)
            return
        self.query_one("#m-search", Button).disabled = True
        select = self.query_one("#m-result", Select)
        select.set_options([])
        select.disabled = True
        self._do_search(query)

    @on(Input.Submitted, "#m-query")
    def _submit_search(self):
        self._search()

    @work(thread=True)
    def _do_search(self, query: str):
        log = self.query_one("#m-log", Log)
        self.app.call_from_thread(log.write_line, f"searching Hugging Face for '{query}'…")
        try:
            results = manage.search_hf_gguf(query)
        except RuntimeError as error:
            self.app.call_from_thread(self._show_search_error, str(error))
            return
        self.app.call_from_thread(self._show_search_results, results)

    def _show_search_error(self, message: str):
        self.query_one("#m-search", Button).disabled = False
        self.query_one("#m-log", Log).write_line(f"search failed: {message}")

    def _show_search_results(self, results: list[manage.HFGGUFFile]):
        button = self.query_one("#m-search", Button)
        select = self.query_one("#m-result", Select)
        button.disabled = False
        select.set_options([(result.display_label, result.url) for result in results])
        select.disabled = not results
        log = self.query_one("#m-log", Log)
        if results:
            log.write_line(f"found {len(results)} GGUF options; choose one to download")
        else:
            log.write_line("no standalone public GGUF files found")

    @on(Select.Changed, "#m-result")
    def _select_result(self, event: Select.Changed):
        if event.value is Select.NULL:
            return
        self.query_one("#m-result", Select).disabled = True
        self._do_add(str(event.value))

    @work(thread=True)
    def _do_add(self, url: str):
        log = self.query_one("#m-log", Log)
        def emit(msg): self.app.call_from_thread(log.write_line, msg)
        filename = manage.gguf_filename_from_url(url)
        name = manage.derive_model_name(filename)
        emit(f"model name -> {name}")
        path = manage.download_gguf(url, STATE.plan.models_dir, log=emit,
                                    dry_run=False)
        if not path:
            emit("download failed"); return
        if not manage.verify_gguf_header(path):
            emit("WARNING: file does not start with GGUF magic — may be corrupt")
        if STATE.plan.mode == cfg.DeploymentMode.CONCURRENCY:
            emit(f"downloaded -> {path}; assign it to a GPU in Setup")
            return
        mtype = cfg.guess_model_type(filename)
        vram = STATE.detected.gpu.vram_mb if STATE.detected and STATE.detected.gpu.present else None
        spec = cfg.ModelSpec(name=name, path=path, mtype=mtype)
        cfg.apply_type_defaults(spec, vram)
        ok = manage.add_model_to_config(STATE.plan.config_path, spec,
                                        STATE.plan.server_bin, log=emit)
        if ok:
            emit("restart llama-swap to pick it up: systemctl restart llama-swap")
            self.app.call_from_thread(self.refresh_models)


# ----------------------------------------------------------------------------
# Tuner
# ----------------------------------------------------------------------------
class TunerScreen(Static):
    def compose(self) -> ComposeResult:
        yield Label("Auto-tune --n-cpu-moe for a MoE model (probes VRAM live). "
                    "Needs the model downloaded and a GPU.")
        with Horizontal():
            yield Input(placeholder="/mnt/data/models/…gguf", id="t-path")
            yield Input(placeholder="ctx (16384)", id="t-ctx")
            yield Input(placeholder="GPU (0)", id="t-gpu")
            yield Button("Tune", id="t-run", variant="primary")
        yield Log(id="t-log", highlight=True)

    @on(Button.Pressed, "#t-run")
    def _run(self):
        path = self.query_one("#t-path", Input).value.strip()
        ctx = self.query_one("#t-ctx", Input).value.strip()
        gpu = self.query_one("#t-gpu", Input).value.strip()
        if path:
            self._do_tune(path, int(ctx) if ctx.isdigit() else 16384,
                          int(gpu) if gpu.isdigit() else 0)

    @work(thread=True)
    def _do_tune(self, path: str, ctx: int, gpu_index: int):
        log = self.query_one("#t-log", Log)
        def emit(msg): self.app.call_from_thread(log.write_line, msg)
        vram = manage.gpu_mem_total_mb(gpu_index)
        res = manage.tune_moe(path, STATE.plan.server_bin, ctx=ctx,
                              vram_budget_mb=vram, log=emit, dry_run=False,
                              gpu_index=gpu_index)
        if res:
            emit(f"\nBEST: --n-cpu-moe {res.n_cpu_moe}  "
                 f"(vram_used={res.vram_used_mb}MiB)  {res.note}")
        else:
            emit("no fit found — model may be too large even fully offloaded")


# ----------------------------------------------------------------------------
# Main app
# ----------------------------------------------------------------------------
class LlamactlApp(App):
    TITLE = "llamactl"
    SUB_TITLE = "local llama-swap manager"
    CSS = """
    Screen { layout: vertical; }
    #hw, #gpu { padding: 1 2; border: round $primary; margin: 1 2; }
    #setup-log, #m-log, #t-log { height: 1fr; border: round $accent; margin: 1 2; }
    DataTable { height: auto; max-height: 15; margin: 1 2; }
    Horizontal { height: auto; }
    Button { margin: 1 1; }
    Input, Select { margin: 1 1; width: 1fr; }
    Label { margin: 1 2; }
    """
    BINDINGS = [("q", "quit", "Quit"), ("r", "refresh", "Refresh")]

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent(initial="tab-dash"):
            with TabPane("Dashboard", id="tab-dash"):
                yield Dashboard()
            with TabPane("Setup", id="tab-setup"):
                yield SetupScreen()
            with TabPane("Models", id="tab-models"):
                yield ModelsScreen()
            with TabPane("Tuner", id="tab-tuner"):
                yield TunerScreen()
        yield Footer()

    def action_refresh(self):
        try:
            self.query_one(Dashboard).refresh_gpu()
        except Exception:
            pass


async def screenshot_all(out_dir: str, mode: str = "swap") -> list[str]:
    """
    Render each tab to an SVG without needing a live terminal. Used by
    `llamactl screenshot`. Populates real detected hardware first.
    """
    from pathlib import Path
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    if STATE.detected is None:
        STATE.detected = detect_mod.detect_all()
    STATE.plan.mode = cfg.DeploymentMode(mode)
    written: list[str] = []
    app = LlamactlApp()
    async with app.run_test(size=(110, 34)) as pilot:
        await pilot.pause()
        for tab, label in [("tab-dash", "1-dashboard"), ("tab-setup", "2-setup"),
                           ("tab-models", "3-models"), ("tab-tuner", "4-tuner")]:
            app.query_one("TabbedContent").active = tab
            await pilot.pause()
            await pilot.pause()
            path = str(Path(out_dir) / f"{label}.svg")
            app.save_screenshot(path)
            written.append(path)
    return written


def main(mode: str = "swap"):
    STATE.plan.mode = cfg.DeploymentMode(mode)
    LlamactlApp().run()


if __name__ == "__main__":
    main()
