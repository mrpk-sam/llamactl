"""
The terminal interface: Overview, Models, Setup and Chat, with one activity log below.

It calls the same functions as the command line. Anything slow runs in a worker
thread, one job at a time, and reports in the activity log.
"""
from __future__ import annotations

import os
import socket
import threading
import time
from dataclasses import replace
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widgets import (
    Button, Checkbox, DataTable, Footer, Input, Label, RichLog, Select, Static, TabbedContent, TabPane,
)

from . import __version__
from . import chat as chat_mod
from . import config as cfg
from . import detect as detect_mod
from . import installer as inst
from . import manage, ops, progress, state, swapconfig

THEME = Theme(
    name="llamactl", dark=True,
    background="#14171a", surface="#1b1f23", panel="#262c31", foreground="#d8dcdf",
    primary="#d9a05b", secondary="#8fa3b0", accent="#d9a05b",
    success="#7fb77e", warning="#e0b84c", error="#d9705f",
)
GOOD, WARN, BAD, DIM = "#7fb77e", "#e0b84c", "#d9705f", "#7d878e"


class State:
    """What this machine looks like, and how to talk to its llama-swap."""
    def __init__(self):
        self.detected = detect_mod.Detected()
        self.plan = inst.InstallPlan()          # how the machine runs now
        self.mode = self.plan.mode              # what is chosen in Setup, until it is installed
        self.instances: list[cfg.ConcurrencyInstance] = []

    def load(self, mode: str | None = None, keep_choices: bool = False):
        self.detected = detect_mod.detect_all()
        self.plan = inst.build_plan(self.detected, mode=cfg.DeploymentMode(mode) if mode else None)
        if not keep_choices:
            self.mode, self.instances = self.plan.mode, list(self.plan.instances)

    @property
    def concurrency(self) -> bool:
        return self.plan.mode == cfg.DeploymentMode.CONCURRENCY


STATE = State()


def gigabytes(mb: float | None) -> str:
    return "?" if mb is None else f"{mb / 1024:.1f}"


def bar(used: float | None, total: float | None, width: int = 24) -> Text:
    """A usage bar that turns yellow, then red, as it fills up."""
    share = min(1.0, (used or 0) / total) if total else 0.0
    color = BAD if share > 0.95 else WARN if share > 0.85 else GOOD
    filled = round(share * width)
    return Text("━" * filled, color) + Text("━" * (width - filled), "#3a4248")


# ----------------------------------------------------------------------------
# Dialogs
# ----------------------------------------------------------------------------
class Confirm(ModalScreen[bool]):
    """A yes/no question. Enter and Escape both mean no unless Yes is chosen."""
    BINDINGS = [Binding("escape", "dismiss(False)", "Cancel"), Binding("y", "dismiss(True)", "Yes"),
                Binding("n", "dismiss(False)", "No")]

    def __init__(self, question: str, yes: str = "Yes"):
        super().__init__()
        self.question, self.yes = question, yes

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(self.question, markup=False)
            with Horizontal(classes="buttons"):
                yield Button("Cancel (n)", id="no")
                yield Button(f"{self.yes} (y)", id="yes", variant="primary")

    def on_mount(self):
        self.query_one("#no", Button).focus()

    @on(Button.Pressed)
    def _answer(self, event: Button.Pressed):
        self.dismiss(event.button.id == "yes")


class Access(ModalScreen[None]):
    """The address and the API key. Only ever on screen: never in the activity log."""
    BINDINGS = [Binding("escape,k,q", "dismiss(None)", "Close"), Binding("c", "copy", "Copy the key")]

    def __init__(self, key: str):
        super().__init__()
        self.key = key

    def compose(self) -> ComposeResult:
        address = ops.network_address(STATE.plan)
        local = address.startswith("http://127.")
        with Vertical(classes="dialog"):
            yield Label("Connect to this machine", classes="title")
            yield Static(Text.assemble(("Address  ", DIM), f"{address}/v1", ("\nWeb page ", DIM), f"{address}/ui/",
                                       ("\nAPI key  ", DIM), (self.key or (f"not found in {STATE.plan.env_file}" if STATE.plan.use_api_key
                                                     else "none needed"), "bold")), id="access")
            yield Static(Text(("Only programs on this machine can use it. " if local else "")
                              + ("The web page takes any username, with the key as the password." if self.key else ""), DIM))
            with Horizontal(classes="buttons"):
                if self.key:
                    yield Button("Copy the key (c)", id="copy")
                yield Button("Close", id="close", variant="primary")

    def on_mount(self):
        self.query_one("#close").focus()

    @on(Button.Pressed, "#copy")
    def action_copy(self):
        if self.key:
            self.app.copy_to_clipboard(self.key)
            self.notify("Sent to your clipboard. If pasting doesn't work, your terminal doesn't allow it: "
                        "select the key with the mouse, holding Shift.")

    @on(Button.Pressed, "#close")
    def _close(self):
        self.dismiss(None)


class AddModel(ModalScreen[dict | None]):
    """Find a model, choose its settings. Returns them; the app does the work."""
    BINDINGS = [Binding("escape", "dismiss(None)", "Cancel")]

    def __init__(self, gpu: detect_mod.GPUDevice | None = None):
        super().__init__()
        self.gpu = gpu                  # for this GPU only; None: the dialog asks
        self.detected = STATE.detected if gpu is None else \
            replace(STATE.detected, gpu=replace(STATE.detected.gpu, devices=[gpu]))
        self.results: list[manage.HFGGUFFile] = []
        self.source: str | None = None

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog wide"):
            yield Label("Add a model" + (f" for GPU {self.gpu.index}" if self.gpu else ""), classes="title")
            yield Input(placeholder="Search Hugging Face, or paste a link or /path/to/model.gguf", id="query")
            yield DataTable(id="results", cursor_type="row", zebra_stripes=True)
            yield Static("Type a name such as Qwen3 4B and press Enter.", id="hint")
            with Horizontal(id="options"):
                yield Input(placeholder="name", id="name")
                yield Input(str(cfg.DEFAULT_CTX), placeholder="context", id="ctx", type="integer")
                if len(self.detected.gpus) > 1:
                    yield Select([("All GPUs", -1)] + [(f"GPU {g.index}", g.index) for g in STATE.detected.gpus],
                                 value=-1, allow_blank=False, id="gpu")
                yield Tick("Speculative", id="spec", tooltip="Faster for code and edits; same answers")
            with Horizontal(classes="buttons"):
                yield Button("Cancel", id="cancel")
                yield Button("Add", id="add", variant="primary", disabled=True)

    def on_mount(self):
        self.query_one("#results", DataTable).add_columns("Repository", "Type", "Size", "Runs on")

    def _hint(self, text: str):
        self.query_one("#hint", Static).update(Text(text))

    def _choose(self, source: str, filename: str, note: str = ""):
        self.source = source
        self.query_one("#name", Input).value = manage.derive_model_name(filename)
        self.query_one("#add", Button).disabled = False
        self._hint(f"{filename}{note}")

    @on(Input.Submitted, "#query")
    def _search(self, event: Input.Submitted):
        query = event.value.strip()
        if Path(query).is_file():
            self._choose(query, Path(query).name)
            self.query_one("#name", Input).focus()
        elif manage.is_gguf_url(query):
            self._choose(query.replace("/blob/", "/resolve/"), manage.gguf_filename_from_url(query))
            self.query_one("#name", Input).focus()
        elif query.startswith("/"):
            self._hint("There is no such file.")
        elif query:
            self._hint("Searching…")
            self._find(query)

    @work(thread=True, exclusive=True)
    def _find(self, query: str):
        try:
            found = manage.search_hf_gguf(query, limit=60)
        except RuntimeError as error:
            self.app.call_from_thread(self._hint, str(error))
            return
        self.app.call_from_thread(self._show, found)

    def _show(self, found: list[manage.HFGGUFFile]):
        self.results = found
        table = self.query_one("#results", DataTable)
        table.clear()
        for item in found:
            fit = ops.fit_note(item.size_bytes, self.detected)
            table.add_row(item.repo_id[:44], item.quantization, manage.format_file_size(item.size_bytes),
                          Text(fit, {"GPU": GOOD, "GPU + RAM": WARN}.get(fit, BAD)))
        self._hint(f"{len(found)} results. Choose one with the arrow keys and Enter." if found else "Nothing found.")
        if found:
            table.focus()

    @on(DataTable.RowSelected, "#results")
    def _picked(self, event: DataTable.RowSelected):
        item = self.results[event.cursor_row]
        self._choose(item.url, item.filename, f", {manage.format_file_size(item.size_bytes)}")
        self.query_one("#add", Button).focus()

    @on(Button.Pressed, "#cancel")
    def _cancel(self):
        self.dismiss(None)

    @on(Button.Pressed, "#add")
    def _add(self):
        gpu = self.query_one("#gpu", Select).value if self.query("#gpu") else -1
        ctx = self.query_one("#ctx", Input).value
        self.dismiss({"source": self.source, "name": self.query_one("#name", Input).value.strip(),
                      "ctx": int(ctx) if ctx.isdigit() and int(ctx) > 0 else cfg.DEFAULT_CTX,
                      "gpu": None if gpu == -1 else gpu, "speculative": self.query_one("#spec", Checkbox).value})


class Tick(Checkbox):
    """A checkbox that is empty when it is off; the standard one shows a dim X."""
    @property
    def BUTTON_INNER(self) -> str:          # noqa: N802  (Textual's name)
        return "✓" if self.value else " "


class EditModel(ModalScreen[dict | None]):
    """Change a model's settings. Returns only what was changed."""
    BINDINGS = [Binding("escape", "dismiss(None)", "Cancel")]

    def __init__(self, row: ops.ModelRow):
        super().__init__()
        self.row, self.loops = row, ops.loop_range(row)

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(self.row.name, classes="title", markup=False)
            yield Label("Context length, in tokens")
            yield Input(self.row.ctx, placeholder="e.g. 32768", id="new-ctx", type="integer")
            yield Static(id="cost")
            if self.loops:
                now, most = self.loops
                yield Label("Loops: more gives better answers, more slowly")
                yield Select([(f"{n}" + (" (recommended)" if n == cfg.DEFAULT_LOOPS else ""), n)
                              for n in range(1, most + 1)], value=now, allow_blank=False, id="loops")
            yield Tick("Thinking", self.row.thinking, id="thinking",
                           tooltip="Off: quicker replies. On: better at hard questions")
            yield Tick("Keep loaded", self.row.keep, id="keep",
                           tooltip="Loads when the machine starts and stays loaded until another model needs the GPU")
            yield Static(Text("Loads at startup and never unloads for being idle. Another model can still "
                              "take its place until you use this one again.", DIM), id="keep-note")
            yield Tick("Helper model", self.row.helper, id="helper", disabled=not self.row.helper,
                           tooltip="A small model that guesses ahead; the answers stay as good")
            yield Static(id="helper-note")
            with Horizontal(classes="buttons"):
                yield Button("Cancel", id="cancel")
                yield Button("Save", id="save", variant="primary")

    def on_mount(self):
        self.query_one("#thinking").display = ops.can_think(self.row)
        if self.row.helper:
            self._note("In use. Untick to turn it off.")
        else:
            self._note("Looking for a helper model…")
            self._look()

    def _note(self, text: str):
        self.query_one("#helper-note", Static).update(Text(text, DIM))

    @work(thread=True, exit_on_error=False)
    def _look(self):
        try:
            helper = ops.find_helper(self.row)
            text = (f"Faster answers ({helper.label}). It is tested here first, which takes a few minutes, "
                    "and kept only if it helps.") if helper else "Nobody has published a helper for this model."
        except RuntimeError as error:
            helper, text = None, str(error)
        if self.is_attached and self.app.is_running:
            self.app.call_from_thread(self._found, bool(helper), text)

    def _found(self, helper: bool, text: str):
        if self.is_attached:
            self.query_one("#helper", Checkbox).disabled = not helper
            self._note(text)

    def _value(self) -> int:
        text = self.query_one("#new-ctx", Input).value
        return int(text) if text.isdigit() else 0

    def _loops(self) -> int | None:
        return self.query_one("#loops", Select).value if self.loops else None

    @on(Select.Changed, "#loops")
    @on(Input.Changed, "#new-ctx")
    def _changed(self):
        text = self.query_one("#new-ctx", Input).value
        fine, note = (True, "") if not text and not self.row.ctx else \
            ops.context_note(self.row, self._value(), STATE.detected, self._loops())
        self.query_one("#cost", Static).update(Text(note, "" if fine else BAD))
        self.query_one("#save", Button).disabled = not fine

    @on(Input.Submitted, "#new-ctx")
    @on(Button.Pressed, "#save")
    def _save(self):
        if self.query_one("#save", Button).disabled:
            return
        new = {"ctx": self._value() or None, "loops": self._loops(), "thinking": self.query_one("#thinking", Checkbox).value,
               "helper": self.query_one("#helper", Checkbox).value, "keep": self.query_one("#keep", Checkbox).value}
        old = {"ctx": int(self.row.ctx) if self.row.ctx.isdigit() else None,
               "loops": self.loops[0] if self.loops else None, "thinking": self.row.thinking,
               "helper": self.row.helper, "keep": self.row.keep}
        self.dismiss({key: value for key, value in new.items() if value != old[key]})

    @on(Button.Pressed, "#cancel")
    def _cancel(self):
        self.dismiss(None)


# ----------------------------------------------------------------------------
# Overview
# ----------------------------------------------------------------------------
class Overview(VerticalScroll):
    BINDINGS = [Binding("k", "app.access", "Address and API key")]

    def compose(self) -> ComposeResult:
        yield Static(id="gpus", classes="card")
        yield Static(id="service", classes="card")
        yield Static(id="checks", classes="card")

    def on_mount(self):
        for name, title in (("gpus", "Machine"), ("service", "Models"), ("checks", "Health")):
            self.query_one(f"#{name}").border_title = title


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class ModelTable(DataTable):
    BINDINGS = [Binding("enter", "select_cursor", "Load")]


class Models(Vertical):
    BINDINGS = [
        Binding("a", "app.add_model", "Add"),
        Binding("e", "app.edit_model", "Edit"),
        Binding("t", "app.tune_model", "Tune"),
        Binding("d,delete", "app.remove_model", "Remove"),
        Binding("c", "app.check_models", "Check"),
        Binding("u", "app.free_gpus", "Unload"),
    ]

    def compose(self) -> ComposeResult:
        yield ModelTable(id="models", cursor_type="row", zebra_stripes=True)
        yield Static(id="empty")

    def on_mount(self):
        self.query_one("#models", DataTable).add_columns("", "Model", "Size", "Context", "In RAM", "GPU")

    @on(DataTable.RowSelected, "#models")
    def _enter(self):
        self.app.action_load_model()

    def selected(self) -> str | None:
        table = self.query_one("#models", DataTable)
        return str(table.get_row_at(table.cursor_row)[1]) if table.is_valid_row_index(table.cursor_row) else None

    def show(self, rows: list[ops.ModelRow], states: dict[str, str]):
        table = self.query_one("#models", DataTable)
        keep, scroll = table.cursor_row, table.scroll_y
        table.clear()
        for row in rows:
            status = states.get(row.name, "")
            mark = Text("●", GOOD) if status == "ready" else Text("◌", WARN) if status else Text(" ")
            table.add_row(mark, row.name, manage.format_file_size(row.size_bytes) if row.size_bytes else Text("–", DIM),
                          row.ctx or Text("–", DIM), row.n_cpu_moe or Text("–", DIM), row.gpu or Text("all", DIM))
        table.move_cursor(row=min(keep, max(0, len(rows) - 1)), animate=False)
        table.scroll_to(y=scroll, animate=False)
        self.query_one("#empty", Static).update("" if rows else "No models yet. Press a to add one.")


# ----------------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------------
class Setup(VerticalScroll):
    BINDINGS = [Binding("p", "app.plan", "Show plan"), Binding("i", "app.install", "Install"),
                Binding("z", "app.undo", "Undo last change")]
    NOTHING, ADD = -1, -2               # beside the positions in the list of models

    def __init__(self):
        super().__init__()
        self.choices: dict[int, list[ops.ModelRow]] = {}
        self.current: dict[int, int] = {}

    def compose(self) -> ComposeResult:
        yield Static(id="about", classes="card")
        with Horizontal(classes="buttons"):
            yield Button("Show plan (p)", id="plan")
            yield Button("Install (i)", id="install", variant="primary")
            yield Button("Undo last change (z)", id="undo")
        yield Select([("Load models on demand with llama-swap", "swap"),
                      ("Keep one model loaded on each GPU", "concurrency")],
                     value=STATE.mode.value, allow_blank=False, id="mode")
        with Vertical(id="instances"):
            for gpu in STATE.detected.gpus:
                name = (gpu.name or "").replace("NVIDIA ", "").replace("GeForce ", "")
                yield Label(f"GPU {gpu.index}  {name}  {gigabytes(gpu.vram_mb)} GB", markup=False)
                yield Select([("Nothing", self.NOTHING)], value=self.NOTHING, allow_blank=False,
                             id=f"keep-{gpu.index}", classes="keep")
                yield Static(id=f"keep-note-{gpu.index}", classes="keep-note")

    def on_mount(self):
        self.query_one("#about").border_title = "This machine"
        self.refresh_instances()

    def refresh_instances(self):
        """Fill each GPU's list with the models on this machine, and select its current one."""
        self.query_one("#mode", Select).value = STATE.mode.value
        shown = STATE.mode == cfg.DeploymentMode.CONCURRENCY
        self.query_one("#instances").display = shown
        if not shown:
            return
        rows = ops.available_models(STATE.plan)
        chosen = {item.gpu_index: item for item in STATE.instances}
        for gpu in STATE.detected.gpus:
            if not self.query(f"#keep-{gpu.index}"):
                continue
            alone = replace(STATE.detected, gpu=replace(STATE.detected.gpu, devices=[gpu]))
            choices, item, value = list(rows), chosen.get(gpu.index), self.NOTHING
            if item:
                same = [i for i, r in enumerate(rows) if r.path == item.model.path and (
                        not r.configured or (r.ctx or str(item.model.ctx), r.flags) ==
                        (str(item.model.ctx), item.model.extra_flags))]
                value = next((i for i in same if item.name.startswith(rows[i].name)), same[0] if same else len(rows))
                if not same:                    # its file or settings are not among the others
                    choices.append(ops.ModelRow(item.name, (item.estimated_model_mb or 0) * 1024 ** 2 or None,
                                                str(item.model.ctx), path=item.model.path, flags=item.model.extra_flags))
            options = [("Nothing", self.NOTHING)]
            for i, row in enumerate(choices):
                fit = {"GPU": "fits", "GPU + RAM": "partly in RAM, slower"}.get(
                    ops.fit_note(row.size_bytes, alone), ops.fit_note(row.size_bytes, alone))
                label = row.name if row.configured else os.path.relpath(row.path, STATE.plan.models_dir)
                size = manage.format_file_size(row.size_bytes) if row.size_bytes else ""
                options.append((Text("  ".join(t for t in (label, size, fit) if t)), i))
            self.choices[gpu.index], self.current[gpu.index] = choices, value
            select = self.query_one(f"#keep-{gpu.index}", Select)
            with self.prevent(Select.Changed):
                select.set_options([*options, ("Add another model…", self.ADD)])
                select.value = value
            fits, note = ops.instance_note(item) if item else (True, "")
            self.query_one(f"#keep-note-{gpu.index}", Static).update(Text(note, DIM if fits else WARN))

    @on(Select.Changed, "#mode")
    def _mode(self, event: Select.Changed):
        if event.value != STATE.mode.value:
            STATE.mode = cfg.DeploymentMode(str(event.value))
            self.refresh_instances()

    @on(Select.Changed, ".keep")
    def _keep(self, event: Select.Changed):
        gpu, value = int((event.select.id or "").removeprefix("keep-")), event.value
        if value == self.current.get(gpu) or value != event.select.value:
            return
        if value == self.ADD:
            event.select.value = self.current[gpu]          # until there is a model to show
            self.app.action_add_model_for(gpu)
        else:
            self.keep(gpu, None if value == self.NOTHING else self.choices[gpu][value])

    def keep(self, gpu: int, row: ops.ModelRow | None):
        STATE.instances = ops.keep_loaded(STATE.instances, STATE.detected, gpu, row)
        self.refresh_instances()

    @on(Button.Pressed)
    def _button(self, event: Button.Pressed):
        action = {"plan": self.app.action_plan, "install": self.app.action_install, "undo": self.app.action_undo}
        if event.button.id in action:
            action[event.button.id]()


# ----------------------------------------------------------------------------
# Chat
# ----------------------------------------------------------------------------
class Chat(Vertical):
    """Talk to a model and see how fast it is."""
    BINDINGS = [Binding("escape", "stop", "Stop / leave"), Binding("ctrl+n", "new", "New chat")]
    # These need the GPU for themselves.
    CONFLICTS = ("tuning", "testing", "installing", "unloading", "undoing", "checking models")

    def __init__(self):
        super().__init__()
        self.messages: list[dict] = []
        self.stream: chat_mod.ChatStream | None = None
        self.names: list[str] = []

    def compose(self) -> ComposeResult:
        yield Select([], prompt="No models yet: add one on the Models tab", id="chat-model")
        with VerticalScroll(id="talk", can_focus=False):
            yield Static(Text("Ask something. The speed is shown under each answer.", DIM), id="intro")
        yield Input(placeholder="Message, Enter to send", id="say")

    def on_mount(self):
        self.set_interval(0.5, self._waiting)

    def on_unmount(self):
        if self.stream:
            self.stream.cancel()

    def show(self, rows: list[ops.ModelRow], states: dict[str, str]):
        names = [row.name for row in rows if row.server]
        if names == self.names:
            return
        self.names = names
        select = self.query_one("#chat-model", Select)
        chosen = select.value
        select.set_options([(name, name) for name in names])
        if names:
            loaded = next((n for n in names if states.get(n) == "ready"), names[0])
            select.value = chosen if chosen in names else loaded

    @property
    def model(self) -> str | None:
        value = self.query_one("#chat-model", Select).value
        return value if value in self.names else None

    @on(Input.Submitted, "#say")
    def _send(self, event: Input.Submitted):
        text, model, app = event.value.strip(), self.model, self.app
        if not text:
            return
        if not model:
            self.notify("Add a model first: Esc, then 2, then a.", severity="warning")
        elif self.stream:
            self.notify("Still answering. Esc stops it.", severity="warning")
        elif app.job and app.job.startswith(self.CONFLICTS):
            self.notify(f"Busy: {app.job}. Try again when it has finished.", severity="warning")
        else:
            others = [n for n in ops.loaded_models(STATE.plan) if n != model] if not STATE.concurrency else []
            if others:
                app.push_screen(Confirm(f"Load {model}? This may unload {', '.join(others)}.", "Load"),
                                lambda yes: self._ask(model, text) if yes else None)
            else:
                self._ask(model, text)

    def _ask(self, model: str, text: str):
        client = ops.client_for(STATE.plan)
        if isinstance(client, manage.ServerPool):
            client = next(i.client for i in client.instances if i.name == model)
        self.query_one("#say", Input).value = ""
        self.query_one("#intro").display = False
        self.messages.append({"role": "user", "content": text})
        self.stream = stream = chat_mod.ChatStream(client, model, list(self.messages))
        self.began = time.monotonic()
        self.answer, self.speed = Static(classes="answer"), Static(classes="speed")
        talk = self.query_one("#talk")
        talk.mount(Static(Text(text), classes="question"), self.answer, self.speed)
        talk.scroll_end(animate=False)
        self._waiting()
        self._receive(stream, next((r.ctx for r in self.app.rows if r.name == model), ""), self.answer, self.speed)

    def _waiting(self):
        if self.stream and self.stream.stats.first is None:
            state = self.app.states.get(self.stream.model)
            doing = "reading your message" if state == "ready" else f"loading {self.stream.model}"
            self.speed.update(Text(f"{doing}… {time.monotonic() - self.began:.0f} s", WARN))

    @work(thread=True, group="chat", exit_on_error=False)
    def _receive(self, stream: chat_mod.ChatStream, ctx: str, answer: Static, speed: Static):
        parts, shown, problem = {"thinking": "", "answer": ""}, 0.0, ""

        def show(final: bool = False):
            if self.app.is_running:
                self.app.call_from_thread(self._show_answer, stream, ctx, answer, speed, dict(parts), final, problem)
        try:
            for kind, text in stream:
                parts[kind] += text
                if time.monotonic() - shown > 0.1:
                    shown = time.monotonic()
                    show()
        except chat_mod.ChatError as error:
            problem = str(error)
            if problem.startswith("HTTP 5") and not STATE.concurrency:
                problem += f". Its log: sudo journalctl -u {STATE.plan.swap_unit} -n 40"
        show(final=True)

    def _show_answer(self, stream, ctx, answer: Static, speed: Static, parts: dict, final: bool, problem: str):
        if answer.is_attached:
            talk = self.query_one("#talk")
            follow = talk.scroll_y >= talk.max_scroll_y - 2
            thinking = parts["thinking"].strip()
            answer.update(Text.assemble((thinking + ("\n\n" if parts["answer"] else ""), f"italic {DIM}") if thinking else "",
                                        parts["answer"].lstrip()))
            line = Text(stream.stats.line(ctx), DIM if final else GOOD) if stream.stats.first is not None else Text()
            if final and stream.cancelled:
                line += Text("  stopped", WARN)
            if problem:
                line += Text(("  " if line else "") + problem, BAD)
            speed.update(line)
            if follow:
                talk.scroll_end(animate=False)
        if final and stream is self.stream:
            self.stream = None
            if parts["answer"].strip():
                self.messages.append({"role": "assistant", "content": parts["answer"]})
            elif self.messages:
                question = self.messages.pop()["content"]       # nothing came back: let it be sent again
                box = self.query_one("#say", Input)
                box.value = box.value or question

    def action_stop(self):
        if self.stream:
            self.stream.cancel()
        else:
            self.screen.query_one("Tabs").focus()

    def action_new(self):
        if self.stream:
            self.stream.cancel()
            self.stream = None
        self.messages = []
        self.query("#talk .question, #talk .answer, #talk .speed").remove()
        self.query_one("#intro").display = True
        self.query_one("#say", Input).focus()


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
class LlamactlApp(App):
    TITLE = "llamactl"
    CSS = """
    #bar { height: 1; background: $panel; padding: 0 1; }
    TabbedContent { height: 1fr; }
    TabPane { padding: 0 1; }
    .card { height: auto; border: round $panel; border-title-color: $primary; padding: 0 1; }
    Models, #models { height: 1fr; }
    #models, #results { background: $background; }
    #empty { height: auto; color: $text-muted; padding: 0 1; }
    #progress { height: 2; display: none; background: $surface; padding: 0 1; }
    #progress.on { display: block; }
    #log { height: 7; border-top: solid $panel; background: $surface; padding: 0 1; border-title-color: $primary; }
    #log.big { height: 65%; }
    #log.hidden { display: none; }
    Chat, #talk { height: 1fr; }
    #talk { padding: 0 1; }
    .question { color: $primary; margin-top: 1; }
    #mode { margin-top: 1; }
    #instances { height: auto; }
    #instances Label { margin-top: 1; }
    .keep-note { height: auto; padding: 0 1; }
    .buttons { height: auto; }
    .buttons Button { margin-right: 1; }
    ModalScreen { align: center middle; background: $background 60%; }
    .dialog { width: 72; max-width: 95%; height: auto; max-height: 95%; border: round $primary;
              background: $surface; padding: 0 2; }
    .dialog.wide { width: 100; }
    .dialog .buttons { margin-top: 1; align-horizontal: right; }
    .title { text-style: bold; color: $primary; }
    #results { height: 1fr; min-height: 5; max-height: 16; }
    #cost { height: auto; min-height: 1; color: $text-muted; }
    #helper-note { height: auto; min-height: 2; padding: 0 1; }
    #keep-note { height: auto; padding: 0 1; }
    EditModel Checkbox { border: none; padding: 0; height: 1; }
    #hint { color: $text-muted; height: auto; }
    #options { height: auto; }
    #options Input { width: 1fr; }
    #options #ctx { width: 14; }
    #options #gpu { width: 18; }
    """
    BINDINGS = [
        Binding("1", "tab('overview')", "Overview", show=False),
        Binding("2", "tab('models-tab')", "Models", show=False),
        Binding("3", "tab('setup')", "Setup", show=False),
        Binding("4", "tab('chat')", "Chat", show=False),
        Binding("l", "big_log", "Log"), Binding("r", "refresh", "Refresh", show=False), Binding("q", "quit", "Quit"),
    ]
    ENABLE_COMMAND_PALETTE = False

    def __init__(self):
        super().__init__()
        self.job: str | None = None
        self.percent = self.address = ""
        self.rows: list[ops.ModelRow] = []
        self.states: dict[str, str] = {}

    def compose(self) -> ComposeResult:
        yield Static(id="bar")
        with TabbedContent(initial="overview"):
            with TabPane("1 Overview", id="overview"):
                yield Overview()
            with TabPane("2 Models", id="models-tab"):
                yield Models()
            with TabPane("3 Setup", id="setup"):
                yield Setup()
            with TabPane("4 Chat", id="chat"):
                yield Chat()
        yield Static(id="progress")
        yield RichLog(id="log", wrap=True, min_width=20, max_lines=5000)
        yield Footer()

    def on_mount(self):
        self.register_theme(THEME)
        self.theme = "llamactl"
        self.query_one("#log").border_title = "Activity"
        self.log_line("Ready. Keys are listed at the bottom; l enlarges this log.")
        self.show_machine()
        self.poll()
        self.set_interval(3, self.poll)

    # ---- log and jobs
    def log_line(self, message: str):
        style = (BAD if any(w in message for w in ("[FAILED]", "[PROBLEM]", "failed:", "FAILED")) else
                 WARN if "WARNING" in message else DIM if message.startswith(("[DRY]", "$ ", "  …")) else "")
        self.query_one("#log", RichLog).write(Text(message, style))

    def start(self, name: str, work_to_do) -> None:
        """Run one job in the background; work_to_do gets a function that writes to the log."""
        if self.job:
            self.notify(f"Still busy: {self.job}", severity="warning")
            return
        self.job = name
        self.update_bar()
        self._run_job(name, work_to_do)

    @work(thread=True, group="job", exit_on_error=False)
    def _run_job(self, name: str, work_to_do):
        def emit(message: str):
            self.call_from_thread(self.log_line, str(message))
        try:
            work_to_do(emit)
        except (OSError, ValueError, RuntimeError) as error:
            emit(f"{name} failed: {error}")
        finally:
            self.job = None
            if self.is_running:
                self.call_from_thread(self.poll)

    def report(self, p: progress.Progress | None) -> None:
        """Show download progress; called from a job's thread."""
        if self.is_running:
            self.call_from_thread(self._show_progress, p)

    def _show_progress(self, p: progress.Progress | None) -> None:
        if not self.query("#progress"):
            return                      # the app is closing
        line = self.query_one("#progress", Static)
        line.set_class(p is not None, "on")
        if p:
            width = self.size.width - 2
            numbers = progress.layout(p, width)[3]
            label = p.label[:max(0, width - len(numbers) - 2)]
            filled = int((p.share or 0) * width)
            line.update(Text.assemble((label, "bold"), " " * max(2, width - len(label) - len(numbers)), numbers, "\n",
                                      ("━" * filled, THEME.primary), ("━" * (width - filled), "#3a4248"),
                                      no_wrap=True))
        percent = f" {int(p.share * 100)}%" if p and p.share is not None else ""
        if percent != self.percent:
            self.percent = percent
            self.update_bar()

    def ask(self, question: str, yes: str = "Yes") -> bool:
        """Ask from inside a job and wait for the answer."""
        done, answer = threading.Event(), [False]

        def answered(value: bool | None):
            answer[0] = bool(value)
            done.set()
        self.call_from_thread(self.push_screen, Confirm(question, yes), answered)
        done.wait()
        return answer[0]

    def root(self) -> bool:
        if os.geteuid() == 0:
            return True
        self.notify("Start llamactl with sudo to change things.", severity="error")
        return False

    # ---- live information
    def update_bar(self, code: int | None = None, count: int = 0):
        if code is not None:
            self._bar = (code, count)
        code, count = getattr(self, "_bar", (0, 0))
        if STATE.concurrency:
            service = Text(f"{len(STATE.plan.instances)} GPU instance(s)")
        elif code == 200:
            service = Text("● ", GOOD) + Text(f"llama-swap, {count} models")
        elif code in (401, 403):
            service = Text("● ", WARN) + Text("llama-swap, key needed (use sudo)")
        else:
            service = Text("○ ", BAD) + Text("llama-swap not running")
        text = Text.assemble(("llamactl ", f"bold {THEME.primary}"), (f"{__version__}  ", DIM),
                             f"{socket.gethostname()}  ", service)
        if self.job:
            text += Text(f"   working:{self.percent} {self.job}", WARN)
        self.query_one("#bar", Static).update(text)

    @work(thread=True, exclusive=True, group="poll")
    def poll(self):
        gpus = manage.gpu_stats()
        memory = detect_mod.detect_system()
        client = ops.client_for(STATE.plan)
        if isinstance(client, manage.ServerPool):
            code, names = 200, []
            states = {i.name: {200: "ready", 503: "loading"}.get(c, "") for i, c in client.health()}
        else:
            code, names = client.models_status()
            states = {str(m.get("model")): str(m.get("state")) for m in client.running() or []} if code == 200 else {}
        try:
            rows = ops.model_rows(STATE.plan)
        except (OSError, ValueError):
            rows = [ops.ModelRow(name, server=False) for name in names]
        if self.is_running:
            self.call_from_thread(self._show_live, gpus, memory, code, rows, states)

    def _show_live(self, gpus, memory, code, rows, states):
        if not self.query("#bar"):
            return                      # the app is closing
        names = {g.index: (g.name or "GPU").replace("NVIDIA ", "").replace("GeForce ", "") for g in STATE.detected.gpus}
        lines = []
        for gpu in gpus:
            lines.append(Text(f"GPU {gpu.index}  {names.get(gpu.index, ''):<14.14}  ") + bar(gpu.used_mb, gpu.total_mb)
                         + Text(f"  {gigabytes(gpu.used_mb)} / {gigabytes(gpu.total_mb)} GB")
                         + Text(f"  {gpu.utilization if gpu.utilization is not None else '?'}% busy", DIM))
        if not gpus:
            lines.append(Text("No NVIDIA GPU found", BAD))
        used = (memory.ram_total_mb or 0) - (memory.ram_available_mb or 0)
        lines.append(Text(f"{'RAM':<22} ") + bar(used, memory.ram_total_mb)
                     + Text(f"  {gigabytes(used)} / {gigabytes(memory.ram_total_mb)} GB"))
        self.query_one("#gpus", Static).update(Text("\n").join(lines))

        self.rows, self.states = rows, states
        active = [(name, status) for name, status in states.items() if status]
        text = Text.assemble(("Loaded      ", DIM))
        if active:
            for i, (name, status) in enumerate(active):
                text += Text(", " if i else "") + Text(name, f"bold {GOOD if status == 'ready' else WARN}")
                text += Text("" if status == "ready" else f" ({status})", DIM)
        else:
            text += Text("nothing; models load when they are asked for" if not STATE.concurrency else "nothing")
        text += Text.assemble(("\nConfigured  ", DIM), f"{len(rows)} models")
        if not STATE.concurrency:
            text += Text.assemble(("\nAddress     ", DIM), f"{self.address}/v1")
        self.query_one("#service", Static).update(text)
        self.query_one(Models).show(rows, states)
        self.query_one(Chat).show(rows, states)
        self.update_bar(code, len(rows))

    def show_machine(self):
        self.address = ops.network_address(STATE.plan)
        checks = inst.check(STATE.plan, STATE.detected)
        lines = [Text("✗ ", BAD) + Text(t) for t in checks.problems] + [Text("! ", WARN) + Text(t) for t in checks.warnings]
        self.query_one("#checks", Static).update(
            Text("\n").join(lines) if lines else Text("✓ ", GOOD) + Text("No problems found"))
        d, plan = STATE.detected, STATE.plan
        cuda = f"{d.cuda.nvcc_version} ({d.cuda.nvcc_path})" if d.cuda.nvcc_present else "no compiler"
        stack = (f"{d.stack.unit or 'llama-swap'}, kept as it is" if d.stack.present else "not installed yet")
        about = Text()
        for i, (label, value) in enumerate((
                ("System", f"{d.system.os_name or 'unknown'}, driver {d.gpu.driver_version or 'none'}"),
                ("CUDA", cuda), ("llama-swap", stack), ("Engine", plan.server_bin), ("Models", plan.models_dir))):
            about += Text("\n" if i else "") + Text(f"{label:<12}", DIM) + Text(value)
        self.query_one("#about", Static).update(about)
        self.query_one(Setup).refresh_instances()

    # ---- general actions
    def action_tab(self, name: str):
        self.query_one(TabbedContent).active = name

    @on(TabbedContent.TabActivated)
    def _tab_shown(self, event: TabbedContent.TabActivated):
        target = {"overview": Overview, "models-tab": "#models", "setup": "#plan", "chat": "#say"}.get(event.pane.id or "")
        self.query_one("#log").set_class(event.pane.id == "chat", "hidden")
        if target:
            self.query_one(target).focus()

    def action_big_log(self):
        self.query_one("#log").toggle_class("big")

    def action_refresh(self):
        self.start("checking the machine", lambda emit: (STATE.load(STATE.plan.mode.value, keep_choices=True),
                                                         self.call_from_thread(self.show_machine)))

    async def action_quit(self):
        if self.job:
            self.notify(f"Still busy: {self.job}. Wait until it has finished.", severity="warning")
        else:
            self.exit()

    def action_access(self):
        if STATE.concurrency:
            self.notify(f"Each GPU's server listens on this machine only. Its key is in {STATE.plan.server_env_file}.")
        elif self.root():
            self.push_screen(Access(inst.api_key(STATE.plan)))

    # ---- model actions
    def _row(self) -> ops.ModelRow | None:
        name = self.query_one(Models).selected()
        return next((r for r in self.rows if r.name == name), None)

    def _swap_only(self) -> bool:
        if STATE.concurrency:
            self.notify("Each GPU has its own fixed model here; change it in Setup.", severity="warning")
        return not STATE.concurrency

    def _save(self, emit, change) -> bool:
        """Change the config, after warning about what it interrupts."""
        warning = ops.reload_warning(STATE.plan, STATE.detected)
        if warning and not self.ask(f"{warning}\n\nContinue?", "Continue"):
            emit("not saved")
            return False
        plan = STATE.plan
        if not change(swap_bin=plan.swap_bin, env_file=plan.env_file, log=emit):
            return False
        if STATE.detected.stack.active and not STATE.detected.stack.watch_config:
            emit(f"llama-swap sees this after a restart: systemctl restart {plan.swap_unit}")
        return True

    def action_add_model(self):
        if self._swap_only() and self.root():
            self.push_screen(AddModel(), lambda choice: self._add(choice) if choice else None)

    def _engine_ready(self, path: str, emit) -> bool:
        """Build the llama.cpp this model needs, if it needs one of its own and agrees to it."""
        possible, question = ops.engine_question(STATE.plan, STATE.detected, path)
        if question and (not possible or not self.ask(f"{question}\n\nBuild it?", "Build")):
            emit(question if not possible else "not built, so the model was not added")
            emit(f"The model file is at {path}")
            return False
        return not question or inst.build_missing(STATE.plan, inst.Runner(
            False, emit, f"engine for {Path(path).name}", self.report)).ok

    def _add(self, choice: dict):
        def job(emit):
            source, plan = choice["source"], STATE.plan
            path = str(Path(source).resolve()) if Path(source).is_file() else \
                manage.download_gguf(source, plan.models_dir, log=emit, report=self.report)
            if not path:
                return
            spec = ops.make_spec(STATE.detected, path, choice["name"], choice["ctx"], choice["gpu"],
                                 speculative=choice["speculative"])
            if not self._engine_ready(path, emit):
                return
            server = inst.server_for(plan, path)
            features = cfg.server_features(server)
            if self._save(emit, lambda **k: swapconfig.add_model(plan.config_path, spec, server, features, **k)) \
                    and spec.n_cpu_moe:
                emit("Part of this model runs from RAM. Select it and press t to find its fastest setting.")
        self.start(f"adding {choice['name']}", job)

    def action_add_model_for(self, index: int):
        """Get a model to keep on this GPU. It is only chosen in Setup; llama-swap's config stays as it is."""
        gpu = next(g for g in STATE.detected.gpus if g.index == index)

        def add(choice: dict | None):
            if not choice:
                return

            def job(emit):
                source, plan = choice["source"], STATE.plan
                path = str(Path(source).resolve()) if Path(source).is_file() else \
                    manage.download_gguf(source, plan.models_dir, log=emit, report=self.report)
                if not path:
                    return
                flags = ["--spec-type", "ngram-mod"] if choice["speculative"] and \
                    cfg.server_features(plan.server_bin).ngram_mod else []
                row = ops.ModelRow(choice["name"] or manage.derive_model_name(Path(path).name), ctx=str(choice["ctx"]),
                                   path=path, flags=flags)
                self.call_from_thread(self.query_one(Setup).keep, index, row)
                emit(f"{row.name} is chosen for GPU {index}. Press i in Setup to start using it.")
            self.start(f"adding {choice['name']}", job)
        if self.job:
            self.notify(f"Still busy: {self.job}", severity="warning")
        elif self.root():
            self.push_screen(AddModel(gpu), add)

    def action_edit_model(self):
        row = self._row()
        if not row or not self._swap_only() or not self.root():
            return
        if not row.server:
            self.notify(f"{row.name} does not run llama-server, so llamactl can't edit it.", severity="warning")
            return

        def edit(changes: dict | None):
            if not changes:
                return
            name = f"testing a helper for {row.name}" if changes.get("helper") else f"changing {row.name}"
            self.start(name, lambda emit: ops.edit_model(
                STATE.plan, row, changes, log=emit, report=self.report,
                ask=lambda question: self.ask(f"{question}\n\nContinue?", "Continue"),
                save=lambda **values: self._save(emit, lambda **k: swapconfig.edit_model(
                    STATE.plan.config_path, row.name, **values, **k))))
        self.push_screen(EditModel(row), edit)

    def action_remove_model(self):
        row = self._row()
        if not row or not self._swap_only() or not self.root():
            return

        def answered(yes: bool | None):
            if yes:
                self.start(f"removing {row.name}", lambda emit: self._save(
                    emit, lambda **k: swapconfig.remove_model(STATE.plan.config_path, row.name, **k)))
        self.push_screen(Confirm(f"Remove {row.name} from the config? Its file is kept.", "Remove"), answered)

    def action_load_model(self):
        row = self._row()
        if not row:
            return

        def job(emit):
            emit(f"loading {row.name}…")
            started, client = time.monotonic(), ops.client_for(STATE.plan)
            if isinstance(client, manage.ServerPool):
                client = next(i.client for i in client.instances if i.name == row.name)
            code = client.ping_model(row.name)
            emit(f"{row.name} answered after {time.monotonic() - started:.0f} s" if code == 200
                 else f"{row.name} FAILED (HTTP {code})")

        loaded = [n for n in ops.loaded_models(STATE.plan) if n != row.name]
        if loaded and not STATE.concurrency:
            self.push_screen(Confirm(f"Load {row.name}? This may unload {', '.join(loaded)}.", "Load"),
                             lambda yes: self.start(f"loading {row.name}", job) if yes else None)
        else:
            self.start(f"loading {row.name}", job)

    def action_check_models(self):
        def job(emit):
            client = ops.client_for(STATE.plan)
            targets = ([(i.name, i.client) for i in client.instances] if isinstance(client, manage.ServerPool)
                       else [(row.name, client) for row in self.rows])
            for name, target in targets:
                code = target.ping_model(name)
                emit(f"  {name}: {'ok' if code == 200 else f'FAILED (HTTP {code})'}")
        self.push_screen(Confirm(f"Load all {len(self.rows)} models one after another? This unloads what is running now "
                                 "and can take a while.", "Check"),
                         lambda yes: self.start("checking models", job) if yes else None)

    def action_free_gpus(self):
        self.push_screen(Confirm("Unload everything from the GPUs? This cuts off answers in progress.", "Unload"),
                         lambda yes: self.start("unloading", lambda emit: emit(manage.freegpu(ops.client_for(STATE.plan))))
                         if yes else None)

    def action_tune_model(self):
        row = self._row()
        if not row or not self._swap_only() or not self.root():
            return
        if not row.server:
            self.notify(f"{row.name} does not run llama-server, so llamactl can't tune it.", severity="warning")
            return
        if not ops.can_tune(row):
            self.notify(f"Tune is for mixture-of-experts models, and {row.name} isn't one. "
                        "To make it faster, press e and tick Helper model.", severity="warning", timeout=10)
            return

        def job(emit):
            plan = STATE.plan
            entry = swapconfig.load(plan.config_path)["models"][row.name]
            command, path = manage.server_command(str(entry["cmd"]))
            env = dict(str(e).split("=", 1) for e in entry.get("env") or [] if "=" in str(e))
            loaded = ops.loaded_models(plan)
            if loaded:
                manage.freegpu(ops.client_for(plan))
            gpu = int(row.gpu) if row.gpu.isdigit() else 0
            best = manage.tune_moe(path, plan.server_bin, gpu_index=gpu, log=emit, command=command, env=env)
            if not best:
                return
            result = f"{best.n_cpu_moe} layers in RAM: {best.tokens_per_sec or 0:.1f} tokens/s, {best.free_mb} MiB free"
            emit(f"best: {result}")
            if self.ask(f"Best setting for {row.name}:\n{result}\n\nSave it?", "Save"):
                self._save(emit, lambda **k: swapconfig.set_n_cpu_moe(plan.config_path, row.name, best.n_cpu_moe, **k))
        self.push_screen(Confirm(f"Tune {row.name}? This unloads the GPU and loads the model several times.", "Tune"),
                         lambda yes: self.start(f"tuning {row.name}", job) if yes else None)

    # ---- setup actions
    def _install(self, dry_run: bool):
        def job(emit):
            detected = detect_mod.detect_all()
            plan = inst.build_plan(detected, mode=STATE.mode, instances=list(STATE.instances))
            results = inst.run_install(plan, detected, dry_run=dry_run, log=emit, report=self.report)
            if all(r.ok for r in results):
                emit("This is only the plan; nothing was changed." if dry_run else "Installed.")
            if not dry_run:
                STATE.load(keep_choices=True)
            self.call_from_thread(self.show_machine)
        self.query_one("#log").add_class("big")
        self.start("planning" if dry_run else "installing", job)

    def action_plan(self):
        self._install(dry_run=True)

    def action_install(self):
        keep = STATE.mode == cfg.DeploymentMode.CONCURRENCY
        if keep and not STATE.instances:
            self.notify("Choose a model for at least one GPU first.", severity="warning")
        elif self.root():
            stops = "This stops llama-swap, because both need the same GPU memory. Its config and models stay, and undo " \
                    "(z) starts it again.\n\n" if keep and STATE.detected.stack.active else ""
            self.push_screen(Confirm(f"{stops}Install on this machine? Look at the plan first (p).\n\nOver an unreliable "
                                     "connection, quit and run `sudo llamactl install` instead: that keeps going if "
                                     "the connection drops.", "Install"),
                             lambda yes: self._install(dry_run=False) if yes else None)

    def action_undo(self):
        def undo(emit):
            state.rollback(log=emit)
            STATE.load()
            self.call_from_thread(self.show_machine)
        run = next((r for r in state.runs() if not r.get("rolled_back") and r.get("changes")), None)
        if not run:
            self.notify("There is nothing to undo.")
        elif self.root():
            warning = ops.reload_warning(STATE.plan, STATE.detected)
            self.push_screen(Confirm(f"Undo this: {run['title']}?" + (f"\n\n{warning}" if warning else ""), "Undo"),
                             lambda yes: self.start("undoing", undo) if yes else None)


async def screenshot_all(out_dir: str, mode: str | None = None, size: tuple[int, int] = (100, 30)) -> list[str]:
    """Save each tab as an SVG image, without a real terminal."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    STATE.load(mode)
    written: list[str] = []
    app = LlamactlApp()
    async with app.run_test(size=size) as pilot:
        for number, tab in enumerate(("overview", "models-tab", "setup", "chat"), 1):
            app.action_tab(tab)
            await pilot.pause(1.5)
            path = str(Path(out_dir) / f"{number}-{tab.removesuffix('-tab')}.svg")
            app.save_screenshot(path)
            written.append(path)
    return written


def main(mode: str | None = None):
    STATE.load(mode)
    LlamactlApp().run()
