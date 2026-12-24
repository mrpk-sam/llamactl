"""
Edit llama-swap's config.yaml without disturbing anything else in it.

Comments, key order, groups, macros, per-model env and settings llamactl knows
nothing about all survive. A change is checked with llama-swap's own validator
(when this version has one) before the live file is replaced.
"""
from __future__ import annotations

import io
import os
import re
import shlex
import subprocess
import tempfile
from pathlib import Path

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap
from ruamel.yaml.scalarstring import LiteralScalarString

from . import config as cfg
from . import state


def _yaml() -> YAML:
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 1_000_000          # never re-wrap somebody's long command
    yaml.indent(mapping=2, sequence=4, offset=2)
    return yaml


def load(path: str | Path) -> CommentedMap:
    document = _yaml().load(Path(path).read_text())
    if document is None:
        document = CommentedMap()
    if not isinstance(document, CommentedMap):
        raise ValueError(f"{path} is not a llama-swap config (expected a mapping)")
    return document


def dump(document: CommentedMap) -> str:
    out = io.StringIO()
    _yaml().dump(document, out)
    return out.getvalue()


def model_names(path: str | Path) -> list[str]:
    return [str(name) for name in (load(path).get("models") or {})]


def read_env_file(path: str | Path | None) -> dict[str, str]:
    """KEY=value lines, as systemd reads them. Values are never logged."""
    result: dict[str, str] = {}
    if path:
        try:
            for line in Path(path).read_text().splitlines():
                key, eq, value = line.strip().partition("=")
                if eq and not key.startswith("#"):
                    result[key.strip()] = value.strip().strip("\"'")
        except OSError:
            pass
    return result


def validate(text: str, swap_bin: str | None, env_file: str | None = None) -> str | None:
    """None if the config is fine, otherwise what llama-swap says is wrong with it."""
    try:
        _yaml().load(text)
    except Exception as error:
        return f"not valid YAML: {error}"
    if not swap_bin or not Path(swap_bin).exists():
        return None
    try:
        usage = subprocess.run([swap_bin, "--help"], capture_output=True, text=True, timeout=10, check=False)
        if "-validate" not in usage.stdout + usage.stderr:
            return None
        secrets = read_env_file(env_file)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(text)
            result = subprocess.run([swap_bin, "-config", str(path), "-validate"], capture_output=True,
                                    text=True, timeout=30, check=False, env={**os.environ, **secrets})
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode == 0:
        return None
    message = (result.stderr or result.stdout).strip()
    for value in secrets.values():
        if len(value) >= 6:
            message = message.replace(value, "[key]")
    return message[-600:] or "llama-swap rejected the config"


def _commit(path: str, document: CommentedMap, title: str, swap_bin: str | None,
            env_file: str | None, log, dry_run: bool) -> bool:
    text = dump(document)
    problem = validate(text, swap_bin, env_file)
    if problem:
        log(f"not saved, the config would be invalid: {problem}")
        return False
    if dry_run:
        log(f"[DRY] would update {path}")
        return True
    run = state.Run(title)
    run.write(path, text)
    log(f"updated {path} (undo with: llamactl rollback)")
    return True


def add_model(path: str, spec: cfg.ModelSpec, server_bin: str, features: cfg.ServerFeatures | None = None,
              swap_bin: str | None = None, env_file: str | None = None, log=print,
              dry_run: bool = False) -> bool:
    if not Path(path).exists():
        log(f"config not found: {path}")
        return False
    document = load(path)
    if document.get("models") is None:
        document["models"] = CommentedMap()
    models = document["models"]
    if spec.name in models:
        log(f"'{spec.name}' is already in the config; remove it or choose another --name")
        return False
    if isinstance(models, CommentedMap):
        models.fa.set_block_style()          # a new config holds "models: {}"
    stanza = CommentedMap(spec.stanza(server_bin, features))
    stanza["cmd"] = LiteralScalarString(stanza["cmd"])
    models[spec.name] = stanza
    log(f"{spec.name}:")
    for line in str(stanza["cmd"]).splitlines():
        log(f"  {line}")
    return _commit(path, document, f"add model {spec.name}", swap_bin, env_file, log, dry_run)


def remove_model(path: str, name: str, swap_bin: str | None = None, env_file: str | None = None,
                 log=print, dry_run: bool = False) -> bool:
    document = load(path)
    models = document.get("models") or {}
    if name not in models:
        log(f"'{name}' is not in the config")
        return False
    del models[name]
    for group in (document.get("groups") or {}).values():
        members = group.get("members") if isinstance(group, dict) else None
        if members and name in members:
            members.remove(name)
    _set_preload(document, name, False)
    return _commit(path, document, f"remove model {name}", swap_bin, env_file, log, dry_run)


_VALUE = r"""(?:'[^']*'|"[^"]*"|\S+)"""
CONTEXT, THINKING = ("-c", "--ctx-size"), ("-rea", "--reasoning")
HELPER = ("-md", "--model-draft", "--spec-draft-model")
HELPER_LAYERS = ("-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft", "--spec-draft-ngl")
OVERRIDE = ("--override-kv",)
_LOOPS = re.compile(r"[\w.-]+\.num_loops=int:(\d+)")
_THINK_SETTING = re.compile(r"""(enable_thinking\\?["']?\s*:\s*)(true|false)""")


def split_command(cmd: str) -> tuple[str, str] | None:
    """(up to and including llama-server, its flags). In `taskset -c 0-7 llama-server -c 8192`
    only the second -c is llama-server's."""
    server = re.search(r"llama-server(?=[\s'\"]|$)", cmd)
    return (cmd[:server.end()], cmd[server.end():]) if server else None


def get_flag(flags: str, names: tuple[str, ...]) -> str:
    found = re.search(rf"(?<!\S)(?:{'|'.join(names)})(?:\s+|=)({_VALUE})", flags)
    return found.group(1).strip("'\"") if found else ""


def set_flag(flags: str, names: tuple[str, ...], value: str | None) -> str:
    """Replace, add (on a line of its own) or, with None, remove one flag. The rest stays as written."""
    pattern = rf"(?<!\S)({'|'.join(names)})(\s+|=){_VALUE}"
    if value is None:
        flags = re.sub(rf"\n[ \t]*{pattern}[ \t]*(?=\n|$)", "", flags)       # alone on its line
        return re.sub(rf"{pattern}[ \t]*", "", flags)
    if re.search(pattern, flags):
        return re.sub(pattern, lambda m: f"{m.group(1)}{m.group(2)}{value}", flags)
    return flags.rstrip("\n") + f"\n{names[0]} {value}\n"


def thinking_off(flags: str) -> bool:
    setting = _THINK_SETTING.search(flags)
    return get_flag(flags, THINKING) == "off" or bool(setting and setting.group(2) == "false")


def loops(flags: str) -> int | None:
    found = _LOOPS.search(flags)
    return int(found.group(1)) if found else None


def uses_helper(flags: str) -> bool:
    return "draft-mtp" in get_flag(flags, ("--spec-type",)).split(",")


def change_command(cmd: str, ctx: int | None = None, thinking: bool | None = None,
                   helper: str | None = None, loops: str | None = None) -> str:
    """
    A model's command with other settings; None leaves one alone. `helper` is the path of
    a draft model, "built-in" for one inside the model file, or "" for none. `loops` is the
    setting as llama-server wants it, such as "dory2.num_loops=int:2".
    """
    parts = split_command(cmd)
    if not parts:
        raise ValueError("this entry does not run llama-server")
    server, flags = parts
    if ctx is not None:
        flags = set_flag(flags, CONTEXT, str(ctx))
    if thinking is not None and thinking == thinking_off(flags):
        flags, found = _THINK_SETTING.subn(rf"\g<1>{str(thinking).lower()}", flags)
        flags = set_flag(flags, THINKING, None if thinking or found else "off")
    if loops is not None:
        flags, found = _LOOPS.subn(loops, flags)
        if not found:
            others = get_flag(flags, OVERRIDE)
            flags = set_flag(flags, OVERRIDE, shlex.quote(f"{others},{loops}" if others else loops))
    if helper is not None:
        kinds = [k for k in get_flag(flags, ("--spec-type",)).split(",") if k not in ("", "none", "draft-mtp")]
        flags = set_flag(set_flag(flags, HELPER, None), HELPER_LAYERS, None)
        kinds += ["draft-mtp"] if helper else []
        flags = set_flag(flags, ("--spec-type",), ",".join(kinds) or None)
        if helper and helper != "built-in":
            flags = set_flag(set_flag(flags, HELPER, shlex.quote(helper)), HELPER_LAYERS, "99")
    return server + flags


def _preload(document) -> list:
    """The models llama-swap loads when it starts, and again after a config change."""
    try:
        return document["hooks"]["on_startup"]["preload"] or []
    except (KeyError, TypeError):
        return []


def _set_preload(document, name: str, on: bool) -> None:
    names = _preload(document)
    if on and name not in names:
        place = document
        for key in ("hooks", "on_startup"):
            if not isinstance(place.get(key), dict):
                place[key] = CommentedMap()
            place = place[key]
        if names:
            names.append(name)
        else:
            place["preload"] = [name]
    elif not on and name in names:
        names.remove(name)
        if not names:                       # leave no empty sections behind
            del document["hooks"]["on_startup"]["preload"]
            if not document["hooks"]["on_startup"]:
                del document["hooks"]["on_startup"]
            if not document["hooks"]:
                del document["hooks"]


def kept_loaded(document, name: str) -> bool:
    """Loaded at the start and never unloaded for being idle."""
    ttl = document["models"][name].get("ttl", -1)
    return name in _preload(document) and (document.get("globalTTL", 0) if ttl == -1 else ttl) == 0


def edit_model(path: str, name: str, ctx: int | None = None, thinking: bool | None = None,
               helper: str | None = None, keep: bool | None = None, loops: str | None = None,
               swap_bin: str | None = None, env_file: str | None = None, log=print,
               dry_run: bool = False) -> bool:
    """Change some of one model's settings; see change_command. `keep`: stay loaded."""
    document = load(path)
    entry = (document.get("models") or {}).get(name)
    if not isinstance(entry, dict) or "cmd" not in entry:
        log(f"'{name}' is not in the config")
        return False
    try:
        new = change_command(str(entry["cmd"]), ctx, thinking, helper, loops)
    except ValueError as error:
        log(f"'{name}': {error}")
        return False
    if keep == kept_loaded(document, name):
        keep = None
    if new == str(entry["cmd"]) and keep is None:
        log(f"{name} already has these settings")
        return True
    if new != str(entry["cmd"]):
        entry["cmd"] = LiteralScalarString(new) if "\n" in new else new
    if keep is not None:
        others = [str(other) for other in _preload(document) if other != name]
        if keep and others:
            log(f"{', '.join(others)} also loads at the start; if they don't fit together, {name} is the one that stays")
        entry["ttl"] = 0 if keep else cfg.DEFAULT_TTL
        _set_preload(document, name, keep)
    what = ", ".join([f"context {ctx}"] * (ctx is not None)
                     + [f"loops {str(loops).rpartition(':')[2]}"] * (loops is not None)
                     + [f"thinking {'on' if thinking else 'off'}"] * (thinking is not None)
                     + [f"helper model {'on' if helper else 'off'}"] * (helper is not None)
                     + ["kept loaded" if keep else f"unloaded after {cfg.DEFAULT_TTL // 60} idle minutes"] * (keep is not None))
    log(f"{name}: {what}")
    return _commit(path, document, f"{name}: {what}", swap_bin, env_file, log, dry_run)


def set_n_cpu_moe(path: str, name: str, value: int, swap_bin: str | None = None,
                  env_file: str | None = None, log=print, dry_run: bool = False) -> bool:
    """Change only --n-cpu-moe in one model's command; every other flag stays as written."""
    document = load(path)
    entry = (document.get("models") or {}).get(name)
    if not entry or "cmd" not in entry:
        log(f"'{name}' is not in the config")
        return False
    cmd = str(entry["cmd"])
    pattern = r"(?<!\S)(--n-cpu-moe|-ncmoe)(\s+|=)\d+"
    if re.search(pattern, cmd):
        new = re.sub(pattern, lambda m: f"{m.group(1)}{m.group(2)}{value}", cmd)
    else:
        new = cmd.rstrip("\n") + f"\n--n-cpu-moe {value}\n"
    entry["cmd"] = LiteralScalarString(new) if "\n" in new else new
    return _commit(path, document, f"tune {name}: --n-cpu-moe {value}", swap_bin, env_file, log, dry_run)
