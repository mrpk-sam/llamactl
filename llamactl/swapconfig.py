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
    return _commit(path, document, f"remove model {name}", swap_bin, env_file, log, dry_run)


def set_context(path: str, name: str, ctx: int, swap_bin: str | None = None,
                env_file: str | None = None, log=print, dry_run: bool = False) -> bool:
    """Change only the context length in one model's command."""
    document = load(path)
    entry = (document.get("models") or {}).get(name)
    cmd = str(entry.get("cmd") or "") if isinstance(entry, dict) else ""
    # Only what follows llama-server: in `taskset -c 0-7 llama-server ...` the first -c is not ours.
    server = re.search(r"llama-server(?=[\s'\"]|$)", cmd)
    if not server:
        log(f"'{name}' is not in the config" if not entry else f"'{name}' does not run llama-server")
        return False
    before, flags = cmd[:server.end()], cmd[server.end():]
    flags, found = re.subn(r"(?<!\S)(-c|--ctx-size)(\s+|=)\S+", lambda m: f"{m.group(1)}{m.group(2)}{ctx}", flags)
    new = before + flags if found else cmd.rstrip("\n") + f"\n-c {ctx}\n"
    entry["cmd"] = LiteralScalarString(new) if "\n" in new else new
    log(f"{name}: context {ctx}")
    return _commit(path, document, f"context of {name}: {ctx}", swap_bin, env_file, log, dry_run)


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
