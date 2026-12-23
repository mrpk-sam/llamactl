"""
What llamactl remembers, and the record that lets it undo what it did.

  /etc/llamactl/settings.json     paths and GPU assignments (no secrets)
  /var/lib/llamactl/runs/<time>/  one folder per run that changed something:
                                  manifest.json plus the files as they were before
  /var/log/llamactl/<time>.log    full output of installs and builds
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ETC = Path(os.environ.get("LLAMACTL_ETC", "/etc/llamactl"))
STATE = Path(os.environ.get("LLAMACTL_STATE", "/var/lib/llamactl"))
LOGS = Path(os.environ.get("LLAMACTL_LOGS", "/var/log/llamactl"))


def timestamp() -> str:
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def load_settings() -> dict:
    try:
        data = json.loads((ETC / "settings.json").read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def atomic_write(path: str | Path, content: str, mode: int | None = None) -> None:
    """Replace a file in one step, keeping its owner and permissions. Follows symlinks."""
    path = Path(os.path.realpath(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    old = path.stat() if path.exists() else None
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp, mode if mode is not None else (old.st_mode & 0o7777 if old else 0o644))
        if old and os.geteuid() == 0:
            os.chown(temp, old.st_uid, old.st_gid)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class Run:
    """Records every change of one run, so `llamactl rollback` can reverse it."""

    def __init__(self, title: str):
        self.id = timestamp()
        self.dir = STATE / "runs" / self.id
        self.data: dict = {"id": self.id, "title": title, "changes": [], "rolled_back": False}

    def _save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        atomic_write(self.dir / "manifest.json", json.dumps(self.data, indent=2), 0o600)

    def _add(self, change: dict) -> None:
        self.data["changes"].append(change)
        self._save()

    def write(self, path: str | Path, content: str, mode: int | None = None) -> str | None:
        """Write a file. Returns where the previous version was kept, if there was one."""
        path = Path(os.path.realpath(path))
        backup = None
        if path.exists():
            self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            backup = str(self.dir / f"{len(self.data['changes'])}-{path.name}")
            shutil.copy2(path, backup)
        # Record first: if the write is interrupted, rollback still knows about it.
        self._add({"kind": "file", "path": str(path), "backup": backup,
                   "sha256": _digest(content.encode())})
        atomic_write(path, content, mode)
        return backup

    def link(self, path: str | Path, target: str) -> None:
        path = Path(path)
        old = os.readlink(path) if path.is_symlink() else None
        self._add({"kind": "link", "path": str(path), "old": old})
        temp = path.with_name(f".{path.name}.new")
        temp.unlink(missing_ok=True)
        temp.symlink_to(target)
        os.replace(temp, path)

    def unit(self, name: str) -> None:
        """Record a systemd unit's state just before this run enables and starts it."""
        def ask(verb: str) -> bool:
            return subprocess.run(["systemctl", verb, "--quiet", name], check=False,
                                  capture_output=True).returncode == 0
        self._add({"kind": "unit", "name": name, "enabled": ask("is-enabled"), "active": ask("is-active")})

    def stopping(self, name: str) -> None:
        """Record a systemd unit just before this run stops and disables it."""
        self.unit(name)
        self.data["changes"][-1]["kind"] = "stopped"
        self._save()


def runs() -> list[dict]:
    """Every recorded run, newest first."""
    found = []
    for manifest in sorted((STATE / "runs").glob("*/manifest.json"), reverse=True):
        try:
            found.append(json.loads(manifest.read_text()))
        except (OSError, ValueError):
            continue
    return found


def edited_since(run: dict) -> list[str]:
    """Files changed by someone else after this run wrote them."""
    last = {c["path"]: c for c in run["changes"] if c["kind"] == "file"}
    result = []
    for path, change in last.items():
        try:
            if _digest(Path(path).read_bytes()) != change["sha256"]:
                old = change["backup"]
                if not old or Path(path).read_bytes() != Path(old).read_bytes():
                    result.append(path)
        except OSError:
            continue
    return result


def rollback(run_id: str | None = None, dry_run: bool = False, log=print, force: bool = False) -> bool:
    """Undo a run (the newest one not yet undone). Later runs must be undone first."""
    pending = [r for r in runs() if not r.get("rolled_back") and r.get("changes")]
    if not pending:
        log("nothing to roll back")
        return False
    target = pending[0]
    if run_id and run_id != target["id"]:
        log(f"undo the newest run first: {target['id']} ({target['title']})")
        return False
    log(f"undoing {target['id']}: {target['title']}")
    edited = edited_since(target)
    if edited and not force:
        log("these files were edited after that run, and undoing it would lose the edits:")
        for path in edited:
            log(f"  {path}")
        log("nothing was changed; use --force to undo it anyway")
        return False
    ok, reload_units, restart = True, False, []
    prefix = "[DRY] " if dry_run else ""
    for change in reversed(target["changes"]):
        kind = change["kind"]
        if kind == "unit":
            reload_units = True
            for was, verb in ((change["active"], "stop"), (change["enabled"], "disable")):
                if not was:
                    log(f"{prefix}systemctl {verb} {change['name']}")
                    if not dry_run:
                        subprocess.run(["systemctl", verb, change["name"]], check=False, capture_output=True)
            continue
        if kind == "stopped":
            restart += [(verb, change["name"]) for was, verb in ((change["enabled"], "enable"), (change["active"], "start"))
                        if was]
            continue
        path = Path(change["path"])
        if kind == "link":
            log(f"{prefix}point {path} back to {change['old']}" if change["old"] else f"{prefix}remove {path}")
            if not dry_run:
                path.unlink(missing_ok=True)
                if change["old"]:
                    path.symlink_to(change["old"])
        elif change["backup"]:
            log(f"{prefix}restore {path}")
            if not dry_run:
                try:
                    old = Path(change["backup"])
                    atomic_write(path, old.read_text(), old.stat().st_mode & 0o7777)
                except OSError as error:
                    log(f"  could not restore: {error}")
                    ok = False
        else:
            log(f"{prefix}remove {path}")
            if not dry_run:
                path.unlink(missing_ok=True)
        reload_units = reload_units or path.suffix in (".service", ".timer")
    if not dry_run and reload_units and shutil.which("systemctl"):
        subprocess.run(["systemctl", "daemon-reload"], check=False, capture_output=True)
    for verb, name in restart:                  # last: what took their place is stopped by now
        log(f"{prefix}systemctl {verb} {name}")
        if not dry_run:
            subprocess.run(["systemctl", verb, name], check=False, capture_output=True)
    if dry_run:
        return True
    if ok:
        target["rolled_back"] = True
        atomic_write(STATE / "runs" / target["id"] / "manifest.json", json.dumps(target, indent=2), 0o600)
        log("done. Downloaded models, built engines and apt packages were left in place.")
    return ok
