"""
Everyday operations: list and check models, free the GPU, find and add models on
Hugging Face, and tune how much of a mixture-of-experts model stays in RAM.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from . import config as cfg
from . import progress
from .progress import format_file_size


# ----------------------------------------------------------------------------
# Talking to llama-swap
# ----------------------------------------------------------------------------
@dataclass
class SwapClient:
    base_url: str = "http://127.0.0.1:8080"
    api_key: str = ""

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _get(self, path: str, timeout: int = 15) -> tuple[int, str]:
        req = urllib.request.Request(self.base_url + path, headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode() if e.fp else ""
        except Exception as e:
            return 0, str(e)

    def _post(self, path: str, body: dict | None = None, timeout: int = 300) -> tuple[int, str]:
        data = json.dumps(body).encode() if body is not None else b""
        headers = self._headers()
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode() if e.fp else ""
        except Exception as e:
            return 0, str(e)

    def models_status(self, timeout: int = 5) -> tuple[int, list[str]]:
        """(HTTP status, model names). 0 = not reachable, 401 = wrong or missing key."""
        code, body = self._get("/v1/models", timeout=timeout)
        if code != 200:
            return code, []
        try:
            return code, [m["id"] for m in json.loads(body).get("data", [])]
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            return code, []

    def list_models(self) -> list[str]:
        return self.models_status()[1]

    def running(self) -> list[dict] | None:
        """Loaded models, or None if llama-swap can't be asked."""
        code, body = self._get("/running", timeout=5)
        try:
            return list(json.loads(body).get("running") or []) if code == 200 else None
        except (json.JSONDecodeError, AttributeError, TypeError):
            return None

    def health(self) -> int:
        return self._get("/health", timeout=2)[0]

    def unload_all(self) -> bool:
        code, _ = self._post("/api/models/unload")
        return code in (200, 204)

    def unload(self, model: str) -> bool:
        code, _ = self._post("/api/models/unload/" + urllib.parse.quote(model, safe=""))
        return code in (200, 204)

    def ping_model(self, model: str, timeout: int = 300) -> int:
        """Send a tiny completion; return HTTP code (200 = loads & serves)."""
        code, _ = self._post(
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1},
            timeout=timeout,
        )
        return code


@dataclass
class InstanceEndpoint:
    name: str
    gpu_index: int
    port: int
    unit_name: str
    api_key: str = ""
    host: str = "127.0.0.1"

    @property
    def client(self) -> SwapClient:
        return SwapClient(f"http://{self.host}:{self.port}", self.api_key)


@dataclass
class ServerPool:
    instances: list[InstanceEndpoint]

    @classmethod
    def from_specs(cls, specs: list[cfg.ConcurrencyInstance], api_key: str = ""):
        return cls([
            InstanceEndpoint(
                name=spec.name, gpu_index=spec.gpu_index, port=spec.port,
                unit_name=spec.unit_name, api_key=api_key, host=spec.host,
            )
            for spec in specs
        ])

    def _systemctl_all(self, action: str) -> bool:
        ok = True
        for instance in self.instances:
            try:
                result = subprocess.run(
                    ["systemctl", action, instance.unit_name],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                ok = ok and result.returncode == 0
            except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
                ok = False
        return ok

    def stop_all(self) -> bool:
        return self._systemctl_all("stop")

    def start_all(self) -> bool:
        return self._systemctl_all("start")

    def health(self) -> list[tuple[InstanceEndpoint, int]]:
        return [(instance, instance.client.health()) for instance in self.instances]


# ----------------------------------------------------------------------------
# nvidia-smi helpers (used by freegpu/clearvram/tuner)
# ----------------------------------------------------------------------------
@dataclass
class GPUStat:
    index: int
    used_mb: int | None
    total_mb: int | None
    utilization: int | None


def gpu_stats() -> list[GPUStat]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if out.returncode != 0:
            return []
        stats: list[GPUStat] = []
        for line in out.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 4:
                continue
            values = [int(value) if value.isdigit() else None for value in parts]
            if values[0] is not None:
                stats.append(GPUStat(values[0], values[1], values[2], values[3]))
        return stats
    except Exception:
        return []


def gpu_mem_used_mb(gpu_index: int = 0) -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--id={gpu_index}", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if out.returncode == 0:
            return int(out.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return None


def gpu_mem_total_mb(gpu_index: int = 0) -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--id={gpu_index}", "--query-gpu=memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if out.returncode == 0:
            return int(out.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return None


# ----------------------------------------------------------------------------
# freegpu / clearvram
# ----------------------------------------------------------------------------
def _vram_status(client: SwapClient | ServerPool) -> str:
    indexes = ([instance.gpu_index for instance in client.instances]
               if isinstance(client, ServerPool) else [stat.index for stat in gpu_stats()] or [0])
    values = []
    for index in dict.fromkeys(indexes):
        used, total = gpu_mem_used_mb(index), gpu_mem_total_mb(index)
        values.append(f"gpu{index}={used}/{total} MiB" if used is not None else f"gpu{index}=unknown")
    return " ".join(values)


def startpool(pool: ServerPool) -> str:
    ok = pool.start_all()
    return f"started={'yes' if ok else 'FAILED'} instances={len(pool.instances)}"


def freegpu(client: SwapClient | ServerPool) -> str:
    """Unload all llama-swap models. Returns a status line with VRAM after."""
    ok = client.stop_all() if isinstance(client, ServerPool) else client.unload_all()
    time.sleep(3)
    vram = _vram_status(client)
    action = "stopped" if isinstance(client, ServerPool) else "unloaded"
    return f"{action}={'ok' if ok else 'FAILED'}  vram_used={vram}"


def clearvram(client: SwapClient | ServerPool,
              extra_unload_urls: list[str] | None = None) -> str:
    """
    freegpu + optionally hit other services' unload endpoints (e.g. a TTS or
    image service). llamactl's scope is llama-swap, so extras are opt-in URLs.
    """
    ok = client.stop_all() if isinstance(client, ServerPool) else client.unload_all()
    api_key = (client.instances[0].api_key if isinstance(client, ServerPool) and client.instances
               else client.api_key if isinstance(client, SwapClient) else "")
    for url in (extra_unload_urls or []):
        try:
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            req = urllib.request.Request(url, headers=headers, method="POST")
            urllib.request.urlopen(req, timeout=10)
        except Exception:
            pass
    time.sleep(2)
    vram = _vram_status(client)
    target = "instance pool" if isinstance(client, ServerPool) else "llama-swap"
    return (f"cleared={ok} ({target}{'+extras' if extra_unload_urls else ''}), "
            f"vram_used={vram}")


# ----------------------------------------------------------------------------
# modelcheck — health-ping every configured model
# ----------------------------------------------------------------------------
def modelcheck(client: SwapClient | ServerPool) -> list[tuple[str, int]]:
    """Ping each model; return [(name, http_code)]. 200=healthy, else broken."""
    if isinstance(client, ServerPool):
        return [
            (instance.name, instance.client.ping_model(instance.name))
            for instance in client.instances
        ]
    results = []
    for m in client.list_models():
        code = client.ping_model(m)
        results.append((m, code))
    return results


# ----------------------------------------------------------------------------
# addmodel — the smart one
# ----------------------------------------------------------------------------
HF_API_BASE = "https://huggingface.co/api"
HF_BASE = "https://huggingface.co"
_QUANT = re.compile(
    r"(?:^|[-_.])((?:UD-)?(?:IQ\d(?:_[A-Z0-9]+)*|Q\d(?:_[A-Z0-9]+)*|"
    r"MXFP\d+(?:_[A-Z0-9]+)*|BF16|F16|F32))(?:[-_.]|$)",
    re.IGNORECASE,
)
_QUANT_SUFFIX = re.compile(
    r"[-_.](?:UD-)?(?:IQ\d(?:_[A-Z0-9]+)*|Q\d(?:_[A-Z0-9]+)*|"
    r"MXFP\d+(?:_[A-Z0-9]+)*|BF16|F16|F32)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class HFGGUFFile:
    """One downloadable GGUF model: a single file, or the first of its parts."""
    repo_id: str
    filename: str
    url: str
    revision: str
    size_bytes: int | None = None      # all parts together
    downloads: int = 0
    parts: int = 1

    @property
    def quantization(self) -> str:
        match = _QUANT.search(self.filename)
        return match.group(1).upper() if match else "GGUF"

    @property
    def display_label(self) -> str:
        size = format_file_size(self.size_bytes)
        split = f", {self.parts} parts" if self.parts > 1 else ""
        return f"{self.filename}  ({self.quantization}, {size}{split}) — {self.repo_id}"


def _hf_headers() -> dict:
    token = os.environ.get("HF_TOKEN", "")
    return {"User-Agent": "llamactl", **({"Authorization": f"Bearer {token}"} if token else {})}


def _hf_get_json(url: str, timeout: int = 20):
    request = urllib.request.Request(url, headers=_hf_headers())
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Hugging Face returned HTTP {error.code}") from error
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RuntimeError(f"could not reach Hugging Face: {error}") from error


_PART = re.compile(r"-(\d{5})-of-(\d{5})(?=\.gguf$)", re.IGNORECASE)


def split_parts(filename: str) -> list[str]:
    """Every file of a split model, given any one of them; [filename] if it isn't split."""
    match = _PART.search(filename)
    if not match:
        return [filename]
    return [f"{filename[:match.start()]}-{n:05d}-of-{match.group(2)}{filename[match.end():]}"
            for n in range(1, int(match.group(2)) + 1)]


def _is_helper(filename: str) -> bool:
    """A draft model (MTP) that only works next to its big model."""
    folder, _, name = filename.lower().rpartition("/")
    return name.startswith("mtp-") or folder.split("/")[-1] == "mtp"


_QUANT = re.compile(r"[-._](?:UD[-_])?(?:I?Q\d\w*|BF16|F16|F32|MXFP4\w*)$", re.IGNORECASE)


def find_helper(model_path: str) -> HFGGUFFile | None:
    """
    The draft model published for this model, in a repository of exactly the same name:
    a helper made for another model does not work.
    """
    base = _QUANT.sub("", _PART.sub(".gguf", Path(model_path).name).removesuffix(".gguf"))
    if not re.search(r"\d", base):
        return None
    found = _hf_get_json(f"{HF_API_BASE}/models?" + urllib.parse.urlencode(
        {"search": base, "filter": "gguf", "sort": "downloads", "direction": "-1", "limit": 20, "full": "true"}))
    best: tuple[bool, int, HFGGUFFile] | None = None
    for model in found if isinstance(found, list) else []:
        repo = str(model.get("id") or "")
        if re.sub(r"-GGUF$", "", repo.rpartition("/")[2], flags=re.I).lower() != base.lower():
            continue
        names = [str(s.get("rfilename")) for s in model.get("siblings") or []]
        if not any(_is_helper(n) and n.lower().endswith(".gguf") for n in names):
            continue
        quoted, revision = urllib.parse.quote(repo, safe="/"), str(model.get("sha") or "main")
        detail = _hf_get_json(f"{HF_API_BASE}/models/{quoted}?blobs=true")
        for item in detail.get("siblings") or []:
            name, size = str(item.get("rfilename")), item.get("size")
            if not (_is_helper(name) and name.lower().endswith(".gguf") and isinstance(size, int)):
                continue
            url = f"{HF_BASE}/{quoted}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(name)}"
            rank = (not repo.startswith("unsloth/"), size, HFGGUFFile(repo, name, url, revision, size))
            if best is None or rank[:2] < best[:2]:
                best = rank
    return best[2] if best else None


def _is_model_gguf(filename: str, names: set[str]) -> bool:
    """A model to offer: not a projector, and for split models the first part of a full set."""
    lower = filename.lower()
    if not lower.endswith(".gguf") or any(w in lower for w in ("mmproj", "projector", "adapter", "imatrix")):
        return False
    if _is_helper(lower) or re.search(r"(?<![a-z])(lora|dflash\d*)(?![a-z])", lower):
        return False
    parts = split_parts(filename)
    return parts[0] == filename and all(part in names for part in parts)


def search_hf_gguf(query: str, limit: int = 40, repo_limit: int = 8) -> list[HFGGUFFile]:
    """
    Search Hugging Face model repos and return their GGUF models. Gated repos are
    left out unless HF_TOKEN is set.

    Download URLs are pinned to the repo SHA returned by the search API, so a
    later repo update cannot silently change the selected model.
    """
    query = query.strip()
    if not query:
        return []

    params = urllib.parse.urlencode({
        "search": query,
        "filter": "gguf",
        "sort": "downloads",
        "direction": "-1",
        "limit": repo_limit,
        "full": "true",
    })
    models = _hf_get_json(f"{HF_API_BASE}/models?{params}")
    if not isinstance(models, list):
        raise RuntimeError("Hugging Face returned an unexpected search response")

    results: list[HFGGUFFile] = []
    seen: set[tuple[str, str]] = set()
    for model in models:
        if not isinstance(model, dict) or (
                (model.get("private") or model.get("gated")) and not os.environ.get("HF_TOKEN")):
            continue
        repo_id = model.get("id") or model.get("modelId")
        revision = model.get("sha") or "main"
        if not isinstance(repo_id, str) or not isinstance(revision, str):
            continue

        names = [
            item.get("rfilename")
            for item in model.get("siblings", [])
            if isinstance(item, dict) and isinstance(item.get("rfilename"), str)
        ]
        names = [name for name in names if _is_model_gguf(name, set(names))]
        if not names:
            continue

        sizes: dict[str, int] = {}
        repo_path = urllib.parse.quote(repo_id, safe="/")
        try:
            detail = _hf_get_json(f"{HF_API_BASE}/models/{repo_path}?blobs=true")
            for item in detail.get("siblings", []) if isinstance(detail, dict) else []:
                name, size = item.get("rfilename"), item.get("size")
                if isinstance(name, str) and isinstance(size, int):
                    sizes[name] = size
        except RuntimeError:
            # Search results remain useful even if the optional size lookup fails.
            pass

        downloads = model.get("downloads") if isinstance(model.get("downloads"), int) else 0
        for filename in names:
            key = (repo_id, filename)
            if key in seen:
                continue
            seen.add(key)
            file_path = urllib.parse.quote(filename, safe="/")
            rev_path = urllib.parse.quote(revision, safe="")
            results.append(HFGGUFFile(
                repo_id=repo_id,
                filename=filename,
                url=f"{HF_BASE}/{repo_path}/resolve/{rev_path}/{file_path}?download=true",
                revision=revision,
                size_bytes=(sum(sizes[part] for part in split_parts(filename))
                            if all(part in sizes for part in split_parts(filename)) else None),
                downloads=downloads,
                parts=len(split_parts(filename)),
            ))
            if len(results) >= limit:
                return results
    return results


def derive_model_name(filename: str) -> str:
    """A tidy model id from a file name: no .gguf, part number or quantization."""
    name = _PART.sub("", filename)
    if name.lower().endswith(".gguf"):
        name = name[:-5]
    name = _QUANT_SUFFIX.sub("", name)
    name = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return name or "model"


def gguf_filename_from_url(url: str) -> str:
    """Return the decoded filename from a direct or generated GGUF URL."""
    return Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).name


def is_gguf_url(value: str) -> bool:
    parsed = urllib.parse.urlparse(value)
    return parsed.scheme in ("http", "https") and parsed.path.lower().endswith(".gguf")


def _hf_file_facts(url: str) -> tuple[int | None, str | None]:
    """(size, sha256) of a Hugging Face file, from the headers of its download link."""
    class Stop(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    request = urllib.request.Request(url, headers=_hf_headers(), method="HEAD")
    try:
        response = urllib.request.build_opener(Stop).open(request, timeout=20)
    except urllib.error.HTTPError as error:
        if error.code not in (301, 302, 303, 307, 308):
            raise
        response = error
    size = response.headers.get("X-Linked-Size") or response.headers.get("Content-Length")
    etag = (response.headers.get("X-Linked-Etag") or "").strip('"')
    return (int(size) if size and size.isdigit() else None,
            etag if re.fullmatch(r"[0-9a-f]{64}", etag) else None)


def sha256(path: Path, report: progress.Report | None = None) -> str:
    digest, done = hashlib.sha256(), 0
    meter = progress.Meter("checking the file", path.stat().st_size, report) if report else None
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 22):
            digest.update(chunk)
            done += len(chunk)
            if meter:
                meter.update(done)
    if meter:
        meter.close()
    return digest.hexdigest()


def _download(url: str, dest: Path, size: int | None, log, report: progress.Report, label: str = "") -> None:
    """Download to <name>.part, continuing an earlier attempt, and retry dropped connections."""
    part = dest.with_name(dest.name + ".part")
    began, before = time.monotonic(), part.stat().st_size if part.exists() else 0
    if before:
        log(f"  continuing from {format_file_size(before)}")
    for attempt in range(8):
        have = part.stat().st_size if part.exists() else 0
        if size and have >= size:
            break
        headers = _hf_headers() if urllib.parse.urlparse(url).hostname == "huggingface.co" else {
            "User-Agent": "llamactl"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            request = urllib.request.Request(url)
            for key, value in headers.items():   # the token must not follow a redirect elsewhere
                request.add_unredirected_header(key, value) if key == "Authorization" else \
                    request.add_header(key, value)
            with urllib.request.urlopen(request, timeout=60) as response:
                resumed = response.status == 206
                have = have if resumed else 0
                meter = progress.Meter(label or dest.name, size, report, have)
                with part.open("ab" if resumed else "wb") as out:
                    while chunk := response.read(1 << 18):
                        out.write(chunk)
                        have += len(chunk)
                        meter.update(have)
            if not size or have >= size:
                break
        except urllib.error.HTTPError as error:
            if error.code in (401, 403, 404):
                raise
        except OSError:
            pass
        finally:
            report(None)
        log("  connection dropped, continuing")
        time.sleep(min(30, 2 ** attempt))
    if size and part.stat().st_size != size:
        raise OSError(f"incomplete download: {part.stat().st_size} of {size} bytes")
    seconds = max(1.0, time.monotonic() - began)
    log(f"  downloaded in {progress.format_time(seconds)}"
        + (f", {format_file_size((part.stat().st_size - before) / seconds)}/s" if part.stat().st_size > before else ""))
    os.replace(part, dest)


def download_gguf(url: str, models_dir: str, log=print, dry_run: bool = False,
                  report: progress.Report | None = None) -> str | None:
    """
    Download a model (every part of a split one) and return the local path, or None.
    Files are checked against the checksum Hugging Face publishes. Models are always
    served from a local file, so a change in the repo can't change what runs.
    """
    if not gguf_filename_from_url(url).lower().endswith(".gguf"):
        log("the link does not point to a .gguf file")
        return None
    parsed = urllib.parse.urlparse(url)
    folder, name = os.path.split(urllib.parse.unquote(parsed.path))
    urls = {part: urllib.parse.urlunparse(parsed._replace(path=urllib.parse.quote(f"{folder}/{part}")))
            for part in split_parts(name)}
    first = Path(models_dir) / split_parts(name)[0]
    report = report or progress.log_lines(log)
    if dry_run:
        for part, link in urls.items():
            log(f"[DRY] download {link} to {models_dir}/{part}")
        return str(first)
    try:
        Path(models_dir).mkdir(parents=True, exist_ok=True)
        facts = {part: _hf_file_facts(link) for part, link in urls.items()}
        todo = [p for p, (size, _) in facts.items()
                if not (Path(models_dir, p).exists() and size in (None, Path(models_dir, p).stat().st_size))]
        needed = sum((facts[p][0] or 0) - (Path(models_dir, p + ".part").stat().st_size
                     if Path(models_dir, p + ".part").exists() else 0) for p in todo)
        free = shutil.disk_usage(models_dir).free
        if needed > free - 2 * 1024 ** 3:
            log(f"not enough disk space in {models_dir}: needs {format_file_size(needed)}, "
                f"{format_file_size(free)} free (2 GiB is kept in reserve)")
            return None
        for number, part in enumerate(urls, 1):
            dest = Path(models_dir, part)
            if part not in todo:
                log(f"already here: {dest}")
                continue
            size, sha = facts[part]
            if dest.exists():
                log(f"{dest} exists with a different size; move it away first")
                return None
            log(f"downloading {part} ({format_file_size(size)})")
            _download(urls[part], dest, size, log, report,
                      f"part {number} of {len(urls)}" if len(urls) > 1 else "")
            if sha:
                log("  checking the checksum")
                if sha256(dest, report) != sha:
                    dest.unlink()
                    log("  the checksum is wrong; the file was deleted. Try again")
                    return None
            if not verify_gguf_header(str(dest)):
                dest.unlink()
                log("  this is not a GGUF file; it was deleted")
                return None
    except (OSError, ValueError) as error:
        log(f"download failed: {error}")
        return None
    return str(first)


def verify_gguf_header(path: str) -> bool:
    """GGUF files start with the letters GGUF."""
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


# ----------------------------------------------------------------------------
# Tuner: the fewest MoE layers in RAM that still fit on the GPU
# ----------------------------------------------------------------------------
@dataclass
class TuneResult:
    n_cpu_moe: int
    vram_used_mb: int | None = None
    free_mb: int | None = None
    tokens_per_sec: float | None = None


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def smallest_that_fits(fits, low: int, high: int, guess: int) -> int | None:
    """
    Smallest n in low..high for which fits(n) is true, assuming that once it fits,
    larger n fit too. Starts at the guess to need few tries, and always ends.
    """
    best = None
    n = min(max(guess, low), high)
    while low <= high:
        if fits(n):
            best, high = n, n - 1
        else:
            low = n + 1
        if best is not None and low <= high and best == guess:
            n = max(low, best - 2)          # the estimate is usually close
        elif best is None and n == guess:
            n = min(high, n + 3)
        else:
            n = (low + high) // 2
    return best


_MOE_FLAG = ("--n-cpu-moe", "-ncmoe")


def server_command(cmd: str, ctx: int | None = None, keep_moe: bool = False) -> tuple[list[str] | None, str]:
    """
    Split a llama-swap cmd into words, ready to run with other --n-cpu-moe values.
    Returns (words, model path), or (None, why this can't be tuned).
    """
    lines = [line for line in cmd.replace("\\\n", " ").splitlines() if not line.lstrip().startswith("#")]
    try:
        words = shlex.split(" ".join(lines))
    except ValueError as error:
        return None, f"can't parse this model's command: {error}"
    server = next((i for i, w in enumerate(words) if os.path.basename(w) == "llama-server"), None)
    if server is None:
        return None, "this entry does not run llama-server, so it can't be tuned"
    if any("${" in w and w != "${PORT}" for w in words):
        return None, "this entry uses macros; tune its model file instead: llamactl tune /path/model.gguf"
    path, result, i = "", words[:server + 1], server + 1
    while i < len(words):
        word = words[i]
        value = words[i + 1] if i + 1 < len(words) else ""
        if word in _MOE_FLAG and not keep_moe:
            i += 2
            continue
        if word in ("-m", "--model"):
            path = value
        if word in ("-c", "--ctx-size") and ctx:
            result += [word, str(ctx)]
            i += 2
            continue
        result.append(word)
        i += 1
    return (result, path) if path else (None, "this entry has no local model file (-m)")


class OutOfMemory(RuntimeError):
    pass


@contextmanager
def trial_server(command: list[str], port: int, env: dict[str, str]) -> Iterator[SwapClient]:
    """Run a llama-server on a private port until the block ends; raises if it does not start."""
    run_env = {**os.environ, **env}
    for secret in ("LLAMA_API_KEY", "LLAMA_SWAP_API_KEY"):
        run_env.pop(secret, None)
    with tempfile.TemporaryFile() as output:
        process = subprocess.Popen([w.replace("${PORT}", str(port)) for w in command], env=run_env,
                                   stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 900
            client = SwapClient(f"http://127.0.0.1:{port}")
            while client.health() != 200:
                if process.poll() is not None:
                    output.seek(0)
                    text = output.read().decode(errors="replace")
                    if re.search(r"out of memory|failed to allocate|unable to allocate|cudaMalloc", text, re.I):
                        raise OutOfMemory("not enough GPU memory")
                    raise RuntimeError("llama-server failed for another reason than memory:\n"
                                       + "\n".join(text.strip().splitlines()[-8:]))
                if time.monotonic() > deadline:
                    raise RuntimeError("the model did not load within 15 minutes")
                time.sleep(1)
            yield client
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            time.sleep(1)


SPEED_PROMPTS = ("Explain how a car engine works in about 300 words.",
                 "Write a Python function that reads a CSV file and returns its rows as dictionaries.")


def measure_speed(command: list[str], env: dict[str, str]) -> float:
    """Tokens per second for a model's command, over an explanation and some code."""
    with trial_server(command, free_port(), env) as client:
        tokens = seconds = 0.0
        for number, prompt in enumerate(("Hello", *SPEED_PROMPTS)):
            code, body = client._post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                "max_tokens": 256 if number else 8}, timeout=900)
            timings = json.loads(body).get("timings", {}) if code == 200 else {}
            if not timings.get("predicted_per_second"):
                raise RuntimeError(f"it loaded, but did not answer (HTTP {code})")
            if number:                       # the first request only warms up
                tokens += timings["predicted_n"]
                seconds += timings["predicted_n"] / timings["predicted_per_second"]
    return tokens / seconds


def tune_moe(model_path: str, server_bin: str, ctx: int = 16384, gpu_index: int = 0,
             headroom_mb: int = cfg.HEADROOM_MB, log=print, dry_run: bool = False,
             command: list[str] | None = None, env: dict[str, str] | None = None) -> TuneResult | None:
    """
    Load the model with different --n-cpu-moe values on a private port and find the
    smallest that leaves `headroom_mb` free on one GPU. Measures speed on the way.
    `command` is a configured model's own command (see server_command), so that all
    its other settings count; without it, llamactl's defaults for this model are used.
    """
    try:
        info = cfg.gguf.model_info(model_path)
    except (OSError, ValueError) as error:
        log(f"can't read {model_path}: {error}")
        return None
    if not info.is_moe:
        log("this is not a mixture-of-experts model, so there is nothing to tune. "
            "To make it faster, try: llamactl models edit <name> --helper on")
        return None
    total = gpu_mem_total_mb(gpu_index)
    if not total and not dry_run:
        log(f"can't read the memory of GPU {gpu_index}")
        return None
    layers = info.layers or cfg.UNKNOWN_MOE_LAYERS
    spec = cfg.ModelSpec("tune", model_path, cfg.ModelType.MOE, ctx=ctx, jinja=True)
    if command:
        given = next((command[i + 1] for i, w in enumerate(command[:-1])
                      if w in ("-c", "--ctx-size") and i and command[i - 1] != "taskset"), "")
        spec.ctx = int(given) if given.isdigit() else ctx
    need = info.file_bytes // (1024 * 1024) + cfg.COMPUTE_MB + cfg.estimate_kv_mb(info, spec.ctx, spec.kv_quant)
    guess = cfg.estimate_n_cpu_moe(need, layers, (total or 12282) - headroom_mb) or 0
    features = cfg.server_features(server_bin)
    port = free_port() if not dry_run else 9997
    results: dict[int, TuneResult] = {}

    def trial_command(n: int) -> list[str]:
        if command:
            return [str(port) if w in ("${PORT}", "'${PORT}'") else w for w in command] + ["--n-cpu-moe", str(n)]
        trial = replace(spec, n_cpu_moe=n, in_ram=n > 0, ngl=99)
        return [server_bin, "-m", model_path, "--host", "127.0.0.1", "--port", str(port),
                *shlex.split(" ".join(trial.flag_lines(features)))]

    if dry_run:
        log(f"[DRY] CUDA_VISIBLE_DEVICES={gpu_index} " + " ".join(trial_command(guess)))
        log(f"[DRY] then try other values between 0 and {layers}, keeping {headroom_mb} MiB free")
        return TuneResult(guess)

    def fits(n: int) -> bool:
        log(f"  {n} layers' experts in RAM: loading…")
        try:
            with trial_server(trial_command(n), port, {**(env or {}), "CUDA_VISIBLE_DEVICES": str(gpu_index),
                                                       "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}) as client:
                code, body = client._post("/completion", {"prompt": "Write a short story about a lighthouse.",
                                                          "n_predict": 96, "temperature": 0}, timeout=600)
                used = gpu_mem_used_mb(gpu_index)
        except OutOfMemory:
            log("    out of memory")
            return False
        if code != 200 or used is None or total is None:
            log("    loaded, but could not answer a request")
            return False
        speed = json.loads(body).get("timings", {}).get("predicted_per_second")
        result = TuneResult(n, used, total - used, speed)
        enough = result.free_mb >= headroom_mb
        log(f"    {result.free_mb} MiB free, {speed or 0:.1f} tokens/s" + ("" if enough else ": too tight"))
        if enough:
            results[n] = result
        return enough

    log(f"{Path(model_path).name}: {layers} layers, GPU {gpu_index} with {total} MiB")
    try:
        best = smallest_that_fits(fits, 0, layers, guess)
    except RuntimeError as error:
        log(str(error))
        return None
    if best is None:
        log("nothing fits, even with every layer's experts in RAM; use a smaller context or quantization")
        return None
    return results[best]
