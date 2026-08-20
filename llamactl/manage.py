"""
Manager operations for llamactl — the daily-driver toolkit.

These replace the shell aliases built during bring-up (addmodel/freegpu/clearvram/
modelcheck) and add the live --n-cpu-moe tuner that automates the binary-search
we did by hand (gpt-oss=8, 35B=24) against real nvidia-smi.

Everything talks to a running llama-swap over HTTP and edits config.yaml in place
(with backup). GPU-touching ops (tuner) shell out to the real llama-server; those
are the parts that can only be exercised on the target box.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import yaml  # PyYAML; used to safely round-trip config.yaml

from . import config as cfg


# ----------------------------------------------------------------------------
# Talking to llama-swap
# ----------------------------------------------------------------------------
@dataclass
class SwapClient:
    base_url: str = "http://localhost:8080"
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

    def list_models(self) -> list[str]:
        code, body = self._get("/v1/models")
        if code != 200:
            return []

    def health(self) -> int:
        code, _ = self._get("/health", timeout=2)
        return code
        try:
            data = json.loads(body)
            return [m["id"] for m in data.get("data", [])]
        except (json.JSONDecodeError, KeyError):
            return []

    def unload_all(self) -> bool:
        code, _ = self._post("/api/models/unload")
        return code in (200, 204)

    def unload(self, model: str) -> bool:
        code, _ = self._post(f"/api/models/unload/{model}")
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
               if isinstance(client, ServerPool) else [0])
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
    time.sleep(1)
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
QUANT_SUFFIXES = ["-Q4_K_M", "-Q5_K_M", "-Q6_K", "-Q8_0", "-UD-Q4_K_XL",
                  "-Q4_K_S", "-Q3_K_M", "-MXFP4", "-mxfp4", "-q8_0", "-q4_k_m"]
HF_API_BASE = "https://huggingface.co/api"
HF_BASE = "https://huggingface.co"
_GGUF_SHARD = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)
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
    """One directly downloadable, single-file GGUF search result."""
    repo_id: str
    filename: str
    url: str
    revision: str
    size_bytes: int | None = None
    downloads: int = 0

    @property
    def quantization(self) -> str:
        match = _QUANT.search(self.filename)
        return match.group(1).upper() if match else "GGUF"

    @property
    def display_label(self) -> str:
        size = format_file_size(self.size_bytes)
        return f"{self.filename}  ({self.quantization}, {size}) — {self.repo_id}"


def format_file_size(size_bytes: int | None) -> str:
    if size_bytes is None:
        return "size unknown"
    size = float(size_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size_bytes} B"


def _hf_get_json(url: str, timeout: int = 20):
    request = urllib.request.Request(url, headers={"User-Agent": "llamactl/0.1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Hugging Face returned HTTP {error.code}") from error
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RuntimeError(f"could not reach Hugging Face: {error}") from error


def _is_standalone_gguf(filename: str) -> bool:
    lower = filename.lower()
    return (
        lower.endswith(".gguf")
        and not _GGUF_SHARD.search(filename)
        and not any(word in lower for word in ("mmproj", "projector", "adapter"))
    )


def search_hf_gguf(query: str, limit: int = 40, repo_limit: int = 8) -> list[HFGGUFFile]:
    """
    Search public Hugging Face model repos and return standalone GGUF files.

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
        if not isinstance(model, dict) or model.get("private") or model.get("gated"):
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
        names = [name for name in names if _is_standalone_gguf(name)]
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
                size_bytes=sizes.get(filename),
                downloads=downloads,
            ))
            if len(results) >= limit:
                return results
    return results


def derive_model_name(filename: str) -> str:
    """Strip .gguf + quant suffix, lowercase, tidy separators. Mirrors the alias."""
    name = filename
    if name.lower().endswith(".gguf"):
        name = name[:-5]
    stripped = _QUANT_SUFFIX.sub("", name)
    if stripped != name:
        name = stripped
    else:
        for suf in QUANT_SUFFIXES:
            if name.endswith(suf):
                name = name[: -len(suf)]
                break
    name = name.lower().replace("_", "-").replace(".", "-")
    # collapse repeats
    name = re.sub(r"-{2,}", "-", name).strip("-")
    return name


def gguf_filename_from_url(url: str) -> str:
    """Return the decoded filename from a direct or generated GGUF URL."""
    return Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).name


def is_gguf_url(value: str) -> bool:
    parsed = urllib.parse.urlparse(value)
    return parsed.scheme in ("http", "https") and parsed.path.lower().endswith(".gguf")


def download_gguf(url: str, models_dir: str, log=print, dry_run: bool = False) -> str | None:
    """
    wget -c the file into models_dir. Returns the local path, or None on failure.
    We ALWAYS download to a local path and pin -m to it — never bare -hf (repo drift
    is the bug that broke gpt-oss when the repo added eagle3 drafts).
    """
    filename = gguf_filename_from_url(url)
    if not filename.lower().endswith(".gguf"):
        log("download URL does not point to a .gguf file")
        return None
    dest = str(Path(models_dir) / filename)
    if dry_run:
        log(f"[DRY] wget -c -O {dest} {url}")
        return dest
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    log(f"downloading {filename} …")
    out = subprocess.run(["wget", "-c", "-O", dest, url],
                         capture_output=True, text=True, check=False)
    if out.returncode != 0:
        log(f"download failed: {out.stderr[-300:]}")
        return None
    return dest


def verify_gguf_header(path: str) -> bool:
    """Cheap corruption check: GGUF magic is 'GGUF' at byte 0."""
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def add_model_to_config(
    config_path: str,
    spec: cfg.ModelSpec,
    server_bin: str,
    log=print,
    dry_run: bool = False,
) -> bool:
    """
    Insert a new model stanza into config.yaml, preserving apiKeys and existing
    models. Dup-safe: refuses if the name already exists. Backs up first.
    """
    p = Path(config_path)
    if not p.exists():
        log(f"config not found: {config_path}")
        return False

    doc = yaml.safe_load(p.read_text()) or {}
    models = doc.get("models", {})
    if spec.name in models:
        log(f"'{spec.name}' already in config — skipping (edit it instead)")
        return False

    # Build the stanza as a dict matching llama-swap's schema
    stanza = {
        "cmd": spec.build_cmd(server_bin) + "\n",  # block scalar
        "ttl": spec.ttl,
    }
    if spec.health_timeout and spec.health_timeout != 120:
        stanza["healthCheckTimeout"] = spec.health_timeout
    models[spec.name] = stanza
    doc["models"] = models

    if dry_run:
        log(f"[DRY] would add stanza '{spec.name}' to {config_path}")
        log("---- generated cmd ----")
        log(spec.build_cmd(server_bin))
        return True

    # backup
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    shutil.copy2(config_path, f"{config_path}.bak-{ts}")

    # Re-render via our own renderer to keep the nice multi-line cmd formatting,
    # rather than PyYAML's default flow style which mangles the cmd block.
    specs = _reparse_specs(doc, server_bin)
    # ensure our new spec is represented exactly as built
    rendered = _render_from_doc(doc, server_bin)
    p.write_text(rendered)
    log(f"added '{spec.name}' and wrote {config_path} (backup .bak-{ts})")
    return True


def _reparse_specs(doc: dict, server_bin: str):
    """Placeholder for future round-trip fidelity; not needed for append path."""
    return doc.get("models", {})


def _render_from_doc(doc: dict, server_bin: str) -> str:
    """
    Render a full config.yaml from a parsed doc, keeping apiKeys and using a
    clean multi-line cmd block for each model. We reconstruct the cmd string as
    stored (already a full command) and re-wrap it.
    """
    lines: list[str] = []
    if "apiKeys" in doc and doc["apiKeys"]:
        lines.append("apiKeys:")
        for k in doc["apiKeys"]:
            lines.append(f'  - "{k}"')
        lines.append("")
    lines.append("models:")
    for name, stanza in doc.get("models", {}).items():
        lines.append(f'  "{name}":')
        lines.append("    cmd: |")
        cmd = (stanza.get("cmd") or "").strip()
        for chunk in cfg._wrap_cmd(cmd):
            lines.append(f"      {chunk}")
        lines.append(f"    ttl: {stanza.get('ttl', 600)}")
        if "healthCheckTimeout" in stanza:
            lines.append(f"    healthCheckTimeout: {stanza['healthCheckTimeout']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def remove_model_from_config(config_path: str, name: str, log=print, dry_run: bool = False) -> bool:
    p = Path(config_path)
    doc = yaml.safe_load(p.read_text()) or {}
    if name not in doc.get("models", {}):
        log(f"'{name}' not in config")
        return False
    if dry_run:
        log(f"[DRY] would remove '{name}' from {config_path}")
        return True
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    shutil.copy2(config_path, f"{config_path}.bak-{ts}")
    del doc["models"][name]
    p.write_text(_render_from_doc(doc, ""))
    log(f"removed '{name}' (backup .bak-{ts})")
    return True


# ----------------------------------------------------------------------------
# The --n-cpu-moe tuner — automates the manual binary search
# ----------------------------------------------------------------------------
@dataclass
class TuneResult:
    n_cpu_moe: int
    fit: bool
    vram_used_mb: int | None
    tokens_per_sec: float | None
    note: str = ""


def tune_moe(
    model_path: str,
    server_bin: str,
    ctx: int = 16384,
    vram_budget_mb: int | None = None,
    start: int = 8,
    step: int = 8,
    max_n: int = 48,
    headroom_mb: int = 1024,
    jinja: bool = True,
    log=print,
    dry_run: bool = False,
    gpu_index: int = 0,
) -> TuneResult | None:
    """
    Binary-ish search for the smallest --n-cpu-moe that fits with headroom.
    Launches llama-server on a scratch port, loads, measures VRAM, kills it.
    Lower n = more experts on GPU = faster but more VRAM. We want the smallest
    n that still leaves `headroom_mb` free — exactly the by-hand tune (gpt-oss=8,
    35B=24) but automated.

    Real execution needs a GPU; dry_run prints the plan.
    """
    if vram_budget_mb is None:
        vram_budget_mb = gpu_mem_total_mb(gpu_index) or 12282
    port = 9997

    def try_n(n: int) -> tuple[bool, int | None]:
        flags = [
            server_bin, "-m", model_path,
            "--host", "127.0.0.1", "--port", str(port),
            "-ngl", "99", "--n-cpu-moe", str(n), "-c", str(ctx),
            "--no-mmap", "-fa", "on",
        ]
        if jinja:
            flags.append("--jinja")
        cmd = f"CUDA_VISIBLE_DEVICES={gpu_index} " + " ".join(flags)
        if dry_run:
            log(f"[DRY] try n={n}: {cmd}")
            return True, None
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        proc = subprocess.Popen(flags, env=env, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        try:
            # wait for load (poll /health up to 120s)
            loaded = False
            for _ in range(120):
                time.sleep(1)
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as rsp:
                        if rsp.status == 200:
                            loaded = True
                            break
                except Exception:
                    if proc.poll() is not None:  # process died (OOM)
                        return False, None
            if not loaded:
                return False, None
            time.sleep(2)
            used = gpu_mem_used_mb(gpu_index)
            return True, used
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
            time.sleep(2)

    log(f"tuning --n-cpu-moe for {Path(model_path).name} "
        f"(budget {vram_budget_mb}MiB, headroom {headroom_mb}MiB)")
    best: TuneResult | None = None
    n = start
    while n <= max_n:
        ok, used = try_n(n)
        if dry_run:
            return TuneResult(n_cpu_moe=start, fit=True, vram_used_mb=None,
                              tokens_per_sec=None, note="(dry-run) plan only")
        if ok and used is not None:
            free = vram_budget_mb - used
            log(f"  n={n}: loaded, vram_used={used}MiB, free={free}MiB")
            if free >= headroom_mb:
                # fits with headroom — this is a candidate; try to go LOWER (faster)
                best = TuneResult(n, True, used, None, f"fits with {free}MiB free")
                if n == start:
                    # already at the lowest we tried; try even lower
                    lower = max(0, n - step)
                    if lower < n:
                        n = lower
                        continue
                break
            else:
                log(f"  n={n}: too tight ({free}MiB free) — raising")
                n += step
        else:
            log(f"  n={n}: failed to load (likely OOM) — raising")
            n += step
    return best
