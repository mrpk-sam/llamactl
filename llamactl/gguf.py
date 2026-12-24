"""Read the metadata header of a GGUF file (no tensors, standard library only)."""
from __future__ import annotations

import functools
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

# GGUF value types
_SCALARS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
    10: "<Q", 11: "<q", 12: "<d",
}
_STRING, _ARRAY = 8, 9
MAX_KEYS = 100_000
MAX_STRING = 1 << 24
MAX_LAYERS = 1024


@dataclass
class ModelInfo:
    architecture: str = ""
    name: str = ""
    layers: int | None = None
    experts: int | None = None
    experts_used: int | None = None
    context_length: int | None = None
    nextn_layers: int = 0  # multi-token-prediction (MTP) layers, used by draft-mtp
    embedding: int | None = None
    heads: int | None = None
    kv_heads: int | None = None
    key_length: int | None = None
    file_bytes: int = 0
    can_think: bool = False  # the chat template has a switch for thinking
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_moe(self) -> bool:
        return bool(self.experts and self.experts > 1)

    @property
    def max_loops(self) -> int:
        """How often a looped model can go through its middle layers; 0 for ordinary models."""
        value = self.metadata.get(f"{self.architecture}.loop_conditioning.max_loops")
        return value if isinstance(value, int) else 0

    def to_dict(self) -> dict:
        return {
            "architecture": self.architecture,
            "name": self.name,
            "layers": self.layers,
            "experts": self.experts,
            "experts_used": self.experts_used,
            "context_length": self.context_length,
            "nextn_layers": self.nextn_layers,
            "file_bytes": self.file_bytes,
            "is_moe": self.is_moe,
        }


def _read(handle: BinaryIO, fmt: str):
    size = struct.calcsize(fmt)
    data = handle.read(size)
    if len(data) != size:
        raise ValueError("truncated GGUF header")
    return struct.unpack(fmt, data)[0]


def _string(handle: BinaryIO, keep: bool = True) -> str | None:
    length = _read(handle, "<Q")
    if length > MAX_STRING:
        raise ValueError("GGUF string is too long")
    if not keep:
        handle.seek(length, 1)
        return None
    return handle.read(length).decode("utf-8", errors="replace")


def _value(handle: BinaryIO, kind: int, keep: bool) -> Any:
    if kind in _SCALARS:
        return _read(handle, _SCALARS[kind])
    if kind == _STRING:
        return _string(handle, keep)
    if kind == _ARRAY:
        item_kind = _read(handle, "<I")
        count = _read(handle, "<Q")
        if item_kind in _SCALARS and count <= MAX_LAYERS:       # one number per layer
            return [_read(handle, _SCALARS[item_kind]) for _ in range(count)]
        if item_kind in _SCALARS:  # skip fixed-size arrays in one seek
            handle.seek(struct.calcsize(_SCALARS[item_kind]) * count, 1)
        else:
            for _ in range(count):
                _value(handle, item_kind, False)
        return None  # vocabularies are not kept
    raise ValueError(f"unknown GGUF value type {kind}")


def read_metadata(path: str | Path) -> dict[str, Any]:
    with open(path, "rb") as handle:
        if handle.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version = _read(handle, "<I")
        if version < 2:
            raise ValueError(f"GGUF version {version} is not supported")
        _read(handle, "<Q")  # tensor count
        keys = _read(handle, "<Q")
        if keys > MAX_KEYS:
            raise ValueError("too many GGUF metadata keys")
        metadata: dict[str, Any] = {}
        for _ in range(keys):
            key = _string(handle) or ""
            kind = _read(handle, "<I")
            value = _value(handle, kind, True)
            if value is not None:
                metadata[key] = value
        return metadata


def split_size(path: Path) -> int:
    """Total size of a model, all shards of a split GGUF included."""
    name = path.name
    marker = name.rfind("-00001-of-")
    if marker < 0:
        return path.stat().st_size
    prefix = name[:marker]
    return sum(item.stat().st_size for item in path.parent.glob(f"{prefix}-*-of-*.gguf"))


def model_info(path: str | Path) -> ModelInfo:
    path = Path(path)
    metadata = read_metadata(path)
    arch = str(metadata.get("general.architecture", ""))

    def number(key: str) -> int | None:
        value = metadata.get(f"{arch}.{key}")
        return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    return ModelInfo(
        architecture=arch,
        name=str(metadata.get("general.name", "")),
        layers=number("block_count"),
        experts=number("expert_count"),
        experts_used=number("expert_used_count"),
        context_length=number("context_length"),
        nextn_layers=number("nextn_predict_layers") or 0,
        embedding=number("embedding_length"),
        heads=number("attention.head_count"),
        kv_heads=number("attention.head_count_kv"),
        key_length=number("attention.key_length"),
        file_bytes=split_size(path),
        can_think="enable_thinking" in str(metadata.get("tokenizer.chat_template", "")),
        metadata={k: v for k, v in metadata.items() if not k.startswith("tokenizer.")},
    )


def cached_info(path: str | Path) -> ModelInfo:
    """model_info, remembered until the file changes."""
    stat = Path(path).stat()
    return _cached(str(path), stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=64)
def _cached(path: str, _changed: int, _size: int) -> ModelInfo:
    return model_info(path)
