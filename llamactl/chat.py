"""
A streamed chat with a model, and how fast it was.

llama-server reports its own timings with every piece of the answer; those are used
when present, and otherwise the speed is measured here.
"""
from __future__ import annotations

import http.client
import json
import socket
import time
import urllib.parse
from collections.abc import Iterator
from dataclasses import dataclass

from .manage import SwapClient


@dataclass
class Stats:
    prompt_tokens: int = 0              # read for this answer
    cached_tokens: int = 0              # already read for an earlier one
    prompt_rate: float | None = None    # tokens per second
    tokens: int = 0                     # written
    rate: float | None = None
    first: float | None = None          # seconds until the answer began, loading included

    @property
    def context(self) -> int:
        return self.prompt_tokens + self.cached_tokens + self.tokens

    def line(self, ctx: str = "") -> str:
        parts = [f"{self.rate:.1f} t/s"] if self.rate else []
        parts.append(f"{self.tokens} tokens")
        if self.prompt_rate:
            parts.append(f"prompt {self.prompt_rate:.0f} t/s")
        if self.first is not None:
            parts.append(f"first word {self.first:.1f} s")
        if ctx.isdigit() and int(ctx) and self.context:
            parts.append(f"context {100 * self.context / int(ctx):.0f}%")
        return " · ".join(parts)


class ChatError(RuntimeError):
    pass


class ChatStream:
    """One answer. Iterate for ("thinking" | "answer", text); cancel() from any thread."""

    def __init__(self, client: SwapClient, model: str, messages: list[dict]):
        self.client, self.model, self.messages = client, model, messages
        self.stats = Stats()
        self.cancelled = False
        self._socket: socket.socket | None = None

    def cancel(self) -> None:
        self.cancelled = True
        if self._socket:
            try:
                self._socket.shutdown(socket.SHUT_RDWR)     # wakes the reader; the server stops too
            except OSError:
                pass

    def __iter__(self) -> Iterator[tuple[str, str]]:
        url = urllib.parse.urlsplit(self.client.base_url)
        connection = http.client.HTTPConnection(url.hostname or "127.0.0.1", url.port or 80, timeout=900)
        try:
            connection.connect()
            self._socket = connection.sock
            if self.cancelled:
                return
            yield from self._read(connection)
        except (OSError, http.client.HTTPException) as error:
            if not self.cancelled:
                raise ChatError(f"lost the connection to the server: {error or type(error).__name__}") from error
        finally:
            connection.close()

    def _read(self, connection: http.client.HTTPConnection) -> Iterator[tuple[str, str]]:
        body = {"model": self.model, "messages": self.messages, "stream": True, "timings_per_token": True,
                "stream_options": {"include_usage": True}}
        began, first = time.monotonic(), 0.0
        connection.request("POST", "/v1/chat/completions", json.dumps(body),
                           {**self.client._headers(), "Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise ChatError(_reason(response.status, response.read(20000)))
        finished = False
        for raw in response:
            line = raw.decode(errors="replace").strip()
            if line == "data: [DONE]":
                finished = True
                break
            if not line.startswith("data:"):
                continue
            try:
                event = json.loads(line[5:])
            except ValueError:
                continue
            if event.get("error"):
                raise ChatError(_reason(0, line[5:].encode()))
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                finished = finished or bool(choice.get("finish_reason"))
                for kind, text in (("thinking", delta.get("reasoning_content")), ("answer", delta.get("content"))):
                    if text:
                        if self.stats.first is None:
                            first = time.monotonic()
                            self.stats.first = first - began
                        self.stats.tokens += 1
                        yield kind, text
            self._measure(event, first)
        if not finished and not self.cancelled:
            raise ChatError("the server stopped in the middle of the answer")

    def _measure(self, event: dict, first: float) -> None:
        stats, timings, usage = self.stats, event.get("timings"), event.get("usage")
        if timings:
            stats.prompt_tokens = int(timings.get("prompt_n") or 0)
            stats.cached_tokens = int(timings.get("cache_n") or 0)
            stats.prompt_rate = timings.get("prompt_per_second")
            stats.tokens = int(timings.get("predicted_n") or stats.tokens)
            stats.rate = timings.get("predicted_per_second") if stats.tokens > 1 else None
            return
        if usage:
            stats.tokens = int(usage.get("completion_tokens") or stats.tokens)
            if not stats.prompt_rate:
                stats.prompt_tokens = int(usage.get("prompt_tokens") or 0)
        elapsed = time.monotonic() - first
        if first and not stats.prompt_rate and stats.tokens > 1 and elapsed > 0.2 and not usage:
            stats.rate = (stats.tokens - 1) / elapsed


def _reason(status: int, body: bytes) -> str:
    """What the server says went wrong, in one line."""
    text = body.decode(errors="replace").strip()
    try:
        error = json.loads(text).get("error")
        text = str(error.get("message") if isinstance(error, dict) else error or text)
    except (ValueError, AttributeError):
        pass
    if status in (401, 403):
        return "the server refused the API key (start llamactl with sudo)"
    return (f"HTTP {status}: " if status else "") + (text[:300] or "no reason given")
