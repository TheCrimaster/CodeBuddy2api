"""Regression tests for safe SSE stream retry and premature EOF handling."""

import asyncio
import json
import os
import tempfile

_creds_tmp = tempfile.mkdtemp(prefix="cb_retry_test_creds_")
os.environ["CODEBUDDY_CREDS_DIR"] = _creds_tmp
import config
config._config_cache["CODEBUDDY_CREDS_DIR"] = _creds_tmp

import httpx
import pytest
from src.codebuddy_router import CodeBuddyStreamService


class _ScriptedResponse:
    def __init__(self, steps):
        self.status_code = 200
        self._steps = steps

    async def aiter_text(self, chunk_size=8192):
        for item in self._steps:
            if isinstance(item, Exception):
                raise item
            yield item


class _ScriptedStreamCtx:
    def __init__(self, owner):
        self._owner = owner

    async def __aenter__(self):
        self._owner["calls"] += 1
        idx = min(self._owner["calls"] - 1, len(self._owner["scripts"]) - 1)
        return _ScriptedResponse(self._owner["scripts"][idx])

    async def __aexit__(self, *exc):
        return False


class _ScriptedClient:
    def __init__(self, scripts):
        self.state = {"calls": 0, "scripts": scripts}

    def stream(self, *args, **kwargs):
        return _ScriptedStreamCtx(self.state)


def _chunk_line(text):
    obj = {
        "id": "c1",
        "model": "m",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
    }
    return "data: " + json.dumps(obj) + "\n\n"


def _collect_stream(monkeypatch, scripts, max_retries=3):
    client = _ScriptedClient(scripts)
    monkeypatch.setattr("src.codebuddy_router.get_http_client", _make_get(client))
    svc = CodeBuddyStreamService()
    svc.connection_manager.max_retries = max_retries
    svc.connection_manager.retry_delay = 0.0

    async def _go():
        out = []
        try:
            resp = await svc.handle_stream_response({"model": "m"}, {})
            async for c in resp.body_iterator:
                out.append(c.decode("utf-8") if isinstance(c, bytes) else c)
        except Exception as e:
            out.append("EXC:" + type(e).__name__)
        return "".join(out), client.state["calls"]

    return asyncio.run(_go())


def _make_get(client):
    async def _get():
        return client
    return _get


def test_premature_eof_without_done_is_not_treated_as_clean_success(monkeypatch):
    # Upstream ends cleanly at TCP level but never sends [DONE].
    raw, calls = _collect_stream(monkeypatch, [[_chunk_line("partial-only")] * 2])
    assert calls == 1, f"already-emitted partial stream must not be re-requested, got {calls} calls"
    assert "stream_interrupted" in raw, f"client must be told stream is incomplete, got: {raw}"


def test_midstream_reset_after_partial_output_does_not_replay_request(monkeypatch):
    scripts = [
        [_chunk_line("FIRST-PART"), httpx.ReadError("connection reset mid-body")],
        [_chunk_line("SHOULD_NEVER_APPEAR")],
    ]
    raw, calls = _collect_stream(monkeypatch, scripts)
    assert calls == 1, f"must not replay model request after partial output was sent, calls={calls}"
    assert "SHOULD_NEVER_APPEAR" not in raw
    assert "FIRST-PART" in raw
    assert "stream_interrupted" in raw


def test_pre_output_connect_failure_retries_silently_without_error_frame(monkeypatch):
    scripts = [
        [httpx.ConnectError("connection refused before any byte")],
        [_chunk_line("fresh-ok"), "data: [DONE]\n\n"],
    ]
    raw, calls = _collect_stream(monkeypatch, scripts)
    assert calls == 2, f"expected 1 silent retry before output, got calls={calls}"
    assert "connection_retry" not in raw
    assert "fresh-ok" in raw
    # every non-DONE payload must be valid JSON without a synthetic error frame
    for line in raw.splitlines():
        if line.startswith("data:") and line[5:].strip() != "[DONE]":
            obj = json.loads(line[5:].strip())
            assert "error" not in obj


def test_exhausted_pre_output_retries_surface_terminal_error(monkeypatch):
    scripts = [[httpx.ConnectError("down")]]
    raw, calls = _collect_stream(monkeypatch, scripts, max_retries=2)
    assert calls == 3
    assert "connection_failed" in raw or "EXC:" in raw
