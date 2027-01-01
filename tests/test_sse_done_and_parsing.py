"""Regression tests for SSE [DONE] sentinel exactness and data parsing."""

import asyncio
import json
import os
import tempfile

# Isolate credentials dir before importing router singleton (avoid creating REPO_ROOT/.codebuddy_creds).
_creds_tmp = tempfile.mkdtemp(prefix="cb_router_test_creds_")
os.environ["CODEBUDDY_CREDS_DIR"] = _creds_tmp
import config
config._config_cache["CODEBUDDY_CREDS_DIR"] = _creds_tmp

from src.codebuddy_router import CodeBuddyStreamService, parse_sse_line


class _FakeResponse:
    status_code = 200

    def __init__(self, chunks):
        self._chunks = chunks

    async def aiter_text(self, chunk_size=8192):
        for c in self._chunks:
            yield c


class _FakeStreamCtx:
    def __init__(self, chunks):
        self._chunks = chunks

    async def __aenter__(self):
        return _FakeResponse(self._chunks)

    async def __aexit__(self, *exc):
        return False


class _FakeClient:
    def __init__(self, chunks):
        self._chunks = chunks

    def stream(self, method, url, json=None, headers=None):
        return _FakeStreamCtx(self._chunks)


def _run_stream(monkeypatch, upstream_chunks):
    svc = CodeBuddyStreamService()
    fake_client = _FakeClient(upstream_chunks)
    monkeypatch.setattr("src.codebuddy_router.get_http_client", _fake_get_client(fake_client))

    async def _collect():
        resp = await svc.handle_stream_response({"model": "m"}, {})
        out = []
        async for item in resp.body_iterator:
            if isinstance(item, bytes):
                item = item.decode("utf-8")
            out.append(item)
        return "".join(out)

    raw = asyncio.run(_collect())
    payloads = []
    for line in raw.split("\n"):
        line = line.strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            payloads.append("[DONE]")
        else:
            payloads.append(json.loads(body))
    return payloads


def _fake_get_client(client):
    async def _get():
        return client
    return _get


def _chunk_obj(content, finish=None):
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "codebuddy-model",
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": finish}],
    }


def test_done_literal_inside_content_does_not_truncate_stream(monkeypatch):
    c1 = "data: " + json.dumps(_chunk_obj("before ")) + "\n\n"
    # Literal [DONE] inside the model's text payload must not end the SSE stream.
    c2 = "data: " + json.dumps(_chunk_obj("token [DONE] marker after")) + "\n\n"
    c3 = "data: " + json.dumps(_chunk_obj("", finish="stop")) + "\n\n"
    done = "data: [DONE]\n\n"
    payloads = _run_stream(monkeypatch, [c1 + c2, c3 + done])
    texts = [p["choices"][0]["delta"].get("content", "") for p in payloads if isinstance(p, dict)]
    assert "before token [DONE] marker after" == "".join(texts)
    assert payloads[-1] == "[DONE]"


def test_sse_data_colon_without_space_is_parsed_and_normalized(monkeypatch):
    raw_line = "data:" + json.dumps(_chunk_obj("hello-no-space"))
    payloads = _run_stream(monkeypatch, [raw_line + "\n\n" + "data: [DONE]\n\n"])
    dicts = [p for p in payloads if isinstance(p, dict)]
    assert any(d.get("model") == "codebuddy-model" for d in dicts)
    assert payloads[-1] == "[DONE]"


def test_malformed_data_line_is_not_forwarded_raw_into_openai_stream(monkeypatch):
    good = "data: " + json.dumps(_chunk_obj("ok")) + "\n\n"
    bad = "data: {this is not valid json\n\n"
    payloads = _run_stream(monkeypatch, [good + bad + "data: [DONE]\n\n"])
    assert isinstance(payloads[-1], str) and payloads[-1] == "[DONE]"
    texts = [p["choices"][0]["delta"].get("content", "") for p in payloads if isinstance(p, dict)]
    assert "".join(texts) == "ok"


def test_parse_sse_line_handles_optional_single_space():
    obj = {"choices": [{"delta": {"content": "x"}}]}
    assert parse_sse_line("data:" + json.dumps(obj)) == obj
    assert parse_sse_line("data: " + json.dumps(obj)) == obj
