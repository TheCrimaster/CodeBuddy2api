"""Regression tests for OpenAI tool-call message validation and payload copy safety."""

import os
import tempfile

_creds_tmp = tempfile.mkdtemp(prefix="cb_payload_test_creds_")
os.environ["CODEBUDDY_CREDS_DIR"] = _creds_tmp
import config
config._config_cache["CODEBUDDY_CREDS_DIR"] = _creds_tmp

import pytest
from fastapi import HTTPException
from src.codebuddy_router import RequestProcessor


def _tool_turn_messages():
    return [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "read file"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "Read", "arguments": '{"file_path":"a.py"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "file content"},
    ]


def test_validate_request_accepts_assistant_tool_calls_without_content():
    msgs = _tool_turn_messages()
    assert "content" not in msgs[2]
    RequestProcessor.validate_request({"model": "m", "messages": msgs})


def test_validate_request_accepts_explicit_null_content_tool_message():
    msgs = _tool_turn_messages()
    msgs[2]["content"] = None
    RequestProcessor.validate_request({"model": "m", "messages": msgs})


def test_validate_request_still_rejects_user_missing_content():
    with pytest.raises(HTTPException):
        RequestProcessor.validate_request({"model": "m", "messages": [{"role": "user"}]})


def test_prepare_payload_does_not_mutate_caller_message_dicts():
    orig = {
        "model": "m",
        "messages": [
            {"role": "system", "content": "Claude Code instructions"},
            {"role": "user", "content": "hello"},
        ],
    }
    prepared = RequestProcessor.prepare_payload(orig)
    assert orig["messages"][0]["content"] == "Claude Code instructions"
    assert prepared["messages"][0]["content"] != orig["messages"][0]["content"]


def test_prepare_payload_list_content_not_mutated_in_place():
    orig = {
        "model": "m",
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "Anthropic model prompt"}]},
            {"role": "user", "content": "hello"},
        ],
    }
    orig_copy = {"model": "m", "messages": [{"role": "system", "content": [{"type": "text", "text": "Anthropic model prompt"}]}, {"role": "user", "content": "hello"}]}
    RequestProcessor.prepare_payload(orig)
    assert orig["messages"][0]["content"][0]["text"] == orig_copy["messages"][0]["content"][0]["text"]
