"""Tests for lowering the httpx client logger to WARNING in web.py.

Importing web has side effects (config load + token manager singleton), so every
assertion runs in a clean child interpreter with an isolated credential dir and
working directory; the parent process only asserts on the child's JSON result and
that no files were created inside the repository.
"""
import json
import logging
import os
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULT_MARKER = "Q5_RESULT:"

CHILD_CODE = r"""
import json
import logging
import sys

creds_dir = sys.argv[1]

import config
config._config_cache["CODEBUDDY_CREDS_DIR"] = creds_dir

import web
from src.codebuddy_token_manager import codebuddy_token_manager

payload = {
    "root_level": logging.getLogger().level,
    "httpx_level": logging.getLogger("httpx").level,
    "httpx_info_enabled": logging.getLogger("httpx").isEnabledFor(logging.INFO),
    "httpx_warning_enabled": logging.getLogger("httpx").isEnabledFor(logging.WARNING),
    "token_manager_creds_dir": codebuddy_token_manager.creds_dir,
}
print("Q5_RESULT:" + json.dumps(payload))
"""


def _snapshot(root: pathlib.Path):
    paths = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for name in dirnames + filenames:
            paths.add(str(pathlib.Path(dirpath, name).relative_to(root)))
    return paths


def test_import_web_sets_httpx_warning_and_keeps_root_info(tmp_path):
    work_dir = tmp_path / "cwd"
    work_dir.mkdir()
    creds_dir = tmp_path / "creds"

    before = _snapshot(REPO_ROOT)

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith("CODEBUDDY_")
    }
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    proc = subprocess.run(
        [sys.executable, "-c", CHILD_CODE, str(creds_dir)],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"child failed rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    result_lines = [
        line for line in proc.stdout.splitlines() if line.startswith(RESULT_MARKER)
    ]
    assert len(result_lines) == 1, (
        f"expected one result line\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    payload = json.loads(result_lines[0][len(RESULT_MARKER):])

    assert payload["root_level"] == logging.INFO, payload
    assert payload["httpx_level"] == logging.WARNING, payload
    assert payload["httpx_info_enabled"] is False, payload
    assert payload["httpx_warning_enabled"] is True, payload

    # Credential override must point into tmp_path, and importing web must not
    # create credential dirs or any other files inside the repository.
    assert os.path.normcase(os.path.abspath(payload["token_manager_creds_dir"])) == os.path.normcase(
        os.path.abspath(str(creds_dir))
    ), payload
    assert creds_dir.is_dir()
    assert not (REPO_ROOT / ".codebuddy_creds").exists()

    after = _snapshot(REPO_ROOT)
    assert after == before, f"importing web created unexpected files: {sorted(after - before)}"
