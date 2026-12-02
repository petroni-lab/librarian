"""The skill's update notice: installed copy vs the ``main`` tree GitHub returns."""

from __future__ import annotations

import http.client
import io
import json
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "skills" / "librarian" / "scripts"))

import _update_check  # noqa: E402
from _update_check import check_for_update  # noqa: E402

# Watched paths plus one that is not, to check that docs changing on main stay silent.
PATHS = ["librarian", "skills/librarian", "pyproject.toml", "uv.lock", "README.MD"]


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True).stdout


@pytest.fixture
def installed(tmp_path: Path) -> Path:
    # An installed copy is HEAD's files, as a host's plugin cache holds them.
    archive = _git("archive", "--format=tar", "HEAD", *PATHS)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(tmp_path, filter="data")
        else:
            tar.extractall(tmp_path)
    return tmp_path


@pytest.fixture
def github_main(monkeypatch: pytest.MonkeyPatch) -> None:
    # GitHub's tree for main, with git's own blob ids for HEAD.
    tree = []
    for line in _git("ls-tree", "-r", "HEAD", *PATHS).decode().splitlines():
        meta, path = line.split("\t", 1)
        _mode, kind, sha = meta.split()
        tree.append({"path": path, "type": kind, "sha": sha})
    body = json.dumps({"tree": tree, "truncated": False}).encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(body))


def _append(path: Path) -> None:
    path.write_text(path.read_text(encoding="utf-8") + "\n# local change\n", encoding="utf-8")


def _to_crlf(path: Path) -> None:
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))


@pytest.mark.parametrize(
    ("change", "expect_notice"),
    [
        (lambda root: None, False),
        # A Windows checkout with core.autocrlf=true has CRLF text files.
        (lambda root: _to_crlf(root / "skills/librarian/scripts/search.py"), False),
        (lambda root: _append(root / "README.MD"), False),
        (lambda root: _append(root / "librarian/agent.py"), True),
        (lambda root: _append(root / "skills/librarian/SKILL.md"), True),
        (lambda root: (root / "uv.lock").unlink(), True),
    ],
    ids=["current", "crlf", "docs-only", "package", "skill", "missing-file"],
)
def test_notice_only_when_a_watched_file_differs(
    installed: Path, github_main: None, change: Callable[[Path], None], expect_notice: bool
) -> None:
    change(installed)
    notice = check_for_update(installed)
    assert (notice is not None) == expect_notice
    if expect_notice:
        assert "UPDATE AVAILABLE" in notice


def test_prefix_sibling_of_watched_file_is_ignored(
    installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A file on main sharing the prefix of a watched top-level file must not match.
    tree = [
        {"path": "pyproject.toml.bak", "type": "blob", "sha": "0" * 40},
        {"path": "uv.lock.old", "type": "blob", "sha": "0" * 40},
    ]
    body = json.dumps({"tree": tree, "truncated": False}).encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(body))
    assert check_for_update(installed) is None


@pytest.mark.parametrize(
    "response_factory",
    [
        lambda: (_ for _ in ()).throw(urllib.error.URLError("network is unreachable")),
        lambda: (_ for _ in ()).throw(http.client.IncompleteRead(b"partial")),
        lambda: io.BytesIO(b"null"),
        lambda: io.BytesIO(json.dumps({"tree": None}).encode()),
        lambda: io.BytesIO(json.dumps({"tree": [{"type": "blob"}]}).encode()),
    ],
    ids=["url-error", "http-exception", "non-dict-json", "null-tree", "malformed-entry"],
)
def test_advisory_failures_give_no_notice(
    installed: Path,
    monkeypatch: pytest.MonkeyPatch,
    response_factory: Callable[[], io.BytesIO],
) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: response_factory())
    _append(installed / "librarian/agent.py")
    assert check_for_update(installed) is None


def test_unreadable_local_file_gives_no_notice(
    installed: Path, github_main: None
) -> None:
    target = installed / "librarian/agent.py"
    target.chmod(0o000)
    try:
        assert check_for_update(installed) is None
    finally:
        target.chmod(0o644)


def test_start_update_check_returns_none_when_stalled(
    installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unblock = threading.Event()

    def slow_urlopen(url: object, timeout: float) -> io.BytesIO:
        unblock.wait(timeout=5)
        return io.BytesIO(b'{"tree": []}')

    monkeypatch.setattr(urllib.request, "urlopen", slow_urlopen)
    started = time.monotonic()
    wait = _update_check.start_update_check(installed, timeout_seconds=0.05)
    try:
        assert wait() is None
        assert time.monotonic() - started < 1.0
    finally:
        unblock.set()
