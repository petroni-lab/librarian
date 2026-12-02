"""Tell the user when the installed skill is behind the repository's ``main`` branch.

Plugin hosts (Claude Code, Codex) keep a cached copy of the repository and do not
refresh it unless the user turns on auto-update or runs an update command, and a
plugin cannot turn that on for them. So the skill compares its own files with
``main`` and prints one notice; it never updates itself.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

REPOSITORY = "petroni-lab/librarian"
BRANCH = "main"
TREE_URL = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{BRANCH}?recursive=1"
REQUEST_HEADERS = {
    "Accept": "application/vnd.github+json",
    "User-Agent": "embl-ai-librarian",
}
TIMEOUT_SECONDS = 5

# What the skill runs. Docs, tests and evals changing on main is no reason to update.
WATCHED_DIRS = ("librarian/", "skills/librarian/")
WATCHED_FILES = ("pyproject.toml", "uv.lock")

NOTICE = (
    f"[Librarian] UPDATE AVAILABLE: this installed copy differs from {REPOSITORY}@{BRANCH}."
    " Follow 'Updates' in SKILL.md."
)


def _git_blob_sha(path: Path) -> str:
    # Git's blob id. CRLF is folded to LF because a Windows clone with
    # core.autocrlf=true checks text out with CRLF; every watched file is text.
    data = path.read_bytes().replace(b"\r\n", b"\n")
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


def _is_watched(path: str) -> bool:
    # Match exact root files and directory prefixes so siblings like pyproject.toml.bak do not match.
    return path in WATCHED_FILES or path.startswith(WATCHED_DIRS)


def check_for_update(root: Path, timeout_seconds: float = TIMEOUT_SECONDS) -> str | None:
    """Compare the skill's files under ``root`` with the ``main`` branch on GitHub.

    Content is compared rather than commits because a host's plugin cache may be a
    plain copy without ``.git``. A clone with local edits also reads as differing,
    which is true. Any network, API or local-read failure returns ``None``: the
    notice is advisory and must never cost the user a search.

    :param root: The repository root the launcher runs from.
    :param timeout_seconds: Socket timeout for the GitHub API request.
    :returns: The notice to print when a watched file differs from or is missing
        against ``main``; ``None`` when the copy is current or the check could not run.
    """
    request = urllib.request.Request(TREE_URL, headers=REQUEST_HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            payload = json.load(response)
        tree = payload["tree"]
        for entry in tree:
            if entry["type"] != "blob":
                continue
            path = entry["path"]
            if not isinstance(path, str) or not _is_watched(path):
                continue
            local = root / path
            if not local.is_file() or _git_blob_sha(local) != entry["sha"]:
                return NOTICE
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        # OSError covers URLError, HTTPError (rate limit), timeouts and local read errors.
        return None
    return None


def start_update_check(
    root: Path, timeout_seconds: float = TIMEOUT_SECONDS
) -> Callable[[], str | None]:
    """Run :func:`check_for_update` in a daemon thread with a bounded wall-clock wait.

    Using a daemon thread keeps early script failures from hanging at interpreter
    exit waiting on a stalled GitHub request, and capping the join to the remaining
    budget prevents a slow response from delaying the printed report.

    :param root: The repository root the launcher runs from.
    :param timeout_seconds: Maximum wall-clock seconds to wait from start.
    :returns: A zero-argument callable returning the update notice, or ``None`` if
        current, failed, or still running past ``timeout_seconds``.
    """
    deadline = time.monotonic() + timeout_seconds
    result: list[str | None] = [None]

    def _run() -> None:
        result[0] = check_for_update(root, timeout_seconds=timeout_seconds)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    def _wait() -> str | None:
        remaining = max(0.0, deadline - time.monotonic())
        thread.join(timeout=remaining)
        return None if thread.is_alive() else result[0]

    return _wait
