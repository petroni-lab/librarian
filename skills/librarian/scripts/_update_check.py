"""Tell the user when the installed skill is behind the repository's ``main`` branch.

Plugin hosts (Claude Code, Codex) keep a cached copy of the repository and do not
refresh it unless the user turns on auto-update or runs an update command, and a
plugin cannot turn that on for them. So the skill compares its own files with
``main`` and prints one notice; it never updates itself.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

REPOSITORY = "petroni-lab/librarian"
BRANCH = "main"
TREE_URL = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{BRANCH}?recursive=1"
TIMEOUT_SECONDS = 5

# What the skill runs. Docs, tests and evals changing on main is no reason to update.
WATCHED_PATHS = ("librarian/", "skills/librarian/", "pyproject.toml", "uv.lock")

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
    return path.startswith(WATCHED_PATHS)


def check_for_update(root: Path) -> str | None:
    """Compare the skill's files under ``root`` with the ``main`` branch on GitHub.

    Content is compared rather than commits because the hosts' caches differ:
    Claude Code keeps a git checkout, Codex a plain copy. A clone with local edits
    also reads as differing, which is true. Any network or API failure returns
    ``None``: the notice is advisory and must never cost the user a search.

    :param root: The repository root the launcher runs from.
    :returns: The notice to print when a watched file differs from or is missing
        against ``main``; ``None`` when the copy is current or the check could not run.
    """
    try:
        with urllib.request.urlopen(TREE_URL, timeout=TIMEOUT_SECONDS) as response:
            tree = json.load(response)["tree"]
    except (OSError, ValueError, KeyError):
        # OSError covers URLError, HTTPError (rate limit) and timeouts.
        return None
    for entry in tree:
        if entry["type"] != "blob" or not _is_watched(entry["path"]):
            continue
        local = root / entry["path"]
        if not local.is_file() or _git_blob_sha(local) != entry["sha"]:
            return NOTICE
    return None
