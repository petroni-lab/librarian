"""Regression tests for the agent skill's launcher and search runner."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "skills" / "librarian" / "scripts"


class _FakeResponse:
    """Minimal ``requests.Response`` stand-in for Europe PMC HTTP calls."""

    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(
                f"{self.status_code} Client Error", response=self  # type: ignore[arg-type]
            )

    def json(self) -> dict[str, Any]:
        return self._payload


def test_skill_search_warns_on_partial_subquery_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When some (not all) Europe PMC sub-queries fail, search.py warns on stderr."""
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    import search as skill_search

    # External CLI executable returning valid Stage-1 queries and Stage-3 ids.
    stub_cli = tmp_path / "stub-claude"
    stub_cli.write_text(
        "#!/bin/sh\n"
        'prompt="$(cat)"\n'
        'case "$prompt" in\n'
        '  *relevant_ids*) printf \'{"relevant_ids": ["paragraph_0_A"]}\\n\' ;;\n'
        '  *) printf \'{"queries": ["metformin lifespan", "bad_subquery", "rapamycin aging"], "ranking_terms": []}\\n\' ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    stub_cli.chmod(0o755)
    monkeypatch.setenv("LIBRARIAN_CLI_PATH", str(stub_cli))
    # Ensure on-disk cache env from the host cannot interfere with the test.
    monkeypatch.delenv("LIBRARIAN_CACHE_DIR", raising=False)

    paper = {
        "id": "12345678",
        "source": "MED",
        "pmid": "12345678",
        "title": "Metformin extends lifespan in mice",
        "authorString": "Smith J",
        "journalInfo": {"journal": {"title": "Aging Cell"}},
        "pubYear": "2024",
        "abstractText": "Metformin extended lifespan in mice by 10 percent.",
        "isOpenAccess": "N",
    }

    def fake_get(
        url: str, params: dict[str, Any] | None = None, timeout: int = 60
    ) -> _FakeResponse:
        query = (params or {}).get("query", "")
        if "bad_subquery" in query:
            # HTTP 400 is non-retryable, so the sub-query fails immediately.
            return _FakeResponse(400, {})
        return _FakeResponse(200, {"resultList": {"result": [paper]}})

    monkeypatch.setattr("librarian.literature_search.requests.get", fake_get)
    monkeypatch.setattr(
        sys, "argv", ["search.py", "--provider", "claude", "does metformin extend lifespan?"]
    )

    exit_code = skill_search.main()
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "relevant=1" in captured.out
    assert "WARNING:" in captured.err
    assert "1 of 3 sub-query search(es) failed" in captured.err
    assert "Evidence may be incomplete." in captured.err


@pytest.mark.parametrize(
    ("extra_env", "expected_module"),
    [
        ({}, "truststore._api"),
        ({"REQUESTS_CA_BUNDLE": "/custom/ca.pem"}, "ssl"),
        ({"SSL_CERT_FILE": "/custom/ca.pem"}, "ssl"),
    ],
)
def test_skill_search_uses_os_truststore_unless_ca_bundle_pinned(
    extra_env: dict[str, str],
    expected_module: str,
) -> None:
    """search.main() activates truststore unless the caller pinned a CA bundle."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE")
    }
    env.update(extra_env)
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{SCRIPTS_DIR}"
    env["LIBRARIAN_CLI_PATH"] = "/nonexistent/librarian-stub-cli"

    # Run in an isolated Python process so ssl.SSLContext mutation stays local.
    driver = (
        "import ssl, sys, search\n"
        "sys.argv = ['search.py', '--provider', 'claude', 'telomeres']\n"
        "try:\n"
        "    search.main()\n"
        "except SystemExit:\n"
        "    pass\n"
        "print(ssl.SSLContext.__module__)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", driver],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.strip() == expected_module


@pytest.mark.skipif(os.name == "nt", reason="run.sh is the POSIX launcher")
@pytest.mark.parametrize(
    ("uv_supports_system_certs", "expected_tls_var"),
    [
        (True, "UV_SYSTEM_CERTS"),
        (False, "UV_NATIVE_TLS"),
    ],
)
def test_run_sh_handles_readonly_home_system_python_and_tls_certs(
    tmp_path: Path,
    uv_supports_system_certs: bool,
    expected_tls_var: str,
) -> None:
    """run.sh redirects unwritable uv dirs, prefers system Python, and enables system certs."""
    readonly_home = tmp_path / "readonly-home"
    readonly_home.mkdir()
    readonly_home.chmod(0o555)
    writable_tmp = tmp_path / "tmp"
    writable_tmp.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    recorded_env = tmp_path / "recorded-env.json"

    help_flag = "  --system-certs" if uv_supports_system_certs else "  --native-tls"
    stub_uv = bin_dir / "uv"
    stub_uv.write_text(
        "#!/usr/bin/env bash\n"
        'case "${1:-}" in\n'
        "  --help)\n"
        f'    printf "%s\\n" "{help_flag}"\n'
        "    exit 0\n"
        "    ;;\n"
        "  cache)\n"
        '    printf "%s\\n" "${UV_CACHE_DIR:-$HOME/.cache/uv}"\n'
        "    exit 0\n"
        "    ;;\n"
        "  sync)\n"
        '    if [ -z "${UV_SYSTEM_CERTS:-}" ] && [ -z "${UV_NATIVE_TLS:-}" ]; then\n'
        '      echo "error: invalid peer certificate: UnknownIssuer" >&2\n'
        "      exit 1\n"
        "    fi\n"
        f'    "{sys.executable}" -c \'import json, os, sys; '
        'keys = ("UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "UV_PROJECT_ENVIRONMENT", '
        '"UV_PYTHON_PREFERENCE", "UV_SYSTEM_CERTS", "UV_NATIVE_TLS"); '
        'open(sys.argv[1], "w").write(json.dumps({k: os.environ.get(k, "") for k in keys}))\' '
        f'"{recorded_env}"\n'
        "    exit 0\n"
        "    ;;\n"
        "  run)\n"
        "    exit 0\n"
        "    ;;\n"
        "esac\n"
        "exit 1\n",
        encoding="utf-8",
    )
    stub_uv.chmod(0o755)

    env = {
        "PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "HOME": str(readonly_home),
        "TMPDIR": str(writable_tmp),
    }
    try:
        completed = subprocess.run(
            ["bash", str(SCRIPTS_DIR / "run.sh"), "search", "--provider", "claude", "telomeres"],
            cwd=workspace,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        # Restore permissions so pytest can clean up tmp_path cleanly.
        readonly_home.chmod(0o755)

    assert completed.returncode == 0, completed.stderr
    captured_env = json.loads(recorded_env.read_text(encoding="utf-8"))
    expected_root = str(writable_tmp / "librarian-uv")
    assert captured_env["UV_CACHE_DIR"] == f"{expected_root}/cache"
    assert captured_env["UV_PYTHON_INSTALL_DIR"] == f"{expected_root}/python"
    assert captured_env["UV_PROJECT_ENVIRONMENT"].startswith(f"{expected_root}/cache/librarian/")
    assert captured_env["UV_PYTHON_PREFERENCE"] == "system"
    assert captured_env[expected_tls_var] == "true"
    if platform.system() != "Darwin":
        assert "retrying once with system TLS certificates" in completed.stderr


@pytest.mark.skipif(os.name == "nt", reason="run.sh is the POSIX launcher")
def test_run_sh_falls_back_to_workspace_when_home_and_tmp_are_readonly(
    tmp_path: Path,
) -> None:
    """When both HOME and TMPDIR are read-only, run.sh falls back to $PWD/.librarian-uv."""
    readonly_home = tmp_path / "readonly-home"
    readonly_home.mkdir()
    readonly_home.chmod(0o555)
    readonly_tmp = tmp_path / "readonly-tmp"
    readonly_tmp.mkdir()
    readonly_tmp.chmod(0o555)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    recorded_cache = tmp_path / "recorded-cache.txt"

    stub_uv = bin_dir / "uv"
    stub_uv.write_text(
        "#!/usr/bin/env bash\n"
        'case "${1:-}" in\n'
        '  --help) printf "  --system-certs\\n"; exit 0 ;;\n'
        '  cache) printf "%s\\n" "${UV_CACHE_DIR:-$HOME/.cache/uv}"; exit 0 ;;\n'
        f'  sync) printf "%s\\n" "$UV_CACHE_DIR" > "{recorded_cache}"; exit 0 ;;\n'
        "  run) exit 0 ;;\n"
        "esac\n"
        "exit 1\n",
        encoding="utf-8",
    )
    stub_uv.chmod(0o755)

    env = {
        "PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "HOME": str(readonly_home),
        "TMPDIR": str(readonly_tmp),
    }
    try:
        completed = subprocess.run(
            ["bash", str(SCRIPTS_DIR / "run.sh"), "search", "--provider", "claude", "telomeres"],
            cwd=workspace,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        readonly_home.chmod(0o755)
        readonly_tmp.chmod(0o755)

    assert completed.returncode == 0, completed.stderr
    assert recorded_cache.read_text(encoding="utf-8").strip() == str(
        workspace / ".librarian-uv" / "cache"
    )
