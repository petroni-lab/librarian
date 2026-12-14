"""The benchmark scripts read literature_eval.toml or stop; they never run on silent defaults.

uv run pytest tests/test_eval_config_loading.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

LIT_ROOT = Path(__file__).resolve().parents[1] / "evals" / "Literature"


def test_setup_stops_when_the_configuration_cannot_be_read(tmp_path: Path) -> None:
    """A configuration that fails to load must not leave every setting at its default."""
    environment = {**os.environ, "LITERATURE_EVAL_CONFIG": str(tmp_path / "missing.toml")}

    completed = subprocess.run(
        ["bash", str(LIT_ROOT / "setup.sh"), "--check"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode != 0
    assert "could not read the configuration" in completed.stderr
    assert completed.stdout == ""


def test_configuration_loads_on_a_fresh_clone_through_the_python_uv_finds(tmp_path: Path) -> None:
    """Before `uv sync` there is no .venv, and the system python3 may be too old to read TOML."""
    # Stands in for an old system interpreter.
    old_python = tmp_path / "python3"
    old_python.write_text("#!/usr/bin/env bash\necho 'SyntaxError' >&2\nexit 1\n")
    old_python.chmod(0o755)
    # Stands in for uv: `uv python find` answers with a working interpreter.
    stub_uv = tmp_path / "uv"
    stub_uv.write_text(
        f'#!/usr/bin/env bash\n[ "$1 $2" = "python find" ] && echo "{sys.executable}"\n'
    )
    stub_uv.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        # A repository root with no .venv in it.
        "REPO_ROOT": str(tmp_path),
    }
    # Settings of the developer's own shell that would change what is loaded.
    for inherited in ("LIBRARIAN_MODEL", "LITERATURE_EVAL_CONFIG", "BENCH_BASE_PYTHON"):
        environment.pop(inherited, None)

    completed = subprocess.run(
        ["bash", "-c", f'. "{LIT_ROOT}/bench_env.sh" && bench_load_config && echo "$LIBRARIAN_MODEL"'],
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() != ""
