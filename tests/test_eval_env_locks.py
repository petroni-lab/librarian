"""The benchmark environments install what the librarian needs at run time.

uv run pytest tests/test_eval_env_locks.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parents[1]
ENVS = REPO_ROOT / "evals" / "Literature" / "envs"
# The orchestrator's web server and the skill launcher run in the repository's
# own environment rather than in the benchmark environments.
NOT_IN_BENCHES = {"fastapi", "uvicorn", "truststore"}


def _spec_requirements(spec: Path) -> dict[str, Requirement]:
    """Requirements of a .in file by canonical name, following its ``-r`` includes."""
    requirements: dict[str, Requirement] = {}
    for raw_line in spec.read_text(encoding="utf-8").splitlines():
        line = re.sub(r"(^|\s)#.*", "", raw_line).strip()
        if not line:
            continue
        if line.startswith("-r "):
            requirements.update(_spec_requirements(spec.parent / line[3:].strip()))
            continue
        requirement = Requirement(line)
        requirements[canonicalize_name(requirement.name)] = requirement
    return requirements


def _locked_versions(lock: Path) -> dict[str, str]:
    """Pinned version by canonical name; a package pinned to a URL maps to ``""``."""
    pins = re.findall(
        r"^([A-Za-z0-9._-]+)(?:==([^\s\;]+)| @ )", lock.read_text(encoding="utf-8"), flags=re.M
    )
    return {canonicalize_name(name): version for name, version in pins}


def _is_pinned(requirement: Requirement, pinned: dict[str, str]) -> bool:
    """Whether a lock holds *requirement* at a version its specifier accepts."""
    version = pinned.get(canonicalize_name(requirement.name))
    if version is None:
        return False
    return bool(requirement.url) or requirement.specifier.contains(version, prereleases=True)


def test_bench_base_lists_the_librarian_runtime_dependencies() -> None:
    """A dependency added to pyproject.toml must reach every benchmark environment."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    expected = {
        canonicalize_name(requirement.name): str(requirement)
        for requirement in map(Requirement, project["dependencies"])
        if canonicalize_name(requirement.name) not in NOT_IN_BENCHES
    }

    base = _spec_requirements(ENVS / "_librarian.in")

    assert {name: str(requirement) for name, requirement in base.items()} == expected


def test_pyproject_ships_all_runtime_features_in_core_dependencies() -> None:
    """All runtime features ship in core dependencies with no optional extras."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    core_names = {canonicalize_name(Requirement(dep).name) for dep in project["dependencies"]}

    assert "optional-dependencies" not in project
    assert "docling" not in core_names


@pytest.mark.parametrize("lock", sorted(ENVS.glob("*.lock")), ids=lambda lock: lock.stem)
def test_lock_pins_everything_its_spec_requires(lock: Path) -> None:
    """A lock left behind by its .in file installs an environment missing a dependency."""
    pinned = _locked_versions(lock)
    required = _spec_requirements(lock.with_suffix(".in"))

    not_pinned = sorted(str(r) for r in required.values() if not _is_pinned(r, pinned))

    assert not_pinned == [], f"run evals/Literature/setup.sh --relock {lock.stem}"


@pytest.mark.parametrize("lock", sorted(ENVS.glob("*.lock")), ids=lambda lock: lock.stem)
def test_lock_header_names_its_python_and_no_absolute_path(lock: Path) -> None:
    """The harness reads the Python version from the header, and the header is published."""
    compile_command = lock.read_text(encoding="utf-8").splitlines()[1]

    assert "--python-version 3." in compile_command
    assert " /" not in compile_command


def test_relock_gives_uv_paths_inside_the_repository(tmp_path: Path) -> None:
    """uv copies its arguments into the lock header, so they must not name the checkout."""
    recorded_arguments = tmp_path / "uv-arguments"
    # Stands in for uv: answers `uv python find` with this interpreter, records
    # what it was asked to compile, and writes no lock.
    stub_uv = tmp_path / "uv"
    stub_uv.write_text(
        "#!/usr/bin/env bash\n"
        f'if [ "$1" = python ]; then echo "{sys.executable}"; exit; fi\n'
        f'printf "%s\\n" "$@" > "{recorded_arguments}"\n'
    )
    stub_uv.chmod(0o755)
    # Stands in for the base interpreter: setup.sh asks it only for its version,
    # and goes on only if that is the one the locks were compiled for.
    lock_header = (ENVS / "sqa.lock").read_text(encoding="utf-8").splitlines()[1]
    lock_python = re.search(r"--python-version (\S+)", lock_header).group(1)
    stub_python = tmp_path / "python"
    stub_python.write_text(f"#!/usr/bin/env bash\necho {lock_python}\n")
    stub_python.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "BENCH_BASE_PYTHON": str(stub_python),
    }

    subprocess.run(
        ["bash", str(ENVS.parent / "setup.sh"), "--relock", "sqa"],
        env=environment,
        check=True,
        capture_output=True,
        timeout=120,
    )

    arguments = recorded_arguments.read_text(encoding="utf-8").splitlines()
    assert arguments[-2:] == ["evals/Literature/envs/sqa.lock", "evals/Literature/envs/sqa.in"]
