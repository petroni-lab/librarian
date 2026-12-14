"""The ProClaim seam check catches an upstream call the librarian backend no longer fits.

uv run pytest tests/test_proclaim_seam.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

from evals.Literature.ProClaim import check_seam

_HELPERS = """
def append_to_jupytext_log(*args, **kwargs): ...
def build_subprocess_env(*args, **kwargs): ...
def generate_notebook(*args, **kwargs): ...
def init_jupytext_log(*args, **kwargs): ...
"""
_SETTINGS = """
class VerificationSettings:
    model_config = SettingsConfigDict(extra="ignore")
"""
_EVIDENCE_API = """
def extract_and_add_facts(*args, **kwargs): ...
def get_evidence_summary(*args, **kwargs): ...
def setup_workspace(*args, **kwargs): ...
def emit_verdict{emit_verdict_parameters}: ...
"""


def _proclaim_clone(root: Path, emit_verdict_parameters: str) -> Path:
    """A stand-in for the ProClaim checkout: only what the seam check reads."""
    package = root / "src" / "proclaim" / "verification"
    package.mkdir(parents=True)
    (package / "evidence_programming_direct.py").write_text(_HELPERS)
    (package / "config.py").write_text(_SETTINGS)
    (package / "evidence_api.py").write_text(
        _EVIDENCE_API.format(emit_verdict_parameters=emit_verdict_parameters)
    )
    return root


@pytest.mark.parametrize(
    ("emit_verdict_parameters", "expected_status"),
    [
        ("(*args, **kwargs)", 0),
        # ProClaim's emit_verdict() takes a required argument the backend's
        # call does not pass: every claim would fail at its verdict.
        ("(verdict, calibration, **rest)", 1),
    ],
    ids=["call-fits", "required-argument-not-passed"],
)
def test_seam_check_compares_the_verdict_call_with_proclaims_signature(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    emit_verdict_parameters: str,
    expected_status: int,
) -> None:
    """A function that is still there but wants another argument does not fit."""
    clone = _proclaim_clone(tmp_path / "clone", emit_verdict_parameters)

    status = check_seam.main(["--clone", str(clone)])

    assert status == expected_status
    if expected_status:
        assert "calibration" in capsys.readouterr().err
