"""The SuppQA eval keeps the answering-model key out of run_config.json (#97)
and refuses a preflight it could not read the supplements for.

uv run --extra supplementary pytest tests
"""

import json
import sys
from pathlib import Path

import pytest

from evals.Literature.SuppQA import run_suppqa_eval as ev

_KEY = "sk-dummy-key-0123456789"


@pytest.mark.parametrize(
    "key_args",
    [
        ["--api-key", _KEY],
        [f"--api-key={_KEY}"],
        ["--api", _KEY],
        [f"--api={_KEY}"],
    ],
    ids=["separate", "equals", "abbreviated", "abbreviated-equals"],
)
def test_run_config_masks_the_api_key(tmp_path, monkeypatch, key_args):
    data = tmp_path / "q.jsonl"
    data.write_text("")
    argv = [
        "--arm", "supp", "--out-dir", str(tmp_path / "out"), "--data-file", str(data),
        "--model", "m", *key_args,
    ]
    monkeypatch.setattr(sys, "argv", ["run_suppqa_eval.py", *argv])
    args = ev.parse_args(argv)
    assert args.api_key == _KEY
    ev.run(args)

    text = (tmp_path / "out" / "run_config.json").read_text()
    assert _KEY not in text
    assert "***" in json.loads(text)["command"][-1]


def test_preflight_refuses_to_run_without_the_supplementary_readers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without them every Word or spreadsheet supplement would be read as empty."""
    monkeypatch.setitem(sys.modules, "docx", None)  # as if python-docx were not installed
    data = tmp_path / "q.jsonl"
    data.write_text("")
    args = ev.parse_args(
        ["--arm", "preflight", "--out-dir", str(tmp_path / "out"), "--data-file", str(data)]
    )

    with pytest.raises(ImportError, match="supplementary"):
        ev.run(args)
