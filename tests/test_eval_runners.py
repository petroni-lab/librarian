"""The benchmark runners read a model's reply correctly, and refuse a run they cannot score.

uv run pytest tests/test_eval_runners.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest

from evals.Literature.LabBench import run_labbench_eval

REPO_ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def _chat_server(
    choice: dict[str, Any] | None = None,
    *,
    status: int = 200,
) -> Iterator[str]:
    """Serve *choice* (or an HTTP error *status*) for every chat completion; yield the base URL."""
    if status == 200:
        assert choice is not None
        payload: dict[str, Any] = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "answer-model",
            "choices": [{"index": 0, **choice}],
        }
    else:
        payload = {"error": {"message": f"HTTP {status}"}}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    ("choice", "expected_choice"),
    [
        # A vLLM server that names the thinking field `reasoning` and leaves
        # `content` empty: the answer is in the thinking field.
        (
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning": "[ANSWER]A[/ANSWER]",
                },
            },
            "A",
        ),
        # Cut off by max_tokens mid-thought: the trace mentions an option, but
        # the model never answered.
        (
            {
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Perhaps the answer is A, but let me check",
                },
            },
            None,
        ),
    ],
    ids=["answer-in-reasoning-field", "truncated-thinking-is-no-answer"],
)
def test_labbench_reads_the_answer_a_thinking_model_gave(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    choice: dict[str, Any],
    expected_choice: str | None,
) -> None:
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    data_file = tmp_path / "dbqa.jsonl"
    question = {
        "id": "q1",
        "question": "Which gene is mutated?",
        "ideal": "TP53",
        "distractors": ["BRCA1", "EGFR"],
    }
    data_file.write_text(json.dumps(question) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    with _chat_server(choice) as base_url:
        args = run_labbench_eval.parse_args(
            [
                "--task", "DbQA", "--mode", "baseline", "--no-progress",
                "--base-url", base_url, "--api-key", "test-key",
                "--data-file", str(data_file), "--out-dir", str(out_dir),
            ]
        )  # fmt: skip
        run_labbench_eval.run_evaluation(args)

    row = json.loads((out_dir / "predictions.jsonl").read_text(encoding="utf-8"))
    assert row["error"] is False
    assert row["predicted_choice"] == expected_choice


def test_sqa_refuses_the_orchestrator_transport() -> None:
    """The orchestrator's answers carry no [n] citations, so Citation F1 would be ~0."""
    script = REPO_ROOT / "evals" / "Literature" / "SQA_bench" / "run_sqa_new_stack.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--via-api"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
    )
    assert completed.returncode == 2
    assert "--via-api is not supported" in completed.stderr


def test_sqa_multi_refuses_the_orchestrator_transport_before_building_its_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that is refused must not first spend minutes installing an environment."""
    monkeypatch.delenv("PYTHON_BIN", raising=False)
    monkeypatch.setenv("BENCH_ENV_ROOT", str(tmp_path))
    # A build attempt fails at once instead of downloading the environment.
    monkeypatch.setenv("BENCH_ENV_NO_BUILD", "true")
    script = REPO_ROOT / "evals" / "Literature" / "SQA_bench" / "run_sqa_multi.sh"
    completed = subprocess.run(
        ["bash", str(script), "--via-api"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
    )
    assert completed.returncode == 1
    assert "cannot run with --via-api" in completed.stderr
    assert list(tmp_path.iterdir()) == []


def test_sqa_skips_multi_on_a_host_that_cannot_list_its_gpus(tmp_path: Path) -> None:
    """A CPU host with apptainer has no working nvidia-smi; bio and neuro must still finish cleanly."""
    # What nvidia-smi does without a driver: an error line on stdout, then a failure.
    failing_nvidia_smi = "echo 'Failed to initialize NVML: Unknown Error'\nexit 255"
    for name, body in (("apptainer", "exit 0"), ("nvidia-smi", failing_nvidia_smi)):
        stub = tmp_path / name
        stub.write_text(f"#!/usr/bin/env bash\n{body}\n")
        stub.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "LIBRARIAN_URL": "http://localhost:1/v1",
        # With an image set, the multi target goes on to count the GPUs.
        "APPTAINER_IMAGE": "docker://example/image",
        "BENCH_ENV_ROOT": str(tmp_path / "envs"),
    }
    # Settings of the developer's own shell that would change what is asked for.
    for inherited in ("ONLY", "JUDGE_GPUS"):
        environment.pop(inherited, None)
    script = REPO_ROOT / "evals" / "Literature" / "SQA_bench" / "run_sqa.sh"

    completed = subprocess.run(
        ["bash", str(script), "--dry-run"],
        env=environment,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    assert "SKIP  multi" in completed.stdout
    assert "found 0" in completed.stdout


@pytest.mark.parametrize(
    "stale_zero_passage_resume",
    [False, True],
    ids=["fresh-run", "resume-over-stale-zero-passage-row"],
)
def test_sqa_does_not_score_a_run_in_which_no_question_was_answered(
    tmp_path: Path,
    stale_zero_passage_resume: bool,
) -> None:
    """Scoring nothing prints Citation F1 0.00, which reads as a result."""
    question_text = "Does cadmium cross the placenta?"
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({"input": question_text}) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    extra_args: list[str] = []
    if stale_zero_passage_resume:
        # A soft-failed search row (prose with 0 passages) is not an answered
        # question; if its retry also fails, it must be cleared and not scored.
        stale_pred = out_dir / "pred_synth-m_lib-m_1_2026_01_01_00_00_00.json"
        stale_pred.write_text(
            json.dumps(
                [
                    {
                        "input": question_text,
                        "output": "stale answer with no evidence",
                        "action": "search",
                        "ctxs": [],
                        "passage_count": 0,
                    }
                ]
            ),
            encoding="utf-8",
        )
        extra_args.append("--resume")

    environment = {
        k: v
        for k, v in os.environ.items()
        if k.lower() not in {"http_proxy", "https_proxy", "all_proxy"}
    }
    environment["NO_PROXY"] = "127.0.0.1"
    environment["no_proxy"] = "127.0.0.1"
    environment["SCHOLARQA_OUTPUT_DIR"] = str(out_dir)

    script = REPO_ROOT / "evals" / "Literature" / "SQA_bench" / "run_sqa_new_stack.py"
    # Non-retryable 401 fails on the first attempt without backoff retries.
    with _chat_server(status=401) as failing_model:
        completed = subprocess.run(
            [
                sys.executable, str(script), "--bench", "bio",
                "--data-file", str(questions),
                "--synthesis-base-url", failing_model, "--synthesis-model", "m",
                "--librarian-base-url", failing_model, "--librarian-model", "m",
                "--max-retries", "0",
                *extra_args,
            ],
            env=environment,
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
            timeout=60,
        )  # fmt: skip

    assert completed.returncode != 0
    assert "no question was answered" in completed.stderr
    assert "EXCLUDED from the scores" not in completed.stdout
    assert "CITATION EVAL" not in completed.stdout
    # What --resume picks up is on disk before the stop, with the error recorded.
    error_files = list(out_dir.glob("pred_*_errors.json"))
    assert len(error_files) == 1
    recorded_errors = json.loads(error_files[0].read_text(encoding="utf-8"))
    assert len(recorded_errors) == 1
    pred_files = [
        p for p in out_dir.glob("pred_*.json") if not p.name.endswith("_errors.json")
    ]
    assert len(pred_files) == 1
    saved_preds = json.loads(pred_files[0].read_text(encoding="utf-8"))
    assert saved_preds[0]["output"] == ""
