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
def _chat_server(choice: dict[str, Any]) -> Iterator[str]:
    """Serve *choice* as the only choice of every chat completion; yield the base URL."""
    reply = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "answer-model",
        "choices": [{"index": 0, **choice}],
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            encoded = json.dumps(reply).encode("utf-8")
            self.send_response(200)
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


def test_sqa_does_not_score_a_run_in_which_no_question_was_answered(tmp_path: Path) -> None:
    """Scoring nothing prints Citation F1 0.00, which reads as a result."""
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({"input": "Does cadmium cross the placenta?"}) + "\n")
    # No model answers on this port, so the only question fails.
    unreachable_model = "http://127.0.0.1:9/v1"
    script = REPO_ROOT / "evals" / "Literature" / "SQA_bench" / "run_sqa_new_stack.py"

    completed = subprocess.run(
        [
            sys.executable, str(script), "--bench", "bio", "--data-file", str(questions),
            "--synthesis-base-url", unreachable_model, "--synthesis-model", "m",
            "--librarian-base-url", unreachable_model, "--librarian-model", "m",
            "--max-retries", "0",
        ],
        env={**os.environ, "SCHOLARQA_OUTPUT_DIR": str(tmp_path / "out")},
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=300,
    )

    assert completed.returncode != 0
    assert "no question was answered" in completed.stderr
    assert "CITATION EVAL" not in completed.stdout
    # What --resume picks up is on disk before the stop.
    assert list((tmp_path / "out").glob("pred_*_errors.json"))
