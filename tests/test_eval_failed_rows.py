"""A benchmark row that failed is never scored as an answer, and --resume retries it.

uv run pytest tests/test_eval_failed_rows.py
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from evals.Literature.LabBench import run_labbench_eval
from evals.Literature.ProClaim import verifier

_CHAT_REPLY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "answer-model",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "[ANSWER]A[/ANSWER]"},
        }
    ],
}


@pytest.fixture
def failing_retrieval_server(monkeypatch):
    """One local server: the orchestrator route fails, the chat route answers.

    Yields ``(base_url, chat_calls)``; ``chat_calls`` collects every request
    the answering model received.
    """
    chat_calls: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if self.path == "/run-agent/stream":
                body = 'event: error\ndata: {"error": "Europe PMC 503"}\n\n'
                content_type = "text/event-stream"
            else:
                chat_calls.append(self.path)
                body = json.dumps(_CHAT_REPLY)
                content_type = "application/json"
            encoded = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", chat_calls
    finally:
        server.shutdown()
        server.server_close()


def test_labbench_failed_retrieval_is_an_error_row_not_an_answer(
    tmp_path: Path, failing_retrieval_server
) -> None:
    """A literature-search outage must not be answered from the bare question.

    Such an answer would be scored as a knowledge-layer answer, and --resume
    would never retry it.
    """
    base_url, chat_calls = failing_retrieval_server
    data_file = tmp_path / "dbqa.jsonl"
    question = {
        "id": "q1",
        "question": "Which gene is mutated?",
        "ideal": "TP53",
        "distractors": ["BRCA1", "EGFR"],
    }
    data_file.write_text(json.dumps(question) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    args = run_labbench_eval.parse_args(
        [
            "--task", "DbQA", "--mode", "knowledge", "--no-progress",
            "--via-api", "--api-base-url", base_url,
            "--base-url", f"{base_url}/v1", "--api-key", "test-key",
            "--data-file", str(data_file), "--out-dir", str(out_dir),
        ]
    )  # fmt: skip

    result = run_labbench_eval.run_evaluation(args)

    row = json.loads((out_dir / "predictions.jsonl").read_text(encoding="utf-8"))
    assert row["error"] is True
    assert "Europe PMC 503" in row["metadata"]["error"]
    assert chat_calls == []
    assert result["metrics"]["n_errors"] == 1
    assert result["metrics"]["n_total"] == 0


def _proclaim_examples() -> list[verifier.ProClaimExample]:
    """Five claims in one subset; c3's gold label equals the fallback label."""
    gold_labels = {
        "c1": "SUPPORT",
        "c2": "REFUTE",
        "c3": "UNCERTAIN",
        "c4": "REFUTE",
        "c5": "REFUTE",
    }
    return [
        verifier.ProClaimExample(
            id=claim_id,
            subset="signor",
            claim=f"Claim {claim_id}",
            gold_label=gold_label,
        )
        for claim_id, gold_label in gold_labels.items()
    ]


def _verdict(label: str) -> str:
    """A well-formed model reply carrying *label*."""
    return json.dumps({"verdict": label, "reasoning": "r", "citations": []})


def test_proclaim_failed_claims_count_as_wrong_and_are_retried_on_resume(
    tmp_path: Path,
) -> None:
    """A claim that errored or returned no parseable verdict is not a prediction.

    It is recorded with the fallback label UNCERTAIN, so scoring it as predicted
    would credit every failed claim whose gold label is UNCERTAIN; counting it
    as a true negative for the other labels would lower macro FPR; and reusing
    it from the cache or on --resume would make the failure permanent.
    """
    examples = _proclaim_examples()
    out_dir = tmp_path / "out"
    cache_path = tmp_path / "cache.json"

    def first_runner(prompt: str) -> str:
        if "Claim c2" in prompt:
            raise RuntimeError("Europe PMC 503")
        if "Claim c3" in prompt:
            return "no verdict in this reply"
        # c1 is correct (SUPPORT/SUPPORT); c4 is a false positive for SUPPORT.
        return _verdict("SUPPORT")

    first_config = verifier.EvalConfig(
        progress=False, cache_enabled=True, cache_path=cache_path, runner=first_runner
    )
    first = verifier.run_proclaim_evaluation(
        examples[:4], config=first_config, out_dir=out_dir
    )["metrics"]["combined"]
    assert first["n"] == 4
    assert first["agr"] == round(1 / 4, 4)
    assert first["n_errors"] == 2
    assert first["confusion_matrix"]["UNCERTAIN"]["UNCERTAIN"] == 0
    assert first["per_class"]["UNCERTAIN"]["fn"] == 1
    # Failed rows c2 and c3 must not count as true negatives for SUPPORT: only
    # c4 is a non-SUPPORT claim with a real verdict, and it was a false positive.
    assert first["per_class"]["SUPPORT"]["tn"] == 0
    assert first["macro_fpr"] == round(1 / 3, 4)
    assert "counted as incorrect" in (out_dir / "summary.md").read_text("utf-8")

    # A run killed mid-append leaves a truncated last line. A resumed run that
    # is ALSO killed mid-way must not have glued new rows onto that fragment.
    predictions_path = out_dir / "predictions.jsonl"
    with predictions_path.open("a", encoding="utf-8") as handle:
        handle.write('{"id": "c5", "subset": "signor", "predicted_label":')

    interrupted_calls: list[str] = []

    def interrupted_runner(prompt: str) -> str:
        claim_id = next(
            c for c in ("c1", "c2", "c3", "c4", "c5") if f"Claim {c}" in prompt
        )
        interrupted_calls.append(claim_id)
        if claim_id == "c5":
            raise KeyboardInterrupt
        return _verdict({"c2": "REFUTE", "c3": "UNCERTAIN"}[claim_id])

    interrupted_config = verifier.EvalConfig(
        progress=False,
        cache_enabled=True,
        cache_path=cache_path,
        runner=interrupted_runner,
    )
    with pytest.raises(KeyboardInterrupt):
        verifier.run_proclaim_evaluation(
            examples, config=interrupted_config, out_dir=out_dir, resume=True
        )
    assert interrupted_calls == ["c2", "c3", "c5"]

    final_calls: list[str] = []

    def final_runner(prompt: str) -> str:
        claim_id = next(
            c for c in ("c1", "c2", "c3", "c4", "c5") if f"Claim {c}" in prompt
        )
        final_calls.append(claim_id)
        return _verdict("REFUTE")

    final_config = verifier.EvalConfig(
        progress=False, cache_enabled=True, cache_path=cache_path, runner=final_runner
    )
    final = verifier.run_proclaim_evaluation(
        examples, config=final_config, out_dir=out_dir, resume=True
    )["metrics"]["combined"]

    assert final_calls == ["c5"]
    saved_rows = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]
    assert [row["id"] for row in saved_rows] == ["c1", "c2", "c3", "c4", "c5"]
    assert final["n"] == 5
    assert final["n_errors"] == 0
    assert final["agr"] == round(4 / 5, 4)


@pytest.mark.parametrize(
    ("env_effort", "extra_args", "expected_efforts"),
    [
        (
            None,
            ["--librarian-agent", "--reasoning-effort", "high"],
            ["high", "high", "high"],
        ),
        (None, ["--no-agent", "--reasoning-effort", "medium"], ["medium"]),
        ("", ["--no-agent"], [None]),
    ],
    ids=["librarian-and-verdict-high", "cli-medium", "env-empty-omits"],
)
def test_proclaim_sends_the_configured_reasoning_effort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env_effort: str | None,
    extra_args: list[str],
    expected_efforts: list[str | None],
) -> None:
    """The level configured via CLI or env reaches every ProClaim model call."""
    if env_effort is None:
        monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    else:
        monkeypatch.setenv("LLM_REASONING_EFFORT", env_effort)

    csv_body = "id,claim,label\nc1,Claim c1,SUPPORT\n"
    (tmp_path / "signor.csv").write_text(csv_body, encoding="utf-8")
    (tmp_path / "connectomedb.csv").write_text(csv_body, encoding="utf-8")

    sent_efforts: list[str | None] = []

    class _Reply:
        def __init__(self, body: dict[str, Any]) -> None:
            self.status_code = 200
            self._body = body

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return self._body

    def fake_post(
        url: str, headers: dict[str, str], json: dict[str, Any], timeout: int
    ) -> _Reply:
        del url, headers, timeout
        sent_efforts.append(json.get("reasoning_effort"))
        if "--librarian-agent" in extra_args:
            if len(sent_efforts) == 1:
                content = '{"queries": ["Claim c1"], "ranking_terms": ["c1"]}'
            elif len(sent_efforts) == 2:
                content = '{"relevant_ids": ["paragraph_0_A"]}'
            else:
                content = _verdict("SUPPORT")
        else:
            content = _verdict("SUPPORT")
        return _Reply({"choices": [{"message": {"content": content}}]})

    def fake_get(url: str, **kwargs: Any) -> _Reply:
        del url, kwargs
        return _Reply(
            {
                "resultList": {
                    "result": [
                        {
                            "pmid": "12345",
                            "title": "T",
                            "abstractText": "Claim c1 is supported.",
                            "authorString": "A",
                            "journalTitle": "J",
                            "pubYear": "2024",
                        }
                    ]
                }
            }
        )

    monkeypatch.setattr("librarian.llm_client.requests.post", fake_post)
    monkeypatch.setattr("librarian.literature_search.requests.get", fake_get)

    verifier.main(
        [
            "--proclaim-path", str(tmp_path),
            "--subset", "signor",
            "--out-dir", str(tmp_path / "out"),
            "--no-progress",
            "--llm-base-url", "http://example.test/v1",
            "--llm-model", "m",
            *extra_args,
        ]
    )  # fmt: skip

    assert sent_efforts == expected_efforts
