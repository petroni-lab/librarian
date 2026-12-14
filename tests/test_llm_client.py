"""LLMClient retries in-flight calls when another thread drops a rejected param (#126)."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
import requests

from librarian.llm_client import LLMClient, LLMRequestError


# Stands in for requests.Response: the status, JSON body and text LLMClient reads.
class _FakeResponse:
    def __init__(self, status_code: int, body: Any) -> None:
        self.status_code = status_code
        self._body = body
        self.text = str(body)
        self.headers: dict[str, str] = {}

    def json(self) -> Any:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error", response=self)


def test_concurrent_400_for_same_rejected_param_retries_every_in_flight_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two in-flight calls that both sent a rejected param must both retry and succeed."""
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    client = LLMClient(base_url="http://example.test/v1", model_name="test-model")

    # Hold both first attempts inside post() so neither processes the 400 before
    # both have already sent reasoning_effort.
    both_in_flight = threading.Barrier(2, timeout=5)
    seen_payloads: list[dict[str, Any]] = []
    lock = threading.Lock()

    def fake_post(
        url: str, headers: dict[str, str], json: dict[str, Any], timeout: int
    ) -> _FakeResponse:
        del url, headers, timeout
        with lock:
            seen_payloads.append(dict(json))
        if "reasoning_effort" in json:
            both_in_flight.wait()
            return _FakeResponse(
                400,
                {
                    "error": {
                        "param": "reasoning_effort",
                        "message": "Unknown parameter: 'reasoning_effort'",
                    }
                },
            )
        prompt = json["messages"][0]["content"]
        return _FakeResponse(
            200, {"choices": [{"message": {"content": f"ok:{prompt}"}}]}
        )

    monkeypatch.setattr("librarian.llm_client.requests.post", fake_post)

    def ask(label: str) -> str:
        return client.chat_completion([{"role": "user", "content": label}])

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(ask, ["first", "second"]))

    assert results == ["ok:first", "ok:second"]

    # Later calls omit the rejected parameter without paying another 400.
    before_third = len(seen_payloads)
    assert ask("third") == "ok:third"
    assert len(seen_payloads) == before_third + 1
    assert "reasoning_effort" not in seen_payloads[-1]


def test_reasoning_effort_is_low_when_none_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no level asked, a reasoning model can spend the whole reply thinking."""
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    client = LLMClient(base_url="http://example.test/v1", model_name="test-model")
    seen_payloads: list[dict[str, Any]] = []

    def fake_post(
        url: str, headers: dict[str, str], json: dict[str, Any], timeout: int
    ) -> _FakeResponse:
        del url, headers, timeout
        seen_payloads.append(json)
        return _FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr("librarian.llm_client.requests.post", fake_post)

    assert client.chat_completion([{"role": "user", "content": "q"}]) == "ok"
    assert seen_payloads[0]["reasoning_effort"] == "low"


@pytest.mark.parametrize(
    ("env_value", "attr_override"),
    [
        ("", None),
        ("   ", None),
        ("low", None),
    ],
    ids=["empty-env", "whitespace-env", "cleared-on-client"],
)
def test_reasoning_effort_can_be_omitted(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str,
    attr_override: str | None,
) -> None:
    """Setting LLM_REASONING_EFFORT='' or clearing client.reasoning_effort omits the field."""
    monkeypatch.setenv("LLM_REASONING_EFFORT", env_value)
    client = LLMClient(base_url="http://example.test/v1", model_name="test-model")
    if env_value.strip():
        client.reasoning_effort = attr_override
    seen_payloads: list[dict[str, Any]] = []

    def fake_post(
        url: str, headers: dict[str, str], json: dict[str, Any], timeout: int
    ) -> _FakeResponse:
        del url, headers, timeout
        seen_payloads.append(json)
        return _FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr("librarian.llm_client.requests.post", fake_post)

    assert client.chat_completion([{"role": "user", "content": "q"}]) == "ok"
    assert "reasoning_effort" not in seen_payloads[0]


@pytest.mark.parametrize(
    ("status_code", "error_body"),
    [
        (
            422,
            {
                "detail": [
                    {
                        "type": "extra_forbidden",
                        "loc": ["body", "reasoning_effort"],
                        "msg": "Extra inputs are not permitted",
                    }
                ]
            },
        ),
        (
            400,
            [
                {
                    "error": {
                        "code": 400,
                        "message": (
                            "Invalid JSON payload received. "
                            'Unknown name "reasoning_effort": Cannot find field.'
                        ),
                    }
                }
            ],
        ),
        (
            400,
            {
                "error": {
                    "param": None,
                    "message": "Unrecognized request argument supplied: reasoning_effort",
                }
            },
        ),
        (
            400,
            {
                "error": {
                    "message": 'Unsupported "reasoning_effort". Use "temperature".',
                }
            },
        ),
    ],
    ids=[
        "fastapi-422-loc",
        "gemini-list-double-quoted",
        "unquoted-null-param",
        "double-quoted-earliest-param",
    ],
)
def test_400_and_422_drop_rejected_param_across_error_formats(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    error_body: Any,
) -> None:
    """Endpoints rejecting reasoning_effort with 400/422 in non-OpenAI shapes still recover."""
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    client = LLMClient(base_url="http://example.test/v1", model_name="test-model")
    seen_payloads: list[dict[str, Any]] = []

    def fake_post(
        url: str, headers: dict[str, str], json: dict[str, Any], timeout: int
    ) -> _FakeResponse:
        del url, headers, timeout
        seen_payloads.append(dict(json))
        if "reasoning_effort" in json:
            return _FakeResponse(status_code, error_body)
        return _FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr("librarian.llm_client.requests.post", fake_post)

    assert (
        client.chat_completion([{"role": "user", "content": "q"}], temperature=0.2)
        == "ok"
    )
    assert len(seen_payloads) == 2
    assert "reasoning_effort" not in seen_payloads[-1]
    assert seen_payloads[-1]["temperature"] == 0.2


@pytest.mark.parametrize("status_code", [400, 422])
def test_non_dict_error_body_surfaces_cleanly_as_llm_request_error(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    """A 400/422 list body without a matching param must raise LLMRequestError, not AttributeError."""
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    client = LLMClient(base_url="http://example.test/v1", model_name="test-model")
    attempts = 0

    def fake_post(
        url: str, headers: dict[str, str], json: dict[str, Any], timeout: int
    ) -> _FakeResponse:
        del url, headers, json, timeout
        nonlocal attempts
        attempts += 1
        return _FakeResponse(status_code, ["unexpected error list"])

    monkeypatch.setattr("librarian.llm_client.requests.post", fake_post)

    with pytest.raises(LLMRequestError):
        client.chat_completion([{"role": "user", "content": "q"}])

    assert attempts == 1


@pytest.mark.parametrize(
    ("effort", "expected_attempts"),
    [
        ("", 1),
        ("low", 2),
    ],
)
def test_400_for_param_no_longer_sent_does_not_retry(
    monkeypatch: pytest.MonkeyPatch,
    effort: str,
    expected_attempts: int,
) -> None:
    """A 400 naming a parameter that was not sent surfaces immediately."""
    monkeypatch.setenv("LLM_REASONING_EFFORT", effort)

    client = LLMClient(base_url="http://example.test/v1", model_name="test-model")
    attempts = 0

    def always_400(
        url: str, headers: dict[str, str], json: dict[str, Any], timeout: int
    ) -> _FakeResponse:
        del url, headers, json, timeout
        nonlocal attempts
        attempts += 1
        return _FakeResponse(
            400,
            {
                "error": {
                    "param": "reasoning_effort",
                    "message": "Unknown parameter: 'reasoning_effort'",
                }
            },
        )

    monkeypatch.setattr("librarian.llm_client.requests.post", always_400)

    with pytest.raises(LLMRequestError):
        client.chat_completion([{"role": "user", "content": "q"}])

    assert attempts == expected_attempts


def test_400_for_dropped_param_keeps_other_params_mentioned_in_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit rejection of an omitted field must not disable temperature."""
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    client = LLMClient(base_url="http://example.test/v1", model_name="test-model")
    seen_payloads: list[dict[str, Any]] = []

    def fake_post(
        url: str, headers: dict[str, str], json: dict[str, Any], timeout: int
    ) -> _FakeResponse:
        del url, headers, timeout
        seen_payloads.append(json)
        if json["messages"][0]["content"] == "next question":
            return _FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]})
        return _FakeResponse(
            400,
            {
                "error": {
                    "param": "reasoning_effort",
                    "message": "Unsupported 'reasoning_effort'. Use 'temperature'.",
                }
            },
        )

    monkeypatch.setattr("librarian.llm_client.requests.post", fake_post)

    with pytest.raises(LLMRequestError):
        client.chat_completion([{"role": "user", "content": "first question"}])

    assert len(seen_payloads) == 2
    assert "reasoning_effort" not in seen_payloads[-1]
    reply = client.chat_completion(
        [{"role": "user", "content": "next question"}], temperature=0.2
    )
    assert reply == "ok"
    assert seen_payloads[-1]["temperature"] == 0.2
