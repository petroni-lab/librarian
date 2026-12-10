"""Offline tests for SynthesisAgent's direct-reply formatting hook."""

from __future__ import annotations

import json
from typing import Any

import pytest

from librarian.synthesis import SynthesisAgent


class _ScriptedLLM:
    """Minimal LLM double returning scripted chat completion responses."""

    def __init__(self, *responses: str) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 0,
    ) -> str:
        self.prompts.append(messages[-1]["content"])
        return self._responses.pop(0)


def _reply_json(answer: str, language: str = "English") -> str:
    """Build a router JSON response selecting the direct-reply path."""
    return json.dumps({"language": language, "action": "reply", "answer": answer})


@pytest.mark.parametrize("output_channel", [None, "terminal"])
def test_direct_reply_preserves_terminal_behavior_and_streams_consistently(
    output_channel: str | None,
) -> None:
    llm = _ScriptedLLM(_reply_json("A ribosome translates mRNA into protein."))
    agent = SynthesisAgent(llm_client=llm)
    chunks: list[str] = []

    result = agent.run(
        "What is a ribosome?",
        output_channel=output_channel,
        stream_callback=chunks.append,
    )

    assert result.answer == "A ribosome translates mRNA into protein."
    assert result.debug["action"] == "reply"
    assert chunks == [result.answer]


@pytest.mark.parametrize(
    ("query", "history", "reply"),
    [
        ("What is a ribosome?", None, "A ribosome translates mRNA into protein."),
        (
            "Repeat the earlier finding.",
            [
                {"role": "user", "content": "What did the study find?"},
                {"role": "assistant", "content": "Metformin extended lifespan by 5%."},
            ],
            "Earlier answer: Metformin extended lifespan by 5%.",
        ),
    ],
)
def test_subclass_hook_formats_direct_replies_and_matches_stream(
    query: str,
    history: list[dict[str, str]] | None,
    reply: str,
) -> None:
    seen: list[tuple[str, str | None]] = []

    class CustomChannelSynthesisAgent(SynthesisAgent):
        def _format_direct_reply(
            self,
            reply: str,
            output_channel: str | None = None,
        ) -> str:
            seen.append((reply, output_channel))
            return f"<{output_channel}>{reply}</{output_channel}>"

    llm = _ScriptedLLM(_reply_json(reply))
    agent = CustomChannelSynthesisAgent(llm_client=llm)
    chunks: list[str] = []

    result = agent.run(
        query,
        conversation_history=history,
        output_channel="custom",
        stream_callback=chunks.append,
    )

    expected = f"<custom>{reply}</custom>"
    assert seen == [(reply, "custom")]
    assert result.answer == expected
    assert chunks == [expected]
    assert result.debug["action"] == "reply"
    assert result.debug["passages"] == []
    if history is not None:
        assert "Metformin extended lifespan by 5%." in llm.prompts[0]


@pytest.mark.parametrize(
    ("bad_output", "exc_type"),
    [
        (None, TypeError),
        (42, TypeError),
        (["formatted"], TypeError),
        ("", ValueError),
        ("   \n\t", ValueError),
    ],
)
def test_invalid_hook_output_raises_before_streaming(
    bad_output: Any,
    exc_type: type[Exception],
) -> None:
    class BrokenHookSynthesisAgent(SynthesisAgent):
        def _format_direct_reply(
            self,
            reply: str,
            output_channel: str | None = None,
        ) -> Any:
            return bad_output

    llm = _ScriptedLLM(_reply_json("Raw router answer."))
    agent = BrokenHookSynthesisAgent(llm_client=llm)
    chunks: list[str] = []

    with pytest.raises(exc_type) as caught:
        agent.run(
            "What is a ribosome?",
            output_channel="custom",
            stream_callback=chunks.append,
        )

    assert chunks == []
    assert caught.value.run_debug["action"] == "reply"


def test_non_string_output_channel_raises_on_direct_reply() -> None:
    llm = _ScriptedLLM(_reply_json("Raw router answer."))
    agent = SynthesisAgent(llm_client=llm)
    chunks: list[str] = []

    with pytest.raises(TypeError):
        agent.run(
            "What is a ribosome?",
            output_channel=123,  # type: ignore[arg-type]
            stream_callback=chunks.append,
        )

    assert chunks == []


def test_subclass_hook_unsupported_channel_fails_before_streaming() -> None:
    class StrictChannelSynthesisAgent(SynthesisAgent):
        def _format_direct_reply(
            self,
            reply: str,
            output_channel: str | None = None,
        ) -> str:
            if output_channel not in (None, "supported"):
                raise ValueError(f"Unsupported output channel: {output_channel!r}")
            return f"ok: {reply}"

    llm = _ScriptedLLM(_reply_json("Raw router answer."))
    agent = StrictChannelSynthesisAgent(llm_client=llm)
    chunks: list[str] = []

    with pytest.raises(ValueError, match="Unsupported output channel"):
        agent.run(
            "What is a ribosome?",
            output_channel="unsupported",
            stream_callback=chunks.append,
        )

    assert chunks == []
