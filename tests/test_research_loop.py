"""The research loop's ledger, planning rounds and final selection, offline.

uv run pytest tests/test_research_loop.py
"""

import json
import os
import signal
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from librarian.agent import RunResult
from librarian.config import load_research_loop_config, load_runtime_config
from librarian.literature_search import LiteratureSearchError
from librarian.llm_client import LLMClient, LLMRequestError
from librarian.research_loop import (
    DEFAULT_LOOP_PROMPT_PATH,
    LoopResult,
    ResearchLoop,
    SearchRecord,
    _numeric_pmids,
    build_retrievers,
    merge_passages,
)
from librarian.tracing_port import NullTracer

# The shipped prompt's placeholders, with a marker between the two evidence blocks.
TEMPLATE = (
    "{research_question}\nPREVIOUS\n{previous_searches}\nLAST\n{last_searches}\n"
    "{eligible_context_pmids} {max_context_queries} {max_specific_queries}"
)


def _paper(pmid: str) -> dict:
    """One librarian paper with a single snippet naming its PMID."""
    return {
        "pmid": pmid,
        "evidence_snippets": [f"evidence {pmid}"],
        "evidence_sections": ["Abstract"],
        "evidence_section_types": ["abstract"],
    }


class FakeRetriever:
    """Answers each question from a fixed table; a missing question fails retrieval."""

    def __init__(self, papers_by_question: dict):
        self.papers_by_question = papers_by_question

    def run(self, query: str) -> RunResult:
        """Return the table's papers for *query*."""
        if query not in self.papers_by_question:
            raise LiteratureSearchError(f"no papers for {query!r}")
        papers = [_paper(pmid) for pmid in self.papers_by_question[query]]
        return RunResult(papers=papers, debug={"search_queries": [query]})


class InterruptingRetriever(FakeRetriever):
    """Records each question; on *interrupt_on* sends Ctrl-C, then answers it."""

    def __init__(self, papers_by_question: dict, interrupt_on: str):
        super().__init__(papers_by_question)
        self.interrupt_on = interrupt_on
        self.asked: list = []

    def run(self, query: str) -> RunResult:
        """Record *query*; interrupt the main thread on the chosen question."""
        self.asked.append(query)
        if query == self.interrupt_on:
            os.kill(os.getpid(), signal.SIGINT)
            # Still in flight while the main thread cancels the queued questions.
            time.sleep(0.2)
        return super().run(query)


class ScriptedPlanner:
    """Replies in order and keeps every prompt it was sent."""

    def __init__(self, replies: list):
        self.replies = list(replies)
        self.prompts: list = []

    def chat_completion(self, messages, temperature, max_tokens, timeout) -> str:
        """Record the prompt, return the next scripted reply."""
        self.prompts.append(messages[0]["content"])
        return self.replies.pop(0)


def _run(loop: ResearchLoop) -> LoopResult:
    """Run *loop* on the question ``seed`` and return its filled result."""
    result = LoopResult(question="seed")
    loop.run(result)
    return result


def _reply(context=(), specific=(), pmids=()) -> str:
    """A planner reply as JSON text."""
    payload = {
        "context_queries": list(context),
        "specific_queries": list(specific),
        "selected_pmids": list(pmids),
    }
    return json.dumps(payload)


class RecordingTracer(NullTracer):
    """Keeps span names in start order and counts the functions bound to a thread."""

    def __init__(self):
        self.spans: list = []
        self.bound = 0

    def start_span(self, name, *, attributes=None):
        """Record *name*, then open a no-op span."""
        self.spans.append(name)
        return super().start_span(name, attributes=attributes)

    def bind_current_trace_context(self, fn):
        """Count the binding; the function runs unchanged."""
        self.bound += 1
        return fn


def _loop(papers_by_question: dict, replies: list, tracer=None, **overrides) -> tuple:
    """A loop over fake retrievers: two rounds, three papers per specific by default."""
    defaults = {"max_rounds": 2, "specific_max_papers": 3, "planner_max_retries": 2}
    config = replace(load_research_loop_config(), **{**defaults, **overrides})
    retriever = FakeRetriever(papers_by_question)
    retrievers = {"seed": retriever, "context": retriever, "specific": retriever}
    planner = ScriptedPlanner(replies)
    loop = ResearchLoop(retrievers, planner, TEMPLATE, config, tracer=tracer)
    return loop, planner


def test_ledger_rounds_and_final_selection():
    papers = {
        "seed": ["1", "2"],
        "C1": ["3", "4"],
        "S1": ["5", "6", "7", "8"],
        "C2": ["9", "2"],
    }
    replies = [
        _reply(context=["C1"], specific=["S1"], pmids=["1"]),
        # 5 is specific-only and 999 invented: both ignored, the round goes on.
        _reply(context=["C2"], pmids=["4", "5", "999"]),
        _reply(pmids=["2"]),
    ]
    loop, planner = _loop(papers, replies)
    result = _run(loop)

    # The specific result keeps its first three papers in the judge's ranking.
    specific = result.specific_searches[0]
    assert [paper["pmid"] for paper in specific.passages] == ["5", "6", "7"]
    assert specific.debug["paper_selection"]["omitted_pmids"] == ["8"]
    # Round 2 sees the seed through its own selection only, and S1 as latest.
    previous, latest = planner.prompts[1].split("LAST")
    assert "<pmid_1>" in previous and "<pmid_2>" not in previous
    assert "<pmid_3>" in latest and "<pmid_5>" in latest
    assert '["3", "4"] 16 64' in latest
    # S1 moved to the history, so the final review sees only C2 as latest.
    previous, latest = planner.prompts[2].split("LAST")
    assert "<pmid_5>" in previous and "<pmid_5>" not in latest
    assert '["2", "9"] 0 0' in latest
    # The seed's paper 2 stays discarded although C2's copy was selected later.
    assert [s.selected_pmids for s in result.context_searches] == [["1"], ["4"], ["2"]]
    assert result.selected_pmids == ["1", "4", "2"]
    assert [p["pmid"] for p in result.passages] == ["1", "4", "2", "5", "6", "7"]
    assert result.final_selection["round"] == 3


def test_round_without_questions_does_not_end_the_loop():
    # Round 1 asks nothing; round 2 still plans, from an empty latest batch.
    replies = [_reply(pmids=["1"]), _reply(context=["C1"]), _reply(pmids=["2"])]
    loop, planner = _loop({"seed": ["1"], "C1": ["2"]}, replies)
    result = _run(loop)
    assert len(planner.prompts) == 3
    assert planner.prompts[1].split("LAST")[1] == "\nnull\n[] 16 64"
    assert [trace["context_queries"] for trace in result.planning] == [[], ["C1"]]
    assert result.final_selection["round"] == 3
    assert [p["pmid"] for p in result.passages] == ["1", "2"]


def test_final_review_is_skipped_when_the_batch_has_nothing_to_select():
    # The last round's only context question fails retrieval: no paper to select.
    loop, planner = _loop({"seed": ["1"]}, [_reply(context=["missing"])], max_rounds=1)
    result = _run(loop)
    assert len(planner.prompts) == 1
    assert result.final_selection is None
    assert result.context_searches[1].error.startswith("LiteratureSearchError")


def test_loop_traces_its_run_rounds_and_planner_calls():
    tracer = RecordingTracer()
    replies = [_reply(context=["C1"], pmids=["1"]), _reply(pmids=["2"])]
    loop, _ = _loop({"seed": ["1"], "C1": ["2"]}, replies, tracer=tracer)
    _run(loop)
    round_spans = ["research_loop.round", "research_loop.plan"]
    assert tracer.spans == ["research_loop.run", *round_spans, *round_spans]
    # The one round with questions hands its span to the retrieval threads.
    assert tracer.bound == 1


def test_invalid_replies_are_retried():
    valid = _reply(context=["seed", " SEED "], pmids=["1"])
    loop, _ = _loop(
        {"seed": ["1"]}, ["not json", '{"context_queries": []}', valid, _reply()]
    )
    result = _run(loop)
    trace = result.planning[0]
    assert trace["attempt"] == 3 and len(trace["previous_attempts"]) == 2
    # The seed question, however spelled, is never asked again.
    assert trace["context_queries"] == []


def _snippet_retriever(papers_by_question: dict) -> SimpleNamespace:
    """A retriever whose snippets name the question, so merged copies stay apart."""

    def run(query: str) -> RunResult:
        """Return each listed PMID with a snippet naming *query*."""
        papers = [
            {
                **_paper(pmid),
                "evidence_snippets": [f"{query} on {pmid}"],
            }
            for pmid in papers_by_question[query]
        ]
        return RunResult(papers=papers, debug={})

    return SimpleNamespace(run=run)


def test_planner_failure_ends_the_rounds_and_the_final_review_still_runs():
    # Round 2's planner gives up: no third round, and the final review selects
    # from C1, the batch round 2 could not review.
    replies = [_reply(context=["C1"], pmids=["1"])] + ["not json"] * 3
    replies.append(_reply(pmids=["3"]))
    loop, planner = _loop({"seed": ["1", "2"], "C1": ["3"]}, replies, max_rounds=3)
    result = _run(loop)
    assert len(planner.prompts) == 5
    assert [failure["round"] for failure in result.planner_failures] == [2]
    assert len(result.planner_failures[0]["failed_attempts"]) == 3
    assert result.final_selection["round"] == 4
    assert [p["pmid"] for p in result.passages] == ["1", "3"]


def test_unreviewed_batch_keeps_only_its_ledger_papers():
    # Round 2 and the final review both fail: C1 was never reviewed, so it keeps
    # only the papers the ledger already holds (1), not the unselected 3.
    retriever = _snippet_retriever({"seed": ["1", "2"], "C1": ["1", "3"]})
    retrievers = {"seed": retriever, "context": retriever, "specific": retriever}
    replies = [_reply(context=["C1"], pmids=["1"])] + ["not json"] * 6
    config = replace(load_research_loop_config(), max_rounds=2, planner_max_retries=2)
    loop = ResearchLoop(retrievers, ScriptedPlanner(replies), TEMPLATE, config)
    result = _run(loop)
    assert [failure["round"] for failure in result.planner_failures] == [2, 3]
    assert result.final_selection is None
    (paper,) = result.passages
    assert paper["evidence_snippets"] == ["seed on 1", "C1 on 1"]


def test_interrupt_keeps_finished_retrievals_and_cancels_queued_ones():
    retriever = InterruptingRetriever(
        {"seed": ["1"], "A": ["2"], "B": ["3"], "C": ["4"], "S": ["5"]}, "B"
    )
    retrievers = {"seed": retriever, "context": retriever, "specific": retriever}
    planner = ScriptedPlanner([_reply(context=["A", "B", "C"], specific=["S"])])
    config = replace(load_research_loop_config(), max_concurrent_retrievals=1)
    loop = ResearchLoop(retrievers, planner, TEMPLATE, config)
    result = LoopResult(question="seed")
    with pytest.raises(KeyboardInterrupt):
        loop.run(result)
    # B was in flight and finishes; C and S were queued and never start.
    assert retriever.asked == ["seed", "A", "B"]
    assert [s.question for s in result.context_searches] == ["seed", "A", "B"]


def test_a_paper_id_matching_a_selected_pmid_is_not_evidence_for_it():
    # C1 returns a different paper whose paper_id equals the seed's selected
    # PMID 345. C1 has no numeric PMID, so no review covers it, and its paper
    # must not join PMID 345's evidence through the ledger.
    papers_by_query = {
        "seed": [{**_paper("345"), "evidence_snippets": ["seed on 345"]}],
        "C1": [{**_paper(""), "paper_id": "345", "evidence_snippets": ["other"]}],
    }
    retriever = SimpleNamespace(
        run=lambda query: RunResult(papers=papers_by_query[query], debug={})
    )
    retrievers = {"seed": retriever, "context": retriever, "specific": retriever}
    planner = ScriptedPlanner([_reply(context=["C1"], pmids=["345"])])
    config = replace(load_research_loop_config(), max_rounds=1)
    result = _run(ResearchLoop(retrievers, planner, TEMPLATE, config))
    assert result.final_selection is None
    (paper,) = result.passages
    assert paper["evidence_snippets"] == ["seed on 345"]


def test_questions_over_a_ceiling_make_the_reply_invalid():
    papers = {"seed": ["1"], "A": ["2"], "S1": ["3"]}
    replies = [
        # Two new context questions over a ceiling of one: sampled again.
        _reply(context=["A", "B"], specific=["S1"], pmids=["1"]),
        # The seed was already asked, so only A counts against the ceiling.
        _reply(context=["seed", "A"], specific=["S1"], pmids=["1"]),
        # The final review allows no question at all: sampled again.
        _reply(specific=["S2"], pmids=["2"]),
        _reply(pmids=["2"]),
    ]
    loop, _ = _loop(
        papers, replies, max_rounds=1, max_context_queries=1, max_specific_queries=1
    )
    result = _run(loop)
    trace = result.planning[0]
    assert trace["attempt"] == 2
    assert "ceiling" in trace["previous_attempts"][0]["parse_error"]
    assert trace["context_queries"] == ["A"] and trace["specific_queries"] == ["S1"]
    assert result.final_selection["attempt"] == 2
    assert "ceiling" in result.final_selection["previous_attempts"][0]["parse_error"]
    assert result.selected_pmids == ["1", "2"]


def test_zero_rounds_review_the_seed_batch_only():
    loop, planner = _loop({"seed": ["1", "2"]}, [_reply(pmids=["2"])], max_rounds=0)
    result = _run(loop)
    assert len(planner.prompts) == 1
    assert planner.prompts[0].endswith('["1", "2"] 0 0')
    assert result.planning == []
    assert result.final_selection["round"] == 1
    assert [p["pmid"] for p in result.passages] == ["2"]


def test_planner_client_ignores_reasoning_content(monkeypatch):
    choice = {"message": {"content": "", "reasoning_content": '{"draft": 1}'}}
    response = SimpleNamespace(
        status_code=200,
        raise_for_status=lambda: None,
        json=lambda: {"choices": [choice]},
    )
    monkeypatch.setattr(
        "librarian.llm_client.requests.post", lambda *args, **kwargs: response
    )
    messages = [{"role": "user", "content": "q"}]
    assert LLMClient(model_name="m").chat_completion(messages) == '{"draft": 1}'
    planner = LLMClient(model_name="m", content_only=True)
    assert planner.chat_completion(messages) == ""


def test_failed_retrieval_is_shown_and_can_be_asked_again():
    replies = [_reply(context=["missing"]), _reply(context=["missing"]), _reply()]
    loop, planner = _loop({"seed": ["1"]}, replies)
    result = _run(loop)
    assert result.context_searches[1].error.startswith("LiteratureSearchError")
    # The planner sees the failure, not an empty result, and may ask again.
    latest = planner.prompts[1].split("LAST")[1]
    assert "<query>\nmissing\n</query>\n<evidences>\nretrieval failed" in latest
    assert result.planning[1]["context_queries"] == ["missing"]

    loop, _ = _loop({}, [])
    with pytest.raises(RuntimeError, match="seed retrieval failed"):
        _run(loop)


@pytest.mark.parametrize("short", ["evidence_sections", "evidence_section_types"])
def test_retriever_without_aligned_sections_stops_the_run(short: str):
    paper = {
        "pmid": "1",
        "evidence_snippets": ["a"],
        "evidence_sections": ["Abstract"],
        "evidence_section_types": ["abstract"],
        short: [],
    }
    unaligned = SimpleNamespace(run=lambda query: RunResult(papers=[paper], debug={}))
    retrievers = {"seed": unaligned, "context": unaligned, "specific": unaligned}
    config = load_research_loop_config()
    planner = ScriptedPlanner([])
    loop = ResearchLoop(retrievers, planner, TEMPLATE, config)
    # A wiring bug: the seed raises at once, before any planner call is paid for.
    with pytest.raises(ValueError, match=f"{short} not aligned"):
        _run(loop)
    assert planner.prompts == []


def test_only_retrieval_errors_fail_a_question():
    def retrieve(query: str) -> RunResult:
        """Fail the LLM request on ``llm``, hit a bug on ``bug``, else answer."""
        if query == "llm":
            raise LLMRequestError("LLM API request failed: 503")
        if query == "bug":
            raise TypeError("bad argument")
        return RunResult(papers=[_paper("1")], debug={})

    retriever = SimpleNamespace(run=retrieve)
    retrievers = {"seed": retriever, "context": retriever, "specific": retriever}
    replies = [_reply(context=["llm"], pmids=["1"]), _reply(specific=["bug"])]
    config = replace(load_research_loop_config(), max_rounds=2)
    loop = ResearchLoop(retrievers, ScriptedPlanner(replies), TEMPLATE, config)
    result = LoopResult(question="seed")
    # The failed request is the question's error; the bug stops the run.
    with pytest.raises(TypeError, match="bad argument"):
        loop.run(result)
    llm_search = result.context_searches[1]
    assert llm_search.error == "LLMRequestError: LLM API request failed: 503"
    assert result.specific_searches == []


def test_merge_keeps_each_snippet_with_its_section():
    first = {
        "pmid": "1",
        "evidence_snippets": ["a"],
        "evidence_sections": ["Abstract"],
        "evidence_section_types": ["abstract"],
    }
    second = {
        "pmid": "1",
        "evidence_snippets": ["a", "b"],
        "evidence_sections": ["Abstract", "Supplementary: S1.pdf"],
        "evidence_section_types": ["abstract", "supplementary"],
    }
    (merged,) = merge_passages([[first], [second]])
    assert merged["evidence_snippets"] == ["a", "b"]
    assert merged["evidence_sections"] == ["Abstract", "Supplementary: S1.pdf"]
    assert merged["evidence_section_types"] == ["abstract", "supplementary"]
    # The per-question record is untouched.
    assert first["evidence_sections"] == ["Abstract"]
    assert first["evidence_section_types"] == ["abstract"]


def test_prompt_contract_and_config():
    loop_config = load_research_loop_config()
    retrievers = {"seed": None, "context": None, "specific": None}
    with pytest.raises(ValueError, match="last_searches"):
        ResearchLoop(retrievers, None, "{previous_searches}", loop_config)
    shipped = DEFAULT_LOOP_PROMPT_PATH.read_text(encoding="utf-8")
    ResearchLoop(retrievers, None, shipped, loop_config)
    # The [research_loop] table leaves the runtime config loadable.
    assert load_runtime_config().num_subqueries >= 3
    assert loop_config.planner_max_retries == 2
    with pytest.raises(ValueError, match="max_concurrent_retrievals"):
        replace(loop_config, max_concurrent_retrievals=0)
    with pytest.raises(ValueError, match="max_rounds"):
        replace(loop_config, max_rounds=-1)


def test_only_numeric_pmid_fields_are_selectable():
    papers = [{"pmid": " 12 "}, {"pmid": "", "paper_id": "345"}, {"pmid": "PMC9"}]
    search = SearchRecord(1, "context", "q", passages=papers)
    assert _numeric_pmids([search]) == {"12"}


def test_build_retrievers_disables_supplementary_stage_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loop retrievers keep supplementary off by default unless explicitly opted in."""
    import sys

    monkeypatch.setitem(sys.modules, "docx", None)
    runtime_config = load_runtime_config()
    loop_config = load_research_loop_config()

    retrievers = build_retrievers(
        runtime_config, loop_config, llm_client=object(), literature_source=object()
    )
    assert set(retrievers) == {"seed", "context", "specific"}

    with pytest.raises(ImportError, match="supplementary"):
        build_retrievers(
            runtime_config,
            loop_config,
            supplementary_stage=True,
            llm_client=object(),
            literature_source=object(),
        )
