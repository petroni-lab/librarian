"""Every evidence record says whether its full-text body was read, why not, and whether it came from a PDF.

uv run --extra supplementary pytest tests
"""

import json
import re
from unittest.mock import Mock

import pytest

from librarian import LibrarianAgent, load_runtime_config
from librarian.literature_search import EuropePmcSource, Fulltext

_JATS = (
    "<article><body><sec><title>Results</title>"
    "<p>One.</p><p>Two.</p><p>Three.</p></sec></body></article>"
)
_FRAGMENT_JATS = "<article><body><sec><p>Lone caption.</p></sec></body></article>"
_EMPTY_JATS = "<article><body></body></article>"

_OA = {"inEPMC": True, "isOpenAccess": True, "pmcid": "PMC1"}


@pytest.mark.parametrize(
    ("paper", "fulltexts", "status"),
    [
        (_OA, {"PMC1": Fulltext("PMC1", xml=_JATS)}, "extracted"),
        (_OA, {"PMC1": Fulltext("PMC1", xml=_JATS, from_pdf=True)}, "extracted"),
        (_OA, {"PMC1": Fulltext("PMC1", xml=_EMPTY_JATS)}, "no_body"),
        # A PDF-built text with no body read is not marked as PDF evidence.
        (_OA, {"PMC1": Fulltext("PMC1", xml=_EMPTY_JATS, from_pdf=True)}, "no_body"),
        (_OA, {"PMC1": Fulltext("PMC1", xml=_FRAGMENT_JATS)}, "short_body"),
        (_OA, {"PMC1": Fulltext("PMC1", error="HTTP 500", status=500)}, "no_body"),
        (_OA, {"PMC1": Fulltext("PMC1", error="timeout")}, "fetch_failed"),
        (_OA, {"PMC1": Fulltext("PMC1", error="HTTP 503", status=503)}, "fetch_failed"),
        (_OA, {}, "fetch_failed"),
        ({"inEPMC": True, "isOpenAccess": True}, {}, "no_body"),
        (
            {"inEPMC": True, "isOpenAccess": False, "pmcid": "PMC1"},
            {},
            "not_open_access",
        ),
        ({"inEPMC": False, "isOpenAccess": False}, {}, "not_in_epmc"),
    ],
)
def test_status_and_has_fulltext_follow_what_stage_2_read(paper, fulltexts, status):
    agent = LibrarianAgent(load_runtime_config(), llm_client=object())
    paper = {"abstract": "Abstract text.", **paper}
    agent._paragraph_records_for_paper(paper, fulltexts)
    record = agent._passage_from_paper(paper)
    assert record["fulltext_status"] == status
    assert record["has_fulltext"] is (status in {"extracted", "short_body"})
    assert bool(record["fulltext_note"]) is (status != "extracted")
    # Only a body actually read from a PDF-built text is marked as such.
    from_pdf = any(fulltext.from_pdf for fulltext in fulltexts.values())
    assert record["fulltext_from_pdf"] is (from_pdf and record["has_fulltext"])


def test_enrichment_off_is_its_own_status():
    agent = LibrarianAgent(
        load_runtime_config(), llm_client=object(), full_text_enrichment=False
    )
    paper = dict(_OA, abstract="Abstract text.")
    agent._paragraph_records_for_paper(paper, {})
    record = agent._passage_from_paper(paper)
    assert record["fulltext_status"] == "enrichment_disabled"
    assert record["fulltext_from_pdf"] is False


def test_detached_captions_are_citable_in_a_short_full_text() -> None:
    xml = (
        "<article><body><p>Brief introduction.</p></body><floats-group>"
        "<fig><caption><p>Fin length doubled in two weeks.</p></caption></fig>"
        "<fig><caption><p>Fin length was measured daily.</p></caption></fig>"
        "</floats-group></article>"
    )
    source = Mock(spec=EuropePmcSource)
    source.search.return_value = [{"pmid": "1", **_OA}]
    source.fetch_fulltext_many.return_value = {"PMC1": Fulltext("PMC1", xml=xml)}

    def complete(messages: list[dict[str, str]], **kwargs: object) -> str:
        prompt = messages[-1]["content"]
        if '"sentences"' not in prompt:
            return json.dumps({"queries": ["fin length"]})
        ids = re.findall(r'"id": "(paragraph_\d+_[A-Z]+)",\s*"text": "Fin length', prompt)
        return json.dumps({"relevant_ids": ids})

    llm = Mock()
    llm.chat_completion.side_effect = complete
    agent = LibrarianAgent(load_runtime_config(), llm_client=llm, literature_source=source)

    [record] = agent.run("How quickly did fin length increase?").papers
    assert "Fin length doubled in two weeks." in " ".join(record["evidence_snippets"])
    assert record["has_fulltext"] is True
    assert record["fulltext_status"] == "short_body"
