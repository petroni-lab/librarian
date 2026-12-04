"""``extract_body_paragraphs`` drops boilerplate sections marked only by title (#101)."""

from __future__ import annotations

import json
import re
from unittest.mock import Mock

import pytest

from librarian import LibrarianAgent, load_runtime_config
from librarian.jats import extract_body_paragraphs
from librarian.literature_search import EuropePmcSource, Fulltext

# Structure of PMC12275167: declarations as plain <sec>s, no sec-type.
_XML = """<article><body>
<sec><title>Results</title><p>Drug X reduced tumour volume.</p></sec>
<sec><title>Funding of public health programmes</title><p>Budgets rose in 2020.</p></sec>
<sec id="sec10"><title>Declaration</title>
  <sec><title>Ethics approval and consent to participate:</title><p>Approved by board.</p></sec>
  <sec><title>Consent for publication:</title><p>Not applicable.</p></sec>
  <sec><title>Conflict of Interest:</title><p>None declared.</p></sec>
  <sec><title>Funding:</title><p>No funding.</p></sec>
  <sec><title>Authors’ Contribution:</title><p>All authors wrote it.</p></sec>
  <sec><title>Acknowledgments:</title><p>We thank the lab.</p></sec>
</sec>
<sec><title>Competing interests</title><p>None.</p></sec>
<sec><title>Data Availability Statement.</title><p>On request.</p></sec>
</body></article>"""


def test_title_only_boilerplate_sections_are_dropped() -> None:
    titles = [r["section_title"] for r in extract_body_paragraphs(_XML)]
    assert titles == ["Results", "Funding of public health programmes"]


@pytest.mark.parametrize("sec_type", ["supplementary", "Supplementary"])
def test_supplementary_sec_type_is_dropped(sec_type: str) -> None:
    # "supplementary" is the section_type reserved for supplementary-file
    # records; a body section carrying it crashed the run (#106).
    xml = f"""<article><body>
<sec><title>Results</title><p>Drug X reduced tumour volume.</p></sec>
<sec sec-type="{sec_type}"><title>Supplementary Information</title>
<p>Table S1 lists primers.</p></sec>
</body></article>"""
    titles = [r["section_title"] for r in extract_body_paragraphs(xml)]
    assert titles == ["Results"]


def test_floats_group_figures_and_tables_are_read() -> None:
    # MDPI's bucket JATS (e.g. PMC8307698) keeps every figure and table in a
    # <floats-group> after <back>; Europe PMC serves the same paper inline.
    xml = """<article><body>
<sec><title>Results</title><p>Drug X reduced tumour volume (Figure 1, Table 1).</p></sec>
</body><back><ack><p>We thank the lab.</p></ack></back>
<floats-group>
<fig id="f1"><label>Figure 1</label><caption><p>Tumour volume over 30 days.</p></caption></fig>
<table-wrap id="t1"><label>Table 1</label><caption><p>Primers</p></caption>
<table><tr><th>Gene</th><th>Primer</th></tr><tr><td>ACTB</td><td>ACGT</td></tr></table>
</table-wrap>
</floats-group></article>"""
    texts = [r["text"] for r in extract_body_paragraphs(xml)]
    body = texts.index("Drug X reduced tumour volume (Figure 1, Table 1).")
    caption = texts.index("Figure 1: Tumour volume over 30 days.")
    table = texts.index("Table 1. Primers. Gene | Primer ; ACTB | ACGT")
    assert body < caption < table
    assert "We thank the lab." not in texts


@pytest.mark.parametrize("label", ["Figure 1", "Figure 1.", "Figure 1 :"])
@pytest.mark.parametrize("inline", [False, True])
def test_figure_caption_is_one_labelled_record(inline: bool, label: str) -> None:
    # A <fig>'s caption reached the evidence as a bare paragraph: its <label>
    # and caption <title> were dropped, so a cited caption could not be traced
    # to its figure (PMC3258128, whose labels end in a full stop). A <fig>
    # inside a <p> also leaked its caption into that paragraph's prose.
    fig = (
        f'<fig id="f1"><label>{label}</label>'
        "<caption><title>Tumour growth.</title><p>Volume over 30 days.</p></caption>"
        '<graphic href="f1.jpg"/></fig>'
    )
    prose = (
        f"<p>Drug X reduced tumour volume.{fig}Survival doubled.</p>"
        if inline
        else "<p>Drug X reduced tumour volume. Survival doubled.</p>"
    )
    xml = f"""<article><body><sec sec-type="results"><title>Results</title>
{prose}{"" if inline else fig}
</sec></body></article>"""
    assert extract_body_paragraphs(xml) == [
        {
            "text": "Drug X reduced tumour volume. Survival doubled.",
            "section_title": "Results",
            "section_type": "results",
        },
        {
            "text": "Figure 1: Tumour growth. Volume over 30 days.",
            "section_title": "Results",
            "section_type": "fig-caption",
        },
    ]


@pytest.mark.parametrize(
    "fig, expected",
    [
        # Elsevier repeats the label in <alt-text>; it is not caption prose.
        (
            '<fig id="f1"><label>Fig. 3</label>'
            "<caption><p><bold>Schematic of X</bold>. Details here.</p></caption>"
            '<alt-text id="a1">Fig. 3</alt-text><graphic xlink:href="gr3.jpg"/></fig>',
            "Fig. 3: Schematic of X. Details here.",
        ),
        # Non-breaking space between word and number (both recorded fixtures).
        (
            '<fig id="f1"><label>Figure\xa01</label>'
            "<caption><p>Caption text.</p></caption></fig>",
            "Figure 1: Caption text.",
        ),
        # Caption <title> without a trailing period stays a separate sentence from <p>.
        (
            '<fig id="f1"><label>Figure 1</label>'
            "<caption><title>Tumour growth</title><p>Volume over 30 days.</p></caption></fig>",
            "Figure 1: Tumour growth. Volume over 30 days.",
        ),
        # Inline tags directly inside <caption> keep surrounding text.
        (
            '<fig id="f1"><label>Figure 1</label>'
            "<caption>Expression of <italic>IFNG</italic> in macrophages.</caption></fig>",
            "Figure 1: Expression of IFNG in macrophages.",
        ),
        # Multiple <caption> elements are kept rather than overwriting the first.
        (
            '<fig id="f1"><label>Figure 1</label>'
            "<caption><p>Overview.</p></caption><caption><p>Details.</p></caption></fig>",
            "Figure 1: Overview. Details.",
        ),
    ],
)
def test_figure_label_variants_seen_in_real_jats(fig: str, expected: str) -> None:
    xml = (
        '<article xmlns:xlink="http://www.w3.org/1999/xlink"><body>'
        f"<sec><title>Results</title><p>Prose.</p>{fig}</sec></body></article>"
    )
    captions = [
        r for r in extract_body_paragraphs(xml) if r["section_type"] == "fig-caption"
    ]
    assert [r["text"] for r in captions] == [expected]


def test_figure_without_a_caption_yields_no_record() -> None:
    # A bare graphic has nothing to cite; emitting a label-only record would
    # put "Figure 1" into the evidence as if it were a passage.
    xml = """<article><body><sec><title>Results</title><p>Prose.</p>
<fig id="f1"><label>Figure 1</label><graphic href="f1.jpg"/></fig>
</sec></body></article>"""
    assert [r["text"] for r in extract_body_paragraphs(xml)] == ["Prose."]


def test_cited_figure_caption_keeps_its_label_in_stage_3() -> None:
    # With "Figure 1. ...", pySBD splits "Figure 1." off as its own sentence, so
    # citing only the informative sentence drops the figure label.
    xml = (
        "<article><body><sec><title>Results</title>"
        "<p>Unrelated background.</p>"
        '<fig id="f1"><label>Figure 1.</label>'
        "<caption><p>Tumour volume fell by half over 30 days.</p></caption></fig>"
        "</sec></body></article>"
    )
    source = Mock(spec=EuropePmcSource)
    source.search.return_value = [
        {"pmid": "1", "inEPMC": True, "isOpenAccess": True, "pmcid": "PMC1"}
    ]
    source.fetch_fulltext_many.return_value = {"PMC1": Fulltext("PMC1", xml=xml)}

    def complete(messages: list[dict[str, str]], **kwargs: object) -> str:
        prompt = messages[-1]["content"]
        if '"sentences"' not in prompt:
            return json.dumps({"queries": ["tumour volume"]})
        ids = re.findall(
            r'"id": "(paragraph_\d+_[A-Z]+)",\s*"text": "[^"]*Tumour volume[^"]*"',
            prompt,
        )
        return json.dumps({"relevant_ids": ids})

    llm = Mock()
    llm.chat_completion.side_effect = complete
    agent = LibrarianAgent(
        load_runtime_config(), llm_client=llm, literature_source=source
    )
    [passage] = agent.run("How did tumour volume change?").papers
    assert passage["evidence_snippets"] == [
        "Figure 1: Tumour volume fell by half over 30 days."
    ]
