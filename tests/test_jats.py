"""``extract_body_paragraphs`` drops boilerplate sections marked only by title (#101)."""

from __future__ import annotations

import pytest

from librarian.jats import extract_body_paragraphs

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
    caption = texts.index("Tumour volume over 30 days.")
    table = texts.index("Table 1. Primers. Gene | Primer ; ACTB | ACGT")
    assert body < caption < table
    assert "We thank the lab." not in texts
