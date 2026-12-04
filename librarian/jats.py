"""JATS full-text XML → body paragraph records.

Europe PMC serves open-access full text as JATS (Journal Article Tag Suite) XML.
``extract_body_paragraphs`` walks that tree and returns prose, table and
figure-caption records from the body and detached floats, in document order. It
skips front/back matter, references, and boilerplate sections (funding,
supplementary material, …).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

# Fewer body paragraphs than this is a short body: a scan's lone caption or a
# genuinely short paper (letter, erratum). ``literature_search`` tries the
# article's PDF in the PMC bucket when the bucket JATS falls short; if what
# comes back still does, the agent reports ``short_body``.
_MIN_BODY_PARAGRAPHS = 3
# Ancestor tags whose entire subtree is never body content.
_EXCLUDED_ANCESTOR_NAMES = {
    "abstract",
    "app",
    "app-group",
    "article-meta",
    "back",
    "bio",
    "fn-group",
    "front",
    "journal-meta",
    "ref",
    "ref-list",
    "table-wrap-foot",
}
_EXCLUDED_SEC_TYPES = {
    "abbreviations",
    "acknowledgements",
    "acknowledgments",
    "author-contributions",
    "competing-interests",
    "conflict",
    "conflict-of-interest",
    "data-availability",
    "ethics",
    "funding",
    "references",
    # "supplementary" is also the reserved section_type of supplementary-file
    # records (agent.py keys them by supplementary_index), so a body section
    # must never carry it (#106).
    "supplementary",
    "supplementary-material",
}
# Whole-title match on the normalised <sec> title, for publishers that mark
# boilerplate only by its heading. Full match, so "Funding of public health
# programmes" stays.
_EXCLUDED_SEC_TITLE = re.compile(
    r"acknowledge?ments?|funding|conflicts? of interests?|competing interests?"
    r"|authors?(?:'s?)? contributions?|ethics approval.*|ethics statement"
    r"|consent for publication|data availability(?: statement)?"
    r"|availability of data and materials|abbreviations|declarations?"
)


def local_name(tag: str) -> str:
    """Strip the XML namespace from an element tag."""
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _sec_title(sec: ET.Element) -> str:
    for child in sec:
        if local_name(child.tag) == "title":
            return _norm("".join(child.itertext()))
    return ""


def _is_boilerplate_title(title: str) -> bool:
    folded = title.lower().replace("\u2019", "'").replace("\u2018", "'")
    return bool(_EXCLUDED_SEC_TITLE.fullmatch(folded.rstrip(" .:;")))


def _is_excluded(element: ET.Element, parent: Dict[ET.Element, ET.Element]) -> bool:
    """True if ``element`` or any ancestor is boilerplate (front/back/refs/…).

    Table tags are deliberately not in ``_EXCLUDED_ANCESTOR_NAMES``: a
    ``table-wrap`` is rendered by ``_render_table``, not skipped, so checking
    this on the table-wrap element itself (not its parent) still does the
    right thing.
    """
    current: Optional[ET.Element] = element
    while current is not None:
        local = local_name(current.tag)
        if local in _EXCLUDED_ANCESTOR_NAMES:
            return True
        if local == "sec":
            sec_type = str(current.attrib.get("sec-type", "")).strip().lower()
            if sec_type in _EXCLUDED_SEC_TYPES or "reference" in sec_type:
                return True
            if _is_boilerplate_title(_sec_title(current)):
                return True
        current = parent.get(current)
    return False


def _nearest_section(
    element: ET.Element, parent: Dict[ET.Element, ET.Element]
) -> Tuple[str, str]:
    current = parent.get(element)
    while current is not None:
        if local_name(current.tag) == "sec":
            return _sec_title(current), str(current.attrib.get("sec-type", "")).strip()
        current = parent.get(current)
    return "", ""


def _prose_text(element: ET.Element) -> str:
    """itertext of a paragraph, but skipping any embedded table or figure subtree.

    Tables and figures are rendered separately by ``_render_table`` and
    ``_render_figure``; pulling them in here would mash a table's cells or a
    figure's caption into the prose.
    """
    parts: List[str] = []

    def walk(node: ET.Element) -> None:
        if node.text:
            parts.append(node.text)
        for child in node:
            if local_name(child.tag) not in {"table", "table-wrap", "fig"}:
                walk(child)
            else:
                parts.append(" ")
            if child.tail:
                parts.append(child.tail)

    walk(element)
    return _norm("".join(parts))


def _render_table(table_wrap: ET.Element) -> str:
    """Render a <table-wrap> as readable text: label + caption, then each row
    with its cells separated, so the table survives as interpretable evidence
    instead of a run-together blob with no cell boundaries."""
    header: List[str] = []
    for node in table_wrap.iter():
        if local_name(node.tag) in {"label", "caption"}:
            part = _norm("".join(node.itertext()))
            if part:
                header.append(part)
    rows: List[str] = []
    for row in table_wrap.iter():
        if local_name(row.tag) != "tr":
            continue
        cells = [
            _norm("".join(cell.itertext()))
            for cell in row
            if local_name(cell.tag) in {"td", "th"}
        ]
        cells = [c for c in cells if c]
        if cells:
            rows.append(" | ".join(cells))
    pieces = header + ([" ; ".join(rows)] if rows else [])
    return _norm(". ".join(pieces))


def _caption_blocks(caption: ET.Element) -> List[str]:
    # Split on block children (<title>, <p>) so they don't run together,
    # while preserving direct text and inline tags (<italic>, <bold>, ...).
    blocks: List[str] = []
    inline: List[str] = [caption.text] if caption.text else []
    for sub in caption:
        if local_name(sub.tag) in {"title", "p"}:
            if inline:
                blocks.append(_norm("".join(inline)))
                inline = []
            blocks.append(_norm("".join(sub.itertext())))
        else:
            inline.append("".join(sub.itertext()))
        if sub.tail:
            inline.append(sub.tail)
    if inline:
        blocks.append(_norm("".join(inline)))
    return [block for block in blocks if block]


def _render_figure(fig: ET.Element) -> str:
    # Label, then the caption's title and paragraphs, so a cited caption names
    # its figure the way _render_table's header names a table.
    label = ""
    caption_blocks: List[str] = []
    for child in fig:
        name = local_name(child.tag)
        if name == "label":
            # "Figure 1." and "Figure 1:" labels exist; ": " below ends it.
            label = _norm("".join(child.itertext())).rstrip(".: ")
        elif name == "caption":
            caption_blocks.extend(_caption_blocks(child))
    # A figure with no caption text is a bare graphic: nothing to cite.
    if not caption_blocks:
        return ""
    # Separate blocks cleanly when a <title> omits a trailing period.
    caption_parts = [
        block if block[-1] in ".!?:" else f"{block}." for block in caption_blocks[:-1]
    ] + caption_blocks[-1:]
    caption = " ".join(caption_parts)
    # ": " keeps the label attached to the opening sentence in pySBD (a "."
    # splits "Figure 1." into its own sentence, which the judge can omit).
    return ": ".join(part for part in (label, caption) if part)


def extract_body_paragraphs(xml_text: str) -> List[Dict[str, str]]:
    """Body paragraph/table/figure records: ``{text, section_title, section_type}``.

    Skips front/back matter, references, and boilerplate sections
    (acknowledgements, funding, supplementary, …) whether marked by sec-type or
    only by title; carries section metadata so
    the BM25 doc can include section title/type. Tables are kept but rendered
    readably (label + caption + rows with ``|`` between cells, ``;`` between
    rows) instead of mashed into one blob; a table embedded inside a ``<p>`` is
    stripped out of that paragraph's prose and emitted as its own record.
    A figure becomes one record, its label then its caption, with
    ``section_type`` ``"fig-caption"``; like a table, a figure inside a ``<p>``
    is stripped out of that paragraph's prose.

    :param xml_text: The JATS document.
    :returns: The extracted body and detached float records in document order.
    """
    records, _ = extract_fulltext_records(xml_text)
    return records


def extract_fulltext_records(xml_text: str) -> Tuple[List[Dict[str, str]], int]:
    """Extract evidence records and count the records outside detached floats.

    :param xml_text: The JATS document.
    :returns: The ordered evidence records and the number of unique body
        records used to check whether the article body is complete enough.
    """
    if not xml_text:
        return [], 0
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return [], 0

    parent = {child: node for node in root.iter() for child in node}
    containers: List[ET.Element] = []
    detached_elements: set[ET.Element] = set()
    has_body = False
    for element in root.iter():
        local = local_name(element.tag)
        if local == "body":
            has_body = True
            containers.append(element)
        elif local == "floats-group":
            containers.append(element)
            detached_elements.update(element.iter())
    if not has_body:
        containers = [root]
    # A figure's caption paragraphs belong to its single fig-caption record.
    inside_figures = {
        node
        for figure in root.iter()
        if local_name(figure.tag) == "fig"
        for node in figure.iter()
        if node is not figure
    }

    records: Dict[str, Dict[str, str]] = {}
    body_texts: set[str] = set()
    for container in containers:
        # Single document-order pass over prose paragraphs, tables and
        # figures, so a cited float keeps its position relative to the text.
        for element in container.iter():
            local = local_name(element.tag)
            if local == "p" and element not in inside_figures:
                render = _prose_text
            elif local == "table-wrap":
                render = _render_table
            elif local == "fig":
                render = _render_figure
            else:
                continue
            if _is_excluded(element, parent):
                continue
            text = render(element)
            if not text:
                continue
            # Count only records outside detached floats for the PDF fallback.
            # When the source uses this JATS, all records are eligible as evidence.
            if element not in detached_elements:
                body_texts.add(text)
            if text in records:
                continue
            title, sec_type = _nearest_section(element, parent)
            # Marks a caption as a caption, whatever section the figure sits in.
            if local == "fig":
                sec_type = "fig-caption"
            records[text] = {
                "text": text,
                "section_title": title,
                "section_type": sec_type,
            }
    return list(records.values()), len(body_texts)


_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"


def extract_supplementary_captions(xml_text: str) -> Dict[str, str]:
    """Supplementary file name → its human label, from ``<supplementary-material>``.

    Each ``<supplementary-material>`` (or ``<inline-supplementary-material>``)
    names its file(s) via ``xlink:href`` on itself or a ``<media>`` child, and
    carries a ``<label>`` / ``<caption><title>``. Keys are base file names, so
    they match the entries of the supplementary ZIP. Files the JATS does not
    name (common: it often links one index page for several files) are simply
    absent; callers fall back to the file name.
    """
    if not xml_text:
        return {}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return {}

    captions: Dict[str, str] = {}
    for element in root.iter():
        if local_name(element.tag) not in {
            "supplementary-material",
            "inline-supplementary-material",
        }:
            continue
        label = ""
        title = ""
        for child in element.iter():
            local = local_name(child.tag)
            if local == "label" and not label:
                label = _norm("".join(child.itertext()))
            elif local == "title" and not title:
                title = _norm("".join(child.itertext()))
        text = " ".join(part for part in (label, title) if part)
        for node in element.iter():
            href = str(node.attrib.get(_XLINK_HREF, "")).strip()
            if href and text:
                captions.setdefault(href.rsplit("/", 1)[-1], text)
    return captions
