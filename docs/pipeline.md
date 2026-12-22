# Retrieval pipeline

`LibrarianAgent.run(query)` is a single pass (`librarian/agent.py`):

<div align="center"><img src="../assets/PMC_Librarian_v5-1.png" alt="Pipeline diagram: natural-language query to sub-queries, Europe PMC retrieval with BM25 paragraph ranking, then filtering and evidence extraction" width="80%"></div>

## Stage 1: Subqueries Generation

The LLM turns the question into up to N complementary Europe PMC sub-queries
(`prompts/stage_1_europe_pmc_query_generation.md`) plus optional `ranking_terms`
(concise terms a relevant passage or table would use; never searched directly, used
only to help BM25 ranking in Stage 2 and Stage 3b). Each sub-query is checked by a
deterministic syntax validator (`query_validation/`, pure parsing — no LLM call);
invalid field names and malformed Boolean expressions are rejected.

Two conservative fallbacks guard the degenerate cases:

- **Planner output unparseable** — retried once at temperature 0 with a strict-JSON
  instruction. If that also fails, the raw user query is used as the single search query.
- **Every sub-query rejected by the validator** — the planned sub-queries are searched
  unmodified, so a validator false positive can never empty the search plan. (The raw
  user query is *not* substituted in this case.)

## Stage 2: Per-sub-query Retrieval + Paragraph BM25 Ranking

Validated sub-queries run in parallel — one thread per sub-query, capped at the CPUs
actually available (reading the container's cgroup CPU quota when present, so a large
sub-query count can't oversubscribe a small container).

Each sub-query searches the live Europe PMC service (up to `papers_per_subquery`
records), and every returned paper is decomposed into paragraph records: its abstract,
plus — for open-access papers — its full-text body paragraphs (JATS by PMCID from the
PMC Open Access bucket on AWS, or its PDF there converted to JATS when the JATS body
is too short, else Europe PMC's `fullTextXML`; `literature_search.py` + `jats.py` +
`pdf_jats.py`). JATS figure captions become one figure-labelled record each
(`section_type="fig-caption"`) and table text is read inline and from detached
`<floats-group>` elements, while boilerplate sections (by `sec-type` or title) are
dropped. Detached records are eligible as evidence, while the body length determines
whether the AWS source tries the PDF. Paragraphs longer than `max_paragraph_words` are
split into overlapping word windows so a long paragraph can't out-rank a short one on
length alone. Every record's BM25 document mixes in its section title/type and the
paper's own metadata (title/authors/journal/year on the abstract, year only on body
chunks, so a query naming an author or year still matches without letting metadata
dominate every one of a paper's chunks) plus optional Snowball stemming
(`LITERATURE_BM25_STEMMING=0` to disable).

Each sub-query's paragraphs are BM25-ranked against *that sub-query's* text (with
negated terms and filter values stripped) and fused with BM25 over Stage-1
`ranking_terms` via Reciprocal Rank Fusion when terms are present; the top
`paragraphs_per_subquery` are kept (breaking equal scores in document order). Because
complementary sub-queries often surface the same or overlapping paragraphs, the
per-sub-query pools are then merged: identical or overlapping selections from the same
source paragraph are unioned into one record, so a paragraph relevant to several
sub-queries costs the downstream judge budget once.

For direct JATS callers, [`extract_body_paragraphs`](../librarian/jats.py) includes
detached records. Use the second value returned by
`extract_fulltext_records(xml_text)` for the body record count.

## Stage 3: Single-pass Relevance Judge & Evidence Extraction

The merged paragraph pool is segmented into sentences with pySBD, each given a stable
identifier, and judged in batches of `paragraphs_per_judge_batch` paragraphs
(`prompts/stage_3_paragraph_relevance_judge.md`). One LLM call returns an ordered list of sentence
identifiers, which simultaneously filters irrelevant paragraphs, re-ranks the relevant
ones, and extracts the supporting sentences. Cited sentences are grouped by paper into
contiguous evidence spans (`evidence_snippets`) in reading order — a paper whose cited
sentences aren't adjacent yields more than one span rather than one string silently
splicing distant sentences together. There is no cap on evidence length per paper: the
judge's own citation decision is the only filter.

A malformed or truncated judge reply is not discarded outright: ids are salvaged from
the raw text where possible, and an unparseable batch is split and retried (up to two
levels) before giving up on it. Papers the judge never cites are dropped; there is no
final `top_k` cap layered on top of the judge's own decision. Stage 3b/3c (on by default
when `supplementary_stage` is `true`) reads the supplementary files of the kept papers
that declare any and appends the judge's citations from their top BM25-ranked records.

## Stage 3b/3c: Supplementary material

On by default in the library, CLI and HTTP server; off by default in the agent skill and
the research loop. After the relevance judge, Librarian also reads the supplementary PDF,
Word (`.docx`, `.doc`), plain-text (`.txt`, `.md`) and table (`.csv`, `.tsv`, `.xlsx`, `.xls`) files of the kept papers
that declare any (from the PMC Open Access bucket on AWS, then BioStudies, then the
Europe PMC ZIP); the judge reads their best records for the question and its citations
are added to those papers' evidence. This adds up to `supplementary_deadline_seconds`
plus one judge round to a query (pass `--no-supplementary` on the CLI or set
`supplementary_stage = false` to skip it, and set `LIBRARIAN_CACHE_DIR` to reuse
extracted records across runs). Subclasses can override
`LibrarianAgent.read_supplementary` to read the files another way. Legacy `.doc` files
are converted with `antiword` (Linux: `apt install antiword`) or macOS's built-in
`textutil`; with neither on the `PATH` they contribute no text, and the only sign is a
debug log.
