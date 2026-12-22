# Python, CLI and HTTP reference

Install and configure as in the [README](../README.MD#python-cli-and-http) first.

## CLI

Retrieves evidence and synthesizes a cited answer (`--retrieval-only` prints
the ranked passages and raw JSON instead; `--no-supplementary` skips the
supplementary-material pass; `--save-json PATH` writes the run's evidence, counts and
answer to disk). `.env` is loaded automatically.

```bash
uv run main.py "does metformin extend lifespan in mammals?"
```

## Research loop

For questions one retrieval cannot cover, `--research-loop` runs
[`research_loop.py`](../librarian/research_loop.py) instead: the query seeds one
retrieval, then each of three rounds lets an LLM planner select the useful papers of
the latest *context* searches into a ledger and ask new questions of two kinds —
*context* questions that explore the topic and *specific* questions about one
precise point each — run as separate librarian retrievals with their own sizes. A
final call reviews the last batch. A planner reply that does not parse or asks more
questions than a ceiling is sampled again; one still invalid after its retries
ends the rounds early, the final review still runs, and the saved JSON lists it in
`planner_failures`. It prints the selected context evidence plus
every specific result (first 3 papers each), with no synthesis: what to extract
from it is up to you. Budgets are the `[research_loop]` table in
[`config.toml`](../librarian/config.toml); the planner prompt is
[`prompts/research_loop.md`](../librarian/prompts/research_loop.md), or your own with
`--loop-prompt` (it must contain `{previous_searches}` and `{last_searches}`).
Loop retrievals keep supplementary material off by default (pass `--supplementary`
or `build_retrievers(..., supplementary_stage=True)` to opt in). A loop runs dozens
of retrievals, so expect tens of minutes.

```bash
uv run main.py "How does the gut microbiome affect response to cancer immunotherapy?" --research-loop --save-json loop.json
```

## Python

```python
from librarian import LibrarianAgent, load_runtime_config

agent = LibrarianAgent(runtime_config=load_runtime_config())
result = agent.run("does metformin extend lifespan in mammals?")
for paper in result.papers:
    print(paper["title"], paper["year"], paper["pmid"])
    for snippet in paper["evidence_snippets"]:
        print("  ", snippet)
```

`run().papers` contains one record per paper the relevance judge kept — no fixed
top-k. `run()` takes `on_progress=callable` for live stage updates, and the constructor takes
`tracer=` for span tracing (see [`tracing_port.py`](../librarian/tracing_port.py)).

To put `SynthesisAgent` on top of Librarian for a written, cited answer:

```python
from librarian import SynthesisAgent

# Either route + search + summarize in one call:
answer = SynthesisAgent(librarian=agent).run(
    "does metformin extend lifespan in mammals?"
).answer

# Or summarize passages you already retrieved:
answer = SynthesisAgent().run(
    "does metformin extend lifespan in mammals?", result.papers
).answer
```

### Result records

The result is a list of passage dicts:

```python
{
  "evidence_snippets": ["...cited sentence span...", ...],
  # Parallel to evidence_snippets, one entry per span:
  "evidence_sections": ["Results", "Supplementary: Table S1.xlsx", ...],  # where it was cited from
  "evidence_section_types": ["results", "supplementary", ...],  # JATS sec-type ("" if none),
                                                               # "abstract", "fig-caption" or "supplementary"
  "paper_id": "12345678",
  "title": "...", "authors": "...", "journal": "...", "year": "2023",
  "pmid": "12345678", "doi": "10.xxxx/...", "epmcId": "...", "epmcSource": "MED",
  "url": "https://europepmc.org/article/...", "affiliation": "...",
  "has_fulltext": True,
  "fulltext_status": "extracted",  # why the body was or was not read
  "fulltext_note": "",             # short user-facing reason when body was not fully read
  "fulltext_from_pdf": False,      # body built from the article's PDF (the PMC
                                   # bucket's or a source's own), not from JATS
}
```

## Embedding Librarian in another application

Install it directly from GitHub
(`uv add git+https://github.com/petroni-lab/librarian.git` or
`pip install git+https://github.com/petroni-lab/librarian.git`; append `@<tag>` or
`@<commit>` to pin a version), not by name: `librarian` on PyPI is an unrelated
package. Then plug in your own pieces through the constructor and `run()`:

- `llm_client=` — any object with `chat_completion(messages, temperature=...,
  max_tokens=...) -> str`, used instead of building one from `LLM_*`.
- `literature_source=` — your search and full-text backend (a cache, a worker
  pool, ...), implementing `LiteratureSource` in
  [`literature_search.py`](../librarian/literature_search.py). The default,
  `EuropePmcSource`, calls Europe PMC directly and fetches full texts concurrently,
  from the PMC Open Access bucket on AWS first. Because `load_runtime_config()`
  enables `supplementary_stage` by default, implement `fetch_supplementary_many` on
  a custom source to include supplementary files (sources without it are skipped
  without failing the run).
  To cache full texts, wrap any source in `CachedSource(inner, backend)` from
  [`fulltext_cache.py`](../librarian/fulltext_cache.py), with your own `CacheBackend`
  (anything with `get(key)` and `set(key, value, expire_seconds)`), or set
  `LIBRARIAN_CACHE_DIR` for the built-in disk cache (see
  [Configuration](configuration.md)).
- `progress_callback=` on `run()` — called with step `0`, `1`, `2` from the calling
  thread; raise from it to cancel the run.
- `ResearchLoop(..., on_event=...)` — called with `(event_type, payload)` at each
  lifecycle boundary from the calling thread; raise from it to cancel the run. See
  [`librarian/research_loop.py`](../librarian/research_loop.py) for the event names,
  payload schemas, and skip conditions.
- `librarian=` on `SynthesisAgent` — lets `synthesis.run(query, conversation_history=...)`
  route the question (answering from conversation history or searching Europe PMC through
  the injected `LibrarianAgent` when literature is needed) instead of only summarizing
  pre-fetched passages. Subclasses can override `_output_formatting` and
  `_format_direct_reply` to apply channel-specific formatting for `output_channel`.
- `scope_guard=` on `SynthesisAgent` — decides, before routing or searching, whether a
  question is one the agent answers. Anything with `check(query,
  conversation_history) -> ScopeVerdict`, as defined in
  [`scope_port.py`](../librarian/scope_port.py). The default is none: every question goes
  on. `ZeroShotScopeGuard(llm_client=...)` is a ready-made guard that asks the model
  once, with the list of accepted questions in
  [`prompts/scope.md`](../librarian/prompts/scope.md); a question it does not accept gets
  a one-sentence reply and no search. When only part of a question is accepted (a
  research question plus a request for a poem, say), the agent answers that part and
  adds a sentence after the answer saying the rest was not answered.

## HTTP

[`orchestrator.py`](../orchestrator.py) is a minimal FastAPI wrapper:

```bash
uv run uvicorn orchestrator:app --port 8080
curl localhost:8080/run-agent -H 'content-type: application/json' \
    -d '{"query": "does metformin extend lifespan in mammals?"}'
```

`/run-agent/stream` streams one `progress` event per stage, then `result`. Both take
`{"query": ..., "full_text_enrichment": true}`. `GET /health` is the liveness probe;
interactive docs are at `/docs`.
