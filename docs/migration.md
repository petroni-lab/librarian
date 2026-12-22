# Migrating from 1.0.0 to 2.0.0

Version 2.0.0 changes the Python return values of both agents, adds required
configuration keys, and tightens full-text and search error reporting. Update existing
callers as follows:

| In 1.0.0 | In 2.0.0 |
| --- | --- |
| `papers = agent.run(query)` | `papers = agent.run(query).papers` |
| `answer = synthesis.run(query, papers)` | `answer = synthesis.run(query, papers).answer` |
| `agent.last_run_debug` | Save the retrieval result and read `result.debug` |
| `synthesis.last_run_debug` | Save the synthesis result and read `result.debug` |

When you need both the output and its debug details, call `run()` once and keep
its result:

```python
retrieval = agent.run(query)
papers = retrieval.papers
search_queries = retrieval.debug.get("search_queries", [])

synthesis_result = synthesis.run(query, papers)
answer = synthesis_result.answer
route = synthesis_result.debug["action"]
```

Retrieval returns `RunResult(papers, debug)`; synthesis returns
`SynthesisResult(answer, debug)`. Both types are exported from `librarian`.
`last_run_debug` has been removed. Keeping debug details with each result
prevents concurrent calls on one agent from overwriting each other's details.
Injected clients, sources, scope guards, and tracers must also support concurrent
calls; configure agents before sharing them.

A Europe PMC search that fails for one sub-query skips only that sub-query: the
run continues with the others and lists the failed ones in
`debug["failed_subqueries"]` (`{"query", "error"}` each). The run raises
`LiteratureSearchError` only when every sub-query's search failed.

If the pipeline raises, no result is returned. Read partial debug details from
the original exception's `run_debug` attribute instead:

```python
from librarian.literature_search import LiteratureSearchError

try:
    retrieval = agent.run(query)
except LiteratureSearchError as exc:
    failed = exc.run_debug.get("failed_subqueries", [])
    print("Search failed for every sub-query:", [f["query"] for f in failed])
    raise
```

For a failed search through `synthesis.run(query)`, `exc.run_debug` also includes
the route (`action`) and the rewritten search query (`query`) once routing has
completed. Debug details contain only the stages completed before the failure.

Other breaking changes since 1.0.0:

- **Python 3.11+** — `requires-python` is now `>=3.11`; Python 3.10 is no longer
  supported.
- **`reasoning_effort` is sent by default** — every chat completion carries
  `reasoning_effort: low` unless `LLM_REASONING_EFFORT` sets another level; set it
  empty to omit the field. In 1.0.0 the field was sent only when the variable was set.
- **`LibrarianRuntimeConfig` required fields** — custom TOML files or explicit
  constructors now require `filter_max_tokens` and the supplementary-stage knobs
  (`supplementary_stage`, `supplementary_deadline_seconds`, `max_supplementary_bytes`,
  `max_supplementary_records_per_paper`); see
  [`librarian/config.toml`](../librarian/config.toml) and
  [`librarian/config.py`](../librarian/config.py). `supplementary_stage` is `true` by
  default in `config.toml` for single-pass CLI (`main.py`), HTTP (`orchestrator.py`),
  and direct `load_runtime_config()` callers — pass `--no-supplementary` on the CLI
  or `replace(load_runtime_config(), supplementary_stage=False)` in Python to skip
  it. The agent skill (`skills/librarian/`) and `ResearchLoop` (`--research-loop`,
  `build_retrievers`) keep it off by default (`--supplementary` /
  `supplementary_stage=True` opts in). Custom `LiteratureSource` implementations
  without `fetch_supplementary_many` are skipped cleanly.
- **No optional extras** — the Word/spreadsheet supplementary readers and `diskcache`
  are now core dependencies in `pyproject.toml` (install `librarian` directly with no
  `[extra]` suffix; the unused `docling` extra was removed).
- **`has_fulltext` semantics** — now `True` only when full-text body paragraphs were
  actually read into the evidence pool (`fulltext_status` in `{"extracted", "short_body"}`),
  rather than reflecting Europe PMC's `inEPMC` / `hasFreeFullText` flags. Each passage
  now also carries `fulltext_status`, `fulltext_note`, `fulltext_from_pdf`,
  `evidence_sections` and `evidence_section_types`.
- **Error types** — Europe PMC search outages raise `LiteratureSearchError` (only when
  every sub-query fails) and LLM client failures raise `LLMRequestError`.

The CLI commands and HTTP response fields are unchanged.
