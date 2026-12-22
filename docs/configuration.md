# Configuration

Retrieval knobs live in [`librarian/config.toml`](../librarian/config.toml), parsed into
the frozen `LibrarianRuntimeConfig` dataclass in `librarian/config.py`. The shipped
core retrieval knobs closely follow the paper (Table 5 uses 8 sub-queries and
`supplementary_stage = false`; `supplementary_stage` is now enabled by default in
`config.toml`).

The file holds the default values and is self-contained. Every knob is required — there is
no fallback and no env-var override. A knob missing from the TOML, or a `num_subqueries` below 3, fails
loudly at load rather than silently defaulting:

| Knob (`config.toml`) | Meaning |
|---|---|
| `default_model_name` | model to request; empty falls back to the `LLM_MODEL` env var |
| `query_budget_guidance` | how the budget is split across recall / coverage / precision queries; `{max_queries}` is filled from `num_subqueries` |
| `num_subqueries` | sub-queries the planner generates and runs |
| `papers_per_subquery` | Europe PMC results fetched per sub-query |
| `paragraphs_per_subquery` | top-BM25 paragraphs kept per sub-query |
| `paragraphs_per_judge_batch` | paragraphs per Stage-3 LLM call |
| `max_paragraph_words` | window size before a long paragraph is split |
| `paragraph_overlap_words` | overlap between adjacent split windows |
| `filter_temperature` | relevance-judge temperature |
| `filter_max_tokens` | output budget per Stage-3 LLM call |
| `supplementary_stage` | enable the Stage 3b/3c supplementary-material pass (on by default) |
| `supplementary_deadline_seconds` | time budget for reading kept papers' supplementary files |
| `max_supplementary_bytes` | byte cap per paper on downloaded supplementary documents |
| `max_supplementary_records_per_paper` | top BM25 supplementary records per paper passed to the Stage-3c judge |

The `[research_loop]` table, last in the file, holds the research loop's budgets
(round count, per-type question ceilings, planner call settings, concurrent
retrievals) and the sizing knobs of its `seed`, `context` and `specific`
retrievals; `load_research_loop_config()` reads it, `LibrarianRuntimeConfig`
ignores it. Each key is commented in the file.

`paragraphs_per_judge_batch` should be `>= paragraphs_per_subquery * num_subqueries`
so the whole pool is judged in one call — the judge ranks globally, but results from
several batches are only concatenated in batch order, so a smaller value silently
degrades the ranking to per-batch. Raise all three knobs together.

`LibrarianAgent` has no implicit default: the config is a mandatory constructor
argument, so every caller decides its own.

```python
from librarian import LibrarianAgent, load_runtime_config

agent = LibrarianAgent(runtime_config=load_runtime_config())
```

For a one-off change (an ablation sweep, say) don't edit the file — `replace()` the
loaded config. Validation re-runs, so a sweep is checked exactly like the file is:

```python
from dataclasses import replace

cfg = replace(load_runtime_config(), num_subqueries=3, papers_per_subquery=20)
agent = LibrarianAgent(runtime_config=cfg)
```

Three settings stay outside the config file, since they belong to the process rather than
to retrieval tuning:

| Env var | Default | Meaning |
|---|---|---|
| `LITERATURE_BM25_STEMMING` | on | Snowball stemming for BM25 (`0` to disable) |
| `LLM_REASONING_EFFORT` | `low` | `reasoning_effort` sent on every chat completion (e.g. `low`, `medium`, `high`); set empty (`LLM_REASONING_EFFORT=`) to omit. An endpoint that rejects the field with 400 or 422 gets it once; the client then drops it |
| `LIBRARIAN_CACHE_DIR` | unset | Cache full texts and extracted supplementary records on disk in this directory (included in the core install). Successes live 60 days, confirmed 404s 7; capped at 1 GB |
