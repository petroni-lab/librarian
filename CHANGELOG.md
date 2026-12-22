# Changelog

All notable changes to **EMBL AI Librarian** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Shorter `README.MD`:** the usage, configuration, pipeline, agent-skill and migration
  reference now lives in `docs/`, and testing and repository layout in `CONTRIBUTING.md`.

## [2.0.1] - 2026-12-22

First tagged v2 release, covering all changes since `v1.0.0` (superseding the untagged
`2.0.0` version bump in #130 and including the subsequent `2.0.1` skill hardening,
`ResearchLoop` lifecycle events, and ICLR 2027 documentation updates). See
[Migrating from 1.0.0 to 2.0.0](docs/migration.md) for upgrade
examples.

### Breaking Changes

- **Per-run return types and thread-safe agents (#80, #124, #127, #128):**
  `LibrarianAgent.run()` now returns `RunResult(papers, debug)` and
  `SynthesisAgent.run()` returns `SynthesisResult(answer, debug)` (both exported from
  `librarian`). The mutable `last_run_debug` attribute has been removed so one agent
  instance can serve concurrent calls safely; on raised errors, partial stage metadata
  is attached to `exc.run_debug`.
- **Python 3.11+ required (#138):** `requires-python` is now `>=3.11`; Python 3.10 is
  no longer supported.
- **New required `LibrarianRuntimeConfig` fields (#47, #113, #145):** custom TOML
  configs and explicit constructors must set `filter_max_tokens`,
  `supplementary_stage`, `supplementary_deadline_seconds`, `max_supplementary_bytes`,
  and `max_supplementary_records_per_paper` (see `librarian/config.toml` and
  `librarian/config.py`). `supplementary_stage` is enabled by default for single-pass
  CLI (`main.py`), HTTP (`orchestrator.py`), and `load_runtime_config()` callers
  (pass `--no-supplementary` or `dataclasses.replace(cfg, supplementary_stage=False)`
  to disable), while the agent skill and `ResearchLoop` keep it opt-in.
- **`reasoning_effort` sent by default (#142):** `LLMClient` sends
  `reasoning_effort: low` on every chat completion unless `LLM_REASONING_EFFORT`
  specifies another value; set `LLM_REASONING_EFFORT=` empty to omit it. Endpoints
  returning HTTP 400 or 422 for the parameter drop it automatically and retry.
- **Tightened `has_fulltext` semantics and new passage fields (#100, #103, #119, #122):**
  `has_fulltext` is now `True` only when body paragraphs were actually extracted into
  the evidence pool (`fulltext_status` in `{"extracted", "short_body"}`), rather than
  mirroring Europe PMC availability flags. Every returned passage now also includes
  `fulltext_status`, `fulltext_note`, `fulltext_from_pdf`, `evidence_sections`, and
  `evidence_section_types`.
- **Typed search and LLM errors (#72, #99, #109):** Europe PMC search outages raise
  `LiteratureSearchError` (only when every sub-query fails; partial failures are
  recorded in `debug["failed_subqueries"]`), and LLM request failures raise
  `LLMRequestError`.

### Added

- **Iterative `ResearchLoop` (#99, #144, #146):** multi-round *context* and *specific*
  retrieval over a PMID ledger (`librarian/research_loop.py`,
  `librarian/prompts/research_loop.md`, `[research_loop]` in `librarian/config.toml`),
  exposed on the CLI via `--research-loop`, `--loop-prompt`, and `--save-json`.
  Includes `TracingPort` spans, planner retry and over-ceiling re-sampling with
  `LoopResult.planner_failures`, caller-owned partial `LoopResult`, and structured
  lifecycle callbacks via `ResearchLoop(..., on_event=...)`.
- **Supplementary material retrieval — Stage 3b/3c (#73, #81, #82, #83, #111, #113, #145):**
  reads supplementary PDF, Word (`.docx`, `.doc`), plain-text (`.txt`, `.md`), and
  spreadsheet (`.csv`, `.tsv`, `.xlsx`, `.xls`) files for papers kept by the judge,
  resolving sources from the PMC Open Access bucket on AWS, BioStudies, and the
  Europe PMC ZIP fallback. Preserves table headers and column alignment across chunks,
  bounds archive unpacking sizes, caches extracted records with versioned invalidation,
  exposes `list_supplementary` and overridable `LibrarianAgent.read_supplementary`,
  and adds `--supplementary` / `--no-supplementary` and `--save-json` to `main.py`.
- **PMC Open Access AWS full-text retrieval and PDF-to-JATS fallback (#103, #104, #117, #119):**
  `EuropePmcSource` reads open-access JATS full texts concurrently from the PMC Open
  Access bucket on AWS before falling back to Europe PMC `fullTextXML`. When JATS lacks
  a usable body, `librarian/pdf_jats.py` converts the article PDF text layer into
  minimal JATS (filtering headers, footers, front/back matter, keyword blocks, and
  sidebar artifacts) and records `fulltext_from_pdf`.
- **Opt-in on-disk cache (#55, #72, #83, #145):** `CachedSource(inner, backend)` in
  `librarian/fulltext_cache.py` and built-in disk caching via `LIBRARIAN_CACHE_DIR` for
  full texts (with negative TTLs for confirmed permanent failures and
  `Fulltext.from_cache`) and extracted supplementary records.
- **Stage-1 `ranking_terms` with Reciprocal Rank Fusion (#97):** the query planner
  emits optional `ranking_terms` fused with sub-query BM25 via RRF in Stage 2 and
  Stage 3b without adding extra Europe PMC searches.
- **`SynthesisAgent` routing, conversation history, scope guard, and formatting hooks (#53, #57, #69, #129):**
  pass `librarian=` to `SynthesisAgent` so `run(query, conversation_history=...)`
  routes between answering from conversation history and searching Europe PMC; pass
  `scope_guard=` (`ScopePort` / `ZeroShotScopeGuard` in `librarian/scope_port.py`,
  `librarian/prompts/scope.md`) to screen out-of-scope requests; override
  `_output_formatting` and `_format_direct_reply` for channel-specific formatting.
- **Packaging, embedder extension points, and diagnostics (#45, #46, #47, #72, #81, #99):**
  added a Hatchling build backend for direct GitHub tarball installs; injectable
  `llm_client=` and `literature_source=` (`LiteratureSource` protocol) on
  `LibrarianAgent`; `progress_callback=` on `run()` with exception-based cancellation;
  optional Europe PMC `synonym=` expansion; `LLMClient(content_only=True)`; Stage-2
  tracing spans; and per-run judge telemetry in `RunResult.debug["judge_requests"]`.
  All supplementary-reader, disk-cache, and OS-TLS packages (`pypdf`, `python-docx`,
  `openpyxl`, `xlrd`, `diskcache`, `truststore`) ship in the core install with no
  optional extras.
- **Offline recorded-run regression suite and CI (#93, #95, #116):** added the
  recorded-run replay harness (`tests/record_fixture.py`, `tests/fixture_replay.py`,
  `tests/RECORDED_FIXTURE_FLOW.md`), GitHub Actions CI running `uv run pytest tests`
  offline on every PR (`.github/workflows/tests.yml`), and `AGENTS.md` (imported by
  `CLAUDE.md`).
- **Standalone LAB-Bench SuppQA harness (#73, #81, #97, #133):** added
  `evals/Literature/SuppQA/` with pinned question loading, preflight dependency checks,
  and per-stage provenance analysis.

### Changed

- **Agent skill architecture and cross-platform bootstrap (#50, #62, #63, #64, #114, #121, #147):**
  replaced the four-step skill scripts with `skills/librarian/scripts/search.py`
  driving `LibrarianAgent` directly through a CLI-session adapter (`_direct_session.py`,
  with Claude thinking disabled by default for faster runs and a whole-run timeout
  budget). Added native Windows PowerShell support (`run.ps1`), improved Claude Desktop
  and Antigravity CLI discovery and sign-in, automatic writable-directory fallback on
  sandboxed hosts, OS TLS certificate trust (`truststore` + `uv` system certs),
  partial sub-query warnings, unpinned `.claude-plugin/plugin.json` so Claude plugin
  installs track `main`, and a streamlined `SKILL.md` paired with
  `skills/librarian/references/troubleshooting.md`.
- **Concurrent full-text fetching (#49, #55):** `EuropePmcSource` fetches open-access
  full texts concurrently, confirms permanent HTTP failures (`400`/`403`/`404`/`410`)
  before trusting them, and requests `fullTextXML` only for open-access records.
- **Paper acceptance, figures, and documentation (#68, #71, #89, #130, #149, #150, #151, #152, #153):**
  updated `README.MD` and `evals/Literature/` docs for **ICLR 2027** acceptance
  (`arXiv:2607.28229`), refreshed Figure 1 (`assets/benchmark_summary.png`) and the
  pipeline diagram (`assets/PMC_Librarian_v5-1.png`), added the EMBL header logo
  (`assets/embl-logo.png`), and updated install badges and the BibTeX citation.

### Fixed

- **Concurrency and thread safety (#80, #124, #127, #128):** eliminated shared mutable
  per-run state, switched pySBD sentence segmentation to per-call instances (preventing
  dropped sentences under concurrency), gave each worker thread its own `PyStemmer`
  BM25 stemmer, and lock-guarded concurrent HTTP 400/422 parameter-drop retries in
  `LLMClient`.
- **Partial Europe PMC search resilience (#109):** a single failing sub-query no longer
  discards papers from the remaining sub-queries; failures are recorded in
  `debug["failed_subqueries"]` and `search.failed_query_count` spans, and the Europe
  PMC search request timeout was increased.
- **Europe PMC query syntax and BM25 ranking (#88, #96):** aligned Stage-1 planner
  instructions and validator rules with live Europe PMC fields (ISO 639-2/B `LANG:`
  codes, rejecting unsupported `MESH:`, accepting newly verified live fields), stripped
  negated terms and filter values before BM25 ranking, and preserved document order on
  BM25 score ties.
- **JATS XML extraction (#102, #110, #120, #123):** read detached `<floats-group>`
  figures and tables without inflating body-length checks, emit one labelled
  `fig-caption` record per `<fig>` (stripping inline figures from prose), exclude
  title-only boilerplate sections, and drop `<sec sec-type="supplementary">` body
  sections that previously triggered `KeyError`.
- **Evaluation harness reliability (#80, #87, #131, #133, #134, #135, #139, #140, #141, #142, #143):**
  fixed the LitQA2 runner command and 91-question split, ProClaim `RunResult.papers`
  unpacking and `emit_verdict` confidence check, failed-row retry and score exclusion,
  ScholarQA zero-answer detection, graceful ScholarQA-Multi skip when GPUs cannot be
  queried, fresh-clone TOML config loading, reasoning-effort propagation, and relocked
  benchmark environments verified by `tests/test_eval_env_locks.py`.

### Removed

- Legacy four-step skill scripts (`skills/librarian/scripts/step1_query_prompt.py`–`step4_finalize.py` and `_runs.py`) (#50).
- `last_run_debug` attributes on `LibrarianAgent` and `SynthesisAgent` (#80).
- Python 3.10 support (#138).

## [1.0.0] - 2026-09-30

Reference release for the paper
[*Agents Don't Need a New Index: A Scientific Knowledge Layer over Lexical Search*](https://arxiv.org/abs/2607.28229)
(`arXiv:2607.28229`).

### Added

- **Evaluation harness (`evals/Literature/`):** benchmark suites and scripts for
  ScholarQA-Bench, ProClaim-eval, open-form LitQA2 (via AstaBench), and LAB-Bench, each
  in its own locked environment.
- **Synthesis agent (`SynthesisAgent`):** generates cited answers from retrieved
  evidence; `main.py` synthesizes by default (pass `--retrieval-only` for ranked
  passages).
- **Agent skill (`skills/librarian/`):** installable skill and plugin manifests for
  Codex, Claude Code, Antigravity, and opencode running on the host agent's own model
  access.
- **Reworked retrieval pipeline:** paragraph-level pooling across sub-queries, single
  relevance judge with snippet-level citations, author affiliation metadata, uncapped
  per-paper evidence, TOML runtime configuration (`librarian/config.toml`), HTTP
  orchestrator (`orchestrator.py`), and optional `tracer=` span-tracing hook
  (`librarian/tracing_port.py`).

[2.0.1]: https://github.com/petroni-lab/librarian/compare/v1.0.0...v2.0.1
[1.0.0]: https://github.com/petroni-lab/librarian/releases/tag/v1.0.0
