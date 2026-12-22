# Contributing

Issues and pull requests are welcome. [AGENTS.md](AGENTS.md) holds the full rules for code,
tests, documentation and pull requests; they apply to people and coding agents alike.

## Testing

```bash
uv run pytest tests
```

Everything runs offline: no LLM endpoint, network access or credentials. The
[Tests workflow](.github/workflows/tests.yml) runs the same command on every
pull request and every push to `main`.

`tests/test_recorded_run.py` replays real Librarian runs recorded under
`tests/fixtures/integration/`. It hands each run's recorded LLM answers and
Europe PMC results back to the agent through its `llm_client` and
`literature_source` arguments and checks that every stage lands where it
landed when recorded. A replay catches regressions; it does not establish that
the recorded output was correct.

Re-record a case after any intended change to the prompts, sub-query planning,
ranking, chunking, paragraph merging, the judge, or `LibrarianRuntimeConfig`'s
fields, in the same pull request:

```bash
uv run python tests/record_fixture.py --overwrite \
  --case macrophage_activation \
  --query "How does interferon-gamma activate inflammatory gene expression in human macrophages?"
```

Recording needs a reachable OpenAI-compatible endpoint (`--llm-base-url`,
default `http://127.0.0.1:8000/v1`; `LLM_API_KEY` if it needs a key) and
Europe PMC. See [`tests/RECORDED_FIXTURE_FLOW.md`](tests/RECORDED_FIXTURE_FLOW.md)
for how recording and replay work.

## Repository layout

```
pyproject.toml                 project metadata + dependencies (managed by uv)
CHANGELOG.md                   release history since v1.0.0
CONTRIBUTING.md                tests and repository layout
AGENTS.md                      working contract and repo rules for coding agents (imported by CLAUDE.md)
main.py                        CLI entrypoint (synthesis by default, --retrieval-only, --no-supplementary, --research-loop)
orchestrator.py                minimal FastAPI server (blocking + SSE endpoints)
.agents/skills/librarian       symlink to skills/librarian (workspace discovery for Antigravity/opencode)
.claude-plugin/                Claude plugin manifest + Claude marketplace (no `version`: installs track commits)
.codex-plugin/                 Codex plugin manifest
.agents/plugins/               Codex marketplace index
skills/librarian/
  SKILL.md                     the agent skill (Agent Skills spec)
  references/troubleshooting.md setup, auth, TLS/sandbox recovery & provider overrides
  scripts/run.sh               Bash launcher: resolves root, provisions deps via uv
  scripts/run.ps1              Windows launcher: writable-cache fallback, system certs & Python link recovery
  scripts/search.py            runs LibrarianAgent with a CLI-session LLM client
  scripts/_direct_session.py   Claude Code, Codex and Antigravity CLI-session adapter
librarian/
  agent.py                     the retrieval pipeline (start here)
  research_loop.py             ResearchLoop: iterative context/specific retrieval over a PMID ledger
  synthesis.py                 SynthesisAgent: cited answer over the evidence; with a librarian it also routes, searches and reads the conversation history
  citations.py                 author-year citation keys + the summarizer's paper blocks
  config.py                    LibrarianRuntimeConfig, ResearchLoopConfig + config.toml loaders
  config.toml                  the tuning knobs themselves
  tracing_port.py              TracingPort protocol + no-op default (optional tracer=)
  scope_port.py                ScopePort protocol + ZeroShotScopeGuard (optional scope_guard= on SynthesisAgent)
  llm_client.py                minimal OpenAI-compatible client
  literature_search.py         Europe PMC search, AWS PMC OA / BioStudies / Europe PMC full-text & supplementary fetch
  fulltext_cache.py            opt-in full-text and supplementary record cache (CachedSource)
  jats.py                      JATS full-text XML -> body, figure-caption & table records
  pdf_jats.py                  PDF text-layer -> minimal JATS converter (fallback when JATS has no body)
  supplementary.py             supplementary PDF/Word/text/spreadsheet extraction
  progress.py                  stdlib terminal spinner for live progress
  prompts/                     query planner, relevance-judge, router, scope, summarizer, research-loop prompts
  query_validation/            deterministic Europe PMC query validation
tests/                         pytest suite; tests/fixtures/ holds recorded runs replayed offline
docs/                          usage, configuration, pipeline, skill and migration guides
evals/Literature/              evaluation harness: one locked environment per benchmark suite
assets/                        README images and install GIFs
```
