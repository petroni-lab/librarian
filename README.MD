<div align="center">

<img src="assets/embl-logo.png" alt="EMBL logo" width="260">
<h1>AI Librarian</h1>

<h3>The life-sciences knowledge layer for AI agents</h3>

<!-- TODO: project page, once one exists
<h4><a href="https://your-project-page.example">Project Page 🚀</a></h4>
-->

<!--
  TODO: capture a real run and drop it here as assets/demo.gif or assets/teaser.png
  (e.g. a terminal recording of `uv run main.py "<question>"` showing the spinner
  stages and the final ranked evidence passages).
-->
<!-- <img src="assets/PLACEHOLDER-demo.gif" alt="Demo: a natural-language question going in, ranked evidence passages coming out" width="90%"> -->

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-blueviolet.svg?style=for-the-badge)](https://arxiv.org/abs/2607.28229)
[![Paper](https://img.shields.io/badge/arXiv-2607.28229-b31b1b.svg?style=for-the-badge)](https://arxiv.org/abs/2607.28229)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg?style=for-the-badge)](https://www.python.org/)
![Visitors](https://hits.sh/github.com/petroni-lab/librarian.svg?style=for-the-badge&label=visitors&color=44cc11)
[![License](https://img.shields.io/badge/license-MIT-green.svg?style=for-the-badge)](LICENSE)
[![Europe PMC](https://img.shields.io/badge/Europe_PMC-40M%2B_records-0A5032?style=for-the-badge)](https://europepmc.org/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=for-the-badge)](#-contributing)
[![Stars](https://img.shields.io/github/stars/petroni-lab/librarian?logo=github&style=for-the-badge)](https://github.com/petroni-lab/librarian/stargazers)

[![Codex](https://img.shields.io/badge/Codex-install-412991?logo=data:image/svg%2bxml;base64,PHN2ZyByb2xlPSJpbWciIHZpZXdCb3g9IjAgMCAyNCAyNCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48dGl0bGU+T3BlbkFJPC90aXRsZT48cGF0aCBmaWxsPSJ3aGl0ZSIgZD0iTTIyLjI4MTkgOS44MjExYTUuOTg0NyA1Ljk4NDcgMCAwIDAtLjUxNTctNC45MTA4IDYuMDQ2MiA2LjA0NjIgMCAwIDAtNi41MDk4LTIuOUE2LjA2NTEgNi4wNjUxIDAgMCAwIDQuOTgwNyA0LjE4MThhNS45ODQ3IDUuOTg0NyAwIDAgMC0zLjk5NzcgMi45IDYuMDQ2MiA2LjA0NjIgMCAwIDAgLjc0MjcgNy4wOTY2IDUuOTggNS45OCAwIDAgMCAuNTExIDQuOTEwNyA2LjA1MSA2LjA1MSAwIDAgMCA2LjUxNDYgMi45MDAxQTUuOTg0NyA1Ljk4NDcgMCAwIDAgMTMuMjU5OSAyNGE2LjA1NTcgNi4wNTU3IDAgMCAwIDUuNzcxOC00LjIwNTggNS45ODk0IDUuOTg5NCAwIDAgMCAzLjk5NzctMi45MDAxIDYuMDU1NyA2LjA1NTcgMCAwIDAtLjc0NzUtNy4wNzI5em0tOS4wMjIgMTIuNjA4MWE0LjQ3NTUgNC40NzU1IDAgMCAxLTIuODc2NC0xLjA0MDhsLjE0MTktLjA4MDQgNC43NzgzLTIuNzU4MmEuNzk0OC43OTQ4IDAgMCAwIC4zOTI3LS42ODEzdi02LjczNjlsMi4wMiAxLjE2ODZhLjA3MS4wNzEgMCAwIDEgLjAzOC4wNTJ2NS41ODI2YTQuNTA0IDQuNTA0IDAgMCAxLTQuNDk0NSA0LjQ5NDR6bS05LjY2MDctNC4xMjU0YTQuNDcwOCA0LjQ3MDggMCAwIDEtLjUzNDYtMy4wMTM3bC4xNDIuMDg1MiA0Ljc4MyAyLjc1ODJhLjc3MTIuNzcxMiAwIDAgMCAuNzgwNiAwbDUuODQyOC0zLjM2ODV2Mi4zMzI0YS4wODA0LjA4MDQgMCAwIDEtLjAzMzIuMDYxNUw5Ljc0IDE5Ljk1MDJhNC40OTkyIDQuNDk5MiAwIDAgMS02LjE0MDgtMS42NDY0ek0yLjM0MDggNy44OTU2YTQuNDg1IDQuNDg1IDAgMCAxIDIuMzY1NS0xLjk3MjhWMTEuNmEuNzY2NC43NjY0IDAgMCAwIC4zODc5LjY3NjVsNS44MTQ0IDMuMzU0My0yLjAyMDEgMS4xNjg1YS4wNzU3LjA3NTcgMCAwIDEtLjA3MSAwbC00LjgzMDMtMi43ODY1QTQuNTA0IDQuNTA0IDAgMCAxIDIuMzQwOCA3Ljg3MnptMTYuNTk2MyAzLjg1NThMMTMuMTAzOCA4LjM2NCAxNS4xMTkyIDcuMmEuMDc1Ny4wNzU3IDAgMCAxIC4wNzEgMGw0LjgzMDMgMi43OTEzYTQuNDk0NCA0LjQ5NDQgMCAwIDEtLjY3NjUgOC4xMDQydi01LjY3NzJhLjc5Ljc5IDAgMCAwLS40MDctLjY2N3ptMi4wMTA3LTMuMDIzMWwtLjE0Mi0uMDg1Mi00Ljc3MzUtMi43ODE4YS43NzU5Ljc3NTkgMCAwIDAtLjc4NTQgMEw5LjQwOSA5LjIyOTdWNi44OTc0YS4wNjYyLjA2NjIgMCAwIDEgLjAyODQtLjA2MTVsNC44MzAzLTIuNzg2NmE0LjQ5OTIgNC40OTkyIDAgMCAxIDYuNjgwMiA0LjY2ek04LjMwNjUgMTIuODYzbC0yLjAyLTEuMTYzOGEuMDgwNC4wODA0IDAgMCAxLS4wMzgtLjA1NjdWNi4wNzQyYTQuNDk5MiA0LjQ5OTIgMCAwIDEgNy4zNzU3LTMuNDUzN2wtLjE0Mi4wODA1TDguNzA0IDUuNDU5YS43OTQ4Ljc5NDggMCAwIDAtLjM5MjcuNjgxM3ptMS4wOTc2LTIuMzY1NGwyLjYwMi0xLjQ5OTggMi42MDY5IDEuNDk5OHYyLjk5OTRsLTIuNTk3NCAxLjQ5OTctMi42MDY3LTEuNDk5N1oiLz48L3N2Zz4=&style=for-the-badge)](#install-codex)
[![Claude Code](https://img.shields.io/badge/Claude_Code-install-D97757?logo=claude&logoColor=white&style=for-the-badge)](#install-claude)
[![Antigravity](https://img.shields.io/badge/Antigravity-install-4285F4?logo=google&logoColor=white&style=for-the-badge)](#install-antigravity-opencode)
[![opencode](https://img.shields.io/badge/opencode-install-1A1A1A?logo=opencode&logoColor=white&style=for-the-badge)](#install-antigravity-opencode)

</div>

<div align="center"><img src="assets/benchmark_summary.png" alt="Benchmark results: Librarian vs. baselines on open-form LitQA2, ScholarQABench, and ProClaim-eval" width="85%"></div>

**EMBL AI Librarian** is a knowledge layer that upgrades Europe PMC for AI agents. Its
40M+ records were built for people: they expect keywords and fielded query syntax, and
return whole papers. With Librarian, an agent asks in natural language and gets back
the evidence that answers it: the relevant passages, each with its citation. A single
LLM plans complementary sub-queries against the live Europe PMC search, reads the
papers they return, and locates the evidence. Across literature synthesis, claim
verification, and open-form QA, grounding agents in Librarian matches or outperforms
dense retrieval pipelines, web search, and direct Europe PMC API search — without
building an embedding index.

<div align="center">

<h5>If EMBL AI Librarian is useful to you, please consider giving it a ⭐</h5>

</div>

---

## 📰 News

* **[2026.12.22]** **v2.0.1** — first tagged v2 release, adding structured
  `ResearchLoop` lifecycle events (`on_event=`), hardened sandbox/TLS agent-skill
  bootstrap (`truststore` + `references/troubleshooting.md`), and the ICLR 2027
  documentation refresh on top of the 2.0.0 pipeline overhaul. See the full
  [CHANGELOG.md](CHANGELOG.md).
* **[2026.12.18]** The EMBL AI Librarian [paper](https://arxiv.org/abs/2607.28229) has been
  accepted at **ICLR 2027**!
* **[2026.12.14]** **v2.0.0** — major release with iterative retrieval, richer full-text
  and supplementary-material reading, synthesis routing & scope control, full-text
  caching, thread-safe concurrent runs, and a faster agent skill:
  - **Iterative research loop (`ResearchLoop`, `--research-loop`)**: multi-round
    context/specific retrieval over a PMID ledger with configurable budgets in
    `[research_loop]` ([`librarian/research_loop.py`](librarian/research_loop.py)).
  - **Richer full-text extraction**: concurrent full-text fetching from the PMC Open
    Access bucket on AWS first (falling back to PDF-to-JATS conversion via
    [`pdf_jats.py`](librarian/pdf_jats.py) and Europe PMC `fullTextXML`), detached
    `<floats-group>` figures and tables, labelled figure captions (`fig-caption`),
    boilerplate section filtering, and explicit `fulltext_status`, `fulltext_note`,
    `fulltext_from_pdf`, `evidence_sections` and `evidence_section_types` on every
    passage.
  - **Supplementary material (Stage 3b/3c), on by default**: reads supplementary
    PDF, Word, text and spreadsheet files (PMC AWS bucket → BioStudies → Europe PMC ZIP)
    for papers kept by the judge, with extracted-record caching (`--no-supplementary`
    or `supplementary_stage = false` in [`config.toml`](librarian/config.toml) disables
    it). All supplementary and on-disk cache dependencies ship in the core install.
  - **Retrieval, synthesis & embedding upgrades**: Stage-1 `ranking_terms` fused with
    BM25 via Reciprocal Rank Fusion, live-aligned Europe PMC query validation,
    `SynthesisAgent` routing, conversation history and optional `scope_guard=`, opt-in
    on-disk cache (`LIBRARIAN_CACHE_DIR` / `CachedSource`), injectable `llm_client=` and
    `literature_source=` ports, and an offline recorded-run CI test suite.
  - **Thread-safe concurrent runs (breaking Python API)**: `LibrarianAgent.run()` and
    `SynthesisAgent.run()` return `RunResult(papers, debug)` and
    `SynthesisResult(answer, debug)` (removing `last_run_debug`), with thread-safe
    sentence splitting, per-thread BM25 stemmers, concurrent LLM 400/422 retry handling, and
    partial sub-query failure resilience. See
    [Migrating from 1.0.0 to 2.0.0](#migrating-from-100-to-200).
  - **Agent skill overhaul**: runs `LibrarianAgent` directly via a CLI-session client
    (much faster Claude runs with thinking disabled), improved first-run bootstrap on
    macOS/Linux/Windows, and auto-updating plugin manifests.
* **[2026.09.30]** **v1.0** — the reference release for the
  [paper](https://arxiv.org/abs/2607.28229). It ships the evaluation harness: the
  benchmark suites and scripts for ScholarQA-Bench, ProClaim-eval, open-form LitQA2 and
  LAB-Bench, each run in its own locked environment. See
  [`evals/Literature/`](evals/Literature/README.md).
<details>
<summary>Older news</summary>

* **[2026.09.14]** Synthesis agent: `SynthesisAgent` turns the retrieved evidence
  into a cited answer, and `main.py` now does so by default — pass `--retrieval-only`
  for the previous ranked-passages output. It reuses the skill's summarizer prompt,
  so the citation discipline is identical whichever path produced the answer.

* **[2026.09.11]** Librarian is now installable as an **agent skill** — two commands
  in Claude Code or Codex, and a directory symlink for Antigravity and opencode.
  See [🛠️ Install as an agent skill](#️-install-as-an-agent-skill). The same run is also served over HTTP by
  [`orchestrator.py`](orchestrator.py) — see [🐍 Python, CLI & HTTP](#-python-cli--http).
* **[2026.09.03]** Retrieval pipeline rework: paragraph-level pooling across
  sub-queries, a single relevance judge (replacing the two concurrent
  full-text/abstract judges), snippet-level citations, author affiliation,
  uncapped per-paper evidence, and an optional `tracer=` span-tracing hook.
  See [⚙️ Configuration](#️-configuration) — several knobs changed with it.
* **[2026.07.31]** Preprint available on arXiv.
* **[2026.07.30]** Initial release of the EMBL AI Librarian agent and retrieval pipeline.

</details>

---

## 🛠️ Install as an agent skill

Open the section for your agent for a one-minute install. No API key needed: Librarian runs on your agent's own model access.

<a id="install-codex"></a>
<details>
<summary><img src="https://github.com/openai.png?size=32" width="16" height="16" alt=""> <b>Codex / ChatGPT (desktop app)</b> — no terminal needed</summary>

<br>

**Settings → Plugins → Add → Add plugin marketplace**, source
`petroni-lab/librarian`, then search **librarian** in Plugins and click **+**. Type
`/librarian` followed by your question in a new chat.

<img src="assets/install-codex.gif" alt="Installing Librarian from the Codex desktop app: Settings, Plugins, Add plugin marketplace, petroni-lab/librarian, then add librarian" width="90%">

Prefer the Codex CLI?
```bash
codex plugin marketplace add petroni-lab/librarian
codex plugin add librarian@librarian
```

</details>

<a id="install-claude"></a>
<details>
<summary><img src="https://cdn.simpleicons.org/claude/D97757" width="16" height="16" alt=""> <b>Claude (desktop app)</b> — no terminal needed</summary>

<br>

**Settings → Plugins → Add → Add marketplace**, type
`petroni-lab/librarian`, then install **EMBL AI Librarian**. Type `/librarian`
followed by your question in a new chat.

<img src="assets/install-claude-code.gif" alt="Installing Librarian from the Claude desktop app: Settings, Plugins, Add marketplace, petroni-lab/librarian, install" width="90%">

Prefer the Claude Code CLI?
```
/plugin marketplace add petroni-lab/librarian
/plugin install librarian@librarian
```

</details>

<a id="install-antigravity-opencode"></a>
<details>
<summary><img src="https://cdn.jsdelivr.net/gh/selfhst/icons/png/google-antigravity.png" width="16" height="16" alt=""> <img src="https://cdn.simpleicons.org/opencode/888888" width="16" height="16" alt=""> <b>Antigravity / opencode</b></summary>

<br>

Keep a full clone: the skill runs the Python package inside it. Antigravity IDE
uses `~/.gemini/config/skills`, while opencode uses `~/.agents/skills`.
See [Antigravity's skill locations](https://antigravity.google/docs/skills).

macOS/Linux (Antigravity IDE):
```bash
git clone https://github.com/petroni-lab/librarian.git && cd librarian
mkdir -p ~/.gemini/config/skills
ln -s "$PWD/skills/librarian" ~/.gemini/config/skills/librarian
```

Windows PowerShell (Antigravity IDE; junctions need no Administrator privileges):
```powershell
git clone https://github.com/petroni-lab/librarian.git; cd librarian
New-Item -ItemType Directory -Force "$HOME\.gemini\config\skills" | Out-Null
New-Item -ItemType Junction -Path "$HOME\.gemini\config\skills\librarian" -Target "$PWD\skills\librarian"
```

For opencode, substitute `.agents/skills` for `.gemini/config/skills` above;
for the standalone Antigravity CLI, use `.gemini/antigravity-cli/skills`.
Antigravity also scans workspace `.agents/skills/`. On Windows with
`core.symlinks=false`, the tracked `.agents/skills/librarian` link becomes a
text file. The global junction above avoids it; for workspace discovery,
replace **only that Git link placeholder** with a junction:

```powershell
# From the repository root, only when this path is a plain text file:
if (Test-Path .agents/skills/librarian -PathType Leaf) {
    Remove-Item .agents/skills/librarian
    New-Item -ItemType Junction -Path "$PWD\.agents\skills\librarian" -Target "$PWD\skills\librarian"
}
```

Inspect active skills in Antigravity's Customizations menu and start a fresh
conversation after registration. The IDE and CLI are separate installations.
Install `agy` using the [official guide](https://antigravity.google/docs/cli/install/):
`irm https://antigravity.google/cli/install.ps1 | iex` on Windows, or
`curl -fsSL https://antigravity.google/cli/install.sh | bash` on macOS/Linux.
Verify `agy --version`, then run `agy` interactively to sign in once.
You can explicitly use another installed, signed-in provider such as Codex
from Antigravity by requesting `--provider codex`.

</details>

### Using the skill

Ask a biomedical question — the skill activates on its own:

> *Find me evidence on whether metformin extends lifespan in mammals.*

**First run:** ask your question in chat. The launcher reuses or installs
[uv](https://docs.astral.sh/uv/), prepares Python and its dependencies, and
starts the search. The agent handles setup and retries in the same chat.
Codex desktop's bundled CLI and Claude's `CLAUDE_CODE_EXECPATH` are supported.

You only need to intervene for an approval or an interactive sign-in the agent
cannot complete. Desktop login may not authenticate child CLIs; the agent will
open the relevant CLI when possible, ask you to complete sign-in, then resume.
Copying only `skills/librarian/` will not work — keep the whole repository.

On Windows the skill uses `scripts/run.ps1`, so Bash is not required. Both
launchers use UTF-8, prefer an installed Python 3.11+ before downloading one,
automatically redirect `uv`'s cache and Python directories to a writable temp
or workspace folder when a sandbox blocks the default location, and install the
locked runtime dependencies into an environment outside the plugin checkout.
Both `uv` and Python (`truststore`) trust the OS certificate store so corporate
proxies and antivirus HTTPS scanners work without manual overrides. A first run
may still need approved network access for Python and package downloads in
addition to Europe PMC and the model provider. The PowerShell launcher also
retries a broken uv managed-Python link once using the reported directory's
working `python.exe`. If Python setup still fails, see
[`skills/librarian/references/troubleshooting.md`](skills/librarian/references/troubleshooting.md).

### Keeping the skill up to date

An installed plugin is a cached copy: a change pushed to `main` reaches you only
when your agent refreshes that copy, and a plugin cannot switch that on for you.

- **Claude Code:** turn on auto-update once: run `/plugin`, open **Marketplaces**,
  select `librarian`, and enable auto-update. To update by hand instead:
  ```bash
  claude plugin marketplace update librarian && claude plugin update librarian@librarian
  ```
- **Codex:** Codex refreshes Git marketplaces in the background when it starts,
  so restarting it is usually enough. To refresh right away:
  ```bash
  codex plugin marketplace upgrade librarian
  ```
- **Antigravity / opencode (clone):** `git pull` in the clone.

Restart the agent after updating.

<details>
<summary><b>Child model and effort controls</b></summary>

<br>

The skill's two LLM stages (query planning, relevance judging) run as short-lived
child sessions of the authenticated CLI, not through the `LLM_*` settings used by
`main.py`. The skill keeps `supplementary_stage` off by default so runs stay
within CLI session timeouts (pass `--supplementary` to `run.sh` / `run.ps1` to opt
in). Defaults:

| Provider | Child model | Effort | Overrides |
|---|---|---|---|
| Claude Code | configured Claude model | `low` | `LIBRARIAN_CLAUDE_EFFORT` |
| Codex | `gpt-5.6-luna` | `low` | `LIBRARIAN_CODEX_MODEL`, `LIBRARIAN_CODEX_EFFORT` |
| Antigravity | `gemini-3.7-flash-low` | tier is in the model slug | `LIBRARIAN_ANTIGRAVITY_MODEL`, `LIBRARIAN_ANTIGRAVITY_EFFORT` |

Export overrides before starting the parent agent so its children inherit them; an
empty value restores the CLI's default. Low effort is intentional: both stages return
one bounded JSON object from material already in their prompts.

```bash
export LIBRARIAN_CODEX_MODEL=gpt-5.6-terra LIBRARIAN_CODEX_EFFORT=medium
codex
```

</details>

---

## 🐍 Python, CLI & HTTP

For developers: the same pipeline as a library, a command-line tool, and a web
service. These need an OpenAI-compatible LLM endpoint (self-hosted vLLM or a remote
provider).

```bash
git clone https://github.com/petroni-lab/librarian.git && cd librarian
uv sync
cp .env.example .env   # set LLM_BASE_URL, LLM_MODEL, LLM_API_KEY (optional: LLM_REASONING_EFFORT)
```

**CLI** — retrieves evidence and synthesizes a cited answer (`--retrieval-only` prints
the ranked passages and raw JSON instead; `--no-supplementary` skips the
supplementary-material pass; `--save-json PATH` writes the run's evidence, counts and
answer to disk). `.env` is loaded automatically.

```bash
uv run main.py "does metformin extend lifespan in mammals?"
```

**Research loop** — for questions one retrieval cannot cover, `--research-loop` runs
[`research_loop.py`](librarian/research_loop.py) instead: the query seeds one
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
[`config.toml`](librarian/config.toml); the planner prompt is
[`prompts/research_loop.md`](librarian/prompts/research_loop.md), or your own with
`--loop-prompt` (it must contain `{previous_searches}` and `{last_searches}`).
Loop retrievals keep supplementary material off by default (pass `--supplementary`
or `build_retrievers(..., supplementary_stage=True)` to opt in). A loop runs dozens
of retrievals, so expect tens of minutes.

```bash
uv run main.py "How does the gut microbiome affect response to cancer immunotherapy?" --research-loop --save-json loop.json
```

**Python:**

```python
from librarian.agent import LibrarianAgent
from librarian.config import load_runtime_config

agent = LibrarianAgent(runtime_config=load_runtime_config())
result = agent.run("does metformin extend lifespan in mammals?")
for paper in result.papers:
    print(paper["title"], paper["year"], paper["pmid"])
    for snippet in paper["evidence_snippets"]:
        print("  ", snippet)
```

`run().papers` contains one record per paper the relevance judge kept — no fixed
top-k. `run()` takes `on_progress=callable` for live stage updates, and the constructor takes
`tracer=` for span tracing (see [`tracing_port.py`](librarian/tracing_port.py)).

**Embedding librarian** in another application: install it from a commit tarball
(`pip install https://github.com/petroni-lab/librarian/archive/<sha>.tar.gz`), then
plug in your own pieces through the constructor and `run()`:

- `llm_client=` — any object with `chat_completion(messages, temperature=...,
  max_tokens=...) -> str`, used instead of building one from `LLM_*`.
- `literature_source=` — your search and full-text backend (a cache, a worker
  pool, ...), implementing `LiteratureSource` in
  [`literature_search.py`](librarian/literature_search.py). The default,
  `EuropePmcSource`, calls Europe PMC directly and fetches full texts concurrently,
  from the PMC Open Access bucket on AWS first. Because `load_runtime_config()`
  enables `supplementary_stage` by default, implement `fetch_supplementary_many` on
  a custom source to include supplementary files (sources without it are skipped
  without failing the run).
  To cache full texts, wrap any source in `CachedSource(inner, backend)` from
  [`fulltext_cache.py`](librarian/fulltext_cache.py), with your own `CacheBackend`
  (anything with `get(key)` and `set(key, value, expire_seconds)`), or set
  `LIBRARIAN_CACHE_DIR` for the built-in disk cache (see Configuration).
- `progress_callback=` on `run()` — called with step `0`, `1`, `2` from the calling
  thread; raise from it to cancel the run.
- `ResearchLoop(..., on_event=...)` — called with `(event_type, payload)` at each
  lifecycle boundary from the calling thread; raise from it to cancel the run. See
  [`librarian/research_loop.py`](librarian/research_loop.py) for the event names,
  payload schemas, and skip conditions.
- `librarian=` on `SynthesisAgent` — lets `synthesis.run(query, conversation_history=...)`
  route the question (answering from conversation history or searching Europe PMC through
  the injected `LibrarianAgent` when literature is needed) instead of only summarizing
  pre-fetched passages. Subclasses can override `_output_formatting` and
  `_format_direct_reply` to apply channel-specific formatting for `output_channel`.
- `scope_guard=` on `SynthesisAgent` — decides, before routing or searching, whether a
  question is one the agent answers. Anything with `check(query,
  conversation_history) -> ScopeVerdict`, as defined in
  [`scope_port.py`](librarian/scope_port.py). The default is none: every question goes
  on. `ZeroShotScopeGuard(llm_client=...)` is a ready-made guard that asks the model
  once, with the list of accepted questions in
  [`prompts/scope.md`](librarian/prompts/scope.md); a question it does not accept gets
  a one-sentence reply and no search. When only part of a question is accepted (a
  research question plus a request for a poem, say), the agent answers that part and
  adds a sentence after the answer saying the rest was not answered.

**HTTP** — [`orchestrator.py`](orchestrator.py) is a minimal FastAPI wrapper:

```bash
uv run uvicorn orchestrator:app --port 8080
curl localhost:8080/run-agent -H 'content-type: application/json' \
    -d '{"query": "does metformin extend lifespan in mammals?"}'
```

`/run-agent/stream` streams one `progress` event per stage, then `result`. Both take
`{"query": ..., "full_text_enrichment": true}`. `GET /health` is the liveness probe;
interactive docs are at `/docs`.

> **The paper's numbers.** All reported results were measured before this release, with
> self-hosted models from the **GLM-5 family** (**GLM-5** (`glm-5-fp8`) and
> **GLM-5.3-Flash**) served through [vLLM](https://github.com/vllm-project/vllm) for
> Librarian's LLM stages (with 8 sub-queries and `supplementary_stage = false`).
> [`evals/Literature`](evals/Literature/README.md) holds the harness they were measured
> with and the [limits of re-running it](evals/Literature/README.md#limits-of-a-rerun).
> Librarian runs with any OpenAI-compatible endpoint, but weaker models give noticeably
> different evidence quality — the planner has to emit valid Europe PMC fielded syntax.

---

## 😮 Highlights

### 🗣️ Natural language in, ranked evidence out

Europe PMC and similar resources were not built for AI agents: they take keywords and
complex query syntax and return whole papers, so every agent has to learn the syntax,
issue several searches, and read full papers just to find the evidence it needs.
**EMBL AI Librarian** upgrades that interface — an agent asks a question the way a person
would, and gets back the passages that answer it, each paired with citation metadata and
the Europe PMC query that retrieved it.

### 🧭 No index to maintain: one planning call, deterministic retrieval, one judging pass

Librarian keeps no dense vector index of its own — it queries Europe PMC's live search
directly. One LLM call plans complementary sub-queries; everything in between is
deterministic and cheap (query validation, search, full-text fetch, BM25 paragraph
ranking, hierarchical dedup). A single batched LLM pass then filters, re-ranks, and
extracts the final evidence sentences.

### 📈 Consistent gains across three scientific benchmarks

Equipping life-science agents with the Librarian knowledge layer improves results across
all three literature-grounded benchmarks we evaluate — without building or hosting a
dense embedding index:

| Benchmark | Metric | Controlled baseline | + Librarian |
|---|---|---|---|
| **Open-form LitQA2** (GPT-5.4) | Accuracy | 17.6 (no retrieval) / 44.0 (Europe PMC API) / 70.3 (web search) | **78.0** (GLM-5) / 74.0 (GLM-5.3-Flash) |
| **ScholarQABench — Bio** (GLM-5.3-Flash) | Citation F1 | 68.8 (BM25) / 70.6 (Dense) / 74.2 (Dense + reranker, OSDS) | **74.8** (OSDS) / **74.4** (live Europe PMC) |
| **ScholarQABench — Neu** (GLM-5.3-Flash) | Citation F1 | 68.5 (BM25) / 69.2 (Dense) / 73.0 (Dense + reranker, OSDS) | **77.2** (OSDS) / **76.2** (live Europe PMC) |
| **ScholarQABench — Bio / Neu** (GLM-5) | Citation F1 | 67.0 / 68.5 (same agent, BM25 on OSDS) | **73.8 / 79.4** (Multi LLM: **4.91** vs. 4.10) |
| **ProClaim-eval** (Verifier Agent, Claude Sonnet 4.6) | Agreement w/ expert consensus | 0.53 (PubMed + Semantic Scholar) | **0.68** (+15 pts; adapted ProClaim: **0.84** vs. 0.79 reported) |

- **Dense-level synthesis quality with no index:** With the corpus (OSDS) and Synthesis
  Agent (GLM-5.3-Flash) held fixed, Librarian beats BM25 by **+6.0 Bio / +8.7 Neu**
  Citation F1, matches OpenScholar's dense retriever and reranker on Bio, and exceeds it
  on Neu (**+4.2** on OSDS; **+3.1** on live Europe PMC) without hosting a 365 GB
  half-precision (728 GB full-precision) embedding index. At GLM-5.3-Flash rates,
  retrieval costs ~$0.0088 per query (median latency 23.2 s).
- **Beats direct API and web search:** On open-form LitQA2, a GPT-5.4 agent scores
  **+28.6 points** higher with Librarian than when calling the Europe PMC API itself
  (same seed: 72.5 vs. 44.0, using 612 vs. 11.1K retrieved tokens) and **+7.7 points**
  higher than web search (78.0 vs. 70.3). On ProClaim-eval, it raises the one-prompt
  Verifier Agent by **+15 points** over PubMed + Semantic Scholar (0.68 vs. 0.53);
  adapting ProClaim's pipeline to Librarian's pre-selected evidence reaches **0.84**
  (vs. 0.79 reported), while inside ProClaim's unchanged loop it performs on par with
  PubMed + S2.
- **Negative control (LAB-Bench):** On four biology workflow categories whose answers
  are not in the literature (`DbQA`, `SeqQA`, `ProtocolQA`, `Cloning Scenarios`), a
  prompt-only control shows that retrieved literature adds nothing over the prompt alone
  (54.2% vs. 55.7% for GPT-5.4, p = 0.22), contrasting with the +60-point gain on LitQA2
  (17.6% → 78.0%). See the [paper](https://arxiv.org/abs/2607.28229) for full tables,
  component ablations, and cost analysis.

---

## Migrating from 1.0.0 to 2.0.0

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
  [`librarian/config.toml`](librarian/config.toml) and
  [`librarian/config.py`](librarian/config.py). `supplementary_stage` is `true` by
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

## 🔄 Pipeline Overview

`LibrarianAgent.run(query)` is a single pass (`librarian/agent.py`):

<div align="center"><img src="assets/PMC_Librarian_v5-1.png" alt="Pipeline diagram: natural-language query to sub-queries, Europe PMC retrieval with BM25 paragraph ranking, then filtering and evidence extraction" width="80%"></div>


<details>
<summary><b>Stage 1: Subqueries Generation</b></summary>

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

</details>

<details>
<summary><b>Stage 2: Per-sub-query Retrieval + Paragraph BM25 Ranking</b></summary>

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

For direct JATS callers, [`extract_body_paragraphs`](librarian/jats.py) includes
detached records. Use the second value returned by
`extract_fulltext_records(xml_text)` for the body record count.

</details>

<details>
<summary><b>Stage 3: Single-pass Relevance Judge & Evidence Extraction</b></summary>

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

</details>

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

---

## ⚙️ Configuration

<details>
<summary>Show</summary>

Retrieval knobs live in [`librarian/config.toml`](librarian/config.toml), parsed into
the frozen `LibrarianRuntimeConfig` dataclass in `librarian/config.py`. The shipped
core retrieval knobs closely follow the paper (Table 5 uses 8 sub-queries and
`supplementary_stage = false`; `supplementary_stage` is now enabled by default in
`config.toml`).

The file is self-contained and every knob is required — there is no fallback and no
env-var override. A knob missing from the TOML, or a `num_subqueries` below 3, fails
loudly at load rather than silently defaulting:

| Knob (`config.toml`) | Default | Meaning |
|---|---|---|
| `default_model_name` | `""` | model to request; empty falls back to the `LLM_MODEL` env var |
| `query_budget_guidance` | see file | how the budget is split across recall / coverage / precision queries; `{max_queries}` is filled from `num_subqueries` |
| `num_subqueries` | 7 | sub-queries the planner generates and runs |
| `papers_per_subquery` | 50 | Europe PMC results fetched per sub-query |
| `paragraphs_per_subquery` | 16 | top-BM25 paragraphs kept per sub-query |
| `paragraphs_per_judge_batch` | 128 | paragraphs per Stage-3 LLM call |
| `max_paragraph_words` | 250 | window size before a long paragraph is split |
| `paragraph_overlap_words` | 50 | overlap between adjacent split windows |
| `filter_temperature` | 0.1 | relevance-judge temperature |
| `filter_max_tokens` | 8192 | output budget per Stage-3 LLM call |
| `supplementary_stage` | see file | enable the Stage 3b/3c supplementary-material pass (on by default) |
| `supplementary_deadline_seconds` | see file | time budget for reading kept papers' supplementary files |
| `max_supplementary_bytes` | see file | byte cap per paper on downloaded supplementary documents |
| `max_supplementary_records_per_paper` | see file | top BM25 supplementary records per paper passed to the Stage-3c judge |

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

</details>

---

## 📁 Layout

<details>
<summary>Show</summary>

```
pyproject.toml                 project metadata + dependencies (managed by uv)
CHANGELOG.md                   release history since v1.0.0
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
evals/Literature/              evaluation harness: one locked environment per benchmark suite
assets/                        README images and install GIFs
```

</details>

Pipeline regression tests live in `tests/`; see [Testing](#-testing).

---

## ⚠️ Scope & Limitations

Worth knowing before you plug Librarian into a pipeline:

- **Coverage is bounded by Europe PMC.** The full text of paywalled papers is not
  available; those records contribute their abstract only. Extending coverage to other
  EMBL resources (OpenTargets, UniProt, ChEMBL) is planned.
- **Single retrieval round by default.** `LibrarianAgent.run()` issues multiple
  complementary sub-queries in one pass to improve recall, without looping. For broad
  or multi-hop questions that need iterative follow-up searches, use
  [`ResearchLoop`](librarian/research_loop.py) (`--research-loop`).
- **Text only.** Librarian reads caption paragraphs and table text. It cannot interpret
  figure images or visual table layout. Our paper's LAB-Bench evaluation excludes FigQA,
  TableQA, and SuppQA (a standalone SuppQA evaluation harness lives in
  [`evals/Literature/SuppQA/`](evals/Literature/SuppQA/README.md)).
- **Supplementary material (Stage 3b/3c) is on by default.** After the relevance judge,
  Librarian also reads the supplementary PDF, Word (`.docx`, `.doc`), plain-text
  (`.txt`, `.md`) and table (`.csv`, `.tsv`, `.xlsx`, `.xls`) files of the kept papers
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

---

## 🧪 Testing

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

---

## 🤝 Contributing

Issues and pull requests are welcome.

---

## 📄 Citation

If you use EMBL AI Librarian in your research, please cite:

```bibtex
@misc{sigillo2026agentsdontneednew,
      title={Agents Don't Need a New Index: A Scientific Knowledge Layer over Lexical Search},
      author={Luigi Sigillo and Matteo Silvestri and Francesco Tabaro and Rajat Bhatnagar and Syed Irtaza Mubashar and Matt Jeffryes and Daljit Nijjer and Vittorio Perera and Ola Spjuth and Julio Saez-Rodriguez and Melissa Harrison and Fabio Petroni},
      year={2026},
      eprint={2607.28229},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2607.28229},
}
```

---

## 🙏 Acknowledgements

We thank the maintainers of:

- **[Europe PMC](https://europepmc.org/)** — the literature search and full-text API this project builds on
- **[uv](https://docs.astral.sh/uv/)** — Python packaging and environment management
- **[bm25s](https://github.com/xhluca/bm25s)** — fast BM25 paragraph ranking
- **[pysbd](https://github.com/nipunsadvilkar/pySBD)** — sentence boundary detection for evidence extraction

---

## 🌟 Star History

<!-- NOTE: the sealed_token below is embedded in a public file — confirm with
     star-history what it grants before leaving it in the repo. -->

<a href="https://www.star-history.com/?repos=petroni-lab%2Flibrarian&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=petroni-lab/librarian&type=date&theme=dark&legend=top-left&sealed_token=7YgSzSG-SjWbF5xWHHCFQtFqKLapQcVuOL42QMnicXID2d2AbFdS_vqV8pxk-39o8e-i4oeUzGYgEYi2iYQJHVxVVCKGohjFjutFhp25g23bUxe7gZ9LbhXfaB0_AlK5x3pig7NRcSuM_545_CQCKU4zdLXdbRX8bnLwhTPoNO_gF0wTkS2a9ZgMzpGh" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=petroni-lab/librarian&type=date&legend=top-left&sealed_token=7YgSzSG-SjWbF5xWHHCFQtFqKLapQcVuOL42QMnicXID2d2AbFdS_vqV8pxk-39o8e-i4oeUzGYgEYi2iYQJHVxVVCKGohjFjutFhp25g23bUxe7gZ9LbhXfaB0_AlK5x3pig7NRcSuM_545_CQCKU4zdLXdbRX8bnLwhTPoNO_gF0wTkS2a9ZgMzpGh" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=petroni-lab/librarian&type=date&legend=top-left&sealed_token=7YgSzSG-SjWbF5xWHHCFQtFqKLapQcVuOL42QMnicXID2d2AbFdS_vqV8pxk-39o8e-i4oeUzGYgEYi2iYQJHVxVVCKGohjFjutFhp25g23bUxe7gZ9LbhXfaB0_AlK5x3pig7NRcSuM_545_CQCKU4zdLXdbRX8bnLwhTPoNO_gF0wTkS2a9ZgMzpGh" />
 </picture>
</a>

---

## 📝 License

Released under the MIT License. See [LICENSE](LICENSE) for details.
