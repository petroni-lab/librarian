<div align="center">

<img src="assets/embl-logo.png" alt="EMBL logo" width="260">
<h1>AI Librarian</h1>

<h3>The life-sciences knowledge layer for AI agents</h3>

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-blueviolet.svg?style=for-the-badge)](https://arxiv.org/abs/2607.28229)
[![Paper](https://img.shields.io/badge/arXiv-2607.28229-b31b1b.svg?style=for-the-badge)](https://arxiv.org/abs/2607.28229)
[![Tests](https://img.shields.io/github/actions/workflow/status/petroni-lab/librarian/tests.yml?branch=main&label=tests&style=for-the-badge)](https://github.com/petroni-lab/librarian/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg?style=for-the-badge)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg?style=for-the-badge)](LICENSE)

[Install](#install) · [Python, CLI and HTTP](#python-cli-and-http) · [How it works](#how-it-works) · [Results](#results) · [Docs](docs/) · [Citation](#citation)

</div>

**EMBL AI Librarian** lets an AI agent ask a biomedical question in plain language and
get back the passages that answer it, each with its citation. It runs on the live
[Europe PMC](https://europepmc.org/) search (40M+ records), so there is no embedding
index to build or host. A single LLM writes the search queries, reads the papers they
return and picks out the evidence.

<div align="center">
<img src="assets/benchmark_summary.png" alt="Benchmark results: Librarian vs. baselines on open-form LitQA2, ScholarQABench, and ProClaim-eval" width="85%">
</div>
<p align="center"><sub>Summary from the <a href="https://arxiv.org/abs/2607.28229">paper</a>: ScholarQABench bars show live Europe PMC; ProClaim-eval shows agreement as a percentage. See <a href="#results">Results</a> for per-arm details.</sub></p>

## Example

Ask a question in your coding agent, or run it from the CLI:

```bash
uv run main.py --retrieval-only \
  "How does interferon-gamma activate inflammatory gene expression in human macrophages?"
```

Librarian turns the question into several Europe PMC searches, such as:

```text
(TITLE_ABS:"interferon-gamma" OR TITLE_ABS:"IFN-gamma" OR TITLE_ABS:"IFNG")
  AND (TITLE_ABS:macrophage OR TITLE_ABS:monocyte)
```

and returns the sentences that answer it, with the paper and section they come from:

```text
[1] Interferon regulatory factor 1: a key transcriptional node orchestrating macrophage
    polarization: mechanisms and therapeutic potential. (2026)
    PMID: 42985020  PMCID: PMC13732450  DOI: 10.3389/fimmu.2026.1884705
    - [Utilizing multi-omics technologies to decipher the IRF1 regulatory network]
      [...] Gene expression regulated by IRF1-STAT1 at locations where chromatin is
      accessible are inhibited by JAKi, while gene expression regulated by AP-1 and other
      factors are unaffected by JAKi (127). [...]

[2] Potential pathogenic role of CXCL9+CXCL10+ macrophages and prognostic value of
    cytokines in human immune checkpoint inhibitor-associated myocarditis [...] (2026)
    PMID: 43163382  PMCID: PMC13849564  DOI: 10.3389/fonc.2026.1994457
    - [In silico analysis further supports the potential pathogenic role of [...]]
      [...] a putative feed-forward loop whereby IFN-γ may prime macrophages for enhanced
      chemokine production (32, 33) [...]
```

<sub>Real output, shortened at each [...] and re-wrapped, from a small
[recorded run](tests/fixtures/integration/macrophage_activation/). A default run searches
more widely.</sub>

Want a written, cited answer instead of raw passages? Drop `--retrieval-only` — `main.py`
then runs the built-in `SynthesisAgent` on top of Librarian (see
[Python, CLI and HTTP](#python-cli-and-http) to use `SynthesisAgent` from Python).

## Install

Librarian installs as a skill in your coding agent. It uses your agent's own model
access, so you don't need an API key.

**Claude Code**

```
/plugin marketplace add petroni-lab/librarian
/plugin install librarian@librarian
```

**Codex**

```bash
codex plugin marketplace add petroni-lab/librarian
codex plugin add librarian@librarian
```

<details>
<summary><b>Claude desktop app</b> (no terminal needed)</summary>

<br>

**Settings → Plugins → Add → Add marketplace**, type `petroni-lab/librarian`, then
install **EMBL AI Librarian**.

<img src="assets/install-claude-code.gif" alt="Installing Librarian from the Claude desktop app: Settings, Plugins, Add marketplace, petroni-lab/librarian, install" width="90%">

</details>

<details>
<summary><b>Codex / ChatGPT desktop app</b> (no terminal needed)</summary>

<br>

**Settings → Plugins → Add → Add plugin marketplace**, source `petroni-lab/librarian`,
then search **librarian** in Plugins and click **+**.

<img src="assets/install-codex.gif" alt="Installing Librarian from the Codex desktop app: Settings, Plugins, Add plugin marketplace, petroni-lab/librarian, then add librarian" width="90%">

</details>

**Antigravity and opencode:** clone the repository and link the skill folder, as shown in
[docs/skill.md](docs/skill.md#antigravity-and-opencode).

Then ask a biomedical question in a new chat, or start it with `/librarian`:

> *Find me evidence on whether metformin extends lifespan in mammals.*

The first run sets up Python and its dependencies for you. For updates, sign-in and model
settings, see [docs/skill.md](docs/skill.md).

## Python, CLI and HTTP

You need [uv](https://docs.astral.sh/uv/) and an OpenAI-compatible LLM endpoint
(self-hosted vLLM or a remote provider).

```bash
git clone https://github.com/petroni-lab/librarian.git && cd librarian
uv sync
cp .env.example .env   # set LLM_BASE_URL, LLM_MODEL, LLM_API_KEY
uv run main.py "does metformin extend lifespan in mammals?"
```

For broad questions that need several rounds of searching, add `--research-loop`; expect
it to take tens of minutes.

```python
from librarian import LibrarianAgent, load_runtime_config

agent = LibrarianAgent(runtime_config=load_runtime_config())
result = agent.run("does metformin extend lifespan in mammals?")
for paper in result.papers:
    print(paper["title"], paper["year"], paper["pmid"])
    for snippet in paper["evidence_snippets"]:
        print("  ", snippet)
```

To put a synthesis agent on top of Librarian for a written, cited answer (or pass
`result.papers` to `SynthesisAgent().run(query, result.papers)` if you already retrieved
them):

```python
from librarian import SynthesisAgent

synthesis = SynthesisAgent(librarian=agent)
answer = synthesis.run("does metformin extend lifespan in mammals?").answer
```

To serve the same pipeline over HTTP (`POST /run-agent` and SSE `/run-agent/stream`):

```bash
uv run uvicorn orchestrator:app --port 8080
```

To use Librarian in your own project, install it directly from GitHub (append `@<tag>`
to pin a release):

```bash
uv add git+https://github.com/petroni-lab/librarian.git
# or: pip install git+https://github.com/petroni-lab/librarian.git
```

> [!WARNING]
> Don't install `librarian` by name with pip or uv. On PyPI that name belongs to an
> unrelated card game library.

| Guide | What it covers |
|---|---|
| [Usage](docs/usage.md) | CLI flags, research loop, result fields, HTTP server, plugging in your own LLM client or literature source |
| [Configuration](docs/configuration.md) | every setting and environment variable |
| [Migration](docs/migration.md) | moving from 1.0.0 to 2.0.0 |

## How it works

<div align="center"><img src="assets/PMC_Librarian_v5-1.png" alt="Pipeline diagram: natural-language query to sub-queries, Europe PMC retrieval with BM25 paragraph ranking, then filtering and evidence extraction" width="80%"></div>

1. **Plan.** The LLM turns the question into complementary Europe PMC queries, and a
   syntax validator checks them.
2. **Retrieve.** The queries run in parallel. Abstracts and open-access full texts are
   split into paragraphs and ranked with BM25.
3. **Judge.** The LLM reads the best paragraphs, drops the irrelevant ones and extracts
   the sentences that answer the question.

The library, CLI and HTTP server then also read the supplementary files of the papers that
were kept. See [docs/pipeline.md](docs/pipeline.md) for each stage in detail.

## Results

| Benchmark | Without Librarian | With Librarian |
|---|---|---|
| **LitQA2**, open-form: accuracy (%) | 17.6 no retrieval<br>70.3 web search | **78.0** |
| **LitQA2**, open-form, single seed: accuracy (%) | 44.0 agent calling the Europe PMC API | **72.5** |
| **ScholarQABench**, Bio / Neu: Citation F1 | 68.8 / 68.5 BM25<br>74.2 / 73.0 dense retriever + reranker | **74.8 / 77.2** (OSDS)<br>**74.4 / 76.2** (live Europe PMC) |
| **ProClaim-eval**: agreement with experts | 0.53 PubMed + Semantic Scholar | **0.68** |

The answering model is the same within each row: GPT-5.4 for LitQA2, GLM-5.3-Flash for
ScholarQABench and Claude Sonnet 4.6 for ProClaim-eval. The two LitQA2 rows are separate
experiments: Librarian ran on GLM-5 in the first and on GLM-5.3-Flash in the second.
ScholarQABench baselines search the OpenScholar Data Store (OSDS); the chart above plots
Librarian on live Europe PMC.

- **Cost, speed and footprint:** a median of $0.0088 and 23.2 seconds per query with
  GLM-5.3-Flash, with no dense index to host (OpenScholar's OSDS index is 365 GB in half
  precision). On LitQA2, Librarian passes 612 vs. 11.1K retrieved tokens to the answering
  model compared to direct Europe PMC API calls.
- **Where it doesn't help:** on four LAB-Bench tasks whose answers are not in papers,
  adding evidence changes nothing (54.2% with it, 55.7% with the same prompt and no
  evidence).

The [paper](https://arxiv.org/abs/2607.28229) has the full tables, ablations and cost
analysis.

### Reproducing the paper

The paper's numbers were measured with release
[v1.0.0](https://github.com/petroni-lab/librarian/tree/v1.0.0), using 8 sub-queries and
GLM-5 or GLM-5.3-Flash served through [vLLM](https://github.com/vllm-project/vllm).

```bash
git checkout v1.0.0   # then set num_subqueries = 8 in librarian/config.toml
```

Then follow [`evals/Literature`](evals/Literature/README.md). Expect close but not
identical numbers, because Europe PMC changes every day; see the
[limits of a rerun](evals/Literature/README.md#limits-of-a-rerun).

## Limitations

- **Europe PMC only.** For paywalled papers, Librarian sees the abstract but not the full
  text.
- **One round of searching by default.** Use `--research-loop` for multi-step questions.
- **Text only.** It reads captions and table text, but not figure images.
- **The LLM matters.** Weaker models return noticeably worse evidence, because the planner
  has to write valid Europe PMC queries.

## News

- **2026.12.22:** [v2.0.1](https://github.com/petroni-lab/librarian/releases/tag/v2.0.1)
  adds the research loop, supplementary files and thread-safe runs. See the
  [changelog](CHANGELOG.md) and the [migration guide](docs/migration.md).
- **2026.12.18:** The [paper](https://arxiv.org/abs/2607.28229) is accepted at ICLR 2027.
- **2026.09.30:** [v1.0.0](https://github.com/petroni-lab/librarian/releases/tag/v1.0.0),
  the reference release for the paper, with the evaluation harness.
- **2026.07.31:** Preprint on arXiv.

## Citation

```bibtex
@misc{sigillo2026agentsdontneednew,
      title={Agents Don't Need a New Index: A Scientific Knowledge Layer over Lexical Search},
      author={Luigi Sigillo and Matteo Silvestri and Francesco Tabaro and Rajat Bhatnagar and Syed Irtaza Mubashar and Matt Jeffryes and Daljit Nijjar and Vittorio Perera and Ola Spjuth and Julio Saez-Rodriguez and Melissa Harrison and Fabio Petroni},
      year={2026},
      eprint={2607.28229},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2607.28229},
}
```

## Contributing and contact

Found a bug or have a question? [Open an issue](https://github.com/petroni-lab/librarian/issues).
Pull requests are welcome: [CONTRIBUTING.md](CONTRIBUTING.md) explains the tests and the
code layout.

## Acknowledgements

Librarian builds on [Europe PMC](https://europepmc.org/),
[uv](https://docs.astral.sh/uv/), [bm25s](https://github.com/xhluca/bm25s) and
[pySBD](https://github.com/nipunsadvilkar/pySBD). Thank you to their maintainers.

## Star history

<!-- NOTE: the sealed_token below is embedded in a public file — confirm with
     star-history what it grants before leaving it in the repo. -->

<a href="https://www.star-history.com/?repos=petroni-lab%2Flibrarian&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=petroni-lab/librarian&type=date&theme=dark&legend=top-left&sealed_token=7YgSzSG-SjWbF5xWHHCFQtFqKLapQcVuOL42QMnicXID2d2AbFdS_vqV8pxk-39o8e-i4oeUzGYgEYi2iYQJHVxVVCKGohjFjutFhp25g23bUxe7gZ9LbhXfaB0_AlK5x3pig7NRcSuM_545_CQCKU4zdLXdbRX8bnLwhTPoNO_gF0wTkS2a9ZgMzpGh" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=petroni-lab/librarian&type=date&legend=top-left&sealed_token=7YgSzSG-SjWbF5xWHHCFQtFqKLapQcVuOL42QMnicXID2d2AbFdS_vqV8pxk-39o8e-i4oeUzGYgEYi2iYQJHVxVVCKGohjFjutFhp25g23bUxe7gZ9LbhXfaB0_AlK5x3pig7NRcSuM_545_CQCKU4zdLXdbRX8bnLwhTPoNO_gF0wTkS2a9ZgMzpGh" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=petroni-lab/librarian&type=date&legend=top-left&sealed_token=7YgSzSG-SjWbF5xWHHCFQtFqKLapQcVuOL42QMnicXID2d2AbFdS_vqV8pxk-39o8e-i4oeUzGYgEYi2iYQJHVxVVCKGohjFjutFhp25g23bUxe7gZ9LbhXfaB0_AlK5x3pig7NRcSuM_545_CQCKU4zdLXdbRX8bnLwhTPoNO_gF0wTkS2a9ZgMzpGh" />
 </picture>
</a>

## License

[MIT](LICENSE)
