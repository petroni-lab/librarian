# Documentation

Reference guides for **EMBL AI Librarian**. Start with the [README](../README.MD) for an
overview and quickstart.

| Guide | What it covers |
|---|---|
| [Agent skill](skill.md) | Antigravity and opencode setup, first-run details, updates, and child model/effort overrides |
| [Python, CLI and HTTP](usage.md) | CLI flags, research loop, result record schema, embedding hooks, and the FastAPI server |
| [Configuration](configuration.md) | `librarian/config.toml` knobs, `dataclasses.replace()` overrides, and environment variables |
| [Retrieval pipeline](pipeline.md) | Stage-by-stage detail for query planning, retrieval/BM25, relevance judging, and supplementary files |
| [Migration (1.0.0 → 2.0.0)](migration.md) | Breaking API, config, and semantics changes since `v1.0.0` |

For running tests, recording fixtures, and the repository layout, see
[CONTRIBUTING.md](../CONTRIBUTING.md). For benchmark reproduction, see
[evals/Literature/README.md](../evals/Literature/README.md).
