---
name: librarian
description: Retrieve Europe PMC evidence for a biomedical research question. Use when the user needs papers, citations, or literature-backed scientific evidence.
license: MIT
compatibility: Requires network access to Europe PMC; installs uv on first run if missing. Runs in any Agent Skills-compatible harness, but the two LLM steps shell out to a child session, so the `claude`, `codex`, or Antigravity `agy` CLI must be installed and signed in once (the skill installs it if missing).
metadata:
  version: "2.0.1"
---

# Librarian

Runs this repository's `LibrarianAgent` (`librarian/agent.py`) — query planning,
Europe PMC search, full-text chunking, BM25, relevance judge, evidence assembly
— using a fresh `claude`, `codex`, or Antigravity (`agy`) CLI session as its LLM
client. Step 1 runs retrieval and prints the synthesis instructions; Step 2
writes the cited final answer.

## Step 1 — Run retrieval

Run the launcher immediately on one line with the real path and provider
substituted (do not pre-check tools; shell variables do not persist across calls,
and `VAR=x cmd "$VAR"` on one line leaves `$VAR` empty).

macOS / Linux:

```bash
bash "<directory containing this SKILL.md>/scripts/run.sh" search --provider <claude|codex|antigravity> "<user question>"
```

Windows (native PowerShell, no Bash needed):

```powershell
& "<directory containing this SKILL.md>/scripts/run.ps1" search --provider <claude|codex|antigravity> "<user question>"
```

- **Skill directory:** when installed as a Claude plugin, use `${CLAUDE_PLUGIN_ROOT}/skills/librarian`.
- **Provider:** honor an explicit user choice; otherwise match your host (`claude`, `codex`, or `antigravity`). The host and child provider can differ; announce any automatic fallback.
- **Supplementary files:** off by default (`supplementary_stage = false`) to stay within the 540 s budget. Pass `--supplementary` before the question only when the user specifically needs supplementary tables or documents.
- **Timeout:** a run typically takes 1.5–3 min (capped at 540 s). Run in the foreground with the host's longest timeout (in Claude Code, pass `timeout: 600000`).
- **Network approval (first attempt):** in a network-restricted host (such as Codex), request approved network access **on the first attempt** (`sandbox_permissions="require_escalated"` when supported; destinations: Europe PMC, model provider, and on first run `astral.sh` / PyPI).
- **Empty or partial results:** progress goes to stderr; stdout starts with `[Librarian] queries=N paragraphs=N relevant=N`. If `paragraphs=0`, retry once — if still zero, tell the user Librarian found no usable passages. If stderr prints `WARNING: ... judge call(s) failed` or `WARNING: ... sub-query search(es) failed`, tell the user the evidence may be incomplete.

## Step 2 — Synthesize the final answer

After every successful Step 1, the script prints the synthesis instructions
(`librarian/prompts/summarizer.md`) below the evidence report. Do not read that
file separately. Follow those instructions — structure, source-fidelity rules,
and verbatim `Cite as:` markdown links — to answer the user's exact question
directly, not a generic overview of the retrieved papers.

## Failure and context boundaries

- **Evidence only:** use Librarian's retrieved evidence for answers. Never fill gaps from memory.
- **Direct CLI launcher only:** do not replace Step 1 with native subagent tools, and do not read prompts or intermediate files separately.
- **Recover once on failure:** if Step 1 exits non-zero (Python/`uv` setup, missing CLI, sign-in, TLS, or sandbox denial), read `references/troubleshooting.md` in this skill directory and repair each identified prerequisite once through the host's normal permission flow before retrying. Never delete Python environments or login files.
- **Quote the exact error if blocked:** if Librarian remains blocked, report the failing stage and **quote the exact `[Librarian] ...` error line verbatim** in the user's language (do not paraphrase away diagnostic details such as `aswMonFltProxy` or `PermissionError`).
- **Alternate sources require approval:** continue any requested work that can be verified from papers the user supplied; switch to another retrieval source **only if the user authorizes it**, and identify the source used.

## Troubleshooting and overrides

Only read `references/troubleshooting.md` (in the directory containing this
`SKILL.md`) when Step 1 fails, needs setup/auth recovery, or you need
provider model, effort, or `LIBRARIAN_CACHE_DIR` overrides.
