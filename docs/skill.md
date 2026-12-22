# Agent skill: setup details

The one-minute installs for Codex and Claude are in the [README](../README.MD#install).

## Antigravity and opencode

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

## First run

Ask your question in chat. The launcher reuses or installs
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
[`skills/librarian/references/troubleshooting.md`](../skills/librarian/references/troubleshooting.md).

## Keeping the skill up to date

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

## Child model and effort controls

The skill's two LLM stages (query planning, relevance judging) run as short-lived
child sessions of the authenticated CLI, not through the `LLM_*` settings used by
`main.py`. The skill keeps `supplementary_stage` off by default so runs stay
within CLI session timeouts (pass `--supplementary` to `run.sh` / `run.ps1` to opt
in). The variables that change each provider's child model and effort, with their
defaults, are listed in the
[troubleshooting guide](../skills/librarian/references/troubleshooting.md#4-provider-model-effort-and-cache-overrides).

Export overrides before starting the parent agent so its children inherit them; an
empty value restores the CLI's default. Low effort is intentional: both stages return
one bounded JSON object from material already in their prompts.

```bash
export LIBRARIAN_CODEX_MODEL=gpt-5.6-terra LIBRARIAN_CODEX_EFFORT=medium
codex
```
