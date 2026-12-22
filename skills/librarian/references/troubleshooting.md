# Librarian Skill Troubleshooting and Overrides

Read this file only when Step 1 fails, needs setup or authentication recovery,
or requires model/effort/cache overrides. Repair each identified prerequisite
once through the host's normal permission flow, then rerun the original search.
Never delete Python environments or login files; leave terminal commands,
installs, and configuration to the calling agent.

---

## 1. Python and `uv` setup failures

Both launchers (`scripts/run.sh` and `scripts/run.ps1`) automatically:
- locate `uv` or install it from `astral.sh` into the `uv` cache;
- redirect `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, and `UV_PROJECT_ENVIRONMENT` to a writable temp/workspace directory if the default cache or Python directory is blocked by a sandbox;
- prefer an existing system Python `>=3.11` (`UV_PYTHON_PREFERENCE=system`) before downloading a managed build;
- trust the OS certificate store (`UV_SYSTEM_CERTS` / `UV_NATIVE_TLS` for `uv`, and `truststore` for Python `requests`);
- enable UTF-8 for Python and child sessions.

If setup still fails:
- **Network / DNS failure (e.g. `files.pythonhosted.org` or `astral.sh`):** treat as Python setup. Retry once with approved network access (`sandbox_permissions="require_escalated"` on Codex). If it persists, report the exact hostname and error.
- **Cache or managed-Python write denial:** set `UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR` to an absolute path the host allows writing to, then retry. Use `UV_PROJECT_ENVIRONMENT` only for an explicit, writable Librarian environment outside the installed plugin directory.
- **Certificate issuer error (`UnknownIssuer` / `invalid peer certificate`):** set `UV_SYSTEM_CERTS=true` (or `UV_NATIVE_TLS=true` on older `uv`) and retry once. If the host uses a custom PEM bundle, set `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE`.
- **Windows `Missing expected target directory for Python minor version link`:** `run.ps1` already checks the reported directory's `python.exe` (`>=3.11`) and retries once. If recovery fails, locate a working Python `>=3.11` interpreter and rerun with its full path in `UV_PYTHON`, or reuse an already provisioned environment with `LIBRARIAN_PYTHON` (`<repo>/.venv/Scripts/python.exe` on Windows, `<repo>/.venv/bin/python` on macOS/Linux) after verifying it can import `librarian` with the repo on `PYTHONPATH`. If none exists, install a supported Python via `uv` once. Report **Python setup** if this repair also fails.

---

## 2. Provider CLI missing or unauthenticated

Binary discovery runs before retrieval; authentication is checked by the
query-planning session before Europe PMC is contacted.

### CLI not found (`CLI (...) is not installed or not on PATH`)

1. Locate an existing executable and pass it via `LIBRARIAN_CLI_PATH` (full path; does not change `--provider`):
   - **Codex desktop on Windows:** check the running process with `Get-Process codex` to find the app's bundled CLI (the launcher already checks `CODEX_CLI_PATH` and macOS desktop app paths).
   - **Claude desktop:** the launcher checks `CLAUDE_CODE_EXECPATH` and `~/.local/bin/claude`.
   - **Antigravity:** the launcher checks `~/.local/bin/agy` and `%LOCALAPPDATA%\agy\bin`. Note that the Antigravity IDE does not necessarily install the standalone `agy` CLI — verify with `agy --version` (see the [official install guide](https://antigravity.google/docs/cli/install/)).
2. If none exists and the user did not pin a provider, prefer one installed alternative (`--provider <other>`), announce the switch, and do **not** carry a `LIBRARIAN_CLI_PATH` override from the old provider.
3. Otherwise install the selected CLI and retry once:
   - `claude` (macOS/Linux): `curl -fsSL https://claude.ai/install.sh | bash`
   - `claude` (Windows PowerShell): `irm https://claude.ai/install.ps1 | iex`
   - `codex`: `npm install -g @openai/codex` (or `brew install codex` on macOS)
   - `antigravity` (macOS/Linux): `curl -fsSL https://antigravity.google/cli/install.sh | bash`
   - `antigravity` (Windows PowerShell): `irm https://antigravity.google/cli/install.ps1 | iex`

### Authentication and policy cache errors

- **Codex desktop:** reuse the app's bundled CLI and existing authentication first. The launcher creates a temporary writable `CODEX_HOME` and copies `auth.json` and signed policy caches from `CODEX_HOME` (or `~/.codex`) so Codex policies remain enforced.
  - If auth/policy caches cannot be read or copied, request file access through the host's approval flow and retry yourself — refreshing login alone will not fix a sandbox access denial.
  - If policy loading fails, retry once with approved access.
- **Unauthenticated CLI:** if the user did not explicitly choose a provider, you may try one other installed provider (announce it and drop any old `LIBRARIAN_CLI_PATH`). Otherwise launch the relevant CLI in a host terminal when available, ask the user only to complete the interactive sign-in (`/login` for Claude; interactive `agy` session for Antigravity — see [Antigravity headless docs](https://antigravity.google/docs/cli/headless/)), and resume the search afterward without requiring a new request. Desktop app login may not authenticate a separate CLI child.

---

## 3. Network, TLS, and Europe PMC errors

- **Failed connectivity check (`Codex cannot reach chatgpt.com:443`):** no child was launched; retry with approved network access (`sandbox_permissions="require_escalated"`) instead of waiting.
- **Failed Europe PMC search request:** the pipeline already retries transient HTTP/connection errors. Read the full `[Librarian] Search request failed: ...` line before retrying:
  - **DNS, TLS, or local permission errors** occur before an HTTP response. Retry only after resolving an identified prerequisite or host network permission.
  - **`aswMonFltProxy` with access denied (endpoint TLS scanner):** report the exact local TLS permission error and **keep endpoint protection enabled**. Do not advise disabling antivirus protection.
  - **`PermissionError` / `WinError 10013`:** verify the command ran with approved network access (not inside a network-blocked sandbox); if it persists, quote the exact error verbatim and apply the failure boundary in `SKILL.md`.
- **Timeouts:** each child CLI session is capped at 180 s and the whole run at 540 s. A failed or timed-out judge batch is retried in halves; if every judge call or query planning fails, the script exits non-zero. Do not retry unrecognized failures in a loop.

---

## 4. Provider model, effort, and cache overrides

Child sessions use the user's authenticated CLI plan, not `LLM_*` API variables
from `.env`. Set an override to an empty value to restore the CLI's default.

| Variable | Default | Notes |
|---|---|---|
| `LIBRARIAN_CLAUDE_THINKING_TOKENS` | `0` | Passed as `MAX_THINKING_TOKENS`; keeps Claude child calls fast. |
| `LIBRARIAN_CLAUDE_EFFORT` | `low` | Secondary cap (`low`, `medium`, `high`, `xhigh`, `max`). |
| `LIBRARIAN_CODEX_MODEL` | `gpt-5.6-luna` | Bounded JSON tasks; raise only when quality justifies latency. |
| `LIBRARIAN_CODEX_EFFORT` | `low` | Reasoning effort passed to `codex exec`. |
| `LIBRARIAN_ANTIGRAVITY_MODEL` | `gemini-3.7-flash-low` | Tier is in the slug; set `gemini-3.7-flash-high` for a fuller evidence sweep (~2x slower, higher recall). |
| `LIBRARIAN_ANTIGRAVITY_EFFORT` | unset | Optional effort flag for slugs without a tier suffix. |
| `LIBRARIAN_CLI_PATH` | unset | Full path to a custom provider CLI executable. |
| `LIBRARIAN_CACHE_DIR` | unset | Cache fetched full texts and extracted supplementary records on disk across runs (see `docs/configuration.md`). |
