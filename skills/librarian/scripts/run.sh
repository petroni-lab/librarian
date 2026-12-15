#!/usr/bin/env bash
# Run a Librarian script with the project's Python environment.
#
#   run.sh search --provider claude "<question>"
#
# The project root is derived from this script's location, so the skill works
# from a plugin cache, a clone, or a vendored copy — no cwd or git root needed.
# LIBRARIAN_PYTHON overrides the interpreter; otherwise uv provisions the
# environment on first call, so a fresh install needs no separate setup step.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$HERE/../../.."
step="${1:?usage: run.sh search --provider <claude|codex|antigravity> \"<question>\"}"
shift
# pyproject sets [tool.uv] package = false, so neither path below installs the
# librarian package itself; the scripts import it from the checkout.
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

if [ -n "${LIBRARIAN_PYTHON:-}" ]; then
    exec "$LIBRARIAN_PYTHON" "$HERE/$step.py" "$@"
fi

_is_writable_dir() {
    local dir="$1" probe
    [ -n "$dir" ] || return 1
    mkdir -p "$dir" 2>/dev/null || return 1
    probe="$dir/.librarian-write-test-$$"
    : > "$probe" 2>/dev/null || return 1
    rm -f "$probe" 2>/dev/null || true
}

_is_private_writable_dir() {
    # Reject symlinks and foreign-owned directories before installing or executing
    # uv/Python from a shared temporary location such as /tmp.
    local dir="$1"
    [ -n "$dir" ] || return 1
    [ ! -L "$dir" ] || return 1
    mkdir -p -m 0700 "$dir" 2>/dev/null || return 1
    [ -d "$dir" ] && [ ! -L "$dir" ] && [ -O "$dir" ] || return 1
    chmod 0700 "$dir" 2>/dev/null || return 1
    _is_writable_dir "$dir"
}

_fallback_uv_root() {
    # Prefer a UID-scoped TMPDIR path (survives across tasks without multi-user
    # collisions); fall back to the workspace when TMPDIR is blocked or unsafe.
    local candidate uid
    uid="$(id -u)"
    for candidate in "${TMPDIR:-/tmp}/librarian-uv-$uid" "$PWD/.librarian-uv"; do
        if _is_private_writable_dir "$candidate"; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

_enable_uv_system_certs() {
    if "$uv" --help 2>/dev/null | grep -q -- '--system-certs'; then
        export UV_SYSTEM_CERTS=true
    else
        export UV_NATIVE_TLS=true
    fi
}

# The uv installer writes to ~/.local/bin, which a host that was already running
# (a desktop app, an agent session) may not have on PATH yet.
PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin"
uv="$(command -v uv || true)"

# Sandboxed hosts often block writes to $HOME/.cache or $HOME/.local/share;
# redirect uv's writable directories automatically before uv runs.
default_cache="${XDG_CACHE_HOME:-$HOME/.cache}/uv"
if [ -n "$uv" ] && [ -z "${UV_CACHE_DIR:-}" ]; then
    detected_cache="$("$uv" cache dir 2>/dev/null || true)"
    if [ -n "$detected_cache" ]; then
        default_cache="$detected_cache"
    fi
fi
fallback_root=""
if [ -z "${UV_CACHE_DIR:-}" ] && ! _is_writable_dir "$default_cache"; then
    fallback_root="$(_fallback_uv_root || true)"
    if [ -n "$fallback_root" ]; then
        export UV_CACHE_DIR="$fallback_root/cache"
    fi
fi

if [ -z "$uv" ]; then
    uv_cache="${UV_CACHE_DIR:-$default_cache}"
    uv_bin_dir="$(mkdir -p "$uv_cache/librarian-bin" && cd "$uv_cache/librarian-bin" && pwd -P)"
    uv="$uv_bin_dir/uv"
    if [ ! -x "$uv" ]; then
        echo "[Librarian] Python setup: installing uv from astral.sh." >&2
        (
            installer="$(mktemp "$uv_cache/.librarian-uv-install.XXXXXX")"
            trap 'rm -f "$installer"' EXIT
            curl -fsSL --max-time 60 https://astral.sh/uv/0.12.0/install.sh -o "$installer"
            UV_UNMANAGED_INSTALL="$uv_bin_dir" sh "$installer" >&2
        )
    fi
fi

if [ -z "${UV_PYTHON_INSTALL_DIR:-}" ]; then
    default_python_dir="${XDG_DATA_HOME:-$HOME/.local/share}/uv/python"
    detected_python_dir="$("$uv" python dir 2>/dev/null || true)"
    if [ -n "$detected_python_dir" ]; then
        default_python_dir="$detected_python_dir"
    fi
    if ! _is_writable_dir "$default_python_dir"; then
        if [ -z "$fallback_root" ]; then
            fallback_root="$(_fallback_uv_root || true)"
        fi
        if [ -n "$fallback_root" ]; then
            export UV_PYTHON_INSTALL_DIR="$fallback_root/python"
        fi
    fi
fi

# On macOS the system keychain is always present; enable system certs upfront so
# corporate proxies do not break uv. On Linux, retry with system certs on TLS error.
if [ "$(uname -s)" = "Darwin" ] && [ -z "${UV_SYSTEM_CERTS:-}" ] && [ -z "${UV_NATIVE_TLS:-}" ]; then
    _enable_uv_system_certs
fi

# Prefer an already-installed system Python >=3.11 before downloading a managed build.
if [ -z "${UV_PYTHON_PREFERENCE:-}" ] && [ -z "${UV_PYTHON:-}" ]; then
    export UV_PYTHON_PREFERENCE=system
fi

# The plugin checkout can be read-only. Keep environments with matching locks
# together in uv's writable cache, separate from the checkout's dev environment.
if [ -z "${UV_PROJECT_ENVIRONMENT:-}" ]; then
    cache_dir="$("$uv" cache dir)"
    lock_checksum="$(cksum < "$ROOT/uv.lock")"
    export UV_PROJECT_ENVIRONMENT="$cache_dir/librarian/${lock_checksum// /-}"
fi

sync_dir="${UV_CACHE_DIR:-$default_cache}"
mkdir -p "$sync_dir"
sync_log="$(mktemp "$sync_dir/.librarian-sync.XXXXXX")"
if "$uv" sync --project "$ROOT" --locked --no-dev >"$sync_log" 2>&1; then
    if [ -s "$sync_log" ]; then
        cat "$sync_log" >&2
    fi
    rm -f "$sync_log"
    exec "$uv" run --project "$ROOT" --no-sync python "$HERE/$step.py" "$@"
else
    setup_code=$?
    if [ -s "$sync_log" ]; then
        cat "$sync_log" >&2
    fi
    if [ -z "${UV_SYSTEM_CERTS:-}" ] && [ -z "${UV_NATIVE_TLS:-}" ] && grep -qiE 'invalid peer certificate|UnknownIssuer|certificate verify failed|self-signed certificate|unable to get local issuer' "$sync_log"; then
        echo "[Librarian] Python setup: retrying once with system TLS certificates." >&2
        _enable_uv_system_certs
        if "$uv" sync --project "$ROOT" --locked --no-dev >&2; then
            rm -f "$sync_log"
            exec "$uv" run --project "$ROOT" --no-sync python "$HERE/$step.py" "$@"
        else
            setup_code=$?
        fi
    fi
    rm -f "$sync_log"
    echo "[Librarian] Python setup failed. Use the uv error above and read references/troubleshooting.md for setup recovery." >&2
    exit "$setup_code"
fi
