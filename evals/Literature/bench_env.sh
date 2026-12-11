#!/usr/bin/env bash
# bench_env.sh — one locked virtualenv per bench, built the first time it is needed.
#
# Source this; do not execute it. It gives the run scripts:
#
#     bench_python <bench>              print that bench's interpreter, building
#                                       the environment first if it is missing
#                                       or stale
#     bench_python_maybe <bench> <dry>  the same, except that a dry run prints
#                                       the path without building anything
#     bench_run <bench> <cmd...>        run a command under that interpreter,
#                                       with PYTHONPATH at the repository root
#     bench_env_check <bench>           report the environment's state and
#                                       return non-zero if it needs building
#
# and the manifest readers setup.sh shares: bench_manifest, bench_manifest_get,
# bench_envs, bench_optional_envs, bench_env_is_optional.
#
# Each bench gets its own environment, installed with `uv pip sync` from the
# committed, fully pinned envs/<bench>.lock and never resolved at build time.
# `setup.sh --relock` regenerates a lock. The repository's own .venv is not
# involved, so `uv sync` at the root pulls no benchmark dependency.
#
# Builds are lazy: the first run of a bench builds its environment and says so.
# `setup.sh --bench <name>` builds the same thing eagerly.
#
# .envs/<bench>/.stamp holds a hash of everything the environment is derived
# from — the lock, the pinned upstream commit, the base Python version and the
# compile arguments. A mismatch rebuilds.
#
# Two environment variables change the behaviour: BENCH_ENV_ROOT relocates the
# built environments, and BENCH_ENV_NO_BUILD=true turns a missing or stale
# environment into an error instead of a build.

# Resolved relative to this file, so a run script can live anywhere below it.
LIT_ROOT="${LIT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO_ROOT="${REPO_ROOT:-$(cd "$LIT_ROOT/../.." && pwd)}"
BENCH_ENV_ROOT="${BENCH_ENV_ROOT:-$LIT_ROOT/.envs}"

# Benches import from clones that must stay byte-for-byte their pinned commit,
# and bytecode would be written beside the source. Set for everything a runner
# starts, since every runner sources this file.
export PYTHONDONTWRITEBYTECODE=1

# ── Small helpers ────────────────────────────────────────────────────────────

_bench_die() { echo "ERROR: $*" >&2; return 1; }

# sha256 of stdin, from whichever of sha256sum, shasum or Python is present.
_bench_sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum | cut -d' ' -f1
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 | cut -d' ' -f1
    else
        "${PYTHON:-python3}" -c 'import hashlib,sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())'
    fi
}

bench_env_dir()  { printf '%s/%s' "$BENCH_ENV_ROOT" "$1"; }
# Extra `uv pip compile` arguments an environment needs, read from a comment in
# its .in file, which is how a lock is resolved for a machine other than the one
# relocking it:
#
#     # uv-compile-args: --python-platform x86_64-unknown-linux-gnu
bench_compile_args() {
    sed -n 's/^# *uv-compile-args: *//p' "$(bench_spec_file "$1")" 2>/dev/null | head -1
}
bench_lock_file() { printf '%s/envs/%s.lock' "$LIT_ROOT" "$1"; }
bench_spec_file() { printf '%s/envs/%s.in' "$LIT_ROOT" "$1"; }

# The manifest a bench layer contributes; absent for a bench with no upstream
# repository. Parsed by setup.sh too — see its header for the format.
bench_manifest() {
    local m
    for m in "$LIT_ROOT"/*/bench.manifest; do
        [ -f "$m" ] || continue
        # shellcheck disable=SC2143
        if [ "$(sed -n 's/^bench=//p' "$m" | head -1)" = "$1" ]; then
            printf '%s' "$m"
            return 0
        fi
    done
    return 1
}

# The manifest that owns an environment, which for a secondary one -- the
# `sqa-scoring` of `envs=sqa,sqa-scoring` -- is not named `bench=`.
bench_manifest_for_env() {
    local m envs
    bench_manifest "$1" && return 0
    for m in "$LIT_ROOT"/*/bench.manifest; do
        [ -f "$m" ] || continue
        envs="$(sed -n 's/^envs=//p' "$m" | head -1)"
        case ",${envs// /}," in
            *",$1,"*) printf '%s' "$m"; return 0 ;;
        esac
    done
    return 1
}

bench_manifest_get() {
    local manifest="$1" key="$2"
    [ -f "$manifest" ] || return 1
    sed -n "s/^${key}=//p" "$manifest" | head -1
}

# Every environment a bench owns, in build order; the bench's own name when its
# manifest declares none.
bench_envs() {
    local manifest declared
    if manifest="$(bench_manifest "$1")"; then
        declared="$(bench_manifest_get "$manifest" envs)"
    fi
    if [ -n "${declared:-}" ]; then
        printf '%s\n' "${declared//,/ }" | tr ' ' '\n' | sed '/^$/d'
    else
        printf '%s\n' "$1"
    fi
}

# Environments eager setup may skip when they will not build on this machine —
# a CUDA-only scoring stack on a laptop, say. This applies to setup only: a run
# that needs one still tries to build it, and fails there if it cannot.
bench_optional_envs() {
    local manifest declared
    if manifest="$(bench_manifest "$1")"; then
        declared="$(bench_manifest_get "$manifest" envs_optional)"
    fi
    printf '%s' "${declared:-}"
}

bench_env_is_optional() {
    case ",$(bench_optional_envs "$1")," in *",$2,"*) return 0 ;; esac
    return 1
}

# ── The stamp ────────────────────────────────────────────────────────────────

# Everything the built environment is a function of; a change to any of it
# means the environment on disk no longer matches the lock.
_bench_stamp_value() {
    local bench="$1" lock manifest commit=""
    lock="$(bench_lock_file "$bench")"
    if manifest="$(bench_manifest "$bench")"; then
        commit="$(bench_manifest_get "$manifest" commit)"
    fi
    {
        printf 'lock\n'
        cat "$lock" 2>/dev/null
        printf 'commit=%s\n' "$commit"
        printf 'python=%s\n' "$(_bench_base_python_version)"
        printf 'compile_args=%s\n' "$(bench_compile_args "$bench")"
        printf 'schema=2\n'
    } | _bench_sha256
}

# The interpreter the virtualenv is created from, as opposed to the one inside
# it. Its minor version is part of the stamp, since wheels do not cross one.
# The Python minor version every lock in envs/ was compiled for. Read from a
# lock header rather than repeated here, so a relock cannot leave it behind.
bench_required_python() {
    local lock
    for lock in "$LIT_ROOT"/envs/*.lock; do
        [ -f "$lock" ] || continue
        sed -n 's/.*--python-version \([0-9][0-9.]*\).*/\1/p' "$lock" | head -1
        return 0
    done
}

# The interpreter that reads literature_eval.toml, before any of it applies.
# `uv sync` creates .venv without putting it on PATH, so prefer that one. On a
# fresh clone there is no .venv yet and the ambient python3 may be too old to
# read TOML, so ask uv for the version the locks want before falling back.
bench_boot_python() {
    if [ -x "$REPO_ROOT/.venv/bin/python" ]; then printf '%s' "$REPO_ROOT/.venv/bin/python"; return; fi
    local want found
    want="$(bench_required_python)"
    if [ -n "$want" ] && command -v uv >/dev/null 2>&1; then
        if found="$(uv python find "$want" 2>/dev/null)" && [ -n "$found" ]; then
            printf '%s' "$found"; return
        fi
    fi
    if command -v python3 >/dev/null 2>&1; then printf 'python3'; return; fi
    printf 'python'
}

# literature_eval.toml -> the flat variables the runners read. Every entry
# point applies it, so `[paths] python` means the same thing to all of them.
bench_load_config() {
    local boot exports
    boot="$(bench_boot_python)"
    command -v "$boot" >/dev/null 2>&1 || [ -x "$boot" ] || {
        _bench_die "no Python interpreter found; run \`uv sync\` at the repository root"; return 1; }
    # Assigned before it is evaluated: `eval "$(...)"` would turn a failed load
    # into an empty script, and the run would go on with every setting unset.
    exports="$("$boot" "$LIT_ROOT/load_config.py")" || {
        _bench_die "$boot could not read the configuration (error above).
       It needs Python 3.11 or newer; run \`uv sync\` at the repository root"; return 1; }
    eval "$exports"
}

# The interpreter each locked environment is created from. `[paths] python`
# (BENCH_BASE_PYTHON) wins; otherwise uv finds the version the locks want,
# because the ambient python3 is usually not it.
_bench_base_python() {
    if [ -n "${BENCH_BASE_PYTHON:-}" ]; then printf '%s' "$BENCH_BASE_PYTHON"; return; fi
    local want found
    want="$(bench_required_python)"
    if [ -n "$want" ] && command -v uv >/dev/null 2>&1; then
        if found="$(uv python find "$want" 2>/dev/null)" && [ -n "$found" ]; then
            printf '%s' "$found"; return
        fi
    fi
    if command -v python3 >/dev/null 2>&1; then printf 'python3'; return; fi
    printf 'python'
}

# Refuse to build from an interpreter the locks were not compiled for: the
# wheels are hash-pinned per minor version, and a mismatch also makes every
# environment read as stale on the next --check.
bench_require_base_python() {
    local want have
    want="$(bench_required_python)"
    [ -n "$want" ] || return 0
    have="$(_bench_base_python_version)"
    [ "$have" = "$want" ] && return 0
    _bench_die "the locks in envs/ are compiled for Python $want, but the base
       interpreter $(_bench_base_python) is $have.
       Install it and point [paths] python (or BENCH_BASE_PYTHON) at it:
         uv python install $want && export BENCH_BASE_PYTHON=\"\$(uv python find $want)\""
    return 1
}

_bench_base_python_version() {
    "$(_bench_base_python)" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo unknown
}

# ── Building ─────────────────────────────────────────────────────────────────

# Serialise concurrent builds of one bench on a lock directory, so two runs
# started together do not build on top of each other. mkdir is atomic on the
# NFS mounts these often live on, where flock(1) is not.
_bench_with_lock() {
    local bench="$1"; shift
    local lockdir="$BENCH_ENV_ROOT/.$bench.building" waited=0
    mkdir -p "$BENCH_ENV_ROOT"
    while ! mkdir "$lockdir" 2>/dev/null; do
        if [ "$waited" -eq 0 ]; then
            echo "  waiting for another process to finish building the $bench environment..." >&2
        fi
        sleep 2
        waited=$((waited + 2))
        if [ "$waited" -ge 1800 ]; then
            _bench_die "timed out after 30m waiting for $lockdir; remove it if no build is running"
            return 1
        fi
    done
    # shellcheck disable=SC2064
    trap "rmdir '$lockdir' 2>/dev/null || true" RETURN
    "$@"
}

_bench_build() {
    local bench="$1"
    local lock env_dir stamp
    lock="$(bench_lock_file "$bench")"
    env_dir="$(bench_env_dir "$bench")"

    [ -f "$lock" ] || { _bench_die "no lock file for '$bench' at $lock (run setup.sh --relock $bench)"; return 1; }

    echo "BUILD   $bench environment -> ${env_dir#"$REPO_ROOT/"}" >&2
    echo "        from ${lock#"$REPO_ROOT/"}; this is a one-off and can take several minutes." >&2

    rm -rf "$env_dir"
    mkdir -p "$(dirname "$env_dir")"

    if command -v uv >/dev/null 2>&1; then
        uv venv --python "$(_bench_base_python)" "$env_dir" >&2 \
            || { _bench_die "could not create $env_dir"; return 1; }
        VIRTUAL_ENV="$env_dir" uv pip sync --python "$env_dir/bin/python" "$lock" >&2 \
            || { _bench_die "installing $lock into $env_dir failed"; return 1; }
    else
        echo "        (uv not found; falling back to venv + pip)" >&2
        "$(_bench_base_python)" -m venv "$env_dir" >&2 \
            || { _bench_die "could not create $env_dir"; return 1; }
        "$env_dir/bin/python" -m pip install --quiet --upgrade pip >&2
        "$env_dir/bin/python" -m pip install --quiet --no-deps -r "$lock" >&2 \
            || { _bench_die "installing $lock into $env_dir failed"; return 1; }
    fi

    # The manifest's post_install hook, for anything the lock cannot express:
    # an editable install of the clone, or data a package downloads at run time.
    # It runs once per environment the bench owns, with BENCH_ENV_NAME saying
    # which, plus BENCH_ENV_PYTHON, BENCH_ENV_DIR and BENCH_CLONE_DIR.
    local manifest hook
    if manifest="$(bench_manifest_for_env "$bench")"; then
        hook="$(bench_manifest_get "$manifest" post_install)"
        if [ -n "$hook" ]; then
            local bench_dir clone_rel
            bench_dir="$(dirname "$manifest")"
            clone_rel="$(bench_manifest_get "$manifest" clone)"
            echo "        post-install: $hook" >&2
            BENCH_ENV_NAME="$bench" \
            BENCH_ENV_PYTHON="$env_dir/bin/python" \
            BENCH_ENV_DIR="$env_dir" \
            BENCH_CLONE_DIR="${clone_rel:+$bench_dir/$clone_rel}" \
            BENCH_DIR="$bench_dir" \
            REPO_ROOT="$REPO_ROOT" \
                bash "$bench_dir/$hook" >&2 \
                || { _bench_die "post-install hook failed for $bench"; return 1; }
        fi
    fi

    stamp="$(_bench_stamp_value "$bench")"
    printf '%s\n' "$stamp" > "$env_dir/.stamp"
    echo "OK      $bench environment ready" >&2
}

# Build, and remove what a failed build left behind: only a stamped environment
# is meaningful, and an unstamped one would report as "no stamp" ever after.
_bench_build_or_clean() {
    local bench="$1" env_dir
    env_dir="$(bench_env_dir "$bench")"
    if _bench_build "$bench"; then
        return 0
    fi
    [ -f "$env_dir/.stamp" ] || rm -rf "$env_dir"
    return 1
}

# ── The public surface ───────────────────────────────────────────────────────

# Print the reason the environment is not usable as-is, or nothing if it is.
_bench_env_staleness() {
    local bench="$1" env_dir
    env_dir="$(bench_env_dir "$bench")"
    [ -x "$env_dir/bin/python" ] || { echo "not built"; return; }
    [ -f "$env_dir/.stamp" ] || { echo "no stamp"; return; }
    local want have
    want="$(_bench_stamp_value "$bench")"
    have="$(cat "$env_dir/.stamp" 2>/dev/null || true)"
    [ "$want" = "$have" ] || echo "stale (lock, pin or Python version changed)"
}

# Build if needed, then print the interpreter path on stdout. Every diagnostic
# goes to stderr so `$(bench_python sqa)` stays usable.
bench_python() {
    local bench="$1" why env_dir
    env_dir="$(bench_env_dir "$bench")"
    why="$(_bench_env_staleness "$bench")"
    if [ -n "$why" ]; then
        if [ "${BENCH_ENV_NO_BUILD:-false}" = true ]; then
            _bench_die "$bench environment $why, and BENCH_ENV_NO_BUILD is set"
            return 1
        fi
        echo "The $bench environment is $why." >&2
        _bench_with_lock "$bench" _bench_build_or_clean "$bench" || return 1
    fi
    printf '%s/bin/python' "$env_dir"
}

# Like bench_python, except that a dry run prints where the interpreter would
# be and builds nothing.
bench_python_maybe() {
    local bench="$1" dry="${2:-false}"
    if [ "$dry" = true ]; then
        printf '%s/bin/python' "$(bench_env_dir "$bench")"
        return 0
    fi
    bench_python "$bench"
}

# Run a command in the bench's environment. PYTHONPATH carries the repository
# itself, which is not a package (`[tool.uv] package = false`) and so is not
# installed into the environment.
bench_run() {
    local bench="$1"; shift
    local py
    py="$(bench_python "$bench")" || return 1
    PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$py" "$@"
}

# For `setup.sh --check`: say where the environment stands, and return non-zero
# if it is not ready. Never builds.
bench_env_check() {
    local bench="$1" why
    why="$(_bench_env_staleness "$bench")"
    if [ -z "$why" ]; then
        echo "OK      $bench environment"
        return 0
    fi
    echo "MISSING $bench environment ($why)"
    return 1
}
