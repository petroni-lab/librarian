#!/usr/bin/env bash
# literature_eval.sh — one entry point for the four literature benchmarks of the
# paper, re-running the **+Librarian row** of each table.
#
#   ./evals/Literature/literature_eval.sh --bench <litqa2|labbench|proclaim|sqa|all> [opts]
#
# --bench takes a comma-separated list: --bench litqa2,labbench,proclaim runs
# those three in order. `all` is the whole suite.
#
# You pass the base URL of an already-running OpenAI-compatible endpoint serving
# the librarian model. Nothing here starts a model server, and nothing here
# needs a scheduler — it all runs from a plain shell.
#
# Expected numbers (ICLR 2027 paper, +Librarian row, GLM-5):
#   litqa2    Cov 94.5 / Prec 82.6 / Acc 78.0  (GLM-5.3-Flash: 96.7 / 76.5 / 74.0)
#   labbench  SeqQA 63.8, ProtocolQA 73.1, DbQA 36.2, Cloning 45.5 (negative control)
#   proclaim  Verifier 0.68, ProClaim adapted 0.84
#   sqa       Citation F1 (Bio, Neu) + Citation F1 & LLM (Multi)
#
# Those are GLM-5-family numbers (8 sub-queries, supplementary_stage = false).
# These scripts pass no knob overrides, so a rerun measures the agent as
# currently configured in librarian/config.toml: expect close, not identical.
#
# START HERE — a smoke run: three questions, no scoring model to download.
#
#   ./evals/Literature/literature_eval.sh --bench litqa2 --limit 3 \
#       --librarian-url http://localhost:8000/v1 --librarian-model my-model
#
# Options:
#   --bench NAMES       litqa2 | labbench | proclaim | sqa | all   (required)
#                       comma-separated for a subset: litqa2,labbench,proclaim
#   --only X            sub-target within a bench (see that bench's -h)
#   --librarian-url U   OpenAI-compatible base URL serving the librarian model
#   --librarian-model M default: glm-5-fp8
#   --answer-model M    answering LLM, default: gpt-5.4
#   --answer-url U      default: https://api.openai.com/v1
#   --results-root DIR  default: evals/Literature/results
#   --limit N           cap the number of questions (smoke runs)
#   --max-workers N     concurrency (bench-specific default)
#   --in-process        the DEFAULT; the agents are built in this process.
#   --via-api           route every question through a running orchestrator.py
#                       instead (env: LIBRARIAN_API_URL, default
#                       http://localhost:8080). Start it from the repo root with
#                       `uv run uvicorn orchestrator:app --port 8080`. A run that
#                       passes a baseline or per-run-knob flag falls back to
#                       in-process, with a note. Not for sqa, which is refused:
#                       the orchestrator's answers carry no [n] citations.
#   --dry-run           print the commands and exit
#   -h                  this header
#
# WHAT EACH BENCH NEEDS
# Every bench needs the librarian: --librarian-url must serve --librarian-model,
# and there is no offline fallback. Everything below is *in addition* to that.
#
#   bench             local GPU      other endpoints        API keys
#   litqa2            none           —                      OPENAI_API_KEY
#   labbench          none           —                      OPENAI_API_KEY
#   proclaim          1 x >=24 GB    evidence subagent      ANTHROPIC_API_KEY
#   sqa --only bio    1 x >=8 GB     —                      none
#   sqa --only neu    1 x >=8 GB     —                      none
#   sqa --only multi  4 x H100       2 x Prometheus judge   none
#
# Those GPUs are for *scoring*, not retrieval. ProClaim's evidence subagent and
# SQA's AutoAIS scorer are separate jobs, so one >=24 GB card covers both. Only
# `--only multi` needs four, for the two Prometheus 8x7B judges at
# tensor-parallel size 4; it is a 29-question subset, and `--bench sqa` skips it
# with a note when the judges cannot run here, keeping the Citation F1 rows on
# the full 1451- and 1308-question bio and neuro sets.
#
# Multi-GPU note: those judges need NVLink. On cards without it NCCL falls back
# to PCIe peer-to-peer and they die in initialize_model_parallel with
# "unhandled system error".
#
# Generation is pure network, so it can be split across machines: run
# `--skip-citation-eval` on a CPU box, then re-run the same command on the GPU
# one, which picks up the generated answers and goes straight to scoring.
#
# Baselines are not scripted; each bench's script header gives the exact one-flag
# change that produces its baseline row.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

export LITERATURE_DIR="$SCRIPT_DIR"

# shellcheck source=evals/Literature/bench_env.sh
. "$SCRIPT_DIR/bench_env.sh"

# load_config.py maps literature_eval.toml onto the flat environment variables
# the runners read, leaving any variable that is already set alone, so a real
# environment variable and the flags below still win. LITERATURE_EVAL_CONFIG
# points at a personal profile kept outside the repository.
if [ -n "${LITERATURE_EVAL_CONFIG:-}" ]; then
    [ -f "$LITERATURE_EVAL_CONFIG" ] || {
        echo "ERROR: LITERATURE_EVAL_CONFIG not found: $LITERATURE_EVAL_CONFIG" >&2; exit 1; }
    export LITERATURE_EVAL_CONFIG
fi
bench_load_config
# `[paths] python` names the base interpreter each locked environment is created
# from; bench_env.sh resolves it and checks it against the locks.
export BENCH_BASE_PYTHON="$(_bench_base_python)"
bench_require_base_python

BENCH=""
LIBRARIAN_URL_SET=false
LIBRARIAN_MODEL_SET=false
# In-process is the default: the agents are built here and talk to
# $LIBRARIAN_URL directly. --via-api routes through orchestrator.py instead.
VIA_API="${VIA_API:-false}"
PASSTHRU=()

# Paper-exact defaults; every one overridable by env or flag.
export LIBRARIAN_MODEL="${LIBRARIAN_MODEL:-glm-5-fp8}"
export ANSWER_MODEL="${ANSWER_MODEL:-gpt-5.4}"
export ANSWER_URL="${ANSWER_URL:-https://api.openai.com/v1}"
export LIBRARIAN_URL="${LIBRARIAN_URL:-}"
export RESULTS_ROOT="${RESULTS_ROOT:-$SCRIPT_DIR/results}"
export DRY_RUN="${DRY_RUN:-false}"
export ONLY="${ONLY:-}"

while [ $# -gt 0 ]; do
    case "$1" in
        --bench) BENCH="$2"; shift 2 ;;
        --only) ONLY="${ONLY:+$ONLY,}$2"; shift 2 ;;
        --librarian-url) LIBRARIAN_URL="$2"; LIBRARIAN_URL_SET=true; shift 2 ;;
        --librarian-model) LIBRARIAN_MODEL="$2"; LIBRARIAN_MODEL_SET=true; shift 2 ;;
        --answer-model) ANSWER_MODEL="$2"; shift 2 ;;
        --answer-url) ANSWER_URL="$2"; shift 2 ;;
        --results-root) RESULTS_ROOT="$2"; shift 2 ;;
        --limit) export LIMIT="$2"; shift 2 ;;
        --max-workers) export MAX_WORKERS="$2"; shift 2 ;;
        --via-api) VIA_API=true; shift ;;
        --in-process|--no-via-api) VIA_API=false; shift ;;
        --dry-run) DRY_RUN=true; shift ;;
        -h|--help) sed -n '/^set -euo/q;p' "$0"; exit 0 ;;
        *) PASSTHRU+=("$1"); shift ;;
    esac
done

# A --via-api run never opens LIBRARIAN_URL itself, so the requirement and the
# preflight below are both skipped for one. Every bench runner reads $VIA_API.
export VIA_API="${VIA_API:-false}"

# The baseline row (--no-librarian) and the per-run knobs only exist
# in-process, since a server runs the configuration it was started with.
# --via-api falls back to in-process as soon as one of them appears.
for arg in ${PASSTHRU[@]+"${PASSTHRU[@]}"}; do
    case "$arg" in
        --no-librarian|--no-librarian-full-text|--librarian-*|--agent-model|--agent-base-url)
            if [ "$VIA_API" = true ]; then
                echo "NOTE  $arg has no API equivalent — using in-process agents for this run."
                VIA_API=false
            fi
            ;;
    esac
done

# The set of benches is whatever has contributed a bench.manifest, ordered by
# each one's `order`; nothing here names them.
known_benches() {
    local m
    for m in "$SCRIPT_DIR"/*/bench.manifest; do
        [ -f "$m" ] || continue
        printf '%s\t%s\n' \
            "$(sed -n 's/^order=//p' "$m" | head -1)" \
            "$(sed -n 's/^bench=//p' "$m" | head -1)"
    done | sort -n | cut -f2
}
KNOWN="$(known_benches | tr '\n' ' ')"
[ -n "${KNOWN// }" ] || { echo "ERROR: no bench.manifest found under $SCRIPT_DIR." >&2; exit 1; }
[ -n "$BENCH" ] || { echo "ERROR: --bench is required (${KNOWN// /|}, comma-separated, or all)." >&2; exit 1; }
BENCHES=()
if [ "$BENCH" = all ]; then
    # shellcheck disable=SC2206
    BENCHES=($KNOWN)
else
    while IFS= read -r b; do
        [ -n "$b" ] || continue
        case " $KNOWN " in
            *" $b "*) BENCHES+=("$b") ;;
            *) echo "ERROR: unknown --bench '$b' (have: ${KNOWN% })." >&2; exit 1 ;;
        esac
    done <<< "${BENCH//,/$'\n'}"
fi
export LIBRARIAN_URL LIBRARIAN_MODEL ANSWER_MODEL ANSWER_URL RESULTS_ROOT ONLY DRY_RUN

# sqa has no API path (SQA_bench/run_sqa.sh says why and refuses it too). Said
# here so that a multi-bench run stops before the first bench, not at sqa.
if [ "$VIA_API" = true ]; then
    case " ${BENCHES[*]} " in
        *" sqa "*)
            echo "ERROR: --via-api does not cover sqa: the orchestrator writes author-year" >&2
            echo "       citations, and Citation F1 is scored on numbered [n] citations only." >&2
            echo "       Run sqa in-process, in its own invocation without --via-api." >&2
            exit 1 ;;
    esac
fi

# ── Preflight: assert the endpoint actually serves $LIBRARIAN_MODEL ───────────
list_served_models() {
    curl -sf --max-time 10 "${1%/}/models" \
        | python3 -c 'import json,sys; [print(r["id"]) for r in (json.load(sys.stdin).get("data") or []) if r.get("id")]'
}

# A one-token completion, for an endpoint that mounts no /models route: the
# orchestrator is OpenAI-compatible but answers 404 there.
probe_chat_model() {
    local url="$1" want="$2"
    curl -sf --max-time 60 "${1%/}/chat/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"$want\",\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}],\"max_tokens\":1}" \
        >/dev/null 2>&1
}

preflight_endpoint() {
    local url="$1" want="$2" label="$3" models
    if ! models="$(list_served_models "$url" 2>/dev/null)" || [ -z "$models" ]; then
        # No /models is not "not serving": fall back to asking the model directly.
        if probe_chat_model "$url" "$want"; then
            echo "OK    $label: $want @ $url (no /models route; answered a chat probe)"
            return 0
        fi
        echo "ERROR: $label preflight failed — cannot list models at ${url%/}/models," >&2
        echo "       and '$want' did not answer a chat completion there either." >&2
        exit 1
    fi
    if ! grep -Fxq "$want" <<< "$models"; then
        echo "ERROR: $label preflight failed — '$want' is not served at $url" >&2
        echo "Served there:" >&2
        echo "$models" | sed 's/^/  /' >&2
        exit 1
    fi
    echo "OK    $label: $want @ $url"
}
export -f list_served_models probe_chat_model preflight_endpoint

# --librarian-url/--librarian-model arrive after the config has been read, so
# any value that inherited from the librarian still holds the file's. Re-point
# those, and only those; LITERATURE_INHERITED names them.
inherited() { case " ${LITERATURE_INHERITED:-} " in *" $1 "*) return 0 ;; esac; return 1; }
if [ "$LIBRARIAN_MODEL_SET" = true ]; then
    inherited SYNTHESIS_MODEL          && SYNTHESIS_MODEL="$LIBRARIAN_MODEL"
    inherited PROCLAIM_LIBRARIAN_MODEL && PROCLAIM_LIBRARIAN_MODEL="$LIBRARIAN_MODEL"
    inherited LIBRARIAN_API_MODEL      && LIBRARIAN_API_MODEL="$LIBRARIAN_MODEL"
fi
if [ "$LIBRARIAN_URL_SET" = true ]; then
    inherited PROCLAIM_LIBRARIAN_URL && PROCLAIM_LIBRARIAN_URL="$LIBRARIAN_URL"
fi

if [ -z "$LIBRARIAN_URL" ] && [ "$VIA_API" != true ]; then
    echo "ERROR: set --librarian-url (or LIBRARIAN_URL) to the endpoint serving $LIBRARIAN_MODEL." >&2
    exit 1
fi
if [ "$DRY_RUN" != true ] && [ "$VIA_API" != true ]; then
    preflight_endpoint "$LIBRARIAN_URL" "$LIBRARIAN_MODEL" "librarian"
fi


# A bench with an upstream repository needs it cloned first; setup.sh does that.
# Environments are not checked here, because a run builds its own on first use.
missing_clone() {
    local bench="$1" manifest bench_dir clone
    manifest="$(bench_manifest "$bench")" || return 1
    bench_dir="$(dirname "$manifest")"
    clone="$(bench_manifest_get "$manifest" clone)"
    [ -n "$clone" ] || return 1
    [ -d "$bench_dir/$clone/.git" ] && return 1
    printf '%s at %s/%s' "$(bench_manifest_get "$manifest" name)" \
        "${bench_dir#"$SCRIPT_DIR/"}" "$clone"
}

# Every bench that is missing its clone, reported together: --bench all on a
# fresh checkout should say what to fetch in one pass, the way setup.sh --check
# does, not stop at whichever bench came first.
require_setup_all() {
    local bench what missing=()
    for bench in "$@"; do
        what="$(missing_clone "$bench")" && missing+=("$bench|$what")
    done
    [ "${#missing[@]}" -eq 0 ] && return 0
    if [ "${#missing[@]}" -eq 1 ]; then
        echo "ERROR: ${missing[0]%%|*} needs its upstream repository:" >&2
        echo "       ${missing[0]#*|} is not there." >&2
        echo "       Fetch it at its pinned commit:" >&2
        echo "         ./evals/Literature/setup.sh --bench ${missing[0]%%|*}" >&2
    else
        echo "ERROR: ${#missing[@]} benches need their upstream repository:" >&2
        for what in "${missing[@]}"; do
            echo "       ${what%%|*}: ${what#*|} is not there." >&2
        done
        echo "       Fetch them all at their pinned commits:" >&2
        echo "         ./evals/Literature/setup.sh" >&2
    fi
    exit 1
}

run_bench() {
    local bench="$1" manifest bench_dir runner
    manifest="$(bench_manifest "$bench")" || { echo "ERROR: no manifest for $bench" >&2; exit 1; }
    bench_dir="$(dirname "$manifest")"
    runner="$(bench_manifest_get "$manifest" run)"
    [ -n "$runner" ] || { echo "ERROR: $manifest declares no run= script" >&2; exit 1; }
    bash "$bench_dir/$runner" ${PASSTHRU[@]+"${PASSTHRU[@]}"}
}

require_setup_all "${BENCHES[@]}"

for b in "${BENCHES[@]}"; do
    [ "${#BENCHES[@]}" -gt 1 ] && { echo ""; echo "═══ $b ═══"; }
    run_bench "$b"
done
