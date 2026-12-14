"""Librarian agent runtime configuration.

Loaded once via ``load_runtime_config()`` and passed explicitly to
``LibrarianAgent(runtime_config=...)`` — the constructor has no implicit
default, so every caller decides its own config.

Values live in ``config.toml`` (this directory), which is self-contained:
every knob must be set there, there is no fallback.

There is no env-var override mechanism: a one-off change (e.g. an ablation
sweep varying ``num_subqueries``) is a plain ``dataclasses.replace()`` on the
loaded config, done explicitly by the caller:

    cfg = replace(load_runtime_config(), num_subqueries=3)
    LibrarianAgent(runtime_config=cfg, ...)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from mashumaro.mixins.toml import DataClassTOMLMixin

from librarian.supplementary import PDF_EXTRACTORS


# One query per role in query_budget_guidance's recall/coverage/precision split.
MIN_SUBQUERIES = 3


@dataclass(frozen=True)
class LibrarianRuntimeConfig(DataClassTOMLMixin):
    """Tuning knobs for the librarian agent.

    Fields map directly to the constants they replace in ``agent.py``. See
    each field's comment here for what the knob *is*; see ``config.toml`` for
    why a given value is what it is.

    No field has a default: build an instance via ``from_toml()`` (see
    ``load_runtime_config()``) or by passing every argument explicitly.
    """

    # Model used when llm_model_name isn't passed explicitly to LibrarianAgent.
    # Empty means the LLM client falls back to the LLM_MODEL env var.
    default_model_name: Optional[str]
    # How the query budget is spent, split across recall / coverage / precision
    # roles. Held here rather than in the prompt because it is the tunable part;
    # the prompt refers to it as "the budget above". {max_queries} is filled at
    # prompt-build time from num_subqueries, so the cap and the instruction to
    # the planner always agree (one knob drives both).
    query_budget_guidance: str
    # ── The four primary sizing knobs ────────────────────────────────────────
    # How many sub-queries the planner generates and runs. Must be >= MIN_SUBQUERIES
    # (see __post_init__).
    num_subqueries: int
    # Papers Europe PMC returns per sub-query (recall lever, sent as the page size).
    papers_per_subquery: int
    # Stage 2 knob k: top-BM25 paragraphs each sub-query passes to Stage 3.
    paragraphs_per_subquery: int
    # Stage 3 batch size: paragraphs per relevance-judge LLM call. Should be
    # >= paragraphs_per_subquery * num_subqueries so the whole pool is judged
    # in ONE call: the judge ranks globally, but multi-batch results are
    # merely concatenated in batch order, so a smaller value silently
    # degrades the ranking to per-batch. Raise all three knobs together.
    paragraphs_per_judge_batch: int
    # Body paragraphs longer than this are split into overlapping windows before BM25
    # so a long paragraph can't outrank on length alone. Overlap keeps a match that
    # straddles a cut intact.
    max_paragraph_words: int
    paragraph_overlap_words: int
    # Relevance-filter LLM sampling temperature.
    filter_temperature: float
    # Output budget for one Stage-3 judge call. It must hold the model's
    # reasoning trace plus the relevant_ids list: too low and the judge returns
    # nothing and the batch is dropped without an error.
    filter_max_tokens: int
    # ── Supplementary material ───────────────────────────────────────────────
    # Stage 3b/3c: after the judge has chosen the papers, read the supplementary
    # files of those that declare any (PMC bucket on AWS, then BioStudies, then
    # the Europe PMC ZIP); the judge reads the best records and its citations
    # are appended to the paper's evidence. Only applies when full text is
    # fetched.
    supplementary_stage: bool
    # How long Stage 3b waits for the selected papers' supplementary files.
    # Papers are read in the judge's order, so the ones still unread when it
    # runs out are the least relevant. It bounds run(), not the reads: one
    # already running finishes in the background (warming the cache), and can
    # keep a short-lived process from exiting until it does.
    supplementary_deadline_seconds: float
    # Size cap, in bytes, on the supplementary documents kept per paper (and on
    # a fallback ZIP); files past it are skipped, not downloaded or parsed.
    max_supplementary_bytes: int
    # Most supplementary records of one paper the Stage-3c judge reads (before
    # chunking): the paper's best for the question by BM25, out of up to a few
    # hundred extracted and cached.
    max_supplementary_records_per_paper: int
    # How supplementary PDFs are read: "pypdf" (text per page) or "docling"
    # (tables as rows with their header; slow, needs the `docling` extra).
    supplementary_pdf_extractor: str

    def __post_init__(self) -> None:
        """Reject a sub-query budget too small to cover all the query roles.

        ``query_budget_guidance`` spends the budget on a broad high-recall
        safety-net query plus the focused variants that balance it, so a budget
        below three cannot express the allocation it is handed. Runs on
        ``from_toml()`` and on ``dataclasses.replace()`` alike, so an ablation
        sweep is checked the same way the config file is.

        :raises ValueError: if ``num_subqueries`` is below ``MIN_SUBQUERIES``,
            or ``supplementary_pdf_extractor`` is not in ``PDF_EXTRACTORS``.
        """
        if self.supplementary_pdf_extractor not in PDF_EXTRACTORS:
            raise ValueError(
                f"supplementary_pdf_extractor must be one of {PDF_EXTRACTORS}, "
                f"got {self.supplementary_pdf_extractor!r}."
            )
        if self.num_subqueries < MIN_SUBQUERIES:
            raise ValueError(
                f"num_subqueries must be >= {MIN_SUBQUERIES} "
                f"(one query per role: recall safety net, focused variants), "
                f"got {self.num_subqueries}."
            )


@dataclass(frozen=True)
class RetrievalShape:
    """The four sizing knobs of one ``LibrarianAgent`` run, applied with
    ``dataclasses.replace()`` on the runtime config (see the fields above)."""

    num_subqueries: int
    papers_per_subquery: int
    paragraphs_per_subquery: int
    paragraphs_per_judge_batch: int


@dataclass(frozen=True)
class ResearchLoopConfig:
    """Budgets of ``research_loop.ResearchLoop``: the ``[research_loop]`` table.

    No field has a default, like ``LibrarianRuntimeConfig``.
    """

    # Planning rounds after the seed; 0 runs the seed and the final review only.
    max_rounds: int
    # Independent ceilings on the context and specific questions of one round.
    max_context_queries: int
    max_specific_queries: int
    # Papers a specific result keeps, in the judge's ranking; 0 keeps all.
    specific_max_papers: int
    # Planner LLM call: sampling, completion cap, read timeout, and the extra
    # attempts after an invalid reply (unparseable, or over a ceiling).
    planner_temperature: float
    planner_max_tokens: int
    planner_timeout_seconds: int
    planner_max_retries: int
    # Librarian runs in flight at once, across both query types of a round.
    max_concurrent_retrievals: int
    # Retrieval shape of the seed question and of each query type.
    seed: RetrievalShape
    context: RetrievalShape
    specific: RetrievalShape

    def __post_init__(self) -> None:
        """Reject budgets the loop cannot run with.

        Runs on ``from_toml()`` and on ``dataclasses.replace()`` alike, like
        ``LibrarianRuntimeConfig.__post_init__``.

        :raises ValueError: naming the first field below its minimum.
        """
        minimums = {
            "max_rounds": 0,
            "max_context_queries": 0,
            "max_specific_queries": 0,
            "specific_max_papers": 0,
            "planner_max_tokens": 1,
            "planner_timeout_seconds": 1,
            "planner_max_retries": 0,
            "max_concurrent_retrievals": 1,
        }
        for name, minimum in minimums.items():
            value = getattr(self, name)
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}, got {value}.")


@dataclass(frozen=True)
class _ResearchLoopFile(DataClassTOMLMixin):
    # config.toml seen through its [research_loop] table only.
    research_loop: ResearchLoopConfig


_CONFIG_DIR = Path(__file__).parent
_CONFIG_NAME = "config.toml"


def load_research_loop_config() -> ResearchLoopConfig:
    """Return the ``[research_loop]`` table of ``config.toml``.

    It lives in the same file as the runtime config but in its own table, which
    ``LibrarianRuntimeConfig`` ignores, so configs built from other TOML files
    (without the table) keep loading.

    :return: The research loop config.
    :rtype: ResearchLoopConfig
    :raises mashumaro.exceptions.MissingField: if the table or a knob is missing.
    """
    toml_path = _CONFIG_DIR / _CONFIG_NAME
    loaded = _ResearchLoopFile.from_toml(toml_path.read_text(encoding="utf-8"))
    return loaded.research_loop


def load_runtime_config() -> LibrarianRuntimeConfig:
    """Return the ``LibrarianRuntimeConfig`` read from ``config.toml``.

    Fails loudly rather than silently substituting a default — a knob missing
    from the file is an error, not an invitation to guess.

    :return: The runtime config.
    :rtype: LibrarianRuntimeConfig
    :raises FileNotFoundError: if ``config.toml`` is missing.
    :raises mashumaro.exceptions.MissingField: if the TOML file is missing a
        required knob.
    :raises ValueError: if the TOML file sets ``num_subqueries`` below
        ``MIN_SUBQUERIES``.
    """
    toml_path = _CONFIG_DIR / _CONFIG_NAME
    return LibrarianRuntimeConfig.from_toml(toml_path.read_text(encoding="utf-8"))
