"""Configuration for a librarian-backed ProClaim run.

GPL-3.0; see ../NOTICE.

ProClaim's ``VerificationSettings`` knows nothing about the librarian, and its
``model_config`` is ``extra="ignore"``. That combination is the sharpest edge in
this whole integration: a YAML config saying ``retrieval_backend: librarian``
against the plain upstream class is **silently dropped**, the run retrieves with
PubMed instead, and it produces perfectly plausible numbers for the wrong
pipeline.

Subclassing is what closes that. The three fields below are declared, so they
are parsed rather than ignored, and ``load_from_cli`` then asserts that the
backend really did resolve to "librarian" — so a typo in a key, or the wrong
config file, fails at startup instead of forty minutes later in a results table.

``from_yaml`` and ``from_cli`` are inherited unchanged: both end in
``cls(**raw)``, so they build this class without upstream needing to know it
exists.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from proclaim.verification.config import LabelConfig, VerificationSettings

# The label definitions a librarian run is prompted with, in place of
# upstream's defaults. Two things differ. Direction is part of the
# relationship, so a finding in the opposite direction refutes the claim
# instead of being neutral. And REFUTE needs contradicting evidence, so finding
# nothing is UNCERTAIN, where upstream's REFUTE also covers "a thorough search
# yields no evidence". They were tightened after an error analysis of librarian
# runs showed SUPPORT and REFUTE being confused on opposite-direction findings.
LIBRARIAN_STANCE_LABELS = {
    "SUPPORT": (
        "The fact asserts the same relationship as the claim, in the same "
        "direction, and corroborates what the claim states about the entities "
        "involved."
    ),
    "REFUTE": (
        "The fact contradicts the claim — the asserted relationship does not "
        "hold, or holds in a way incompatible with the claim (for example, in "
        "the opposite direction). A fact that describes the relationship with "
        "the wrong direction refutes the claim; it does not support it."
    ),
    "NEUTRAL": (
        "The fact concerns the same entities but does not establish the "
        "specific relationship the claim asserts — it is indirect, out of "
        "context, or only a general association."
    ),
}
LIBRARIAN_VERDICT_LABELS = {
    "SUPPORT": (
        "The retrieved evidence directly corroborates the claim — the same "
        "relationship in the same direction. Judge this on the quality and "
        "relevance of the evidence, not on the number of facts: a single "
        "directly-relevant, credible fact is enough, and a large count of weak "
        "or tangential facts is not."
    ),
    "REFUTE": (
        "The retrieved evidence directly contradicts the claim — the asserted "
        "relationship does not hold, or holds in a way incompatible with the "
        "claim (for example, in the opposite direction). REFUTE requires actual "
        "contradicting evidence: the mere absence of supporting evidence is NOT "
        "a REFUTE. If a thorough search yields no relevant evidence either way, "
        "the verdict is UNCERTAIN, not REFUTE. Judge on quality and relevance, "
        "not counts."
    ),
    "UNCERTAIN": (
        "Use UNCERTAIN only when (a) no relevant extracted evidence exists "
        "after search, so neither support nor contradiction can be assessed, or "
        "(b) credible, relevant facts genuinely conflict in BOTH directions — "
        "substantive support AND substantive contradiction — and no clear "
        "direction remains after weighing quality and relevance. Do not choose "
        "UNCERTAIN merely because the supporting evidence is not perfect, "
        "indirect, or has caveats: if the relevant facts point in one direction "
        "and are not contradicted, choose SUPPORT or REFUTE according to that "
        "direction."
    ),
}


class LibrarianSettings(VerificationSettings):
    """``VerificationSettings`` plus the librarian retrieval backend's fields."""

    labels: LabelConfig = Field(
        default_factory=lambda: LabelConfig(
            stance_labels=LIBRARIAN_STANCE_LABELS,
            verdict_labels=LIBRARIAN_VERDICT_LABELS,
        ),
        description=(
            "Stance and verdict definitions for a librarian run. A `labels:` "
            "block in the YAML config replaces them, as it does upstream."
        ),
    )
    retrieval_backend: Literal["pubmed", "librarian"] = Field(
        default="librarian",
        description=(
            "Retrieval layer backend. This entry point only runs 'librarian': "
            "an in-process LibrarianAgent provides papers and evidence "
            "snippets, and PubMed/S2 search and full-text fetching are bypassed "
            "entirely. The field exists so that a config naming it is parsed "
            "rather than ignored, and so 'pubmed' can be rejected loudly."
        ),
    )
    librarian_llm_base_url: str = Field(
        default="http://localhost:8000/v1",
        description=(
            "OpenAI-compatible base URL of the model service backing the "
            "librarian agent's internal LLM (query planner / relevance filter). "
            "Independent of the evidence-programmer model."
        ),
    )
    librarian_llm_model: str = Field(
        default="",
        description=(
            "Model id served by librarian_llm_base_url. If empty the agent "
            "falls back to its own default model resolution."
        ),
    )


def load_from_cli(argv: list[str] | None = None) -> LibrarianSettings:
    """Parse ProClaim's own CLI into a LibrarianSettings, and check it.

    :raises SystemExit: if the resolved config would not actually run the
        librarian backend. Continuing would silently measure PubMed retrieval
        and report it as the librarian's number.
    """
    cfg = LibrarianSettings.from_cli(argv)
    if cfg.retrieval_backend != "librarian":
        raise SystemExit(
            "ERROR: this entry point runs the librarian retrieval backend, but "
            f"the resolved config says retrieval_backend={cfg.retrieval_backend!r}.\n"
            "       Use one of evals/Literature/ProClaim/configs/*.yaml, or run\n"
            "       ProClaim's own module for a PubMed run."
        )
    return cfg


def _self_check() -> None:
    """Assert the one thing that would otherwise fail silently."""
    fields = LibrarianSettings.model_fields
    for name in ("retrieval_backend", "librarian_llm_base_url", "librarian_llm_model"):
        assert name in fields, f"{name} is not a declared field; it would be ignored"
    # Upstream's extra="ignore" is what makes the subclass necessary; if that
    # ever becomes "forbid" or "allow" upstream, this comment is the trail.
    assert VerificationSettings.model_config.get("extra") == "ignore", (
        "upstream no longer ignores extra keys — revisit why this subclass exists"
    )
    assert "retrieval_backend" not in VerificationSettings.model_fields, (
        "upstream has grown a retrieval_backend field; this subclass may now be "
        "redundant, or worse, conflicting"
    )
    assert "labels" in VerificationSettings.model_fields, (
        "upstream no longer has a labels field; the librarian label definitions "
        "would reach no prompt"
    )
    print("ProClaim librarian config self-check ok")


if __name__ == "__main__":
    _self_check()
