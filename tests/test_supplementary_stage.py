"""Stage 3b/3c: the supplementary files of the papers the judge kept, through ``run``.

uv run pytest tests
"""

import json
import re
import sys
import threading
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Iterator

import pytest

import main as cli_main
from librarian import LibrarianAgent, load_runtime_config
from librarian.fulltext_cache import CachedSource
from librarian.literature_search import EuropePmcSource, Fulltext, Supplementary
from librarian.llm_client import LLMRequestError

_SENTENCE_RE = re.compile(r'"id": "(paragraph_\d+_[A-Z]+)",\s*"text": "((?:[^"\\]|\\.)*)"')


class _LLM:
    """Plans one query; as the judge, cites every sentence containing ``CITE``."""

    def __init__(self, fail_on_supplementary=False):
        self.fail_on_supplementary = fail_on_supplementary

    def chat_completion(self, messages, **kwargs):
        prompt = " ".join(m["content"] for m in messages)
        if '"sentences"' not in prompt:
            return json.dumps({"queries": ["zebrafish fin regeneration"]})
        if self.fail_on_supplementary and "Table S2" in prompt:
            raise TimeoutError("judge timed out")
        cited = [sid for sid, text in _SENTENCE_RE.findall(prompt) if "CITE" in text]
        return json.dumps({"relevant_ids": cited})


def _paper(n, body):
    pmcid = f"PMC{n}"
    paper = {
        "pmid": str(n),
        "pmcid": pmcid,
        "isOpenAccess": True,
        "inEPMC": True,
        "fullTextIds": [pmcid],
        "title": f"Paper {n}",
        "abstract": "",
        "year": "2024",
    }
    xml = (
        f"<article><body><p>{body}</p></body><back>"
        "<supplementary-material/></back></article>"
    )
    return paper, Fulltext(pmcid, xml=xml, status=200)


def _record(text, name="s1.txt"):
    return {
        "text": text,
        "section_title": f"Supplementary: {name}",
        "section_type": "supplementary",
        "supplementary_file": name,
    }


class _Source(EuropePmcSource):
    """Two papers; the judge keeps only paper 1, whose body sentence says CITE."""

    def __init__(self, supplementary_records):
        pairs = [
            _paper(1, "Zebrafish fins regenerate within two weeks CITE."),
            _paper(2, "Mice do not regenerate digits after amputation."),
        ]
        self.papers = [paper for paper, _ in pairs]
        self.fulltexts = {fulltext.pmcid: fulltext for _, fulltext in pairs}
        self.supplementary_records = supplementary_records
        self.fetched = []

    def search(self, query, page_size):
        return [dict(p) for p in self.papers]

    def fetch_fulltext_many(self, pmcids):
        return {p: self.fulltexts[p] for p in pmcids if p}

    def fetch_supplementary_many(self, pmcids, options):
        self.fetched.extend(pmcids)
        return {
            p: Supplementary(p, records=self.supplementary_records, status=200)
            for p in pmcids
        }


def _run(source, llm=None, **config_overrides):
    overrides = {"supplementary_stage": True, **config_overrides}
    config = replace(load_runtime_config(), **overrides)
    agent = LibrarianAgent(config, llm_client=llm or _LLM(), literature_source=source)
    return agent.run("How fast do zebrafish fins regenerate?")


def test_a_cited_supplementary_span_is_appended_to_the_kept_papers_evidence():
    source = _Source([_record("Table S2: fins regrew 95% by day 14 CITE.")])
    result = _run(source)
    assert source.fetched == ["PMC1"], "only the paper the judge kept is read"
    [passage] = result.papers
    assert passage["evidence_snippets"] == [
        "Zebrafish fins regenerate within two weeks CITE.",
        "Table S2: fins regrew 95% by day 14 CITE.",
    ]
    assert passage["evidence_sections"][1] == "Supplementary: s1.txt"
    assert result.debug["supplementary_evidence_count"] == 1
    assert result.debug["supplementary_stage"]["records"] == 1


def test_each_snippet_carries_its_section_type():
    # A consumer tells abstract, JATS sec-type, untyped body and supplementary
    # spans apart by type without parsing evidence_sections labels.
    source = _Source([_record("Table S2: fins regrew 95% by day 14 CITE.")])
    source.papers[0]["abstract"] = "Zebrafish fins regrow rapidly CITE."
    source.fulltexts["PMC1"] = Fulltext(
        "PMC1",
        xml=(
            "<article><body>"
            '<sec sec-type="results"><title>Results</title>'
            "<p>Zebrafish fin regrowth reached 90% CITE.</p></sec>"
            "<p>Untyped zebrafish fin finding CITE.</p>"
            "</body><back><supplementary-material/></back></article>"
        ),
        status=200,
    )
    [passage] = _run(source).papers
    assert passage["evidence_section_types"] == [
        "abstract",
        "results",
        "",
        "supplementary",
    ]


def test_a_failed_supplementary_judge_keeps_stage_3s_evidence():
    source = _Source([_record("Table S2: fins regrew 95% by day 14 CITE.")])
    result = _run(source, llm=_LLM(fail_on_supplementary=True))
    [passage] = result.papers
    assert passage["evidence_snippets"] == [
        "Zebrafish fins regenerate within two weeks CITE."
    ]
    assert result.debug["supplementary_evidence_count"] == 0
    assert result.debug["supplementary_stage"]["judge_failed"] is True


def test_with_the_stage_off_no_supplementary_file_is_fetched():
    source = _Source([_record("Table S2: fins regrew 95% by day 14 CITE.")])
    _run(source, supplementary_stage=False)
    assert source.fetched == []


def test_papers_past_the_deadline_lose_only_their_supplementary_records():
    release = threading.Event()

    class SlowSource(_Source):
        def fetch_supplementary_many(self, pmcids, options):
            release.wait(5)
            return super().fetch_supplementary_many(pmcids, options)

    source = SlowSource([_record("Table S2: fins regrew 95% by day 14 CITE.")])
    try:
        result = _run(source, supplementary_deadline_seconds=0.1)
    finally:
        release.set()
    [passage] = result.papers
    assert passage["evidence_snippets"] == [
        "Zebrafish fins regenerate within two weeks CITE."
    ]
    assert result.debug["supplementary_stage"]["papers_with_records"] == 0
    assert result.debug["supplementary_stage"]["papers_failed"] == 1


def test_default_runtime_config_runs_supplementary_stage_out_of_the_box() -> None:
    """The shipped config.toml enables Stage 3b/3c without caller opt-in."""
    source = _Source([_record("Table S2: fins regrew 95% by day 14 CITE.")])
    agent = LibrarianAgent(
        load_runtime_config(), llm_client=_LLM(), literature_source=source
    )
    result = agent.run("How fast do zebrafish fins regenerate?")
    assert source.fetched == ["PMC1"]
    assert result.debug["supplementary_evidence_count"] == 1


@contextmanager
def _rejecting_llm_server() -> Iterator[str]:
    """Local HTTP stub returning 401 immediately so CLI tests never hit the network."""

    class RejectHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(401)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), RejectHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("flag", [[], ["--supplementary"]], ids=["default", "explicit"])
def test_cli_enables_supplementary_by_default_without_experimental_warning(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: list[str],
) -> None:
    """Default and --supplementary runs check supplementary readers and emit no warning."""
    monkeypatch.setitem(sys.modules, "docx", None)
    monkeypatch.setattr(sys, "argv", ["main.py", *flag, "telomere shortening"])
    with _rejecting_llm_server() as base_url:
        monkeypatch.setenv("LLM_BASE_URL", base_url)
        monkeypatch.setenv("LLM_MODEL", "stub-model")
        monkeypatch.setenv("LLM_API_KEY", "EMPTY")
        with pytest.raises(ImportError, match="supplementary"):
            cli_main.main()
    stderr = capsys.readouterr().err
    assert "EXPERIMENTAL" not in stderr


def test_cli_no_supplementary_disables_supplementary_stage(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--no-supplementary turns Stage 3b/3c off so missing readers do not block the run."""
    monkeypatch.setitem(sys.modules, "docx", None)
    monkeypatch.setattr(
        sys, "argv", ["main.py", "--no-supplementary", "telomere shortening"]
    )
    with _rejecting_llm_server() as base_url:
        monkeypatch.setenv("LLM_BASE_URL", base_url)
        monkeypatch.setenv("LLM_MODEL", "stub-model")
        monkeypatch.setenv("LLM_API_KEY", "EMPTY")
        with pytest.raises(LLMRequestError):
            cli_main.main()
    stderr = capsys.readouterr().err
    assert "EXPERIMENTAL" not in stderr


class _MinimalSource:
    """Custom LiteratureSource implementing only search and fetch_fulltext_many."""

    def __init__(self) -> None:
        paper, fulltext = _paper(1, "Zebrafish fins regenerate within two weeks CITE.")
        self._paper = paper
        self._fulltext = fulltext

    def search(self, query: str, page_size: int) -> list[dict]:
        return [dict(self._paper)]

    def fetch_fulltext_many(self, pmcids: list[str]) -> dict[str, Fulltext]:
        return {p: self._fulltext for p in pmcids if p}


class _DictBackend:
    """In-memory CacheBackend for testing CachedSource wrapping a minimal source."""

    def __init__(self) -> None:
        self._store: dict[str, object] = {}

    def get(self, key: str) -> object:
        return self._store.get(key)

    def set(self, key: str, value: object, expire_seconds: int) -> None:
        self._store[key] = value


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "cached"])
def test_custom_source_without_supplementary_method_skips_stage_cleanly(
    wrapped: bool,
) -> None:
    """A 2-method LiteratureSource (directly or in CachedSource) does not fail Stage 3b."""
    source: object = _MinimalSource()
    if wrapped:
        source = CachedSource(source, _DictBackend())
    agent = LibrarianAgent(
        load_runtime_config(), llm_client=_LLM(), literature_source=source
    )
    result = agent.run("How fast do zebrafish fins regenerate?")
    [passage] = result.papers
    assert passage["evidence_snippets"] == [
        "Zebrafish fins regenerate within two weeks CITE."
    ]
    assert result.debug["supplementary_stage"]["papers_failed"] == 0
    assert result.debug["supplementary_stage"]["papers_with_records"] == 0


def test_skill_search_defaults_to_supplementary_off_and_supports_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """skills/librarian/scripts/search.py keeps supplementary off unless --supplementary is passed."""
    scripts_dir = Path(__file__).resolve().parents[1] / "skills" / "librarian" / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))
    import search as skill_search
    import truststore

    stub_cli = tmp_path / "stub-cli"
    stub_cli.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    stub_cli.chmod(0o755)
    monkeypatch.setenv("LIBRARIAN_CLI_PATH", str(stub_cli))
    monkeypatch.setitem(sys.modules, "docx", None)

    try:
        monkeypatch.setattr(sys, "argv", ["search.py", "--provider", "claude", "telomeres"])
        with pytest.raises(SystemExit):
            skill_search.main()

        monkeypatch.setattr(
            sys, "argv", ["search.py", "--provider", "claude", "--supplementary", "telomeres"]
        )
        with pytest.raises(ImportError, match="supplementary"):
            skill_search.main()
    finally:
        truststore.extract_from_ssl()


def test_cli_research_loop_defaults_to_supplementary_off_and_supports_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """main.py --research-loop keeps supplementary off unless --supplementary is passed."""
    monkeypatch.setitem(sys.modules, "docx", None)
    with _rejecting_llm_server() as base_url:
        monkeypatch.setenv("LLM_BASE_URL", base_url)
        monkeypatch.setenv("LLM_MODEL", "stub-model")
        monkeypatch.setenv("LLM_API_KEY", "EMPTY")

        monkeypatch.setattr(
            sys, "argv", ["main.py", "--research-loop", "telomere shortening"]
        )
        with pytest.raises(RuntimeError):
            cli_main.main()

        monkeypatch.setattr(
            sys,
            "argv",
            ["main.py", "--research-loop", "--supplementary", "telomere shortening"],
        )
        with pytest.raises(ImportError, match="supplementary"):
            cli_main.main()
