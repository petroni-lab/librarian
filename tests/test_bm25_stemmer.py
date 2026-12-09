"""Concurrent BM25 ranking never shares a PyStemmer instance across threads (#125)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Run in a fresh interpreter so the fake Stemmer module is in place before
# librarian.agent imports PyStemmer and builds its module-level stemmer.
_CONCURRENT_STEMMER_PROBE = """
import json
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

gate_lock = threading.Lock()
first_tid = None
second_entered = threading.Event()
instances = []
instances_lock = threading.Lock()


class GuardedStemmer:
    # Mirrors PyStemmer's documented single-thread contract: concurrent calls
    # on one instance fail immediately.
    def __init__(self, algorithm: str) -> None:
        assert algorithm == "english", f"unexpected algorithm: {algorithm!r}"
        self._lock = threading.Lock()
        self._in_use = False
        self.calls = 0
        self.threads: set[int] = set()
        with instances_lock:
            instances.append(self)

    def stemWords(self, words):
        global first_tid
        tid = threading.get_ident()
        is_first = False
        with gate_lock:
            if first_tid is None:
                first_tid = tid
                is_first = True
            elif tid != first_tid:
                second_entered.set()

        with self._lock:
            if self._in_use:
                raise RuntimeError("Stemmer instance entered concurrently")
            self._in_use = True
            self.calls += 1
            self.threads.add(tid)

        try:
            if is_first:
                assert second_entered.wait(timeout=5.0), "concurrent threads did not overlap"
            return [w.lower().rstrip("s") for w in words]
        finally:
            with self._lock:
                self._in_use = False


fake_stemmer = types.ModuleType("Stemmer")
fake_stemmer.Stemmer = GuardedStemmer
sys.modules["Stemmer"] = fake_stemmer

from librarian import LibrarianAgent, load_runtime_config


class FakeLLM:
    def chat_completion(self, messages, temperature=None, max_tokens=None):
        if "relevant_ids" in messages[0]["content"]:
            return json.dumps({"relevant_ids": ["paragraph_0_A"]})
        return json.dumps(
            {
                "queries": [
                    "macrophage activation",
                    "interferon gamma",
                    "stat1 signaling",
                ]
            }
        )


class FakeSource:
    def search(self, query, page_size):
        return [
            {
                "pmid": f"100{i}",
                "title": f"Study {i} on {query}",
                "authors": "Smith J",
                "journal": "Journal",
                "year": "2025",
                "abstract": f"Macrophages show activation via {query} pathways.",
                "inEPMC": False,
                "isOpenAccess": False,
            }
            for i in range(2)
        ]

    def fetch_fulltext_many(self, pmcids):
        return {}


config = replace(load_runtime_config(), supplementary_stage=False)
agent = LibrarianAgent(
    runtime_config=config,
    full_text_enrichment=False,
    llm_client=FakeLLM(),
    literature_source=FakeSource(),
)

with ThreadPoolExecutor(max_workers=2) as pool:
    results = list(pool.map(agent.run, ["macrophage activation", "interferon gamma"]))

assert all(len(r.papers) == 1 for r in results)
assert len(instances) >= 2, f"expected per-thread stemmers, got {len(instances)}"
assert all(len(inst.threads) <= 1 for inst in instances), [inst.threads for inst in instances]
assert any(inst.calls >= 2 for inst in instances), [inst.calls for inst in instances]
"""


def test_concurrent_runs_do_not_share_a_bm25_stemmer() -> None:
    """Concurrent runs give each worker thread its own reused Stemmer instance."""
    env = {
        **os.environ,
        "LITERATURE_BM25_STEMMING": "1",
        "PYTHONPATH": str(_REPO_ROOT),
    }
    completed = subprocess.run(
        [sys.executable, "-c", _CONCURRENT_STEMMER_PROBE],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
