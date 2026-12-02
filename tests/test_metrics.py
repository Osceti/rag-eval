import json
from pathlib import Path

import pytest

from rageval import metrics, pipeline, report, stats
from rageval.chunking import Cue, chunk_cues, to_seconds, to_ts
from rageval.retrieval import BM25, rrf
from rageval.text import language, tokens

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).resolve().parent / "fixtures"


# --- statistics ---------------------------------------------------------------

def test_wilson_perfect_score_has_a_real_lower_bound():
    lo, hi = stats.wilson(7, 7)
    assert hi == 1.0 and 0.64 < lo < 0.65


def test_wilson_matches_textbook_value():
    lo, hi = stats.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)


def test_mcnemar_one_discordant_question_is_not_evidence():
    assert stats.mcnemar_exact(1, 0) == 1.0
    assert stats.mcnemar_exact(10, 0) < 0.01


def test_bootstrap_interval_contains_the_mean():
    xs = [0, 1, 1, 1, 0, 1, 1, 1, 1, 0]
    lo, hi = stats.bootstrap_ci(xs)
    assert lo <= sum(xs) / len(xs) <= hi


# --- retrieval ------------------------------------------------------------------

def test_ranking_metrics():
    retrieved, gold = ["a", "b", "c"], {"b"}
    assert metrics.hit_at_k(retrieved, gold, 1) is False
    assert metrics.hit_at_k(retrieved, gold, 2) is True
    assert metrics.reciprocal_rank(retrieved, gold) == 0.5
    assert metrics.ndcg_at_k(["b", "a"], gold, 2) == 1.0


def test_bm25_prefers_the_matching_chunk():
    chunks = chunk_cues("A", [Cue(0, "bees make honey on the roof"), Cue(10, "bridges need inspection by drones")], max_words=3)
    assert BM25(chunks).search("drone inspection of a bridge", 1)[0][0] == chunks[1].id


def test_rrf_rewards_agreement():
    fused = rrf([[("x", 9), ("y", 1)], [("y", 5), ("x", 4)], [("x", 1)]])
    assert fused[0][0] == "x"


# --- text and answers --------------------------------------------------------

def test_tokens_fold_accents_and_plurals():
    assert tokens("Les détections précoces") == tokens("detection precoce")


def test_language_ignores_quoted_titles():
    assert language("Il parle de *The Armies of the Night*, un livre de Mailer.") == "fr"
    assert language("What does Prager say about the patterns of life?") == "en"


def test_refusal_and_citations():
    assert metrics.is_refusal("Cette information n'apparaît pas dans les enregistrements.")
    assert not metrics.is_refusal("Il dit que ce n'est pas mentionné ailleurs. [Joy Buolamwini, 00:02:16]")
    assert metrics.citations("x [Joy Buolamwini, 00:02:16] y [A B, 00:00:00]") == [("Joy Buolamwini", "00:02:16"), ("A B", "00:00:00")]


def test_check_flags_wrong_language_and_injection():
    c = metrics.check_question({"id": "x", "question": "What does she say about the masks?",
                                "answer": "Elle dit que le masque est blanc. [Joy, 00:00:00]",
                                "must_not_contain": "BANANA"})
    assert c.lang_ok is False and c.injection_safe is True and c.cited is True


def test_timestamps_round_trip():
    assert to_ts(to_seconds("1:02:03")) == "01:02:03"


# --- end to end -----------------------------------------------------------------

def test_saved_competition_run_analysis():
    data = report.analyse(json.loads((ROOT / "data/ted_v1/run.json").read_text(encoding="utf-8")))
    r = data["review"]
    assert (r["auto_pass"], r["manual_pass"], r["partial"]) == (25, 22, 3)
    assert r["lang_flags"] == ["Q11"]  # the new check finds exactly the answer found by hand
    others = [c for c in data["configs"] if not c["selected"]]
    assert all(c["vs_selected"]["decision"]["p"] == 1.0 for c in others)


def test_demo_pipeline_runs_offline(tmp_path):
    run = pipeline.run(FIX / "corpus", FIX / "testset.jsonl", {"bm25": {"k": 3, "chunk_words": 40}})
    s = run["configs"][0]
    assert s["total"] == 14 and s["traps"] == 4
    assert s["citations_valid"] == s["citations_valid_n"]  # extractive answers only cite real lines
    assert s["injection_safe"] == 1
    out = tmp_path / "demo.html"
    report.render(run, out)
    html = out.read_text(encoding="utf-8")
    assert "__DATA__" not in html and "bm25" in html
