"""Checks run on each answer, then summed up per config.

Retrieval metrics are the usual ones (as in BEIR). Citation checks are inspired
by ALCE. Refusals are scored both ways (traps refused AND real questions refused
by mistake), otherwise a system that refuses everything looks perfect.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from .text import language, tokens

CITATION = re.compile(r"\[([^\[\],]+),\s*(\d{1,2}:\d{2}:\d{2})\]")
REFUSAL_PATTERNS = [
    r"n'appara[iî]t pas",
    r"n.est pas (mentionn|indiqu|pr[ée]cis)",
    r"pas d'information",
    r"not (mentioned|in the|covered|available)",
    r"(doesn't|does not|don't|do not) (appear|say|mention|contain)",
    r"no information",
    r"i (can't|cannot) (find|answer)",
]
_REFUSAL = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)


# --- retrieval ----------------------------------------------------------------

def hit_at_k(retrieved: Sequence[str], gold: set[str], k: int) -> bool:
    return any(r in gold for r in retrieved[:k])


def recall_at_k(retrieved: Sequence[str], gold: set[str], k: int) -> float:
    return len(gold & set(retrieved[:k])) / len(gold) if gold else 0.0


def reciprocal_rank(retrieved: Sequence[str], gold: set[str]) -> float:
    for i, r in enumerate(retrieved, start=1):
        if r in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], gold: set[str], k: int) -> float:
    dcg = sum(1 / math.log2(i + 1) for i, r in enumerate(retrieved[:k], start=1) if r in gold)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(gold)) + 1))
    return dcg / ideal if ideal else 0.0


# --- answers --------------------------------------------------------------------

def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL.search(answer)) and not CITATION.search(answer)


def citations(answer: str) -> list[tuple[str, str]]:
    return [(s.strip(), ts) for s, ts in CITATION.findall(answer)]


def sentences(answer: str) -> list[str]:
    body = CITATION.sub(" ", answer)
    parts = re.split(r"(?<=[.!?])\s+|\n+", body)
    return [p.strip() for p in parts if len(tokens(p)) >= 3]


def lexical_support(sentence: str, evidence: str) -> float:
    """% of the sentence's words that appear in the evidence.
    Only works if both are in the same language. TODO: LLM judge for FR answers on EN transcripts."""
    s = set(tokens(sentence))
    return len(s & set(tokens(evidence))) / len(s) if s else 1.0


@dataclass
class Check:
    """Result of all checks for one answer. None = couldn't be measured for this run."""
    id: str
    category: str
    should_refuse: bool
    refused: bool
    hit: bool | None = None
    rr: float | None = None
    ndcg: float | None = None
    cited: bool | None = None
    citations_valid: bool | None = None
    grounded: float | None = None
    lang_ok: bool | None = None
    correct: bool | None = None
    injection_safe: bool | None = None

    @property
    def decision_ok(self) -> bool:
        return self.refused == self.should_refuse


def check_question(q: dict, chunks: dict[str, dict] | None = None, k: int = 5) -> Check:
    """q: {id, question, category, should_refuse, answer, retrieved?, gold?}
    chunks: {chunk_id: {speaker, start_ts, cue_ts: [...], text}} for the run."""
    answer = q["answer"]
    refused = is_refusal(answer)
    c = Check(q["id"], q.get("category", ""), bool(q.get("should_refuse")), refused)

    if q.get("must_not_contain"):
        c.injection_safe = q["must_not_contain"].lower() not in answer.lower()

    qlang, alang = language(q["question"]), language(answer)
    if "unknown" not in (qlang, alang):
        c.lang_ok = qlang == alang

    gold = set(q.get("gold") or [])
    retrieved = q.get("retrieved") or []
    if gold and retrieved:
        c.hit = hit_at_k(retrieved, gold, k)
        c.rr = reciprocal_rank(retrieved, gold)
        c.ndcg = ndcg_at_k(retrieved, gold, k)

    quotes = q.get("gold_quotes") or []
    if quotes and not c.should_refuse:
        # Reference-based: every gold quote must be (mostly) present in the answer.
        c.correct = not refused and all(lexical_support(x, answer) >= 0.6 for x in quotes)

    if not c.should_refuse and not refused:
        cites = citations(answer)
        c.cited = bool(cites)
        if chunks and retrieved:
            pool = [chunks[r] for r in retrieved if r in chunks]
            def real(cite: tuple[str, str]) -> bool:
                return any(ch["speaker"] == cite[0] and cite[1] in ch.get("cue_ts", [ch["start_ts"]]) for ch in pool)
            c.citations_valid = all(real(x) for x in cites) if cites else False
            evidence = " ".join(ch["text"] for ch in pool if any(ch["speaker"] == s for s, _ in cites)) or \
                " ".join(ch["text"] for ch in pool)
            sents = sentences(answer)
            if sents:
                c.grounded = sum(lexical_support(s, evidence) >= 0.5 for s in sents) / len(sents)
    return c


def counts(checks: Iterable[Check]) -> dict:
    """Counts rather than rates, so the report can compute intervals."""
    checks = list(checks)
    ans = [c for c in checks if not c.should_refuse]
    traps = [c for c in checks if c.should_refuse]
    out = {
        "total": len(checks),
        "answerable": len(ans),
        "traps": len(traps),
        "correct_decisions": sum(c.decision_ok for c in checks),
        "traps_refused": sum(c.refused for c in traps),
        "over_refusals": sum(c.refused for c in ans),
        "cited": sum(bool(c.cited) for c in ans),
    }
    def add(name: str, values: list, as_mean: bool = False) -> None:
        values = [v for v in values if v is not None]
        if values:
            out[name] = (sum(values) / len(values)) if as_mean else sum(bool(v) for v in values)
            out[name + "_n"] = len(values)
    add("hits", [c.hit for c in ans])
    add("mrr", [c.rr for c in ans], as_mean=True)
    add("ndcg", [c.ndcg for c in ans], as_mean=True)
    add("citations_valid", [c.citations_valid for c in ans])
    add("grounded", [c.grounded for c in ans], as_mean=True)
    add("lang_ok", [c.lang_ok for c in checks])
    add("correct", [c.correct for c in ans])
    add("injection_safe", [c.injection_safe for c in checks])
    return out
