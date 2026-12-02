"""Builds the dashboard: run.json -> analysis -> one static HTML file (for the HF Space)."""
from __future__ import annotations

import json
from pathlib import Path

from .metrics import check_question
from .stats import mcnemar_exact, questions_needed, wilson
from .text import language

TEMPLATE = Path(__file__).resolve().parent.parent / "dashboard" / "template.html"
DEFAULT_LINKS = {
    "code": "https://github.com/Osceti/rag-eval",
    "clone": "https://github.com/Osceti/rag-eval.git",
    "dir": "rag-eval",
    "author": "https://github.com/Osceti",
    "linkedin": "https://www.linkedin.com/in/oscar-zinetti-94b73b382",
}


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else 0.0, "lo": lo, "hi": hi}


def config_metrics(c: dict) -> dict:
    m = {
        "hit": rate(c["hits"], c.get("hits_n", c["answerable"])) if "hits" in c else None,
        "decision": rate(c["correct_decisions"], c["total"]),
        "traps": rate(c["traps_refused"], c["traps"]),
        "cited": rate(c["cited"], c["answerable"] - c.get("over_refusals", 0)) if "cited" in c else None,
    }
    for extra in ("mrr", "ndcg", "grounded", "latency_p50_s"):
        if extra in c:
            m[extra] = c[extra]
    return m


def paired(a: dict, b: dict, key: str, per_config: dict | None, field: str) -> dict | None:
    """McNemar between the selected config and another one.
    The competition run only kept per-question results for the selected config,
    so for that run I use counts. It's still exact because the selected one got everything right."""
    if per_config and a["config"] in per_config and b["config"] in per_config:
        qa, qb = per_config[a["config"]], per_config[b["config"]]
        ids = [i for i in qa if i in qb and qa[i][field] is not None and qb[i][field] is not None]
        only_a = sum(bool(qa[i][field]) and not qb[i][field] for i in ids)
        only_b = sum(bool(qb[i][field]) and not qa[i][field] for i in ids)
    else:
        ma, mb = a["metrics"][key], b["metrics"][key]
        if not ma or not mb or ma["k"] != ma["n"]:
            return None
        only_a, only_b = ma["k"] - mb["k"], 0
    return {"only_selected": only_a, "only_other": only_b, "p": mcnemar_exact(only_a, only_b)}


def analyse(run: dict, links: dict | None = None) -> dict:
    configs = [{"config": c["config"], "metrics": config_metrics(c)} for c in run["configs"]]
    sel = next(c for c in configs if c["config"] == run["selected"])
    for c in configs:
        c["selected"] = c is sel
        if c is not sel:
            c["vs_selected"] = {
                "hit": paired(sel, c, "hit", run.get("per_config"), "hit"),
                "decision": paired(sel, c, "decision", run.get("per_config"), "decision_ok"),
            }

    questions = []
    for q in run["questions"]:
        chk = check_question(q)
        review = q.get("review") or {}
        questions.append({
            "id": q["id"], "question": q["question"], "category": q.get("category", ""),
            "answer": q["answer"], "auto_pass": bool(q.get("passed")),
            "verdict": review.get("verdict", "pass" if q.get("passed") else "fail"),
            "issue": review.get("issue", ""), "note": review.get("note", ""), "fix": review.get("fix", ""),
            "correct": (q.get("check") or {}).get("correct"),
            "trap": bool(q.get("should_refuse")), "refused": chk.refused,
            "lang_q": language(q["question"]), "lang_a": language(q["answer"]), "lang_ok": chk.lang_ok,
        })

    verdicts = [q["verdict"] for q in questions]
    lang_flags = [q["id"] for q in questions if q["lang_ok"] is False]
    m = sel["metrics"]
    return {
        "meta": {
            "title": run.get("title", run["name"]), "context": run.get("context", ""),
            "talks": run["corpus"]["talks"], "chunks": run["corpus"]["chunks"],
            "selected": run["selected"], "cost": run.get("cost_per_question_eur"),
            "links": {**DEFAULT_LINKS, **(links or {})},
        },
        "headline": [h for h in [
            m["hit"] and {"label": "Retrieval hit rate", "sub": "answerable questions where a right passage was retrieved", **m["hit"]},
            {"label": "Right call: answer or refuse", "sub": "all questions", **m["decision"]},
            {"label": "Trap questions refused", "sub": "questions the talks can't answer", **m["traps"]},
            m["cited"] and {"label": "Answers with a citation", "sub": "answers given", **m["cited"]},
        ] if h],
        "configs": configs,
        "review": {
            "total": len(questions),
            "auto_pass": sum(q["auto_pass"] for q in questions),
            "manual_pass": verdicts.count("pass"),
            "partial": verdicts.count("partial"),
            "fail": verdicts.count("fail"),
            "flagged": [q["id"] for q in questions if q["verdict"] != "pass"],
            "lang_flags": lang_flags,
        },
        "questions": questions,
        "planning": {"pm5": questions_needed(0.05), "pm10": questions_needed(0.10)},
    }


def render(run: dict, out: str | Path, links: dict | None = None, template: Path = TEMPLATE) -> dict:
    data = analyse(run, links)
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = template.read_text(encoding="utf-8").replace("__DATA__", payload)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(html, encoding="utf-8")
    return data
