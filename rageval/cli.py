"""Command line: `python -m rageval {report,run,demo}`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import pipeline, report

ROOT = Path(__file__).resolve().parent.parent
DEMO_CONFIGS = {
    "bm25_top1_chunk40": {"retriever": "bm25", "k": 1, "chunk_words": 40},
    "bm25_top3_chunk40": {"retriever": "bm25", "k": 3, "chunk_words": 40},
    "bm25_top2_chunk80": {"retriever": "bm25", "k": 2, "chunk_words": 80},
}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rageval", description="Evaluate a RAG system and build its dashboard.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("report", help="build the dashboard from a saved run.json")
    r.add_argument("run")
    r.add_argument("-o", "--out", default="space/index.html")
    r.add_argument("--code-url", help="where the 'Code' button points (default: the GitHub repo)")
    r.add_argument("--clone-url", help="url shown in the 'Run it yourself' block")

    e = sub.add_parser("run", help="evaluate configurations on a corpus and a test set")
    e.add_argument("--corpus", required=True, help="folder of timestamped .txt transcripts")
    e.add_argument("--testset", required=True, help="JSONL test set")
    e.add_argument("--configs", help="JSON file {name: {retriever, k, abstain_below}}")
    e.add_argument("--llm", choices=["extractive", "gemini"], default="extractive")
    e.add_argument("--name", default="run")
    e.add_argument("-o", "--out", default="runs/run.json")

    d = sub.add_parser("demo", help="offline end-to-end run on the bundled sample corpus")
    d.add_argument("-o", "--out", default="runs/demo.html")

    a = p.parse_args(argv)
    if a.cmd == "report":
        links = {}
        if a.code_url:
            links["code"] = a.code_url
        if a.clone_url:
            links["clone"] = a.clone_url
            links["dir"] = a.clone_url.rstrip("/").split("/")[-1].removesuffix(".git")
        data = report.render(json.loads(Path(a.run).read_text(encoding="utf-8")), a.out, links)
        rv = data["review"]
        print(f"wrote {a.out}  ·  auto {rv['auto_pass']}/{rv['total']}  ·  manual {rv['manual_pass']}/{rv['total']}")
        return

    if a.cmd == "demo":
        corpus, testset, configs, gen, name = (ROOT / "tests/fixtures/corpus", ROOT / "tests/fixtures/testset.jsonl",
                                                 DEMO_CONFIGS, pipeline.extractive, "demo")
    else:
        corpus, testset, name = a.corpus, a.testset, a.name
        configs = json.loads(Path(a.configs).read_text()) if a.configs else DEMO_CONFIGS
        gen = pipeline.gemini() if a.llm == "gemini" else pipeline.extractive

    result = pipeline.run(corpus, testset, configs, gen, name=name)
    for c in result["configs"]:
        hits = f"hit {c.get('hits', '-')}/{c.get('hits_n', '-')}  mrr {c.get('mrr', 0):.2f}"
        print(f"{c['config']:>16}  {hits}  decisions {c['correct_decisions']}/{c['total']}  "
              f"traps {c['traps_refused']}/{c['traps']}  over-refusals {c['over_refusals']}")
    if a.cmd == "demo":
        report.render(result, a.out)
        print(f"wrote {a.out}")
    else:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {a.out}  ·  next: python -m rageval report {a.out}")


if __name__ == "__main__":
    main()
