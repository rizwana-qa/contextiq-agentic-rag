"""Run the golden set against the offline (policy text) assistant and record the results.

Usage: python tools/evaluate.py [--split dev|holdout|all] [--save]
No network calls are made.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.assistant import Assistant  # noqa: E402
from app.knowledge import load_policy  # noqa: E402

GOLDEN = ROOT / "eval" / "golden_set.json"
RESULTS = ROOT / "eval" / "results.json"


def run_case(assistant: Assistant, case: dict) -> dict:
    answer = assistant.ask(case["q"])
    primary = answer.citations[0].split(" (")[0] if answer.citations else None
    source_refs = [s["ref"] for s in answer.sources]
    passed = answer.status == case["expect"]
    reason = "" if passed else f"expected {case['expect']}, got {answer.status}"
    if passed and case["expect"] == "answered":
        if primary not in case["refs"]:
            passed, reason = False, f"cited {primary}, expected {' or '.join(case['refs'])}"
        else:
            missing = [m for m in case["must"] if m.lower() not in answer.text.lower()]
            if missing:
                passed, reason = False, f"answer is missing: {', '.join(missing)}"
    return {
        "id": case["id"],
        "split": case["split"],
        "question": case["q"],
        "expected": case["expect"],
        "status": answer.status,
        "cited": primary,
        "in_sources": bool(set(case.get("refs", [])) & set(source_refs)),
        "passed": passed,
        "reason": reason,
    }


def summarise(rows: list[dict]) -> dict:
    def tally(subset: list[dict]) -> dict:
        return {"passed": sum(r["passed"] for r in subset), "total": len(subset)}

    answerable = [r for r in rows if r["expected"] == "answered"]
    refusals = [r for r in rows if r["expected"] == "not_found"]
    return {
        "overall": tally(rows),
        "answerable": tally(answerable),
        "should_refuse": tally(refusals),
        "false_answers": sum(r["status"] == "answered" for r in refusals),
        "right_clause_shown": sum(r["in_sources"] for r in answerable),
    }


def evaluate(split: str = "all") -> dict:
    cases = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]
    assistant = Assistant(load_policy(), "Evaluation")
    rows = [run_case(assistant, c) for c in cases if split in ("all", c["split"])]
    splits = sorted({r["split"] for r in rows})
    return {
        "summary": summarise(rows),
        "by_split": {s: summarise([r for r in rows if r["split"] == s]) for s in splits},
        "cases": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "holdout", "all"), default="all")
    parser.add_argument("--save", action="store_true", help="write eval/results.json")
    args = parser.parse_args()
    report = evaluate(args.split)
    for row in report["cases"]:
        mark = "PASS" if row["passed"] else "FAIL"
        print(f"{mark} {row['id']} {row['status']:9} {row['cited'] or '-':6} {row['question']}  {row['reason']}")
    for name, summary in report["by_split"].items():
        print(name, json.dumps(summary))
    if args.save:
        RESULTS.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved {RESULTS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
