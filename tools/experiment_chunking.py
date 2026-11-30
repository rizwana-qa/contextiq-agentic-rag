"""Compare chunking strategies, overlap and top_k on the golden set. Offline and deterministic.

Usage: python tools/experiment_chunking.py
Writes eval/chunking_results.json. No network and no model calls.

Settings are chosen on the dev and holdout splits only. holdout2 is scored after the choice,
for the chosen setting, the baseline and the production Retriever.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.knowledge import load_policy  # noqa: E402
from app.retrieval import Retriever, tokenize  # noqa: E402

OUT = ROOT / "eval" / "chunking_results.json"
SELECTION_SPLITS = ("dev", "holdout")
CHECK_SPLIT = "holdout2"
KS = (1, 2, 3, 4, 5)
OVERLAPS = (0, 10, 20, 30)
CLAUSE_SIZES = (20, 30, 40, 60)
FIXED_SIZES = (30, 50, 80, 120)
SENTENCE_SIZES = (1, 2, 3, 4)
CURRENT_K = 4  # CONTEXT_SECTIONS in app/assistant.py when this experiment was written
# The "At a glance" row (all rows share ref §1) that matches each detail clause family.
GLANCE = {"§3": "1.annual", "§5": "1.sick", "§6": "1.holidays", "§7.1": "1.maternity",
          "§7.3": "1.paternity", "§7.4": "1.parental", "§8.1": "1.bereavement",
          "§8.2": "1.marriage", "§8.3": "1.study", "§8.4": "1.hajj", "§8.5": "1.unpaid"}

# A chunk is a list of (word, section_id) pairs.


def heading(section) -> list[tuple[str, str]]:
    return [(w, section.id) for w in section.title.split()]


def body(section) -> list[tuple[str, str]]:
    return [(w, section.id) for w in section.text.split()]


def windows(items: list, size: int, overlap: int) -> list[list]:
    step = max(1, size - round(size * overlap / 100))
    out = []
    for start in range(0, len(items), step):
        out.append(items[start:start + size])
        if start + size >= len(items):
            break
    return out


def sentences(section) -> list[list[tuple[str, str]]]:
    parts = [p for p in re.split(r"(?<=[.!?])\s+|\n+", section.text) if p.strip()]
    out = [[(w, section.id) for w in p.split()] for p in parts]
    out[0] = heading(section) + out[0]
    return out


def configurations(sections):
    stream = [pair for s in sections for pair in heading(s) + body(s)]
    yield "clause", "whole clause", 0, [heading(s) + body(s) for s in sections]
    for size in CLAUSE_SIZES:
        for overlap in OVERLAPS:
            yield ("clause_window", f"{size} words", overlap,
                   [c for s in sections for c in windows(heading(s) + body(s), size, overlap)])
            yield ("clause_window_heading", f"{size} words + heading", overlap,
                   [heading(s) + c for s in sections for c in windows(body(s), size, overlap)])
    for size in FIXED_SIZES:
        for overlap in OVERLAPS:
            yield "fixed_window", f"{size} words", overlap, windows(stream, size, overlap)
    units = [u for s in sections for u in sentences(s)]
    for size in SENTENCE_SIZES:
        # Overlap is a whole sentence, so the percentage is 1/size.
        for shared in ((0,) if size == 1 else (0, 1)):
            overlap = round(100 * shared / size)
            groups = windows(units, size, overlap)
            yield ("sentence_window", f"{size} sentences", overlap,
                   [[pair for unit in g for pair in unit] for g in groups])
    pages: dict[int, list] = {}
    for s in sections:  # a clause that spans two pages is placed on its first page
        pages.setdefault(s.pages[0], []).extend(heading(s) + body(s))
    yield "page", "one page", 0, [pages[p] for p in sorted(pages)]


class BM25:
    """The app's tokenizer, K1 and B, with no title weight, synonyms, topic rules or penalty."""

    def __init__(self, chunks) -> None:
        self.docs = [Counter(tokenize(" ".join(w for w, _ in c))) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average = sum(self.lengths) / len(self.lengths)
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def rank(self, question: str, limit: int) -> list[int]:
        terms = list(dict.fromkeys(t for t in tokenize(question) if not t[0].isdigit()))
        k1, b = Retriever.K1, Retriever.B
        scored = []
        for i, doc in enumerate(self.docs):
            norm = k1 * (1 - b + b * self.lengths[i] / self.average)
            score = sum(self.idf[t] * doc[t] * (k1 + 1) / (doc[t] + norm) for t in terms if t in doc)
            if score > 0:
                scored.append((-score, i))
        return [i for _, i in sorted(scored)[:limit]]


def relevant_sections(case, sections) -> set[str]:
    """Sections that carry an expected ref (for §1, only the row on the same subject)."""
    glance = {sid for ref in case["refs"] for key, sid in GLANCE.items()
              if ref == key or ref.startswith(key + ".")}
    return {s.id for s in sections
            if s.ref in case["refs"] and (s.ref != "§1" or s.id in glance)}


def is_hit(chunk, case, relevant, need_phrases: bool) -> bool:
    inside = sum(sid in relevant for _, sid in chunk)
    if inside * 2 <= len(chunk):
        return False
    if not need_phrases:
        return True
    text = " ".join(w for w, _ in chunk).lower()
    return all(m.lower() in text for m in case["must"])


def first_rank(flags) -> int | None:
    return next((i for i, flag in enumerate(flags, start=1) if flag), None)


def metrics(ranks: list[dict], words: list[list[int]] | None = None, mixed=None) -> dict:
    total = len(ranks)
    out = {}
    for k in KS:
        row = {"total": total}
        for name in ("answer", "clause"):
            row[f"{name}_hit"] = sum(r[name] is not None and r[name] <= k for r in ranks)
            row[f"{name}_mrr"] = round(sum(1 / r[name] for r in ranks if r[name] and r[name] <= k) / total, 4)
        if words is not None:
            row["avg_context_words"] = round(sum(sum(w[:k]) for w in words) / total, 1)
            row["retrieved_mixed"] = sum(sum(m[:k]) for m in mixed)
            row["retrieved"] = sum(len(m[:k]) for m in mixed)
        out[str(k)] = row
    return out


def score(chunks, cases, sections) -> tuple[dict, dict]:
    index = BM25(chunks)
    mix = [len({sid for _, sid in c}) > 1 for c in chunks]
    ranks, words, mixed, by_case = [], [], [], {}
    for case in cases:
        relevant = relevant_sections(case, sections)
        top = index.rank(case["q"], max(KS))
        row = {name: first_rank([is_hit(chunks[i], case, relevant, name == "answer") for i in top])
               for name in ("answer", "clause")}
        ranks.append(row)
        by_case[case["id"]] = row
        words.append([len(chunks[i]) for i in top])
        mixed.append([mix[i] for i in top])
    return metrics(ranks, words, mixed), by_case


def production(policy, cases) -> tuple[dict, dict]:
    retriever = Retriever(policy)
    ranks, by_case = [], {}
    for case in cases:
        relevant = relevant_sections(case, policy.sections)
        hits = retriever.search(case["q"], limit=max(KS)).hits
        chunks = [heading(h.section) + body(h.section) for h in hits]
        row = {name: first_rank([is_hit(c, case, relevant, name == "answer") for c in chunks])
               for name in ("answer", "clause")}
        row["words"] = [len(c) for c in chunks]
        ranks.append(row)
        by_case[case["id"]] = row
    result = metrics(ranks)
    for k in KS:
        result[str(k)]["avg_context_words"] = round(sum(sum(r["words"][:k]) for r in ranks) / len(ranks), 1)
    return result, by_case


def sign_test(a: dict, b: dict, k_a: int, k_b: int) -> dict:
    """Paired exact test on answer hits: cases only one of the two settings finds."""
    def found(rows, case_id, k):
        rank = rows[case_id]["answer"]
        return rank is not None and rank <= k

    only_a = sorted(c for c in a if found(a, c, k_a) and not found(b, c, k_b))
    only_b = sorted(c for c in a if found(b, c, k_b) and not found(a, c, k_a))
    n = len(only_a) + len(only_b)
    tail = sum(math.comb(n, i) for i in range(min(len(only_a), len(only_b)) + 1))
    p = min(1.0, 2 * tail / 2 ** n) if n else 1.0
    return {"only_first": only_a, "only_second": only_b, "two_sided_p": round(p, 4)}


def main() -> int:
    policy = load_policy()
    sections = policy.sections
    golden = ROOT / "eval" / "golden_set.json"
    answerable = [c for c in json.loads(golden.read_text(encoding="utf-8"))["cases"] if c["expect"] == "answered"]
    selection = [c for c in answerable if c["split"] in SELECTION_SPLITS]
    check = [c for c in answerable if c["split"] == CHECK_SPLIT]
    # Every case must be satisfiable by a whole clause, otherwise the hit definition is wrong.
    for case in answerable:
        relevant = relevant_sections(case, sections)
        if not any(is_hit(heading(s) + body(s), case, relevant, True) for s in sections):
            raise SystemExit(f"{case['id']}: no whole clause satisfies the hit definition")

    runs, chunk_sets = [], {}
    for strategy, size, overlap, chunks in configurations(sections):
        name = f"{strategy} | {size} | {overlap}%"
        result, by_case = score(chunks, selection, sections)
        chunk_sets[name] = (chunks, by_case)
        runs.append({
            "name": name, "strategy": strategy, "size": size, "overlap_percent": overlap,
            "chunks": len(chunks),
            "chunks_mixing_clauses": sum(len({sid for _, sid in c}) > 1 for c in chunks),
            "by_k": result,
            "by_split": {s: score(chunks, [c for c in selection if c["split"] == s], sections)[0]
                         for s in SELECTION_SPLITS},
        })

    # Choice rule, applied to dev + holdout only: at each k, most answer hits, then higher MRR,
    # then fewer context words, then fewer mixed chunks. top_k is the smallest k within one
    # case of the best hit count reached at any k.
    def order(run, k):
        row = run["by_k"][str(k)]
        return (-row["answer_hit"], -row["answer_mrr"], row["avg_context_words"],
                run["chunks_mixing_clauses"] / run["chunks"], run["name"])

    leaders = {k: min(runs, key=lambda r: order(r, k)) for k in KS}
    best_hits = max(leaders[k]["by_k"][str(k)]["answer_hit"] for k in KS)
    chosen_k = next(k for k in KS if leaders[k]["by_k"][str(k)]["answer_hit"] >= best_hits - 1)
    chosen = leaders[chosen_k]
    baseline = runs[0]

    prod, prod_cases = production(policy, selection)
    prod_check, prod_check_cases = production(policy, check)
    chosen_check, chosen_check_cases = score(chunk_sets[chosen["name"]][0], check, sections)
    base_check, base_check_cases = score(chunk_sets[baseline["name"]][0], check, sections)

    report = {
        "inputs": {
            "golden_set_sha256": hashlib.sha256(golden.read_bytes()).hexdigest(),
            "policy_sha256": hashlib.sha256((ROOT / "data" / "policy.json").read_bytes()).hexdigest(),
            "retrieval_py_sha256": hashlib.sha256((ROOT / "app" / "retrieval.py").read_bytes()).hexdigest(),
            "clauses": len(sections), "answerable_selection": len(selection), "answerable_check": len(check),
        },
        "definitions": {
            "answer_hit": "More than half of the chunk's words come from an expected clause AND the chunk contains every required phrase.",
            "clause_hit": "More than half of the chunk's words come from an expected clause.",
            "mrr": "Mean of 1/rank of the first hit within the top k; 0 when there is none.",
            "avg_context_words": "Mean words in the top k chunks, repeated overlap words included.",
            "choice_rule": "dev + holdout only: most answer hits, then MRR, fewer words, less mixing; smallest k within one case of the best.",
        },
        "chosen": {"name": chosen["name"], "top_k": chosen_k},
        "leader_by_k": {str(k): {"name": leaders[k]["name"], **leaders[k]["by_k"][str(k)]} for k in KS},
        "baseline": {"name": baseline["name"], "current_top_k": CURRENT_K},
        "selection_comparison": {
            "chosen_vs_baseline_at_current_k": sign_test(
                chunk_sets[chosen["name"]][1], chunk_sets[baseline["name"]][1], chosen_k, CURRENT_K),
            "chosen_vs_baseline_same_k": sign_test(
                chunk_sets[chosen["name"]][1], chunk_sets[baseline["name"]][1], chosen_k, chosen_k),
            "chosen_vs_production_at_current_k": sign_test(
                chunk_sets[chosen["name"]][1], prod_cases, chosen_k, CURRENT_K),
        },
        "production_retriever": {"selection": prod, CHECK_SPLIT: prod_check,
                                 "selection_ranks": prod_cases, "holdout2_ranks": prod_check_cases},
        "independent_check_holdout2": {
            "chosen": chosen_check, "baseline": base_check,
            "chosen_vs_baseline_same_k": sign_test(chosen_check_cases, base_check_cases, chosen_k, chosen_k),
        },
        "runs": runs,
    }
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print("chosen", chosen["name"], "k", chosen_k, "| configurations", len(runs))
    def show(label, table):
        for k in KS:
            r = table[str(k)]
            print(f"{label:34} k={k} ans {r['answer_hit']}/{r['total']} mrr {r['answer_mrr']:.3f} "
                  f"clause {r['clause_hit']}/{r['total']} words {r.get('avg_context_words')} "
                  f"mixed {r.get('retrieved_mixed')}/{r.get('retrieved')}")
    for k in KS:
        print("leader", k, leaders[k]["name"], leaders[k]["by_k"][str(k)]["answer_hit"])
    show("chosen sel", chosen["by_k"])
    show("baseline sel", baseline["by_k"])
    show("production sel", prod)
    show("chosen h2", chosen_check)
    show("baseline h2", base_check)
    show("production h2", prod_check)
    for strategy in dict.fromkeys(r["strategy"] for r in runs):
        for k in (1, 3, 5):
            best = min((r for r in runs if r["strategy"] == strategy), key=lambda r: order(r, k))
            row = best["by_k"][str(k)]
            print(f"best {best['name']} k={k} ans {row['answer_hit']} mrr {row['answer_mrr']} clause {row['clause_hit']} "
                  f"words {row['avg_context_words']} mixchunks {best['chunks_mixing_clauses']}/{best['chunks']}")
    print("overlap effect (mean answer hit@3 over sized configs)")
    for o in OVERLAPS:
        for strategy in ("clause_window", "clause_window_heading", "fixed_window"):
            group = [r["by_k"]["3"] for r in runs if r["strategy"] == strategy and r["overlap_percent"] == o]
            print(strategy, o, round(sum(g["answer_hit"] for g in group) / len(group), 2),
                  round(sum(g["avg_context_words"] for g in group) / len(group), 1))
    print(json.dumps(report["selection_comparison"]))
    print(json.dumps(report["independent_check_holdout2"]["chosen_vs_baseline_same_k"]))
    for label, rows, k in (("prod sel", prod_cases, 5), ("prod h2", prod_check_cases, 5)):
        print(label, {c: r["answer"] for c, r in rows.items() if r["answer"] != 1})
    return 0


if __name__ == "__main__":
    sys.exit(main())
