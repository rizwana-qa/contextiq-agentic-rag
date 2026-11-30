"""Compare embedding retrieval with the app's keyword search on the golden set.

Usage: python tools/experiment_embeddings.py

This experiment costs money. It sends the policy chunks and the test questions to
OpenRouter's embeddings endpoint with the OPENROUTER_API_KEY from .env. It shows the
size and estimated cost first, and sends nothing unless you answer y.

Writes eval/embedding_results.json (scores only: no text, no vectors, no key).
The app itself does not use embeddings.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import evaluate  # noqa: E402
import experiment_chunking as chunking  # noqa: E402
from app.config import ConfigError, Settings, load_settings  # noqa: E402
from app.knowledge import load_policy  # noqa: E402
from app.llm import HTTP_REASONS, LLMError, OpenRouterClient  # noqa: E402
from app.retrieval import Retriever  # noqa: E402

MODEL = "openai/text-embedding-3-small"
PRICE_PER_MILLION = 0.02  # USD per million input tokens, as listed on openrouter.ai on 30 Nov 2026
BATCH = 64
MAX_REQUESTS = 10  # a hard stop if the inputs ever grow far beyond today's size
TIMEOUT_SECONDS = 60
MAX_BYTES = 8_000_000  # 64 vectors of 1,536 numbers is roughly 2 to 3 MB
CONFIGS = {  # name in experiment_chunking.configurations -> label printed here
    "clause | whole clause | 0%": "embeddings: whole clause",
    "clause_window | 60 words | 30%": "embeddings: 60 words, 30% overlap",
    "fixed_window | 80 words | 20%": "embeddings: fixed 80 words, 20% overlap",
}
CLAUSE = "clause | whole clause | 0%"
KEYWORD = "keyword search (app today)"
HYBRID = "keyword + embeddings: whole clause"
RRF_K = 60  # the usual constant for reciprocal rank fusion; not tuned here
KS = (1, 3, 5)
OUT = ROOT / "eval" / "embedding_results.json"
GROUPS = {"tuned": chunking.SELECTION_SPLITS, "unseen": (chunking.CHECK_SPLIT,)}
BAD_FORMAT = "the response was not in the expected format"


def unit(vector) -> list[float]:
    if not isinstance(vector, list) or not vector:
        raise ValueError("empty vector")
    if not all(type(x) in (int, float) and math.isfinite(x) for x in vector):
        raise ValueError("vector holds something that is not a number")
    norm = math.sqrt(sum(x * x for x in vector))
    if not norm > 0:
        raise ValueError("zero vector")
    return [x / norm for x in vector]


def embed_batch(client: OpenRouterClient, settings: Settings, texts: list[str]) -> tuple[list, dict]:
    """One request. Returns unit vectors in input order, plus the usage the service reported."""
    request = urllib.request.Request(
        f"{settings.base_url}/embeddings",
        data=json.dumps({"model": MODEL, "input": texts, "encoding_format": "float"}).encode("utf-8"),
        headers={"Authorization": f"Bearer {settings.api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    # The app's transport: refuses redirects, bounds time and size, and never echoes the key.
    raw = client._fetch_within_deadline(request, TIMEOUT_SECONDS, MAX_BYTES)
    if len(raw) > MAX_BYTES:
        raise LLMError("the response was too large")
    try:
        body = json.loads(raw.decode("utf-8"))
        if "error" in body:
            code = body["error"].get("code")
            raise LLMError(HTTP_REASONS.get(code, "the service reported an error"))
        rows = sorted(body["data"], key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(texts))):
            raise ValueError("wrong number of vectors")
        vectors = [unit(row["embedding"]) for row in rows]
    except LLMError:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        raise LLMError(BAD_FORMAT) from None
    usage = body.get("usage")
    return vectors, usage if isinstance(usage, dict) else {}


def similarity_ranking(question: list[float], chunks: list[list[float]]) -> list[tuple[int, float]]:
    """(chunk index, cosine similarity), best first. All vectors are already unit length."""
    scored = [(i, sum(a * b for a, b in zip(question, vector))) for i, vector in enumerate(chunks)]
    return sorted(scored, key=lambda pair: (-pair[1], pair[0]))


def fuse(*rankings: list[int]) -> list[int]:
    """Reciprocal rank fusion. Ties go to the item ranked higher in the last ranking."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            score[item] = score.get(item, 0.0) + 1 / (RRF_K + rank)
    last = {item: rank for rank, item in enumerate(rankings[-1])}
    return sorted(score, key=lambda item: (-score[item], last.get(item, len(last)), item))


def tally(ranks: list) -> dict:
    out = {"questions": len(ranks)}
    for k in KS:
        out[f"top{k}"] = sum(r is not None and r <= k for r in ranks)
    out["mrr_at_5"] = round(sum(1 / r for r in ranks if r) / len(ranks), 4) if ranks else 0.0
    return out


def choose_threshold(rows: list[tuple[float, bool]]) -> float:
    """rows are (best similarity, should be answered). Most correct decisions; ties refuse more."""
    values = sorted({value for value, _ in rows})
    candidates = [values[0] - 0.001, values[-1] + 0.001]
    candidates += [(a + b) / 2 for a, b in zip(values, values[1:])]

    def correct(threshold: float) -> int:
        return sum((value >= threshold) == wanted for value, wanted in rows)

    return max(candidates, key=lambda t: (correct(t), t))


def gate_counts(decisions: list[tuple[bool, bool]]) -> dict:
    """decisions are (answered, should be answered)."""
    return {
        "wrong_answers": sum(answered and not wanted for answered, wanted in decisions),
        "should_refuse": sum(not wanted for _, wanted in decisions),
        "missed_answers": sum(wanted and not answered for answered, wanted in decisions),
        "answerable": sum(wanted for _, wanted in decisions),
    }


def analyse(sections, retriever, chunk_sets: dict, cases: list, vector_of) -> dict:
    ranks: dict[str, dict] = {name: {} for name in (KEYWORD, *CONFIGS.values(), HYBRID)}
    best: dict[str, float] = {}
    position = {s.id: i for i, s in enumerate(sections)}
    for case in cases:
        question = vector_of(case["q"])
        ordered = {name: similarity_ranking(question, [vector_of(t) for t in texts])
                   for name, (_, texts) in chunk_sets.items()}
        best[case["id"]] = ordered[CLAUSE][0][1]
        if case["expect"] != "answered":
            continue
        relevant = chunking.relevant_sections(case, sections)

        def first(chunks, indexes):
            return chunking.first_rank(
                [chunking.is_hit(chunks[i], case, relevant, True) for i in indexes[: max(KS)]])

        clause_chunks = chunk_sets[CLAUSE][0]  # one chunk per section, in section order
        keyword = [position[h.section.id] for h in retriever.search(case["q"], limit=len(sections)).hits]
        ranks[KEYWORD][case["id"]] = first(clause_chunks, keyword)
        for name, label in CONFIGS.items():
            ranks[label][case["id"]] = first(chunk_sets[name][0], [i for i, _ in ordered[name]])
        ranks[HYBRID][case["id"]] = first(clause_chunks, fuse(keyword, [i for i, _ in ordered[CLAUSE]]))

    def in_group(group: str, case) -> bool:
        return case["split"] in GROUPS[group]

    methods = {
        label: {
            **{group: tally([by_case[c["id"]] for c in cases
                             if c["expect"] == "answered" and in_group(group, c)]) for group in GROUPS},
            "first_hit_rank": by_case,
        }
        for label, by_case in ranks.items()
    }

    threshold = choose_threshold(
        [(best[c["id"]], c["expect"] == "answered") for c in cases if in_group("tuned", c)])
    app_status = {row["id"]: row["status"] for row in evaluate.evaluate("all")["cases"]}
    refusal = {
        "threshold": round(threshold, 4),
        "chosen_on": "tuned questions only",
        "app_today": {g: gate_counts([(app_status[c["id"]] == "answered", c["expect"] == "answered")
                                      for c in cases if in_group(g, c)]) for g in GROUPS},
        "similarity_threshold": {g: gate_counts([(best[c["id"]] >= threshold, c["expect"] == "answered")
                                                 for c in cases if in_group(g, c)]) for g in GROUPS},
        "best_similarity": {c["id"]: round(best[c["id"]], 4) for c in cases},
    }
    return {"methods": methods, "refusal": refusal}


def show(report: dict) -> None:
    methods = report["methods"]
    sizes = {g: next(iter(methods.values()))[g]["questions"] for g in GROUPS}
    print("\nRight clause and wording found, by how many results are kept")
    print(f"{'':42}{'tuned (' + str(sizes['tuned']) + ')':18}{'unseen (' + str(sizes['unseen']) + ')'}")
    heading = "".join(f"top{k:<3}" for k in KS)
    print(f"{'method':42}{heading}{heading}")
    for label, data in methods.items():
        cells = "".join(f"{data[g][f'top{k}']:<6}" for g in GROUPS for k in KS)
        print(f"{label:42}{cells}")
    refusal = report["refusal"]
    print("\nAnswer or refuse, unseen questions")
    for label, key in (("app today", "app_today"),
                       (f"similarity threshold {refusal['threshold']:.3f}", "similarity_threshold")):
        r = refusal[key]["unseen"]
        print(f"{label:32}wrong answers {r['wrong_answers']} of {r['should_refuse']}, "
              f"missed answers {r['missed_answers']} of {r['answerable']}")
    print("\nThe sets are small: a difference of one or two questions is not evidence.")


def main(settings: Settings | None = None, ask=input, out: Path = OUT) -> int:
    try:
        settings = load_settings() if settings is None else settings
    except ConfigError as error:
        print(f"Settings problem: {error} Nothing was sent.")
        return 1
    if not settings.api_key:
        print("No OpenRouter key found. Add OPENROUTER_API_KEY to the .env file. Nothing was sent.")
        return 1
    if settings.max_ai_calls <= 0:
        print("MAX_AI_CALLS is 0, so AI calls are switched off. Nothing was sent.")
        return 1
    host = urlsplit(settings.base_url).hostname
    if host == "openrouter.ai" and not settings.api_key.startswith("sk-or-"):
        print("The configured key is not an OpenRouter key (those start with sk-or-). Nothing was sent.")
        return 1

    policy = load_policy()
    sections = policy.sections
    cases = [c for c in json.loads(evaluate.GOLDEN.read_text(encoding="utf-8"))["cases"]
             if c["expect"] in ("answered", "not_found")]
    chunk_sets = {}
    for strategy, size, overlap, chunks in chunking.configurations(sections):
        name = f"{strategy} | {size} | {overlap}%"
        if name in CONFIGS:
            chunk_sets[name] = (chunks, [" ".join(word for word, _ in chunk) for chunk in chunks])
    if set(chunk_sets) != set(CONFIGS):
        print("A chunk setting named in this script no longer exists. Nothing was sent.")
        return 1

    chunk_texts = [text for _, texts in chunk_sets.values() for text in texts]
    texts = list(dict.fromkeys(chunk_texts + [c["q"] for c in cases]))  # identical text is sent once
    batches = [texts[i:i + BATCH] for i in range(0, len(texts), BATCH)]
    tokens = sum(len(t) for t in texts) // 4  # rough: about four characters per token
    if len(batches) > MAX_REQUESTS:
        print(f"{len(batches)} requests is above the limit of {MAX_REQUESTS}. Nothing was sent.")
        return 1

    print("Embedding retrieval test")
    print(f"  model     {MODEL}")
    print(f"  endpoint  {settings.base_url}/embeddings")
    print(f"  sends     {len(texts)} texts (policy chunks and {len(cases)} test questions), "
          f"about {tokens:,} tokens, in {len(batches)} requests")
    print(f"  estimate  about ${tokens * PRICE_PER_MILLION / 1_000_000:.4f} "
          f"at ${PRICE_PER_MILLION} per million tokens")
    try:
        reply = ask("Send this text and spend that credit? [y/N] ")
    except (EOFError, KeyboardInterrupt):
        reply = ""
    if reply.strip().lower() not in ("y", "yes"):
        print("Nothing was sent.")
        return 0

    client = OpenRouterClient(settings)
    vectors: dict[str, list[float]] = {}
    used_tokens, costs = 0, []
    for number, batch in enumerate(batches, start=1):
        print(f"  request {number} of {len(batches)} ...", flush=True)
        try:
            result, usage = embed_batch(client, settings, batch)
        except LLMError as error:
            print(f"Stopped at request {number}: {error}. "
                  f"Tokens reported for earlier requests: {used_tokens:,}. No results were saved.")
            return 1
        vectors.update(zip(batch, result))
        if type(usage.get("prompt_tokens")) is int:
            used_tokens += usage["prompt_tokens"]
        if type(usage.get("cost")) in (int, float):
            costs.append(usage["cost"])
    dimensions = {len(v) for v in vectors.values()}
    if len(dimensions) != 1:
        print(f"Stopped: {BAD_FORMAT} (vector sizes differ). No results were saved.")
        return 1

    report = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {
            "model": MODEL,
            "dimensions": dimensions.pop(),
            "golden_set_sha256": hashlib.sha256(evaluate.GOLDEN.read_bytes()).hexdigest(),
            "policy_sha256": hashlib.sha256((ROOT / "data" / "policy.json").read_bytes()).hexdigest(),
            "retrieval_py_sha256": hashlib.sha256((ROOT / "app" / "retrieval.py").read_bytes()).hexdigest(),
            "texts": len(texts),
        },
        "usage": {
            "requests": len(batches),
            "prompt_tokens": used_tokens,
            "cost_reported": round(sum(costs), 8) if len(costs) == len(batches) else None,
        },
        "definitions": {
            "hit": "More than half of the chunk's words come from an expected clause AND the chunk "
                   "contains every required phrase.",
            "tuned": "dev + holdout: questions the keyword search was tuned or checked against.",
            "unseen": "holdout2: the latest set, not used to choose anything here.",
            "hybrid": f"Reciprocal rank fusion (k={RRF_K}) of keyword and embedding ranks.",
        },
        **analyse(sections, Retriever(policy), chunk_sets, cases, vectors.__getitem__),
    }
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    show(report)
    cost = report["usage"]["cost_reported"]
    print(f"\nTokens used: {used_tokens:,}. Cost reported by OpenRouter: "
          f"{'not reported' if cost is None else f'{cost:.6f} credits'}.")
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
