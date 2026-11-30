"""Read-only facts for the Knowledge and Quality views. Nothing here is invented or estimated."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .assistant import RETRIEVAL_METHOD, Assistant
from .config import DATA_DIR, ROOT

SOURCE_DIR = DATA_DIR / "source"
EVAL_DIR = ROOT / "eval"

AUTHORSHIP_NOTE = (
    "The evaluation questions were written by the project builder, so an independent tester "
    "should extend them. Scores come from the policy-text mode and say nothing about AI wording or the agent."
)

CAPABILITIES = (
    ("Retrieval", "Keyword ranking", "implemented", "BM25 over policy clauses with a small synonym map."),
    ("Retrieval", "Embeddings", "not_implemented", "No embedding model is used."),
    ("Retrieval", "Vector store", "not_implemented", "No vector store is used."),
    ("Retrieval", "Multi-part questions", "not_implemented", "A question with several parts is not split or handled as several questions."),
    ("Retrieval", "Languages", "partial", "English only. Questions in a non-Latin script get an English-only message; other languages are not detected."),
    ("Response", "Policy wording answers", "implemented", "Shows the cited clause text. The match to the knowledge base is checked, not whether it is the right clause."),
    ("Response", "AI wording", "partial", "Optional and off by default. Needs a configured key."),
    ("Response", "Refusal and clarification", "partial", "Rule-based. Some off-policy questions can still receive an answer."),
    ("Reliability", "Fallback to policy wording", "implemented", "Used when a model call fails, times out or fails a check."),
    ("Reliability", "Call limits and timeouts", "implemented", "Session cap on AI calls, a total deadline per call and a request rate limit."),
    ("Evidence", "Clause and page citations", "implemented", "Answers cite the clause reference and page."),
    ("Evidence", "AI reply checks", "partial", "Limited rule checks on citations, figures, links, references, negation and wording. They cannot verify meaning in general."),
    ("Evidence", "Offline evaluation", "partial", "Fixed question sets for policy-text mode. Some cases fail."),
    ("Evidence", "Human evaluation", "not_implemented", "No human evaluation has been carried out."),
    ("Agent", "Tool-using agent", "implemented", "Signed in, rules choose between policy search, leave records and the notice planner."),
    ("Agent", "AI agent loop", "partial", "Optional model tool calling with limits and rule checks. Tested against a stand-in model, not a live one."),
    ("Agent", "Leave records", "implemented", "Read-only queries on a temporary copy that holds only the signed-in employee's records."),
    ("Agent", "Conversation memory", "partial", "The last few turns of a session, sent to the model in AI mode only. Lost on restart."),
    ("Agent", "Changing records", "not_implemented", "Requests cannot be created, changed or approved."),
    ("Agent", "Authentication", "not_implemented", "The demo sign-in has no password, so anyone using the app can pick any employee."),
)


def knowledge(assistant: Assistant, source_dir: Path = SOURCE_DIR) -> dict:
    meta = assistant.policy.meta
    source = Path(source_dir) / meta["source_file"]
    try:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
    except OSError:
        integrity = "missing"
    else:
        integrity = "verified" if digest == meta["source_sha256"] else "mismatch"
    keys = (
        "title", "organisation", "document_id", "version", "effective_date",
        "classification", "source_file", "source_sha256",
    )
    document = {key: meta.get(key, "") for key in keys}
    document.update(
        page_count=int(meta["page_count"]),
        clause_count=len(assistant.policy.sections),
        integrity=integrity,
        indexed_at=assistant.indexed_at,  # when this running process built its index
        format="PDF",
        url="/source.pdf",
    )
    return {
        "documents": [document],
        "clauses": [dict(s.as_source(), group=s.group) for s in assistant.policy.sections],
        "retrieval": {"method": RETRIEVAL_METHOD, "embeddings": False, "vector_store": False, "status": "ready"},
        "ingestion": {
            "upload_supported": False,
            "formats": ["PDF"],
            "note": "One fixed PDF. The knowledge base is prepared offline; documents cannot be uploaded in the app.",
        },
    }


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def quality(eval_dir: Path = EVAL_DIR) -> dict:
    """Recorded evaluation files, as they are. A missing file gives empty values."""
    results = _read(Path(eval_dir) / "results.json") or {}
    first = _read(Path(eval_dir) / "results_first_run.json") or {}
    contrast = _read(Path(eval_dir) / "contrast.json") or []
    return {
        "evaluation": {"by_split": results.get("by_split", {}), "cases": results.get("cases", [])},
        "first_run": first.get("by_split", {}),
        "contrast": {"passed": sum(bool(r.get("passes")) for r in contrast), "total": len(contrast)},
        "capabilities": [
            {"area": area, "name": name, "status": status, "detail": detail}
            for area, name, status, detail in CAPABILITIES
        ],
        "human_evaluation": {"status": "none", "detail": "No human evaluation has been carried out. Automated checks are not human evaluation."},
        "authorship_note": AUTHORSHIP_NOTE,
    }
