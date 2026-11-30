"""The record of one signed-in question: stages, tool steps, token usage and the trace."""
from __future__ import annotations

import json
import time
import uuid
from datetime import date

from .agent_common import POLICY_TOOL
from .assistant import RETRIEVAL_METHOD, TRACE_HITS, Answer
from .database import Employee
from .tools import ToolContext, ToolResult

MAX_SHOWN_ARGUMENTS = 300
MAX_TRACE_HITS = 12


# ---- one signed-in question ---------------------------------------------------

class _Usage:
    """Adds up what the service reported. A cost is given only if every call reported one."""

    FIELDS = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cost")

    def __init__(self) -> None:
        self.calls = 0
        self.seen: dict[str, list] = {name: [] for name in self.FIELDS}

    def add(self, usage: dict | None) -> None:
        self.calls += 1
        for name in self.FIELDS:
            value = (usage or {}).get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.seen[name].append(value)

    def as_dict(self) -> dict | None:
        if not self.calls:
            return None
        total = {name: (sum(values) if values else None) for name, values in self.seen.items()}
        cost = total.pop("cost")
        complete = len(self.seen["cost"]) == self.calls
        return {"model_calls": self.calls, **total, "cost_usd": round(cost, 10) if complete else None}


class Run:
    """Everything recorded while one signed-in question is answered."""

    def __init__(self, agent: "Agent", text: str, employee_id: int, today: date, on_stage) -> None:
        self.agent, self.text, self.employee_id, self.today = agent, text, employee_id, today
        self.employee: Employee | None = None
        self.on_stage = on_stage
        self.started = time.monotonic()
        self._open: dict[str, float] = {}
        self.stages: list[dict] = []
        self.steps: list[dict] = []
        self.usage = _Usage()
        self.engine, self.intent, self.effort, self.model = "rules", "policy", None, None
        self.hits: dict[str, dict] = {}
        self.coverage = 0.0
        self.unknown: list[str] = []

    def emit(self, name: str, state: str, label: str | None = None) -> None:
        if self.on_stage:
            if label:
                self.on_stage(name, state, label)
            else:
                self.on_stage(name, state)

    def start(self, name: str, label: str | None = None) -> None:
        self._open[name] = time.monotonic()
        self.emit(name, "started", label)

    def end(self, name: str, status: str, detail: str, label: str | None = None) -> None:
        began = self._open.pop(name, None)
        ms = 0 if began is None else int((time.monotonic() - began) * 1000)
        self.stages.append({"name": name, "status": status, "ms": ms, "detail": detail})
        self.emit(name, status, label)

    def call(self, name: str, arguments: str | dict) -> ToolResult:
        """Run one tool through the registry and record the step."""
        tool = self.agent.registry.get(name)
        label = tool.label if tool else "Unknown tool"
        self.start("tool", label)
        result = self.agent.registry.call(name, arguments, ToolContext(self.employee, self.today))
        self.end("tool", "done" if result.ok else "failed", f"{label}: {result.summary}", label)
        shown = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
        self.steps.append({
            "tool": name[:60],
            "label": label,
            "arguments": " ".join(shown.split())[:MAX_SHOWN_ARGUMENTS],
            "ok": result.ok,
            "summary": result.summary,
            "sql": result.sql,
            "ms": result.ms,
        })
        if name == POLICY_TOOL and result.ok:
            self._record_search(arguments)
        return result

    def _record_search(self, arguments: str | dict) -> None:
        """Repeat the search the policy tool made, to show its scores in the trace."""
        try:
            values = json.loads(arguments) if isinstance(arguments, str) else arguments
            query = str(values["query"])[:500]
        except (ValueError, KeyError, TypeError, RecursionError):
            return
        result = self.agent.assistant.retriever.search(query, limit=TRACE_HITS)
        self.coverage = float(result.coverage)
        self.unknown = list(dict.fromkeys([*self.unknown, *result.unknown]))
        for hit in result.hits:
            known = self.hits.get(hit.section.id)
            if not known or hit.score > known["score"]:
                self.hits[hit.section.id] = {
                    "id": hit.section.id, "ref": hit.section.ref, "title": hit.section.title,
                    "pages": list(hit.section.pages), "score": hit.score, "used": False,
                }

    def agent_trace(self) -> dict:
        return {
            "engine": self.engine,
            "intent": self.intent,
            "employee": {
                "employee_id": self.employee_id,
                "full_name": self.employee.full_name if self.employee else "",
            },
            "effort": self.effort,
            "model": self.model,
            "steps": self.steps,
            "usage": self.usage.as_dict(),
        }

    def duration_ms(self) -> int:
        return int((time.monotonic() - self.started) * 1000)

    def finish(self, answer: Answer, decision: str, reason: str, checks: list[dict]) -> Answer:
        used = {s["id"] for s in answer.sources}
        ranked = sorted(self.hits.values(), key=lambda h: (h["id"] not in used, -h["score"]))[:MAX_TRACE_HITS]
        for hit in ranked:
            hit["used"] = hit["id"] in used
        retriever = self.agent.assistant.retriever
        answer.trace = {
            "request_id": uuid.uuid4().hex[:12],
            "duration_ms": self.duration_ms(),
            "stages": self.stages,
            "retrieval": {
                "method": RETRIEVAL_METHOD,
                "coverage": self.coverage,
                "min_coverage": float(retriever.MIN_COVERAGE),
                "min_score": float(retriever.MIN_SCORE),
                "unknown_words": self.unknown,
                "hits": sorted(ranked, key=lambda h: -h["score"]),
            },
            "gate": {"decision": decision, "reason": reason},
            "checks": checks,
            "agent": self.agent_trace(),
        }
        answer.document = self.agent.assistant.document()
        return answer
