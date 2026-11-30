"""Tool names, shared messages and text helpers for the leave agent."""
from __future__ import annotations

import re
from typing import Iterable

POLICY_TOOL = "search_leave_policy"
SQL_TOOL = "query_leave_database"
PLANNER_TOOL = "notice_planner"

RECORDS_UNAVAILABLE = (
    "Your leave records could not be read, so I cannot answer this from them. "
    "Please try again or contact People & Culture."
)


def straight(text: str) -> str:
    """Curly apostrophes made straight, so one pattern covers both."""
    return text.replace("\u2019", "'").replace("\u2018", "'")


def compile_all(*patterns: str) -> tuple[re.Pattern, ...]:
    return tuple(re.compile(p, re.I) for p in patterns)


def matches_any(patterns: Iterable[re.Pattern], text: str) -> bool:
    return any(p.search(text) for p in patterns)
