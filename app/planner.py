"""Deterministic annual-leave notice planner (policy sections 3.3 to 3.5 and 10)."""
from __future__ import annotations

import math
from datetime import date, timedelta

MIN_DAYS = 0.5
MAX_DAYS = 60.0
CEO_THRESHOLD = 15


class InvalidRequest(ValueError):
    """The planner input is unusable. The message is safe to show to the user."""


def notice_band(days: float) -> tuple[int, str | None]:
    """Calendar days of notice for a request, and a note where the policy table has a gap."""
    if days < 1:
        return 7, "The policy table starts at 1 working day, so the 7-day band is applied."
    if days <= 2:
        return 7, None
    if days < 3:
        return 14, "The table has no band between 2 and 3 days, so the stricter 14-day band is applied."
    if days <= 9:
        return 14, None
    if days < 10:
        return 30, "The table has no band between 9 and 10 days, so the stricter 30-day band is applied."
    return 30, None


def parse_days(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise InvalidRequest("Enter the number of working days.")
    try:
        days = float(value)
    except (ValueError, OverflowError):
        raise InvalidRequest("Enter the number of working days.") from None
    if not math.isfinite(days) or days < MIN_DAYS or days > MAX_DAYS:
        raise InvalidRequest(f"Working days must be between {MIN_DAYS:g} and {MAX_DAYS:g}.")
    if (days * 2) != int(days * 2):
        raise InvalidRequest("Use whole or half days.")
    return days


def parse_start(value: object) -> date | None:
    if value in (None, ""):
        return None
    if not isinstance(value, str) or len(value) != 10:
        raise InvalidRequest("Use the date format YYYY-MM-DD.")
    try:
        start = date.fromisoformat(value)
    except ValueError:
        raise InvalidRequest("Use a real date in the format YYYY-MM-DD.") from None
    if not 2000 <= start.year <= 2100:
        raise InvalidRequest("Choose a start date between 2000 and 2100.")
    return start


def plan(days_value: object, start_value: object = None, today: date | None = None) -> dict:
    days = parse_days(days_value)
    start = parse_start(start_value)
    today = today or date.today()
    notice, gap_note = notice_band(days)

    checks = [{"text": "Your manager responds within 3 business days.", "ref": "§3.4"}]
    if days > CEO_THRESHOLD:
        checks.insert(0, {"text": "A block longer than 15 consecutive working days needs CEO approval.", "ref": "§3.3"})
    checks.append({"text": "In HR-published restricted weeks, Head-of-Department approval is also required.", "ref": "§3.5"})
    checks.append({"text": "Do not book non-refundable travel until the leave system shows approval.", "ref": "§3.4"})

    result = {
        "working_days": days,
        "notice_calendar_days": notice,
        "notice_ref": "§3.4",
        "policy_gap": gap_note,
        "latest_submission": None,
        "status": "no_date",
        "message": f"Submit at least {notice} calendar days before your leave starts.",
        "checks": checks,
    }
    if start is None:
        return result

    latest = start - timedelta(days=notice)
    result["latest_submission"] = latest.isoformat()
    if start <= today:
        result["status"] = "past_start"
        result["message"] = "The start date must be in the future."
        result["latest_submission"] = None
    elif latest < today:
        result["status"] = "late"
        result["message"] = (
            f"The {notice}-day notice window closed on {latest:%d %b %Y}. "
            "Speak to your line manager before making plans."
        )
    else:
        result["status"] = "on_time"
        result["message"] = f"Submit on or before {latest:%d %b %Y} to meet the {notice}-day notice period."
    if start.weekday() >= 5:
        checks.append({"text": "The start date falls on a weekend, which is not a working day.", "ref": "§2"})
    return result
