"""Months, weeks and date ranges: reading them, counting working days and answering about them.

A working day is taken as Monday to Friday (policy section 2). Public holidays are not in
the records, so a count made from dates can be higher than the true figure.
"""
from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from typing import Sequence

MONTHS = ("january february march april may june july august september october november december").split()
_FULL_MONTH = "(?:" + "|".join(MONTHS) + ")"
_ANY_MONTH = "(?:" + "|".join(MONTHS) + "|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)"
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


# ---- formatting ---------------------------------------------------------------

def days_text(value: float) -> str:
    return f"{value:g}"


def plural(value: float, noun: str = "working day") -> str:
    return f"{days_text(value)} {noun}{'' if value == 1 else 's'}"


def date_text(value: object) -> str:
    try:
        parsed = value if isinstance(value, date) else date.fromisoformat(str(value))
    except ValueError:
        return str(value)
    return f"{parsed.day} {parsed:%B %Y}"


def span_text(start: object, end: object) -> str:
    first, last = date_text(start), date_text(end)
    return first if first == last else f"{first} to {last}"


def request_line(row: dict, today: date) -> str:
    dates = span_text(row["start_date"], row["end_date"])
    line = f"• {row['leave_type']}: {dates}, {plural(row['working_days'])}, {row['status']}"
    if row["status"] == "Pending" and str(row["start_date"]) < today.isoformat():
        line += " (start date has passed)"
    return line


# ---- counting working days ----------------------------------------------------

def weekdays_between(start: date, end: date) -> int:
    """Monday to Friday dates from start to end, both included."""
    return sum((start + timedelta(n)).weekday() < 5 for n in range((end - start).days + 1))


def block_end(start: date, days: float) -> date:
    """The last date of a block of working days, if there is no public holiday in it."""
    current, counted = start, 0
    while True:
        counted += current.weekday() < 5
        if counted >= days:
            return current
        current += timedelta(1)


def next_working_day(day: date) -> date:
    while day.weekday() >= 5:
        day += timedelta(1)
    return day


def overlapping(rows: Sequence[dict], start: date, end: date) -> list[dict]:
    first, last = start.isoformat(), end.isoformat()
    return [r for r in rows if str(r["start_date"]) <= last and str(r["end_date"]) >= first]


# ---- relative start dates -------------------------------------------------------

def relative_start(question: str, today: date) -> tuple[date, str] | None:
    """A start such as "tomorrow" or "next week" as (date, the words used)."""
    text = question.lower()
    monday = today - timedelta(today.weekday())
    if re.search(r"\bweek\s+after\s+next\b", text):
        return monday + timedelta(14), "the week after next"
    if re.search(r"\bday\s+after\s+tomorrow\b", text):
        return today + timedelta(2), "the day after tomorrow"
    if re.search(r"\btomorrow\b", text):
        return today + timedelta(1), "tomorrow"
    found = re.search(r"\b(?:(next|this(?:\s+coming)?|coming)\s+)?(" + "|".join(_WEEKDAYS) + r")\b", text)
    if found:
        ahead = (_WEEKDAYS.index(found.group(2)) - today.weekday()) % 7 or 7
        words = f"{found.group(1) or ''} {found.group(2).capitalize()}".strip()
        extra = 7 if re.search(r"\bnext\s+week\b", text) and today + timedelta(ahead) < monday + timedelta(7) else 0
        return today + timedelta(ahead + extra), words
    if re.search(r"\bnext\s+week\b", text):
        return monday + timedelta(7), "next week"
    if re.search(r"\bthis\s+week\b", text):
        return today, "this week"
    if re.search(r"\b(?:from|starting|start|off|leave|days?)\s+(?:from\s+)?today\b|\btoday\s+off\b", text):
        return today, "today"
    return None


# ---- the period a record question is about --------------------------------------

_UNCLEAR = re.compile(
    r"\b(?:since|before|after|until|till|quarter|q[1-4]|half\s+of|summer|winter|spring|autumn|ramadan|eid|christmas|new\s+year|"
    r"past\s+(?:week|month|year)|(?:last|past|next)\s+(?:\d+|few|couple|two|three|four|five|six)(?:\s+of)?\s+(?:days|weeks|months))\b",
    re.I,
)
_MONTH_USE = re.compile(
    r"\b(?:(?P<before>in|on|for|from|during|this|next|last|of|my|and|to|between)\s+(?P<month>" + _ANY_MONTH + r")\b|"
    r"(?P<noun_month>" + _FULL_MONTH + r")(?:'s)?\s+(?=(?:annual\s+|sick\s+)?(?:leave|requests?|holidays?|booking|vacation)\b))"
    r"(?:\s+(?P<year>20\d\d)\b)?",
    re.I,
)


def _month_span(year: int, month: int) -> tuple[date, date, str]:
    last = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last), f"in {MONTHS[month - 1].capitalize()} {year}"


def read_period(text: str, today: date, written: Sequence[dict] = ()) -> dict | None:
    """The period named in a record question: {start, end, label}, {unclear} or None.

    written is the output of find_dates for the same text.
    """
    lower = text.lower()
    span = None
    monday = today - timedelta(today.weekday())
    if written:
        try:
            values = [date(y or today.year, m, d) for item in written for y, m, d in item["dates"]]
        except ValueError:
            return {"unclear": True}
        first, last = min(values), max(values)
        label = f"on {date_text(first)}" if first == last else f"from {span_text(first, last)}"
        span = (first, last, label)
    else:
        found = list(_MONTH_USE.finditer(text))
        names = [(m.group("month") or m.group("noun_month")).lower() for m in found]
        months = {next(n for n in MONTHS if n.startswith(name[:3])) for name in names}
        if len(months) > 1:
            return {"unclear": True}
        if found:
            match = found[0]
            month = MONTHS.index(months.pop()) + 1
            before = (match.group("before") or "").lower()
            if match.group("year"):
                year = int(match.group("year"))
            elif before == "next":
                year = today.year + (month <= today.month)
            elif before == "last":
                year = today.year - (month >= today.month)
            else:
                ahead = re.search(r"\b(?:booked|coming|upcoming|am\s+i)\b", lower)
                year = today.year + bool(ahead and month < today.month)
            span = _month_span(year, month)
    if span is None:
        shift = re.search(r"\b(last|this|next)\s+(week|month|year)\b", lower)
        if shift:
            step = {"last": -1, "this": 0, "next": 1}[shift.group(1)]
            unit = shift.group(2)
            if unit == "week":
                first = monday + timedelta(7 * step)
                span = (first, first + timedelta(6), f"in the week {span_text(first, first + timedelta(6))}")
            elif unit == "month":
                total = today.year * 12 + today.month - 1 + step
                span = _month_span(total // 12, total % 12 + 1)
            else:
                year = today.year + step
                span = (date(year, 1, 1), date(year, 12, 31), f"in {year}")
        else:
            for word, step in (("yesterday", -1), ("today", 0), ("tomorrow", 1)):
                if re.search(rf"\b{word}\b", lower):
                    day = today + timedelta(step)
                    span = (day, day, f"on {date_text(day)}")
                    break
    if _UNCLEAR.search(lower):
        return {"unclear": True}
    if span is None:
        return None
    return {"start": span[0], "end": span[1], "label": span[2]}


# ---- answering about a period -----------------------------------------------------

_STATUS_WORDS = {"approv": "Approved", "accept": "Approved", "reject": "Rejected", "declin": "Rejected", "pending": "Pending"}
_STATUS_QUESTION = re.compile(
    r"(?:^\W*(?:(?:so|and|hi|hello)\W+)?(?:is|was|are|were|has|have|did)\b|\b(?:tell\s+me|check|confirm|know)\s+(?:if|whether)\b)"
    r"[^.?!]*?\bmy\b[^.?!]*?"
    r"\b(approved?|accepted|rejected|declined|pending)\b(?!\s+(?:(?:annual|sick)\s+)?(?:leave|requests?|holidays?|days)\b)",
    re.I,
)


def status_asked(text: str) -> str | None:
    """The status a yes or no question asks about, as in "Was my request approved?"."""
    found = _STATUS_QUESTION.search(text)
    if not found:
        return None
    word = found.group(1).lower()
    return next(status for stem, status in _STATUS_WORDS.items() if word.startswith(stem))


def status_lead(rows: Sequence[dict], asked: str) -> str:
    """A direct yes or no about the requests found."""
    matching = [r for r in rows if r["status"] == asked]
    if len(rows) == 1:
        row = rows[0]
        opening = "Yes" if matching else "No"
        return (
            f"{opening}, it is {row['status'].lower()}: {row['leave_type']} leave, "
            f"{span_text(row['start_date'], row['end_date'])}, {plural(row['working_days'])}."
        )
    if len(matching) == len(rows):
        return f"Yes, all {len(rows)} matching requests are {asked.lower()}."
    counts = ", ".join(
        f"{sum(r['status'] == s for r in rows)} {s.lower()}" for s in ("Approved", "Pending", "Rejected")
        if any(r["status"] == s for r in rows)
    )
    return f"{'Not all of them' if matching else 'No'}: of the {len(rows)} matching requests, {counts}."


def _approved_total(rows: Sequence[dict], start: date, end: date) -> tuple[str, list[str]]:
    """Approved working days inside the period, by leave type, with notes on split requests."""
    totals: dict[str, float] = {}
    notes: list[str] = []
    unsplit = False
    for row in rows:
        first, last = date.fromisoformat(str(row["start_date"])), date.fromisoformat(str(row["end_date"]))
        inside = row["working_days"]
        if first < start or last > end:
            if weekdays_between(first, last) != row["working_days"]:
                unsplit = True
                notes.append(
                    f"I cannot split the request {span_text(first, last)} ({plural(row['working_days'])}) reliably: "
                    "its working days do not match its Monday to Friday dates."
                )
                continue
            inside = weekdays_between(max(first, start), min(last, end))
            notes.append(
                f"The request {span_text(first, last)} ({plural(row['working_days'])} in all) crosses the edge of "
                f"this period. I count only its Monday to Friday dates inside it: {days_text(inside)}."
            )
        totals[row["leave_type"]] = totals.get(row["leave_type"], 0) + inside
    total = sum(totals.values())
    text = plural(total)
    if totals:
        text += " (" + ", ".join(f"{kind} {days_text(value)}" for kind, value in sorted(totals.items())) + ")"
    if unsplit:
        text = f"at least {text}; no exact total, see below"
    return text, notes


def period_lines(
    rows: Sequence[dict], period: dict, text: str, today: date, kind: str | None, leave_year: int
) -> list[str]:
    """An answer about one period: yes or no first, then the requests that fall in it."""
    start, end, label = period["start"], period["end"], period["label"]
    lower = text.lower()
    hits = [r for r in overlapping(rows, start, end) if kind is None or r["leave_type"] == kind]
    noun = f"{kind.lower()} leave" if kind else "leave"
    outside = end.year < leave_year or start.year > leave_year
    caveat = [
        f"The leave records are for the {leave_year} leave year, so this does not show whether leave exists "
        "outside it."
    ] if outside else []
    asked = status_asked(text)
    if not hits:
        opening = "I find" if outside or asked else "No. I find" if re.match(r"\W*(?:do|did|have|am|is|was|are)\b", lower) else "I find"
        if not outside and re.match(r"\W*how\s+(?:many|much)\b", lower):
            opening = "0 approved working days: I find"
        return [f"{opening} no {noun} requests {label} in your records.", *caveat]
    approved = [r for r in hits if r["status"] == "Approved"]
    pending = [r for r in hits if r["status"] == "Pending"]
    total, notes = _approved_total(approved, start, end)
    yes_no = bool(re.match(r"\W*(?:so\W+)?(?:do|did|have|am|is|was|are|has)\b", lower))
    taking = bool(re.search(r"\b(?:take|taken|took|use|used|had)\b", lower))
    summary = f"Approved {noun} dated {label}: {total}."
    if asked:
        lead = status_lead(hits, asked)
    elif not yes_no:
        lead = summary
    elif approved and taking and all(str(r["start_date"]) > today.isoformat() for r in approved):
        lead = f"Not yet: the approved leave {label} has not started. {summary}"
    elif approved:
        lead = f"Yes. {summary}"
    elif pending:
        lead = f"Nothing is approved {label}. There is a pending request, which is not confirmed."
    else:
        lead = f"No. There is no approved or pending {noun} {label}; the request in that period was rejected."
    lines = [lead, *notes, f"Requests with dates {label} ({len(hits)}):", *(request_line(r, today) for r in hits)]
    if any(str(r["end_date"]) > today.isoformat() for r in approved):
        lines.append(f"Some of the approved leave is dated after today, {date_text(today)}, so it is not yet taken.")
    if len(approved) != len(hits):
        lines.append("Pending and rejected requests are not counted as approved days.")
    if notes or any(str(r["start_date"]) < start.isoformat() or str(r["end_date"]) > end.isoformat() for r in hits):
        lines.append("Public holidays are not in the records.")
    return lines + caveat
