"""The rules engine: fixed answer templates built from tool results. No model is used."""
from __future__ import annotations

import re
from datetime import date, timedelta

from .agent_common import PLANNER_TOOL, POLICY_TOOL, RECORDS_UNAVAILABLE, SQL_TOOL
from .agent_periods import (
    MONTHS, block_end, date_text, days_text as _days, next_working_day, overlapping, period_lines, plural as _plural,
    read_period, request_line, span_text, status_asked, status_lead, weekdays_between,
)
from .agent_questions import PENDING_COUNTS, find_dates, leave_request
from .agent_run import Run
from .assistant import Answer, cite
from .database import DatabaseError
from .knowledge import Section
from .tools import ToolResult

# ---- the rules engine ---------------------------------------------------------

REQUESTS_QUERY = (
    "SELECT request_id, leave_type, start_date, end_date, working_days, status, submitted_on, "
    "approved_by_name FROM leave_requests ORDER BY start_date, request_id"
)
BALANCE_QUERY = (
    "SELECT annual_entitlement, annual_used, annual_remaining, annual_pending, sick_days_taken FROM leave_balances"
)
EMPLOYEE_QUERY = (
    "SELECT full_name, email, department, job_title, manager_name, employment_type, location, hire_date, "
    "annual_entitlement FROM employees"
)
CLAUSE_QUERIES = {
    "§2": "definitions working day Monday to Friday excluding UAE public holidays calendar day",
    "§10": "how to request leave workflow line manager reviews and approves or declines with a reason",
    "§3.1": "annual leave entitlement full-time employees working days of paid annual leave per leave year",
    "§3.3": "annual leave booking limits maximum single block consecutive working days CEO approval",
    "§3.4": "notice periods for annual leave requests calendar days notice",
    "§4.1": "carry over maximum unused annual leave days into the next leave year",
    "§4.2": "expiry of carried over days must be used by 31 March",
    "§5.1": "sick leave entitlement fully paid sick leave available after probation",
    "§5.4": "extended illness additional sick leave half pay unpaid",
}


class _Missing(Exception):
    """A record needed for the answer could not be read."""


class Rules:
    """Plain template answers built from tool results, with the arithmetic shown."""

    def __init__(self, run: Run) -> None:
        self.run = run
        self.year = run.agent.database.leave_year
        self.used: dict[str, Section] = {}
        self.codes: set[str] = set()
        self.ask_for = ""
        self._clauses: dict[str, Section] = {}
        self._balance: dict | None = None

    # -- tool access ---------------------------------------------------------
    def rows(self, sql: str) -> tuple[list[dict], bool]:
        result = self.run.call(SQL_TOOL, {"sql": sql})
        if not result.ok:
            raise _Missing
        columns = result.content.get("columns", [])
        return [dict(zip(columns, row)) for row in result.content.get("rows", [])], bool(result.content.get("truncated"))

    def balance(self) -> dict:
        if self._balance is None:
            rows, _ = self.rows(BALANCE_QUERY)
            if not rows:
                raise _Missing
            self._balance = rows[0]
        return self._balance

    def clause(self, ref: str) -> Section | None:
        """A clause as returned by the policy tool, or None if the search did not return it."""
        if ref not in self._clauses:
            result = self.run.call(POLICY_TOOL, {"query": CLAUSE_QUERIES[ref]})
            for source in result.sources if result.ok else []:
                self._clauses.setdefault(source["ref"], self.run.agent.assistant.policy.get(source["id"]))
        return self._clauses.get(ref)

    def figure(self, ref: str, pattern: str) -> str | None:
        """A figure read from the clause text. None means it is unavailable; it is never assumed."""
        section = self.clause(ref)
        found = re.search(pattern, section.text) if section else None
        if not found:
            return None
        self.used[section.id] = section
        return found.group(1)

    # -- templates -------------------------------------------------------------
    def _remaining_line(self, data: dict) -> str:
        entitlement, used, remaining = data["annual_entitlement"], data["annual_used"], data["annual_remaining"]
        if entitlement - used == remaining:
            return f"{_days(entitlement)} - {_days(used)} = {_days(remaining)}"
        return _days(remaining)

    def balance_answer(self) -> list[str]:
        data = self.balance()
        self.codes.update(("pending_past_start", "entitlement_differs"))
        lines = []
        if PENDING_COUNTS.search(self.run.text):
            lines.append(
                "No. Pending days are not deducted from your remaining balance until they are approved."
            )
        if re.search(r"\b(?:can|could)\s+i\s+still\s+(?:book|take|request)\b", self.run.text, re.I):
            pending, left = data["annual_pending"], data["annual_remaining"]
            if pending > 0:
                lines.append(
                    f"Counting pending days as spoken for: {_days(left)} - {_days(pending)} = "
                    f"{_days(left - pending)} working days. Without them, {_days(left)} remain."
                )
            else:
                lines.append(f"You have {_days(left)} working days remaining and nothing pending.")
        lines += [
            f"Your annual leave for {self.year}, in working days:",
            f"• Entitlement: {_days(data['annual_entitlement'])}",
            f"• Used (approved): {_days(data['annual_used'])}",
            f"• Remaining: {self._remaining_line(data)}",
            f"• Pending: {_days(data['annual_pending'])} (not yet approved, so not deducted)",
        ]
        asked = {int(y) for y in re.findall(r"\b20\d\d\b", self.run.text)}
        if asked - {self.year} or re.search(r"\b(?:last|next)\s+year\b", self.run.text, re.I):
            lines.append(f"The records give a balance for {self.year} only.")
        if re.search(r"\b(?:" + "|".join(m for m in MONTHS if m != "may") + r")\b", self.run.text, re.I):
            lines.append("This is the balance as recorded now. I cannot work it out as at a particular month.")
        return lines

    def profile_answer(self) -> list[str]:
        rows, _ = self.rows(EMPLOYEE_QUERY)
        if not rows:
            raise _Missing
        row = rows[0]
        email = [f"• Email: {row.get('email') or 'none recorded'}"] if re.search(r"\be-?mail\b", self.run.text, re.I) else []
        return [
            "From your employee record:",
            *email,
            f"• Manager: {row.get('manager_name') or 'none recorded'}",
            f"• Department: {row.get('department')}",
            f"• Job title: {row.get('job_title')}",
            f"• Hire date: {date_text(row.get('hire_date'))}",
            f"• Employment type: {row.get('employment_type')}, {row.get('location')}",
        ]

    def approver_answer(self) -> list[str]:
        rows, _ = self.rows(EMPLOYEE_QUERY)
        if not rows:
            raise _Missing
        manager = rows[0].get("manager_name")
        lines = [f"Your line manager on record: {manager or 'none recorded'}."]
        if self.figure("§10", r"(Line manager reviews and approves)"):
            lines.append("Section 10 says the line manager reviews and approves or declines a request (§10).")
        requests, _ = self.rows(REQUESTS_QUERY)
        names = sorted({str(r["approved_by_name"]) for r in requests if r.get("approved_by_name")})
        if names:
            lines.append(f"Approver recorded on your past requests: {', '.join(names)}.")
        lines.append("Extra approvals can apply, for example for long blocks or restricted weeks.")
        return lines

    def entitlement_answer(self) -> list[str]:
        rows, _ = self.rows(EMPLOYEE_QUERY)
        if not rows:
            raise _Missing
        row = rows[0]
        self.codes.add("entitlement_differs")
        lines = [
            f"Your record shows an annual leave entitlement of {_days(row['annual_entitlement'])} working days "
            f"({row.get('employment_type')})."
        ]
        standard = self.figure("§3.1", r"entitled to (\d+(?:\.\d+)?) working days")
        if standard:
            lines.append(
                f"Section 3.1 gives full-time employees {standard} working days of paid annual leave per leave year; "
                "part-time employees receive a pro-rata entitlement (§3.1)."
            )
        else:
            lines.append("The policy clause on the standard entitlement is not available right now.")
        return lines

    def sick_answer(self) -> list[str]:
        taken = self.balance()["sick_days_taken"]
        lines = [f"Sick days taken in {self.year} (approved): {_days(taken)}."]
        full = self.figure("§5.1", r"(\d+) working days of fully paid sick leave")
        if full is None:
            return lines + ["The policy clause on paid sick leave is not available right now, so I cannot say what remains."]
        full_days = float(full)
        lines.append(f"Fully paid sick leave: {full} working days per leave year, available after the probation period (§5.1).")
        if taken <= full_days:
            lines.append(
                f"Fully paid days remaining: {full} - {_days(taken)} = {_days(full_days - taken)}, "
                "if you have completed probation. The records do not show probation status."
            )
        else:
            lines.append(f"You are past the fully paid days: {_days(taken)} - {full} = {_days(taken - full_days)} beyond them.")
            section = self.clause("§5.4")
            if section:
                self.used[section.id] = section
                lines.append("Section 5.4 sets out what applies to extended illness (§5.4).")
        return lines

    def carry_answer(self) -> list[str]:
        data = self.balance()
        self.codes.update(("pending_past_start", "entitlement_differs"))
        remaining, pending = data["annual_remaining"], data["annual_pending"]
        lines = [
            f"Carry-over from {self.year} into {self.year + 1}, in working days:",
            f"• Remaining now: {self._remaining_line(data)}",
        ]
        limit = self.figure("§4.1", r"maximum of (\d+)")
        if limit is None:
            lines.append("• The carry-over limit is not available right now.")
        elif remaining <= 0:
            lines.append(f"• You have no unused days to carry over. The limit is {limit} (§4.1).")
        else:
            most = float(limit)
            lines.append(f"• Most you can carry over: min({_days(remaining)}, {limit}) = {_days(min(remaining, most))} (§4.1)")
            if remaining > most:
                lines.append(f"• Above the limit: {_days(remaining)} - {limit} = {_days(remaining - most)} cannot be carried over")
        by = self.figure("§4.2", r"used by (\d{1,2} [A-Z][a-z]+)")
        if by:
            lines.append(f"• Carried days must be used by {by} {self.year + 1}, or they expire (§4.2)")
        else:
            lines.append("• The expiry date for carried days is not available right now.")
        if pending > 0:
            after = remaining - pending
            text = f"• Pending: {_days(pending)}, not yet deducted."
            if limit is not None and after >= 0:
                text += (
                    f" If approved: {_days(remaining)} - {_days(pending)} = {_days(after)}, "
                    f"and min({_days(after)}, {limit}) = {_days(min(after, float(limit)))}"
                )
            lines.append(text)
        lines.append(f"• Leave approved later in {self.year} lowers the figure.")
        lines.append(f"• The records have no carried-over column, so days carried into {self.year} are not included.")
        return lines

    def can_take_answer(self) -> list[str]:
        wanted = leave_request(self.run.text, self.run.today)
        data = self.balance()
        self.codes.update(("pending_past_start", "entitlement_differs"))
        remaining, pending = data["annual_remaining"], data["annual_pending"]
        days, start = wanted["days"], wanted["start"]
        if wanted["problem"]:
            self.ask_for = wanted["problem"]
        if days is None:
            self.ask_for = "Tell me how many working days you want to take, and the start date, and I can check them."
            found = [wanted["problem"]] if wanted["problem"] else []
            if start:
                found += self._booked_lines(start, wanted["end"] or start)
            return [
                *found,
                f"Your remaining annual leave for {self.year}: {self._remaining_line(data)} working days.",
                f"Pending (not yet deducted): {_days(pending)}.",
                self.ask_for,
            ]
        head = f"Check for {_plural(days)} of annual leave"
        if start:
            head += f" from {date_text(start)}"
        elif wanted["month"]:
            head += f" in {MONTHS[wanted['month'][1] - 1].capitalize()} {wanted['month'][0]}"
        lines = [head + ":"]
        if wanted["problem"]:
            lines.append(f"• {wanted['problem']} Tell me the start date as 20 December or YYYY-MM-DD.")
        planned = self.run.call(
            PLANNER_TOOL, {"working_days": days, **({"start_date": start.isoformat()} if start else {})}
        )
        if not planned.ok:
            lines.append(f"• {planned.content.get('error') or 'The notice period could not be worked out.'}")
            if days < 0.5 or days * 2 != int(days * 2):
                self.ask_for = "Give me a number of working days in whole or half days."
                return [*lines, f"• I give no yes or no for {_days(days)} days. {self.ask_for}"]
        if wanted["assumed"]:
            words = wanted["assumed"]
            lines.append(f'• I took "{words}" to mean a start on {date_text(start)} ({start:%A}).')
            if words == "this week" and start.weekday() >= 5:
                lines.append("• No Monday to Friday working day is left in this week.")
        if planned.ok and planned.content.get("status") in ("late", "past_start"):
            lines.append("• Warning: this start date does not meet the notice period (details below).")
        if wanted["assumed"] == "this week" and start.weekday() >= 5:
            self.ask_for = "Give me a later start date and I can check it."
            return [*lines, f"• I give no yes or no for this week. {self.ask_for}"]
        end = None
        if start and days <= 60:
            end = max(block_end(start, days), wanted["end"] or start)
            lines += self._booked_lines(start, end)
        if wanted["counted"]:
            lines.append(
                f"• I counted {_days(days)} Monday to Friday dates from {span_text(start, wanted['end'])}. Public "
                "holidays are not in the records, so the true count may be lower."
            )
        year = start.year if start else wanted["month"][0] if wanted["month"] else wanted["year"]
        if year and year != self.year:
            lines.append(
                f"• These dates fall in {year}. The records show the {self.year} balance only, so I cannot confirm "
                f"the days available then. Today's {self.year} balance: {self._remaining_line(data)}"
            )
        elif end and end.year > self.year:
            lines += self._split_lines(start, end, days, data)
        else:
            lines.append(f"• Remaining in {self.year}: {self._remaining_line(data)}")
            if days <= remaining:
                after = remaining - days
                lines.append(f"• Enough days: yes. Left afterwards: {_days(remaining)} - {_days(days)} = {_days(after)}")
                if pending > 0 and pending <= after:
                    lines.append(
                        f"• Pending: {_days(pending)}, not yet deducted. If approved too: "
                        f"{_days(after)} - {_days(pending)} = {_days(after - pending)}"
                    )
                elif pending > 0:
                    lines.append(
                        f"• Pending: {_days(pending)}, not yet deducted. If approved too, you would be short: "
                        f"{_days(pending)} - {_days(after)} = {_days(pending - after)}"
                    )
            else:
                lines.append(f"• Enough days: no. Short by: {_days(days)} - {_days(remaining)} = {_days(days - remaining)}")
                if pending > 0:
                    lines.append(f"• Pending: {_days(pending)}, not yet deducted. If approved, even fewer days would be left")
        if planned.ok:
            self._notice_lines(planned, days, lines)
            if wanted["month"] and not start:
                lines += self._month_lines(wanted["month"], planned.content.get("notice_calendar_days"), days)
        if wanted["ranged"] and not wanted["counted"]:
            lines.append("• I checked the day count and first date. I did not check the count against the dates written.")
        if wanted["other_counts"]:
            lines.append(f"• I checked one block of {_plural(days)}. Ask about other lengths separately.")
        lines.append("This is a check, not an approval. Submit the request in the leave system and wait for approval.")
        return lines

    def _booked_lines(self, start: date, end: date) -> list[str]:
        """A warning for each request, other than a rejected one, that shares dates with start to end."""
        rows, _ = self.rows(REQUESTS_QUERY)
        return [
            f"• Overlap warning: you already have {'an approved' if r['status'] == 'Approved' else 'a pending'} "
            f"{r['leave_type'].lower()} leave request for {span_text(r['start_date'], r['end_date'])} "
            f"({_plural(r['working_days'])}), which shares dates with this one. Check it before you submit."
            for r in overlapping(rows, start, end) if r["status"] != "Rejected"
        ]

    def _split_lines(self, start: date, end: date, days: float, data: dict) -> list[str]:
        """A block that runs past 31 December. Only its days in the leave year count against that year."""
        last = date(self.year, 12, 31)
        opening = f"• This block runs past {date_text(last)}."
        if not self.figure("§2", r"(Monday to Friday)"):
            return [
                f"{opening} I cannot split it between the two years right now, so I give no yes or no.",
                f"• Today's {self.year} balance: {self._remaining_line(data)}",
            ]
        here = min(float(weekdays_between(start, last)), days)
        remaining, pending = data["annual_remaining"], data["annual_pending"]
        lines = [
            f"{opening} Counting Monday to Friday (§2), {_days(here)} of the {_days(days)} days fall in {self.year} "
            f"and {_days(days - here)} in {self.year + 1}.",
            "• Public holidays are not in the records, so the split and the end date could differ.",
            f"• Remaining in {self.year}: {self._remaining_line(data)}. Only the {self.year} days count against it.",
        ]
        if here <= remaining:
            lines.append(f"• {self.year} part: {_days(remaining)} - {_days(here)} = {_days(remaining - here)} left")
        else:
            lines.append(f"• {self.year} part: {_days(here)} - {_days(remaining)} = {_days(here - remaining)} more than remain")
        if pending > 0:
            lines.append(f"• Pending: {_days(pending)}, not yet deducted.")
        lines.append(
            f"• No overall yes or no: the records show no {self.year + 1} balance for the other {_plural(days - here, 'day')}."
        )
        return lines

    def _month_lines(self, month: tuple[int, int], notice: int, days: float) -> list[str]:
        """For a month with no start date: the earliest start that meets notice, and what is booked."""
        year, number = month
        first = date(year, number, 1)
        last = date(year + number // 12, number % 12 + 1, 1) - timedelta(1)
        earliest = next_working_day(self.run.today + timedelta(notice))
        name = f"{MONTHS[number - 1].capitalize()} {year}"
        lines = []
        if first < earliest:
            text = (
                f"• From today, {date_text(self.run.today)}, a start in {name} before {date_text(earliest)} is too "
                f"late for the {notice}-day notice period."
            )
            if earliest > last:
                text = (
                    f"• From today, {date_text(self.run.today)}, no start in {name} meets the {notice}-day notice period."
                )
            lines.append(f"{text} The earliest working day that meets it is {date_text(earliest)}.")
            if earliest <= last and days <= 60 and block_end(earliest, days).year > year:
                lines.append(f"• A block of {_plural(days)} starting then runs into {year + 1}.")
        rows, _ = self.rows(REQUESTS_QUERY)
        booked = [r for r in overlapping(rows, first, last) if r["status"] != "Rejected"]
        if booked:
            lines.append(f"• Already requested in {name}:")
            lines.extend(request_line(r, self.run.today) for r in booked)
        return lines

    def _notice_lines(self, planned: ToolResult, days: float, lines: list[str]) -> None:
        plan = planned.content
        policy = self.run.agent.assistant.policy
        returned = {source["ref"]: policy.get(source["id"]) for source in planned.sources}
        for ref, section in returned.items():
            self.used[section.id] = section
            self._clauses.setdefault(ref, section)
        ref = plan.get("notice_ref", "§3.4")
        notice = f"• Notice: at least {plan.get('notice_calendar_days')} calendar days before the leave starts ({ref})."
        if plan.get("status") != "no_date":
            notice += f" {plan.get('message', '')}"
        else:
            notice += " Give me a start date to check the latest day to submit."
        lines.append(notice)
        if plan.get("policy_gap"):
            lines.append(f"• {plan['policy_gap']}")
        checks = plan.get("checks", [])
        if not any(c.get("ref") == "§3.3" for c in checks):
            threshold = self.figure("§3.3", r"(\d+) consecutive working days")
            if threshold and days <= float(threshold):
                lines.append(f"• CEO approval: not needed for this length; it applies above {threshold} consecutive working days (§3.3)")
        for check in checks:
            if check.get("ref") in ("§3.3", "§3.5", "§2"):
                lines.append(f"• {check['text'].rstrip('.')} ({check['ref']})")

    def period_answer(self) -> list[str]:
        rows, truncated = self.rows(REQUESTS_QUERY)
        self.codes.update(("pending_past_start", "overlap", "self_approved"))
        text = self.run.text
        period = read_period(text, self.run.today, find_dates(text))
        if truncated or period is None or period.get("unclear"):
            return [
                "I cannot filter your records by that period. Here are the requests in your records "
                "so you can check the dates yourself:",
                *(request_line(r, self.run.today) for r in rows),
            ]
        kind = "Sick" if re.search(r"\bsick\b", text, re.I) else "Annual" if re.search(r"\bannual\b", text, re.I) else None
        lines = period_lines(rows, period, text, self.run.today, kind, self.year)
        if re.search(r"\bwho\b|\b(?:manager|boss|person)\b[^.?!]*\bapprov", text, re.I):
            for r in overlapping(rows, period["start"], period["end"]):
                if r.get("approved_by_name"):
                    lines.append(
                        f"Approver recorded for {span_text(r['start_date'], r['end_date'])}: {r['approved_by_name']}."
                    )
        return lines

    def requests_answer(self) -> list[str]:
        rows, truncated = self.rows(REQUESTS_QUERY)
        self.codes.update(("pending_past_start", "overlap", "self_approved"))
        text = self.run.text.lower()
        wanted = [s for s in ("Pending", "Approved", "Rejected") if re.search(rf"\b{s.lower()}\b", text)]
        if re.search(r"\b(?:waiting|awaiting|outstanding)\b", text):
            wanted = ["Pending"]
        asked = status_asked(self.run.text)
        why = re.search(r"\bwhy\b[^.?!]*?\b(pending|rejected|declined|approved)\b", text)
        if why:
            wanted = [{"declined": "Rejected"}.get(why.group(1), why.group(1).capitalize())]
        elif asked:
            wanted = []  # a yes or no question: show every status, so nothing is hidden
        approver = bool(re.search(
            r"\bapprover\b|\bapproved\s+(?:it|by|my)\b|\bwho\b[^.?!]*\b(?:approv|signed\s+off|authori)|"
            r"\b(?:did|has|have)\b[^.?!]*\bapprov(?:e\b|ed\s+(?:it|my))", text
        ))
        if approver:
            wanted = []  # show every status, so it is clear what was and was not approved
        kind = "Sick" if re.search(r"\bsick\b", text) else "Annual" if re.search(r"\bannual\b", text) else None
        upcoming = bool(re.search(r"\b(?:upcoming|coming|future)\b|\bnext\s+(?:leave|holiday|vacation|day\s+off)\b", text))
        years = {int(y) for y in re.findall(r"\b(20\d\d)\b", text)}
        if re.search(r"\blast\s+year\b", text):
            years.add(self.run.today.year - 1)
        shown = [
            r for r in rows
            if (not wanted or r["status"] in wanted)
            and (kind is None or r["leave_type"] == kind)
            and (not upcoming or str(r["start_date"]) >= self.run.today.isoformat())
            and (not years or int(str(r["start_date"])[:4]) in years)
        ]
        described = " ".join(
            filter(None, ["upcoming" if upcoming else "", "/".join(wanted).lower(), kind.lower() if kind else ""])
        )
        subject = f"{described} leave requests".strip() if described else "leave requests"
        period = f" starting in {', '.join(map(str, sorted(years)))}" if years else ""
        if not shown:
            return [f"Your records show no {subject}{period}."]
        lines = []
        if why:
            lines.append("The records do not say why. Ask your line manager.")
            if wanted == ["Pending"] and self.figure("§3.4", r"respond to leave requests within (\d+) business days"):
                lines.append("Section 3.4 says managers respond within 3 business days (§3.4).")
        elif asked:
            if len(shown) == 1:
                lines.append(status_lead(shown, asked))
            else:
                lines.append("I cannot tell which request you mean, so here is every one with its status.")
                for status in ("Pending", "Rejected"):
                    found = [span_text(r["start_date"], r["end_date"]) for r in shown if r["status"] == status]
                    if found:
                        lines.append(f"{status}, so not approved: {'; '.join(found)}.")
        lines.append(f"Your {subject}{period} ({len(shown)}):")
        for row in shown:
            line = request_line(row, self.run.today)
            if why:
                line += f", submitted {date_text(row['submitted_on'])}"
            if approver and row.get("approved_by_name"):
                line += f", approver recorded: {row['approved_by_name']}"
            lines.append(line)
        if truncated:
            lines.append("Only the first rows are shown.")
        return lines

    # -- putting it together ----------------------------------------------------
    def answer(self, topics: list[str]) -> Answer:
        builders = {
            "profile": self.profile_answer, "balance": self.balance_answer, "entitlement": self.entitlement_answer,
            "approver": self.approver_answer, "period": self.period_answer,
            "sick": self.sick_answer, "carry": self.carry_answer, "can_take": self.can_take_answer,
            "requests": self.requests_answer,
        }
        blocks: list[str] = []
        failed = 0
        for topic in topics:
            try:
                blocks.append("\n".join(builders[topic]()))
            except (_Missing, KeyError, TypeError, ValueError):
                failed += 1
                if RECORDS_UNAVAILABLE not in blocks:
                    blocks.append(RECORDS_UNAVAILABLE)
        if failed == len(topics):
            return Answer("not_found", "records", RECORDS_UNAVAILABLE)
        flags = self._flags()
        if flags:
            blocks.append("\n".join(flags))
        sections = list(self.used.values())
        status = "clarify" if self.ask_for and len(topics) == 1 else "answered"
        return Answer(
            status,
            "records",
            "\n\n".join(blocks),
            citations=[cite(s) for s in sections],
            sources=[s.as_source() for s in sections],
        )

    def _flags(self) -> list[str]:
        try:
            notes = self.run.agent.record_notes(self.run.employee_id, self.run.today)
        except DatabaseError:
            return ["The record checks are not available right now."]
        lines = []
        for note in notes:
            if note["code"] not in self.codes:
                continue
            if note["code"] == "entitlement_differs":
                section = self.clause("§3.1")
                if section:
                    self.used[section.id] = section
            lines.append(f"• {note['text']}")
        return ["Please check:", *lines] if lines else []
