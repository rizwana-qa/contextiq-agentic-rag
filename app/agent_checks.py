"""Checks on a model reply. A reply is shown only if every check passes.

The checks trace figures, clauses, names and claimed actions. They cannot verify meaning.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Iterable, Sequence

from .agent_claims import claims_action, speaks_of_others, wrong_balance
from .agent_common import PLANNER_TOOL, SQL_TOOL, straight
from .agent_questions import day_counts, find_dates, without
from .agent_screen import EVERYDAY_NAMES, People, name_parts
from .database import Employee
from .guardrails import CONTROL_CHARS, LINK_PATTERN, is_non_english_script, numbers_in
from .tools import ToolResult

MAX_ANSWER_CHARS = 2000  # far above the 150 words asked for


# ---- checks on a model reply ------------------------------------------------

AGENT_CHECKS = (
    ("content", "Reply has wording of a sensible length", "the answer was empty, too short, too long or not plain English"),
    ("tool_use", "Based on a successful tool call", "no tool call succeeded"),
    ("figures", "Figures and dates traced to a source",
     "it contained a figure or date that did not come from your records, the tools, the question, the conversation "
     "or shown arithmetic, or gave a balance that does not match your records"),
    ("arithmetic", "Shown arithmetic is correct", "a calculation it showed does not add up"),
    ("references", "Clause references returned by a tool",
     "it cited a clause or page that no tool returned, or gave policy wording without a clause reference"),
    ("names", "No other person named", "it named or described a person who is not in this turn's tool results"),
    ("links", "No added links or contacts", "it contained a link or contact detail that no tool returned"),
    ("actions", "No claimed actions or wrong statuses",
     "it claimed a change, which this assistant cannot make, or gave a request status that your records do not show"),
)
CHECK_LIMIT = "These checks cannot verify meaning."
RECORD_TABLES = re.compile(r"\b(?:from|join)\s+[\"'`\[]?(?:employees|leave_requests|leave_balances)\b", re.I)
CLAUSE_REF = re.compile(
    r"(?:§{1,2}|\b(?:sections?|clauses?|sect?\.)(?=\s*\d))\s*(\d+(?:\.\d+)*)"
    r"((?:\s*(?:,|and|&|or|to|-|\u2013|/)\s*(?:§\s*)?\d+\.\d+(?!\d|\s*(?:working|calendar|days?)))*)",
    re.I,
)
BARE_REF = re.compile(r"\((\d{1,2}\.\d{1,2})\)")
PAGE_REF = re.compile(r"\bpages?\s+(\d+(?:\s*(?:,|and|to|-)\s*\d+)*)", re.I)
_NUM = r"\d+(?:\.\d+)?"
_GAP = r"(?:\s+(?!x\b)[A-Za-z][A-Za-z'&/-]*){0,4}(?:\s*\([^()=\d]{0,40}\))?"
_OPERATOR = r"(?:\+|-|\u00d7|\*|(?<![A-Za-z])x(?![A-Za-z]))"
EQUATION_LEFT = re.compile(
    rf"(?<![\w.]){_NUM}{_GAP}(?:\s*{_OPERATOR}\s*(?:[A-Za-z][A-Za-z'-]*\s+){{0,3}}{_NUM}{_GAP})+\s*$"
)
EQUATION_RIGHT = re.compile(rf"\s*(?:[A-Za-z][A-Za-z'-]*\s+){{0,3}}(-\s?)?({_NUM})")
MIN_MAX = re.compile(
    rf"\b(min|max)(?:imum)?\s*\(([^(),=]{{1,60}}),([^(),=]{{1,60}})\)\s*=\s*(?:[A-Za-z]+\s+){{0,3}}({_NUM})", re.I
)
ID_REF = re.compile(
    r"(?:\brequests?\s*(?:#|number\s+|no\.\s*|id\s*)?|\bemployee\s*(?:#|number\s+|no\.\s*|id\s*)|#)\s*"
    r"(\d+(?:(?:\s*(?:,|and|&)\s*#?)\d+(?![\d.]))*)(?!\d|\.\d|\s*-?\s*(?:working|calendar|days?|weeks?|hours?|months?|years?|of\b))",
    re.I,
)
ONE_IDIOM = re.compile(
    r"\b(?:no|any|each|every|this|that|which|the|another|some)[\s-]+one\b|\bone\s+(?:of\b|or\s+more\b)", re.I
)
# A person introduced by role, which catches names that are in no record.
NAMED_PERSON = re.compile(
    r"(?i:\b(?:manager|approver|approved\s+by|rejected\s+by|declined\s+by|reviewed\s+by|speak\s+(?:to|with)|contact|"
    r"colleague|ask))(?:\s*(?::|,)|\s+(?i:is|named|called))?\s+"
    r"((?:(?:Mr|Mrs|Ms|Dr)\.?\s+)?[A-Z][a-z'-]+(?:\s+(?:Al\s+)?[A-Z][a-z'-]+)*)"
)
TITLED_PERSON = re.compile(r"\b(?:Mr|Mrs|Ms|Dr)\.?\s+([A-Z][a-z'-]+)")
ACTING_PERSON = re.compile(
    r"\b([A-Z][a-z'-]+(?:\s+[A-Z][a-z'-]+)?)\s+(?:has\s+)?(?:approved|rejected|declined|reviewed)\s+(?:your|the|this)\b"
)
COMMON_CAPITALS = frozenset(
    """a about after an and approval are as at before but by can check culture department do for from
    has have head hr i if in is it line manager mr mrs ms dr no none not note of on or people please
    recorded section so team that the then there they this to we yes you your nobody someone somebody who
    system management employer company records record neither also however once when""".split()
)


def _number(value: object) -> float:
    return round(float(value), 6)


def _folded(value: object) -> str:
    return " ".join(str(value).split()).casefold()


class _Truth:
    """What the app itself knows about this employee. Query results are trusted only where they agree.

    Notes are free text and are never read here.
    """

    PROFILE = ("full_name", "email", "department", "job_title", "manager_name", "employment_type", "location", "hire_date")

    def __init__(self, employee: Employee, records: Sequence[dict], balance: dict) -> None:
        self.ids = {_number(employee.employee_id)}
        self.numbers = {0.0, _number(employee.annual_entitlement)}
        self.numbers.update(_number(v) for v in balance.values() if isinstance(v, (int, float)))
        self.names = {_folded(n) for n in (employee.full_name, employee.manager_name) if n}
        self.text = {_folded(getattr(employee, name)) for name in self.PROFILE if getattr(employee, name)}
        self.text.update(("annual", "sick", "compassionate", "parental", "unpaid", "approved", "pending", "rejected"))
        written = [employee.hire_date]
        totals: dict[tuple, list[float]] = {}
        for record in records:
            if isinstance(record.get("request_id"), int):
                self.ids.add(_number(record["request_id"]))
            if record.get("approved_by_name"):
                self.names.add(_folded(record["approved_by_name"]))
            written.extend(record.get(k) for k in ("start_date", "end_date", "submitted_on"))
            days = record.get("working_days") or 0
            self.numbers.add(_number(days))
            keys = (record.get("leave_type"), record.get("status"), str(record.get("start_date"))[:7])
            for mask in range(8):  # every grouping by leave type, status and month
                group = tuple(key if mask & (1 << i) else None for i, key in enumerate(keys))
                total = totals.setdefault(group, [0, 0])
                total[0] += 1
                total[1] += days
        for count, days in totals.values():
            self.numbers.update((_number(count), _number(days)))
        self.text.update(_folded(v) for v in written if v)
        self.dates = {d for v in written if v for item in find_dates(str(v)) for d in item["dates"]}


class Evidence:
    """What this turn's reply may draw on: the question, the conversation, today and tool results."""

    def __init__(
        self, question: str, history: Sequence[tuple[str, str]], today: date, leave_year: int,
        employee: Employee, notes: Iterable[str] = (), names: Iterable[str] = (),
        records: Sequence[dict] = (), balance: dict | None = None,
    ) -> None:
        self.records = [dict(r) for r in records]  # this employee's own requests
        self.balance = dict(balance or {})
        self.today = today
        self.truth = _Truth(employee, self.records, self.balance)
        asked = [*(q for q, _ in history), question]  # not the answers, which may hold planner dates
        self.asked_dates = {d for text in asked for item in find_dates(text) for d in item["dates"]}
        self.numbers: set[float] = {_number(v) for v in (leave_year, leave_year + 1, today.year)}
        self.ids: set[float] = {_number(employee.employee_id)}
        self.dates: set[tuple] = {
            (today.year, today.month, today.day), (leave_year, 1, 1), (leave_year, 12, 31), (leave_year + 1, 1, 1)
        }
        self.years = {leave_year, leave_year + 1, today.year, today.year + 1}
        self.refs: set[str] = set()
        self.pages: set[str] = set()
        self.sources: dict[str, dict] = {}
        self.blobs: list[str] = [employee.email] if employee.email else []
        self.successes = self.record_successes = 0
        self.record_columns: set[str] = set()
        self.policy_version = ""
        self.employee = employee
        self.people_text: set[str] = {employee.full_name.casefold()}
        self.vocabulary: set[str] = set()
        for question_text, answer_text in [*history, (question, "")]:
            self._read_words(question_text, from_user=True)
            if answer_text:
                self._read_words(answer_text, from_user=True)

    def _read_words(self, text: str, from_user: bool = False) -> None:
        """Take the figures and dates written in a piece of free text."""
        dates = find_dates(text, capital_months=not from_user)
        for item in dates:
            self.dates.update(item["dates"])
            if from_user:
                self.numbers.update(_number(d) for _, _, d in item["dates"])
                self.numbers.update(_number(y) for y, _, _ in item["dates"] if y)
        rest = without(text, [item["span"] for item in dates])
        rest = CLAUSE_REF.sub(" ", rest)
        self.numbers.update(_number(n) for n in numbers_in(rest))
        if from_user:
            self.numbers.update(_number(c) for c in day_counts(text))

    def _read_source_text(self, text: str) -> None:
        self.blobs.append(text)
        self.refs.update(self._refs_in(text))
        self._read_words(text)

    @staticmethod
    def _refs_in(text: str) -> set[str]:
        refs: set[str] = set()
        for first, rest in CLAUSE_REF.findall(text):
            refs.add(first)
            refs.update(re.findall(r"\d+(?:\.\d+)*", rest))
        return refs

    def add(self, tool: str, result: ToolResult) -> None:
        if not result.ok:
            return
        self.successes += 1
        for source in result.sources:
            self.sources[source["id"]] = source
            self.refs.add(source["ref"].lstrip("§"))
            self.pages.update(str(p) for p in source["pages"])
            self._read_source_text(f"{source['title']}\n{source['text']}")
        if tool == SQL_TOOL:
            self._add_rows(result)
        elif tool == PLANNER_TOOL:
            self._add_content(self._sourced_plan(result.content))
        else:
            self._add_content(result.content)

    def _sourced_plan(self, content: dict) -> dict:
        """The planner's dates follow from its start date, which the model chose. Keep them only if
        that date is in the conversation or the records."""
        try:
            start = date.fromisoformat(content["latest_submission"]) + timedelta(days=content["notice_calendar_days"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return content
        for year, month, day in self.asked_dates | self.truth.dates:
            if (month, day) == (start.month, start.day) and year in (None, start.year):
                return content
        message = str(content.get("message", ""))
        message = without(message, [item["span"] for item in find_dates(message)])
        return {**content, "latest_submission": None, "message": message}

    def _add_content(self, value: object, key: str = "") -> None:
        if key in ("pages", "working_days"):  # page numbers, and the planner echoing its input
            return
        if isinstance(value, dict):
            for name, item in value.items():
                self._add_content(item, str(name))
        elif isinstance(value, (list, tuple)):
            for item in value:
                self._add_content(item, key)
        elif isinstance(value, str):
            if key in ("ref", "notice_ref"):
                self.refs.add(value.lstrip("§"))
            else:
                self._read_source_text(value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            self.numbers.add(_number(value))

    def _add_rows(self, result: ToolResult) -> None:
        """A value counts only if the app's own records hold it too. The model writes the SQL, so a
        result can carry any constant, name, link or note text."""
        columns = [str(c).lower() for c in result.content.get("columns", [])]
        rows = result.content.get("rows", [])
        if RECORD_TABLES.search(result.sql or ""):  # "SELECT 1" is not a look at the records
            self.record_successes += 1
        self.record_columns.update(columns)
        if "request_id" in columns:  # a list of distinct real requests can be counted
            listed = [row[columns.index("request_id")] for row in rows]
            if len(set(listed)) == len(listed) and all(
                any(value == r.get("request_id") for r in self.records) for value in listed
            ):
                self.numbers.add(_number(len(listed)))
        tallies: dict[tuple[int, object], int] = {}
        for row in rows:
            for index, (column, value) in enumerate(zip(columns, row)):
                if column == "notes" or value is None or isinstance(value, bool):
                    continue
                if column in ("status", "leave_type"):
                    tallies[(index, value)] = tallies.get((index, value), 0) + 1
                if isinstance(value, (int, float)):
                    number = _number(value)
                    if number in self.truth.ids:
                        self.ids.add(number)
                    if number in self.truth.numbers:
                        self.numbers.add(number)
                    continue
                self._add_cell(str(value))
        self.numbers.update({_number(count) for count in tallies.values()} & self.truth.numbers)

    def _add_cell(self, text: str) -> None:
        folded = _folded(text)
        if folded in self.truth.names:
            self.people_text.add(folded)
            return
        if folded in self.truth.text:
            self.blobs.append(text)
            self.vocabulary.update(re.findall(r"[a-z'-]+", folded))
        if re.fullmatch(r"[\d\s,.:;/-]+", text):  # dates and figures, never prose
            dates = find_dates(text)
            for item in dates:
                for found in set(item["dates"]) & self.truth.dates:
                    self.dates.add(found)
                    self.numbers.add(_number(found[0]))
            rest = without(text, [item["span"] for item in dates])
            self.numbers.update({_number(n) for n in numbers_in(rest)} & self.truth.numbers)

    def date_known(self, wanted: tuple) -> bool:
        year, month, day = wanted
        for known_year, known_month, known_day in self.dates:
            if (month, day) != (known_month, known_day):
                continue
            if year is None or year == known_year or (known_year is None and year in self.years):
                return True
        return False


def _evaluate(expression: str) -> float | None:
    """Add, subtract and multiply the figures in a short expression, multiplication first."""
    tokens = re.findall(rf"{_NUM}|{_OPERATOR}", expression)
    if not tokens or len(tokens) % 2 == 0:
        return None
    terms: list[float] = []
    signs: list[str] = []
    try:
        current = float(tokens[0])
        for operator, figure in zip(tokens[1::2], tokens[2::2]):
            if operator in ("+", "-"):
                terms.append(current)
                signs.append(operator)
                current = float(figure)
            else:
                current *= float(figure)
    except ValueError:
        return None
    terms.append(current)
    total = terms[0]
    for sign, term in zip(signs, terms[1:]):
        total = total + term if sign == "+" else total - term
    return total


def _equations(text: str) -> tuple[list[tuple[list[float], float, bool]], str]:
    """Calculations written in the reply, as (inputs, result, correct), and the text without them."""
    found: list[tuple[list[float], float, bool]] = []

    def min_max(match) -> str:
        left, right = _evaluate(match.group(2)), _evaluate(match.group(3))
        if left is None or right is None:
            return match.group(0)
        expected = min(left, right) if match.group(1).lower() == "min" else max(left, right)
        inputs = [float(n) for n in re.findall(_NUM, f"{match.group(2)} {match.group(3)}")]
        found.append((inputs, float(match.group(4)), _number(expected) == _number(match.group(4))))
        return " calculation "

    plain_lines = []
    for line in MIN_MAX.sub(min_max, text).split("\n"):
        parts = line.split("=")
        for index in range(len(parts) - 1):
            left = EQUATION_LEFT.search(parts[index])
            right = EQUATION_RIGHT.match(parts[index + 1])
            if not left or not right:
                continue
            expression = left.group(0)
            value = _evaluate(re.sub(r"\([^()]*\)", " ", expression))
            if value is None:
                continue
            stated = float(right.group(2)) * (-1 if right.group(1) else 1)
            correct = _number(value) == _number(stated)
            spaced = re.search(rf"\s{_OPERATOR}\s|[+\u00d7*]", expression)
            if not correct and not spaced:  # "1-2 days = ..." is a range, not a subtraction
                continue
            found.append(([float(n) for n in re.findall(_NUM, expression)], stated, correct))
        plain_lines.append(" = ".join(parts))
    return found, "\n".join(plain_lines)


def _results_only(text: str) -> str:
    """The text with the left side of each equation removed, so labels meet their results."""
    lines = []
    for line in text.split("\n"):
        parts = line.split("=")
        for index in range(len(parts) - 1):
            left = EQUATION_LEFT.search(parts[index])
            if left and EQUATION_RIGHT.match(parts[index + 1]):
                parts[index] = parts[index][: left.start()]
        lines.append("=".join(parts))
    return "\n".join(lines)


def _prepare(reply: str) -> str:
    """Remove markdown and list markers, and use plain symbols for arithmetic."""
    text = straight(reply).replace("\u2212", "-").replace("\u2013", "-")
    text = re.sub(r"\*\*|__|`", "", text)
    text = re.sub(r"(?m)^[ \t]*(?:[-*\u2022]|\d{1,2}[.)])[ \t]+", "", text)
    text = re.sub(r"\((\s*\d+(?:\.\d+)?(?:\s*[-+\u00d7x*]\s*\d+(?:\.\d+)?)+\s*)\)", r"\1", text)
    text = re.sub(r"(?<=\d)\s+(?:minus|less)\s+(?=\d)", " - ", text)
    text = re.sub(r"(?<=\d)\s+plus\s+(?=\d)", " + ", text)
    text = re.sub(r"\bhalf\s+a\s+dozen\b", "6", text, flags=re.I)
    text = re.sub(r"\b(?:a|one)\s+dozen\b", "12", text, flags=re.I)
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)


def _check_figures(body: str, evidence: Evidence) -> tuple[bool, bool]:
    """Whether every figure is traceable, and whether every shown calculation is right."""
    dates = find_dates(body, capital_months=True)
    traced = True
    for item in dates:
        for position, wanted in enumerate(item["dates"]):
            if evidence.date_known(wanted):
                continue
            # "10 and 31 March" can be a figure followed by a date.
            figure = position == 0 and item["joiner"] in ("and", "&") and _number(wanted[2]) in evidence.numbers
            traced = traced and figure
    text = without(body, [item["span"] for item in dates])
    equations, text = _equations(text)
    arithmetic = all(correct for _, _, correct in equations)
    known = set(evidence.numbers)
    pending = [(inputs, result) for inputs, result, correct in equations if correct]
    while True:  # a result may feed a later calculation
        ready = [e for e in pending if all(_number(n) in known for n in e[0])]
        if not ready:
            break
        for equation in ready:
            known.add(_number(abs(equation[1])))
            pending.remove(equation)
    traced = traced and not pending

    def identifier(match) -> str:
        values = {_number(n) for n in re.findall(r"\d+", match.group(1))}
        return " item " if values <= (evidence.ids | known) else match.group(0)

    def ordinal(match) -> str:
        value = _number(match.group(1))
        days = {_number(d) for _, _, d in evidence.dates}
        return " item " if value in known | days else match.group(1)

    text = ID_REF.sub(identifier, text)
    text = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", ordinal, text)
    text = ONE_IDIOM.sub(" ", text)
    # Wrong results are reported by the arithmetic check, so they are not counted twice.
    wrong = {_number(abs(result)) for _, result, correct in equations if not correct}
    traced = traced and {_number(n) for n in numbers_in(text)} <= known | wrong
    return traced, arithmetic


def _check_names(reply: str, evidence: Evidence, people: People) -> bool:
    text = straight(reply)
    allowed = evidence.people_text
    allowed_parts = {part for name in allowed for part in name_parts(name)} | people.own_parts
    for match in people.full_pattern.finditer(text):
        if " ".join(match.group(0).split()).casefold() not in allowed:
            return False
    rest = people.full_pattern.sub(" ", text)
    for match in people.part_pattern.finditer(rest):
        word = match.group(1)
        if word.casefold() in allowed_parts:
            continue
        if word.casefold() not in EVERYDAY_NAMES:  # other names count even in lowercase
            return False
        if word[0].isupper() and people.acts_as_person(rest, word):
            return False
    if speaks_of_others(text):
        return False
    others = {part for name in evidence.truth.names for part in name_parts(name)} - people.own_parts
    if others and re.search(  # a manager or approver may be named, but has no figures here
        rf"(?i)\b(?:{'|'.join(map(re.escape, sorted(others)))})\s+(?:(?:also|still)\s+)?(?:has|had)\s+(?:\d+|no)\s+"
        r"(?:(?:working|annual|sick|pending|more)\s+)*(?:days?|requests?|leave)\b", text,
    ):
        return False
    policy_words = {w for blob in evidence.blobs for w in re.findall(r"[a-z'-]+", blob.casefold())}
    vocabulary = allowed_parts | evidence.vocabulary | policy_words | COMMON_CAPITALS
    for pattern in (NAMED_PERSON, TITLED_PERSON, ACTING_PERSON):
        for phrase in pattern.findall(text):
            if any(w.rstrip(".'-") not in vocabulary for w in phrase.casefold().split()):
                return False
    return True


def _check_links(body: str, evidence: Evidence) -> bool:
    text = without(body, [item["span"] for item in find_dates(body)])
    text = MIN_MAX.sub(" ", text)
    text = re.sub(rf"{_NUM}(?:\s*[-+x*\u00d7]\s*{_NUM})+\s*(?==)|(?<![\d+]){_NUM}(?:\s+[-+]\s+{_NUM})+", " ", text)
    source = " ".join(evidence.blobs).casefold()
    for link in LINK_PATTERN.findall(text):
        link = link.rstrip(".,;:)")
        if re.fullmatch(r"\+?[\d ()-]+", link) and len(re.sub(r"\D", "", link)) < 7:
            continue
        if link.casefold() not in source:
            return False
    return True


def check_reply(reply: str, evidence: Evidence, people: People) -> list[dict]:
    """Run every check on a model reply. Same shape as guardrails.check_answer."""
    too_long = len(reply) > MAX_ANSWER_CHARS
    words = len(re.findall(r"[A-Za-z]+", reply))
    reply = reply[:MAX_ANSWER_CHARS]  # keeps the pattern checks fast on an oversized reply
    body = _prepare(reply)
    cited: set[str] = set()
    for first, rest in CLAUSE_REF.findall(body):
        cited.add(first)
        cited.update(re.findall(r"\d+(?:\.\d+)*", rest))
    cited.update(r for r in BARE_REF.findall(body) if r in evidence.refs)
    pages = {n for group in PAGE_REF.findall(body) for n in re.findall(r"\d+", group)}
    stripped = BARE_REF.sub(lambda m: " " if m.group(1) in evidence.refs else m.group(0), CLAUSE_REF.sub(" section ", body))
    stripped = re.sub(r"\bQ[1-4]\b", " quarter ", PAGE_REF.sub(" page ", stripped))
    stripped = re.sub(r"(?m)^\s*[Ss]tep\s+\d\s*[:.)]", " ", stripped)
    if evidence.policy_version:  # the document's own version, and only that one
        version = re.escape(evidence.policy_version)
        stripped = re.sub(rf"(?i)\b(?:v|version\s+){version}(?![\d.]*\d)", " version ", stripped)
    traced, arithmetic = _check_figures(stripped, evidence)
    only_policy = evidence.record_successes == 0

    passed = {
        "content": (
            not too_long and words >= 1 and (words >= 3 or re.search(r"\d", reply) is not None)
            and not CONTROL_CHARS.search(reply) and not is_non_english_script(reply)
        ),
        "tool_use": evidence.successes > 0,
        "figures": traced and not wrong_balance(body, _results_only(body), evidence.balance),
        "arithmetic": arithmetic,
        "references": cited <= evidence.refs and pages <= evidence.pages and (bool(cited) or not only_policy),
        "names": _check_names(CLAUSE_REF.sub(" ", reply), evidence, people),
        "links": _check_links(stripped, evidence),
        "actions": not claims_action(body, evidence.records, evidence.today),
    }
    return [
        {
            "id": check_id,
            "label": label,
            "result": "pass" if passed[check_id] else "fail",
            "detail": (f"Passed. {CHECK_LIMIT}" if passed[check_id] else f"Failed: {problem}. {CHECK_LIMIT}"),
        }
        for check_id, label, problem in AGENT_CHECKS
    ]


def first_problem(checks: list[dict]) -> str | None:
    problems = {check_id: problem for check_id, _, problem in AGENT_CHECKS}
    return next((problems[c["id"]] for c in checks if c["result"] != "pass"), None)


def not_run(reason: str) -> list[dict]:
    return [
        {"id": check_id, "label": label, "result": "not_run", "detail": f"{reason} {CHECK_LIMIT}"}
        for check_id, label, _ in AGENT_CHECKS
    ]
