"""Reading a question: dates, day counts and which of the employee's records it is about."""
from __future__ import annotations

import re
from datetime import date
from typing import Iterable

from .agent_common import compile_all, matches_any, straight
from .agent_periods import MONTHS, read_period, relative_start, status_asked, weekdays_between
from .agent_screen import EVERYDAY_NAMES
from .guardrails import NUMBER_WORDS

# ---- reading dates and day counts -------------------------------------------

MONTH_NUMBERS = {name: number for number, name in enumerate(MONTHS, start=1)}
MONTH_NUMBERS.update({name[:3]: number for name, number in list(MONTH_NUMBERS.items())})
MONTH_NUMBERS["sept"] = 9
_MONTH = r"(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"(?:,?\s+(?:of\s+)?(20\d\d))?"
DATE_SHAPES = tuple(
    (kind, re.compile(pattern, re.I))
    for kind, pattern in (
        ("iso", r"(?<![\d-])(20\d\d)-(\d\d)-(\d\d)(?!\d)"),
        ("day_range", rf"(?<![\d.]){_DAY}\s*(-|\u2013|to|until|and|&)\s*{_DAY}(?:\s+of)?[\s-]+({_MONTH})\b\.?{_YEAR}"),
        ("month_range", rf"\b({_MONTH})\.?\s+{_DAY}\s*(-|\u2013|to|until|and|&)\s*{_DAY}(?![\d.]|\s+{_MONTH}\b){_YEAR}"),
        ("day_month", rf"(?<![\d.]){_DAY}(?:\s+of)?[\s-]+({_MONTH})\b\.?{_YEAR}"),
        ("month_day", rf"\b({_MONTH})\.?\s+{_DAY}\b(?![.:]\d|\s*-?\s*(?:working|calendar|days?\b|weeks?\b)){_YEAR}"),
        ("numeric", r"(?<![\d/])(\d{1,2})/(\d{1,2})/(20\d\d)(?![\d/])"),
    )
)


def find_dates(text: str, capital_months: bool = False) -> list[dict]:
    """Dates written in the text, as {span, dates, first}. A year that is not written is None.

    With capital_months a month counts only if capitalised, so "10 may carry over" is no date.
    """
    found: list[dict] = []
    taken: list[tuple[int, int]] = []
    for kind, pattern in DATE_SHAPES:
        for match in pattern.finditer(text):
            span = match.span()
            if any(span[0] < end and start < span[1] for start, end in taken):
                continue
            g = match.groups()
            month_group = {"day_range": 3, "month_range": 0, "day_month": 1, "month_day": 0}.get(kind)
            if month_group is not None:
                word = g[month_group]
                if capital_months and not word[0].isupper():
                    continue
                if word == "may" and re.match(r"\s+(?:be|carry|get|take|have|also|not|need)\b", text[match.end():], re.I):
                    continue
            year = None
            joiner = ""
            if kind == "iso":
                year, values = int(g[0]), [(int(g[1]), int(g[2]))]
            elif kind == "numeric":
                year, values = int(g[2]), [(int(g[1]), int(g[0]))]
            elif kind == "day_range":
                joiner = g[1]
                month = MONTH_NUMBERS[g[3].lower()]
                year, values = int(g[4]) if g[4] else None, [(month, int(g[0])), (month, int(g[2]))]
            elif kind == "month_range":
                joiner = g[2]
                month = MONTH_NUMBERS[g[0].lower()]
                year, values = int(g[4]) if g[4] else None, [(month, int(g[1])), (month, int(g[3]))]
            elif kind == "day_month":
                year, values = int(g[2]) if g[2] else None, [(MONTH_NUMBERS[g[1].lower()], int(g[0]))]
            else:
                year, values = int(g[2]) if g[2] else None, [(MONTH_NUMBERS[g[0].lower()], int(g[1]))]
            taken.append(span)
            found.append({"span": span, "dates": [(year, m, d) for m, d in values], "joiner": joiner.lower()})
    return sorted(found, key=lambda item: item["span"])


def without(text: str, spans: Iterable[tuple[int, int]], filler: str = " date ") -> str:
    pieces, last = [], 0
    for start, end in sorted(spans):
        pieces.extend((text[last:start], filler))
        last = end
    pieces.append(text[last:])
    return "".join(pieces)


TENS = {w: v for w, v in NUMBER_WORDS.items() if v >= 20}
_NUMBER_WORD = (
    r"(?:(?:" + "|".join(TENS) + r")(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?|"
    + "|".join(sorted((w for w, v in NUMBER_WORDS.items() if v < 20), key=len, reverse=True)) + r")"
)
DAY_COUNT = re.compile(
    r"(?<![\w.])(?P<count>half(?:\s+(?:a|of\s+a))?|a\s+couple(?:\s+of)?|\d+(?:\.\d+)?|" + _NUMBER_WORD + r"|an|a)"
    r"(?P<half>\s+and\s+a\s+half)?[\s-]*"
    r"(?:(?:more|extra|additional|further|consecutive|straight|full|whole|working|business|annual|leave|paid|holiday)[\s-]+)*"
    r"(?P<unit>days?|weeks?|fortnight)\b(?!'?\s*(?:notice|before|ago|from\s+now|time\b|in\s+advance|a\s+(?:week|year)))",
    re.I,
)


def _count_value(word: str) -> float:
    word = " ".join(word.lower().replace("-", " ").split())
    if word.startswith("half"):
        return 0.5
    if word.startswith("a couple"):
        return 2.0
    if word in ("a", "an"):
        return 1.0
    if word[0].isdigit():
        return float(word)
    return float(sum(NUMBER_WORDS[part] for part in word.split()))


def day_counts(question: str) -> list[float]:
    """Working days asked about. A week is five working days."""
    counts: list[float] = []
    for match in DAY_COUNT.finditer(question):
        before = question[: match.start()].lower()
        if re.search(r"\b(?:in|within|after|every|per|once|twice)\s+$", before):
            continue
        value = _count_value(match.group("count")) + (0.5 if match.group("half") else 0.0)
        unit = match.group("unit").lower()
        value *= 10 if unit == "fortnight" else 5 if unit.startswith("week") else 1
        if value not in counts:
            counts.append(value)
    if not counts:
        if re.search(r"\b(?:next|this|the\s+whole|the\s+full)\s+week\s+off\b|\btake\s+next\s+week\b", question, re.I):
            counts.append(5.0)
        elif re.search(r"\b(?:monday|tuesday|wednesday|thursday|friday|tomorrow)\s+off\b|\btake\s+tomorrow\b", question, re.I):
            counts.append(1.0)
    return counts


def _next_date(month: int, day: int, today: date) -> date | None:
    """The next time this day of the year comes round, today included."""
    for year in range(today.year, today.year + 5):
        try:
            candidate = date(year, month, day)
        except ValueError:
            continue
        if candidate >= today:
            return candidate
    return None


_NEGATIVE = re.compile(r"(?<![\w.])(?<!\d )[-−]\d+(?:\.\d+)?[\s-]*(?:working\s+)?days?\b", re.I)
_BARE_COUNT = re.compile(
    r"\bif\s+i\s+(?:take|took|book|use)\s+(\d+(?:\.\d+)?)(?![\d/.:-])(?!(?:st|nd|rd|th)\b)"
    r"(?!\s*(?:of\s+)?(?:jan|feb|mar|apr|may\b|jun|jul|aug|sep|oct|nov|dec|week|day|month|hour|%))",
    re.I,
)
_RANGE_JOINER = re.compile(r"^\s*(?:-|–|to|until|till|through)\s*$", re.I)


def asked_counts(question: str) -> list[float]:
    """day_counts, plus a bare number as in "if I take 20"."""
    return day_counts(question) or [float(n) for n in _BARE_COUNT.findall(question)][:1]


def _range_end(question: str, dates: list[dict], start: date) -> date | None:
    """The last date of a written range such as "24 Dec to 2 Jan"."""
    first = dates[0]
    if len(dates) == 1 and len(first["dates"]) == 2 and first["joiner"] not in ("and", "&"):
        last = first["dates"][1]
    elif len(dates) == 2 and (
        _RANGE_JOINER.match(question[first["span"][1] : dates[1]["span"][0]])
        or re.search(r"\bbetween\s*$", question[: first["span"][0]], re.I)
    ):
        last = dates[1]["dates"][-1]
    else:
        return None
    year, month, day = last
    try:
        end = date(year, month, day) if year else _next_date(month, day, start)
    except ValueError:
        return None
    return end if end and end >= start else None


def leave_request(question: str, today: date) -> dict:
    """The day count and start date in a "can I take" question. Assumptions are reported."""
    dates = find_dates(question)
    counts = asked_counts(question)
    start, end, problem, assumed, ranged, counted = None, None, None, None, False, False
    if dates:
        written = dates[0]["dates"]
        ranged = len(written) > 1 or len(dates) > 1
        year, month, day = written[0]
        try:
            start = date(year, month, day) if year else _next_date(month, day, today)
        except ValueError:
            start = None
        if start is None:
            problem = "The date in the question is not a real calendar date."
        else:
            end = _range_end(question, dates, start)
            if end and not counts:
                days = weekdays_between(start, end)
                if days:
                    counts, counted = [float(days)], True
            elif not counts and not ranged and re.search(r"\boff\b", question, re.I):
                counts = [1.0]
    month_only = None
    if not dates:
        found = re.search(r"\b(?:in|during|for|this|next|of)\s+(" + "|".join(MONTHS) + r")\b(?:\s+(20\d\d))?", question, re.I)
        if found:
            month = MONTH_NUMBERS[found.group(1).lower()]
            year = int(found.group(2)) if found.group(2) else today.year + (month < today.month)
            month_only = (year, month)
        elif re.search(r"\bnext\s+month\b", question, re.I):
            month_only = (today.year + today.month // 12, today.month % 12 + 1)
    if not dates and not month_only:
        relative = relative_start(question, today)
        if relative:
            start, words = relative
            assumed = words
            if not counts and re.search(r"\boff\b|\btake\s+(?:tomorrow|today)\b", question, re.I):
                counts = [1.0]
    relative_year = None
    if not dates and not month_only and not start and re.search(r"\bnext\s+year\b", question, re.I):
        relative_year = today.year + 1
    if _NEGATIVE.search(question):
        counts, problem = [], "A number of days cannot be negative."
    return {
        "days": counts[0] if counts else None,
        "other_counts": counts[1:],
        "start": start,
        "end": end,
        "ranged": ranged,
        "counted": counted,
        "assumed": assumed,
        "month": month_only,
        "year": relative_year,
        "problem": problem,
    }


# ---- what the question asks of the records ----------------------------------

PERSONAL_TOPICS = ("profile", "approver", "balance", "requests", "period")
TOPIC_ORDER = ("profile", "approver", "balance", "entitlement", "sick", "carry", "can_take", "period", "requests")
FIRST_PERSON = re.compile(r"\b(?:i|i'm|i've|i'll|i'd|my|me|mine)\b", re.I)
OTHER_LEAVE_TYPES = re.compile(
    r"\b(?:unpaid|maternity|paternity|parental|study|exams?|hajj|marriage|wedding|married|bereavement|compassionate|"
    r"funeral|adopt\w*|nursing|pregnan\w*)\b",
    re.I,
)
PROFILE_PATTERNS = compile_all(
    r"\bwho(?:\s+is|'s)\s+my\s+(?:line\s+)?(?:manager|boss|supervisor)\b",
    r"\bmy\s+(?:line\s+)?(?:manager|boss)'s\s+name\b|\bname\s+of\s+my\s+(?:line\s+)?manager\b",
    r"\bwho\s+(?:manages\s+me|do\s+i\s+report\s+to)\b",
    r"\bperson\s+(?:still\s+)?my\s+(?:line\s+)?manager\b|\bmy\s+(?:line\s+)?manager(?:\s+is|\s*,)?\s*person\b",
    r"\b(?:what|which)(?:\s+is|'s)?\s+(?:my\s+(?:department|job\s+title|title|role|position|location|hire\s+date|"
    r"joining\s+date|start\s+date(?!\s+of)|employment\s+type|contract\s+type|(?:work\s+)?e-?mail(?:\s+address)?)|(?:department|team)\s+(?:am\s+i|do\s+i(?:\s+work)?)\s+in)\b",
    r"\bwhen\s+(?:did\s+i\s+(?:join|start(?:\s+(?:here|work(?:ing)?|at\b))?\s*\??$)|was\s+i\s+hired)",
    r"\b(?:what|which)\s+(?:department|team)\s+(?:am\s+i|do\s+i)(?:\s+(?:work|belong|sit))?\s+(?:in|to|part\s+of)\b",
    r"\bhow\s+long\s+have\s+i\s+(?:worked|been\s+(?:here|working|employed|with|at))\b",
    r"\bam\s+i\s+(?:a\s+|on\s+a\s+)?(?:full|part)[- ]?time\b",
    r"\bmy\s+(?:profile|employment\s+details|employee\s+(?:record|details|profile))\b",
    r"^\W*(?:(?:show|tell)\s+(?:me\s+)?)?my\s+(?:line\s+)?(?:department|job\s+title|hire\s+date|manager)\W*$",
)
SICK_WORD = re.compile(r"\b(?:sick(?:ness)?|ill(?:ness)?)\b", re.I)
SICK_PATTERNS = compile_all(
    r"\b(?:left|remain\w*|used|taken|had|so\s+far|this\s+year|available|balance)\b",
    r"\bhow\s+(?:many|much)\b[^?!]*?\b(?:do\s+i\s+(?:get|have|receive)|am\s+i\s+(?:entitled|allowed)|have\s+i|did\s+i|i\s+have)\b",
    r"\bmy\s+sick\s+(?:leave|days?)\b",
    r"\b(?:can|could|may)\s+i\s+(?:still\s+)?(?:take|have|get)\b[^?!]*?\b(?:days?|weeks?)\b",
)
SICK_POLICY_CUES = re.compile(
    r"\b(?:certificate|sick\s+note|doctor|notif\w+|tell|inform|during|what\s+happens|misuse|process|how\s+(?:do|can|should)\s+i|"
    r"if\s+i\s+(?:get|fall|am)\b|submit\w*|when\s+(?:should|do|must|can|am)\b|deadline|appl(?:y|ying)\b|"
    r"deduct\w*|count(?:s|ed)?\s+(?:against|towards|as))",
    re.I,
)
CARRY_PATTERNS = compile_all(
    r"\bcarr(?:y|ied|ying|ies)\b[^.?!]{0,40}?\b(?:over|forward|into|to\s+(?:next|the\s+next|20\d\d)|next\s+year)\b",
    r"\bcarry[- ]?(?:over|forward)\b|\bcarried[- ]?(?:over|forward)\b|\bcarryover\b|\broll(?:s|ed|ing)?[- ]?over\b",
    r"\b(?:lose|losing|forfeit\w*)\b[^.?!]{0,30}?\b(?:leave|days?|holidays?|vacation|balance|entitlement|them)\b",
    r"\b(?:leave|days|holidays?|balance)\b[^.?!]{0,30}?\b(?:expir\w+|lapse\w*)\b|\bexpir\w+\b[^.?!]{0,30}?\b(?:leave|days|holiday)\b",
    r"\b(?:take|bring|move|keep|save|transfer)\b[^.?!]{0,30}?\b(?:into|to|until|for)\s+next\s+year\b(?<!off next year)",
)
CAN_TAKE_PATTERNS = compile_all(
    r"\b(?:can|could|may|shall|will)\s+i\s+(?:(?:still|also|please|actually|then)\s+)?"
    r"(?:take|book|have|get|request|use|apply\s+for|go\s+on|be\s+off|go\s+away)\b",
    r"(?<!do )(?<!does )(?<!would )\bi\s+(?:want|need|plan|intend|wish|hope|am\s+planning|am\s+thinking\s+of)\s+(?:to\s+|on\s+)?"
    r"(?:take|taking|book|booking|have|get|use|be\s+off|go\s+on)\b",
    r"\b(?:i'd\s+like|i\s+would\s+like|i'm\s+planning|i'm\s+thinking\s+of)\b",
    r"(?<!do )\bi\s+(?:want|need)\s+(?=\d|a\s|an\s|one\s|two\s|three\s|four\s|five\s|six\s|ten\s)",
    r"\benough\b",
    r"\bif\s+i\s+(?:take|book|use|have|took)\b",
    r"\b(?:if|whether)\s+i\s+(?:can|could|may)\s+(?:(?:still|also)\s+)?(?:take|book|have|get|use|apply\s+for|be\s+off)\b",
    r"\bis\s+(?:\d+|an?|one|two|three|four|five|six|ten)\s+(?:days?|weeks?|fortnight)\b[^.?!]*?"
    r"\b(?:possible|ok(?:ay)?|fine|feasible|doable)\s+for\s+me\b",
    r"\b(?:is\s+it\s+(?:ok|okay|possible|fine)|am\s+i\s+able|would\s+i\s+be\s+able|am\s+i\s+allowed)\b[^.?!]*?\b(?:take|book|off)\b",
)
LIMIT_QUESTION = re.compile(
    r"\b(?:more\s+than|over|longer\s+than|at\s+least|up\s+to|fewer\s+than|less\s+than|maximum\s+of|in\s+half[- ]days?)\s*"
    r"(?:\d|a\s|half|one\s|two\s)|\bin\s+half[- ]days?\b",
    re.I,
)
REQUEST_PATTERNS = compile_all(
    r"\bmy\s+(?:(?:annual|sick|pending|approved|rejected|upcoming|recent|last|latest|past|next|booked|leave|holiday|"
    r"previous|current|own|all|time[- ]off)\s+)*(?:requests?|applications?|bookings?|history|leaves|holidays|time\s+off)\b",
    r"\bmy\s+(?:upcoming|recent|last|latest|past|next|booked|pending|approved|rejected|previous)\s+(?:(?:annual|sick)\s+)?"
    r"(?:leave|holiday|vacation|day\s+off)\b",
    r"\b(?:pending|approved|rejected)\s+(?:leave\s+)?requests?\b",
    r"\b(?:what|which)\s+(?:leave|holidays?|days)\s+(?:have\s+i|did\s+i|do\s+i\s+have)\b",
    r"\b(?:show|list|see|view|check)\s+(?:me\s+)?(?:all\s+)?(?:my\s+|the\s+)?(?:leave\s+)?(?:requests|history|bookings)\b",
    r"\b(?:is|was|has|have|did)\s+my\b[^.?!]*?\b(?:approved|rejected|pending|declined|accepted)\b",
    r"\b(?:what|which)\s+(?:dates?|days?)\s+(?:did|have|do)\s+i\s+(?:take(?:n)?\s+off|taken|book(?:ed)?|have\s+(?:off|booked))\b",
    r"\bwhen\s+am\s+i\s+(?:next\s+)?off\b|\bwhen\s+did\s+i\s+(?:last\s+)?(?:take|book|have)\b[^.?!]*?\b(?:leave|holiday|off|vacation)\b",
    r"\bwho\s+(?:signed\s+off|authori[sz]ed|ok(?:ay)?ed)\s+(?:on\s+)?my\b",
    r"^\W*(?:(?:show|see|view)\s+(?:me\s+)?)?(?:my\s+)?(?:leave|request)\s+history\W*$",
    r"\b(?:did|has|have)\s+(?:(?:my\s+)?(?:line\s+)?(?:manager|boss)|person)\s+(?:(?:already|yet)\s+)?"
    r"(?:approved?|reject(?:ed)?|declined?|review(?:ed)?|seen?)\b",
    r"\bwho\s+(?:approved|rejected|declined|reviewed)\s+my\b",
    r"\b(?:approved|rejected|declined|reviewed)\s+by\s+person\b",
    r"\b(?:requests?|leave)\s+(?:did|has)\s+person\s+(?:approve|reject|decline|review)",
    r"\bperson\s+(?:(?:already|ever|yet)\s+)?(?:approved?|reject(?:ed)?|declined?|review(?:ed)?|seen?)\s+(?:my|any|all)\b",
    r"\bstatus\s+of\s+(?:my|the)\b|\b(?:request|leave)\s+status\b",
    r"\bwhen\s+(?:is|was)\s+my\s+(?:next|last)\b",
    r"\b(?:do|did)\s+i\s+have\s+(?:any\s+|a\s+)?(?:(?:leave|holiday)\s+)?(?:pending|upcoming|approved|rejected|booked)\b",
    r"\bdo\s+i\s+have\s+(?:any\s+)?(?:leave|holidays?|time\s+off)\s+(?:booked|coming)\b",
    r"\bhave\s+i\s+(?:got\s+)?(?:any\s+(?:leave|holiday|requests?)|booked)\b",
    r"^\W*(?:any\s+)?(?:pending|my)\s+requests?\W*$",
    r"\b(?:which|what|any)\b[^.?!]*\brequests?\b[^.?!]*\b(?:waiting|awaiting|outstanding)\b",
    r"\bwhy\s+(?:is|was|are|were|has|have)\b[^.?!]*?\bmy\b[^.?!]*?\b(?:pending|rejected|declined|approved)\b"
    r"(?!\s+(?:leave|requests?|holidays?)\b)",
)
REQUEST_POLICY_CUES = re.compile(
    r"\b(?:how\s+(?:do|can|should|long)|how\s+to|(?:can|may|should)\s+i(?!\s+(?:see|view|check|get\s+a\s+list))|what\s+happens|"
    r"do\s+i\s+need|am\s+i\s+allowed|notice|process|who\s+approves|respond|if\s+i|deadline|have\s+to|why|"
    r"(?:can|may|could|should|would)\s+(?:my\s+(?:line\s+)?(?:manager|boss)|the\s+(?:company|manager|employer)|hr|contextiq)|"
    r"(?:can|could|may|might)\s+(?:my|a|the)\s+(?:[\w-]+\s+){0,3}?be|"
    r"(?:is|are)\s+(?:(?:my|the)\s+(?:line\s+)?(?:manager|boss|company|employer)|hr|contextiq)\s+(?:allowed|able|permitted|entitled))\b",
    re.I,
)
BALANCE_PATTERNS = compile_all(
    r"\bmy\s+(?:(?:annual|leave|holiday|vacation|current|remaining)\s+)*balance\b",
    r"^\W*(?:(?:show|check|get)\s+(?:me\s+)?)?(?:(?:my|the)\s+)?(?:(?:annual|leave|holiday|vacation)\s+)*balance(?:\s+(?:please|pls))?\W*$",
    r"\bhow\s+(?:many|much)\b[^.?!]*?\b(?:do|does|have)\s+i\s+(?:(?:still|currently|actually|now)\s+)?(?:have|got)\b(?!\s+to\b)",
    r"\bhow\s+(?:many|much)\b[^.?!]*?\b(?:have\s+i|did\s+i|i\s+have|i've)\s+(?:(?:already|actually)\s+)?(?:used?|taken?|booked|spent|had|got)\b(?!\s+to\b)",
    r"\bhow\s+(?:many|much)\b[^.?!]*?\b(?:days?|leave|holidays?|vacation|pto)\b[^.?!]{0,30}?\b(?:left|remain(?:ing|s)?)\b",
    r"^\W*(?:(?:annual|leave|holiday|vacation)\s+)*days?\s+(?:left|remaining)\W*$",
    r"\b(?:leave|holidays?|vacation|days?)\s+(?:do\s+i\s+have\s+)?(?:left|remaining)\b(?!\s+to\b)",
    r"\bmy\s+(?:remaining|unused|used)\b|\bmy\s+pending\s+(?:days|leave)\b|\bpending\s+days\b",
    r"\b(?:days?|leave)\s+(?:are|is)\s+(?:still\s+)?pending\b",
    r"\b(?:days?|leave|holidays?)\s+(?:that\s+)?i\s+(?:still\s+|currently\s+)?have\b(?!\s+(?:to|been|booked)\b)",
    r"\bhow\s+(?:many|much)\s+(?:pto|(?:leave|holiday|vacation)(?:\s+days)?)\s+have\s+i\s+got\b",
    r"\bwhat(?:'s|\s+is)?\s+(?:my\s+)?(?:left|remaining)\b",
    r"\bdo\s+i\s+(?:still\s+)?have\s+(?:any\s+)?(?:annual\s+)?(?:leave|days|holidays?|vacation)(?:\s+days)?(?:\s+(?:left|remaining))?\s*(?:\?|$)",
    r"\bhow\s+(?:many|much)\b[^.?!]*?\b(?:can|could)\s+i\s+still\s+(?:book|take|request)\b(?!\s+(?:in|during|for|from|on)\b)",
)
BALANCE_POLICY_CUES = re.compile(
    r"\b(?:what\s+happens|deduct\w*|count(?:s|ed)?\s+(?:against|towards|as)|public\s+holidays?|how\s+(?:do|can|is)|why|accru\w*|"
    r"notice|submit|respond)\b",
    re.I,
)
PENDING_COUNTS = re.compile(
    r"\b(?:do|does|are|is|will|have)\b[^.?!]*\bmy\s+pending\b[^.?!]*\b(?:count(?:ed)?|deducted|reduce|come\s+off|taken\s+off)\b",
    re.I,
)
APPROVER_PATTERNS = compile_all(
    r"\bwho(?:\s+is|'s)\s+my\s+(?:leave\s+)?approver\b",
    r"^\W*(?:(?:show|tell)\s+(?:me\s+)?)?my\s+(?:leave\s+)?approver\W*$",
)
# Questions about what the records show for one month, week, date or year.
PERIOD_PATTERNS = compile_all(
    r"\bhow\s+(?:many|much)\b[^.?!]*?\b(?:did|have|had)\s+i\b[^.?!]*?\b(?:take|taken|use|used|had|have|book|booked|spent|got)\b",
    r"\bhow\s+(?:many|much)\b[^.?!]*?\b(?:i\s+(?:have\s+)?(?:took|taken|used|booked|had)|i've\s+(?:taken|used|booked|had))\b",
    r"\b(?:did|have)\s+i\s+(?:(?:already|actually|ever)\s+)?(?:take|taken|use|used|book|booked|have|had|got)\b",
    r"\bdo\s+i\s+have\b[^.?!]*?\b(?:leave|holidays?|vacation|booked|time\s+off|days?\s+off|requests?|anything)\b",
    r"\bam\s+i\s+(?:booked\s+)?(?:off|on\s+(?:leave|holiday|vacation)|away)\b",
    r"\b(?:show|list|see|view|what|which|check|any)\b[^.?!]*?\bmy\b[^.?!]*?\b(?:requests?|leaves?|holidays?|bookings?|time\s+off|days\s+off)\b",
    r"\b(?:what|which)\s+(?:dates?|days?|leave)\s+(?:did|have|do|am)\s+i\b",
    r"^\W*(?:(?:show|list)\s+(?:me\s+)?)?my\s+(?:\w+\s+){0,2}?(?:requests?|leave|holidays?)\b",
    r"\bmy\s+(?:leave|requests?|holidays?)\s+(?:in|on|for|from|during)\b",
)
NOT_A_PERIOD_QUESTION = re.compile(
    r"\b(?:(?:can|could|may|should|will|would)\s+i|left|remain\w*|balance|notice|carr(?:y|ied)|expir\w*|lose|entitle\w*|"
    r"certificate|policy|if\s+i|do\s+i\s+(?:need|have\s+to)|allowed|how\s+(?:do|can|should|to)|what\s+happens|cancel\w*|"
    r"chang\w+|resign\w*|paid)\b",
    re.I,
)
ENTITLEMENT_PATTERNS = compile_all(
    r"\bmy\s+(?:annual\s+(?:leave\s+)?|leave\s+|holiday\s+)?(?:entitlement|allowance)\b",
    r"\bhow\s+(?:many|much)\b[^.?!]*?\b(?:do\s+i\s+(?:get|receive)|am\s+i\s+(?:entitled|allowed|due)|is\s+my\s+(?:\w+\s+){0,2}(?:entitlement|allowance))\b",
    r"\bam\s+i\s+entitled\s+to\s+(?:\d+|annual)",
)
RECORD_PATTERNS = compile_all(
    r"\bmy\s+(?:leave\s+)?records?\b",
    r"\b(?:about|summary\s+of|overview\s+of|show(?:\s+me)?|check)\s+my\s+(?:annual\s+)?leave\b(?!\s+(?:policy|entitlement|request))",
    r"^\W*what(?:'?s|\s+is)\s+my\s+(?:annual\s+)?leave\W*$",
)


def _as_self(question: str, own_name: str) -> str:
    """The user's own name rewritten as "my" or "i", so one set of patterns covers both."""
    text = straight(question)
    names = [n for n in (" ".join(own_name.split()), *own_name.split()) if len(n) > 1]
    for name in names:
        flags = 0 if name.casefold() in EVERYDAY_NAMES else re.I
        text = re.sub(rf"\b{re.escape(name)}'s\b", "my", text, flags=flags)
        text = re.sub(rf"\b(does|do|has|did|is|can|will|for|of)\s+{re.escape(name)}\b", r"\1 i", text, flags=flags)
    return text


def record_topics(question: str, own_name: str = "") -> list[str]:
    """Which parts of the signed-in employee's records the question asks about."""
    text = _as_self(question, own_name)
    first = bool(FIRST_PERSON.search(text))
    other_type = bool(OTHER_LEAVE_TYPES.search(text))
    topics: set[str] = set()
    if matches_any(PROFILE_PATTERNS, text):
        topics.add("profile")
    sick = bool(SICK_WORD.search(text)) and not SICK_POLICY_CUES.search(text) and matches_any(SICK_PATTERNS, text)
    about_figures = re.search(r"\b(?:left|remain\w*|used|taken|entitle\w*|paid)\b", text, re.I)
    if re.search(r"\bsick(?:\s+leave)?\s+(?:requests?|applications?|bookings?|history)\b", text, re.I) and not about_figures:
        sick = False  # a list of requests, not the sick-day figures
    if sick and (first or re.search(r"\b(?:left|remaining)\b", text, re.I)):
        topics.add("sick")
    if first and not SICK_WORD.search(text) and matches_any(CARRY_PATTERNS, text) and not re.search(r"\bcertificate\b", text, re.I):
        topics.add("carry")
    month_or_later = re.search(r"\b(?:in|during)\s+(?:" + "|".join(MONTHS) + r")\b|\bnext\s+(?:week|month)\b", text, re.I)
    if (
        not other_type and not SICK_WORD.search(text) and "carry" not in topics
        and not LIMIT_QUESTION.search(text) and matches_any(CAN_TAKE_PATTERNS, text)
        and (
            asked_counts(text) or find_dates(text) or month_or_later or _NEGATIVE.search(text)
            or re.search(r"\benough\b[^.?!]*\b(?:leave|days?|holidays?|balance)\b", text, re.I)
            or re.search(r"\b(?:tomorrow|(?:next|this)\s+week|(?:mon|tues|wednes|thurs|fri)day)\b[^.?!]*\boff\b|\boff\b[^.?!]*\b(?:tomorrow|(?:next|this)\s+week|(?:mon|tues|wednes|thurs|fri)day)\b", text, re.I)
        )
    ):
        topics.add("can_take")
    strong = re.search(r"\b(?:status|show|list|see|view|which|do\s+i\s+have|have\s+i|any\s+pending|who\s+approved)\b", text, re.I)
    strong = strong or re.search(r"^\W*why\s+(?:is|was|are|were|has|have)\b[^.?!]*?\bmy\b[^.?!]*?\b(?:pending|rejected|declined)\b", text, re.I)
    if matches_any(REQUEST_PATTERNS, text) and (strong or not REQUEST_POLICY_CUES.search(text)):
        topics.add("requests")
    if matches_any(BALANCE_PATTERNS, text) and not BALANCE_POLICY_CUES.search(text) and not other_type:
        about_sick = SICK_WORD.search(text) and not re.search(r"\b(?:annual|holidays?|vacation|balance)\b", text, re.I)
        if not about_sick and not (topics & {"carry", "can_take"}):
            topics.add("balance")
    if (
        not other_type and not SICK_WORD.search(text) and matches_any(ENTITLEMENT_PATTERNS, text)
        and re.search(r"\b(?:leave|days?|holidays?|vacation|entitlement|allowance|pto)\b", text, re.I)
        and not re.search(r"\b(?:notice|paid\s+out|encash\w*|terminat\w*|resign\w*|public\s+holidays?)\b", text, re.I)
        and not (topics & {"carry", "can_take"})
    ):
        topics.add("entitlement")
    if matches_any(APPROVER_PATTERNS, text):
        topics.add("approver")
    if PENDING_COUNTS.search(text) and not SICK_WORD.search(text):
        topics.add("balance")
    if not topics and matches_any(RECORD_PATTERNS, text) and not REQUEST_POLICY_CUES.search(text):
        topics.update(("balance", "requests"))
    if first and not other_type and not (topics & {"carry", "can_take", "entitlement"}) and _about_a_period(text):
        both = re.search(r"\bhow\s+(?:many|much)\b[^.?!]*?\bdo\s+i\s+have\s*(?:,|and\b)", text, re.I)
        topics -= {"requests", "sick"} if both else {"balance", "requests", "sick"}
        topics.add("period")
    elif "sick" in topics and status_asked(text):  # name the request, not only the sick-day figures
        topics.remove("sick")
        topics.add("requests")
    return [t for t in TOPIC_ORDER if t in topics]


def _about_a_period(text: str) -> bool:
    """True for a question about the records in a named period, or the status of a dated request."""
    if NOT_A_PERIOD_QUESTION.search(text):
        return False
    status = status_asked(text)
    if not status and not matches_any(PERIOD_PATTERNS, text):
        return False
    period = read_period(text, date(2000, 6, 15), find_dates(text))  # only whether one is named
    if period is None:
        return False
    if re.search(r"\bthis\s+year\b", text, re.I):
        # The balance and sick answers already cover annual and sick figures for the year.
        return bool(re.search(r"\b(?:total|altogether|off|taken|had)\b", text, re.I)) and not (
            SICK_WORD.search(text) or re.search(r"\bannual\b|\brequests?\b", text, re.I)
        )
    return True


def asks_own_records(question: str) -> bool:
    """True when a signed-out question clearly asks for the user's own records."""
    if re.search(r"\b(?:cash(?:ed)?\s+(?:out|in)|encash\w*|paid\s+(?:out|for)|pay(?:ment)?\s+(?:out|for)|quit\w*|resign\w*|terminat\w*|leave\s+the\s+company)\b", question, re.I):
        return False
    if re.search(r"\bwould\s+i\s+have\s+(?:left|remaining)\b", question, re.I):
        return True
    topics = record_topics(question)
    if set(topics) & set(PERSONAL_TOPICS):
        return bool(FIRST_PERSON.search(question))
    if "sick" in topics:
        return bool(re.search(r"\b(?:left|remaining|have\s+i|i\s+have|used|taken)\b", question, re.I))
    return "carry" in topics and bool(re.search(r"\bmy\s+remaining\b", question, re.I))
