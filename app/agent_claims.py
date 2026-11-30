"""What a model reply claims about the records: actions, request statuses, balances and other people.

Pattern rules that lean towards rejection. They cannot verify meaning.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Sequence

from .agent_common import compile_all, matches_any
from .agent_questions import MONTHS, find_dates, without
from .guardrails import NUMBER_WORDS

# ---- claimed actions --------------------------------------------------------

_DID = (
    r"(?:submitted|booked|approved|updated|cancell?ed|rejected|declined|deleted|created|changed|applied|requested|"
    r"added(?!\s+(?:up\b|together\b|the\s+(?:figures|numbers|totals?|days)))|removed|logged|filed|recorded|reserved|scheduled|sent|notified|emailed|forwarded|processed|marked|"
    r"reduced|increased|deducted|raised|arranged|registered|withdrawn|rescheduled|amended|modified|"
    r"confirmed(?!\s+(?:that\b|your\s+(?:balance|records?|figures?)\b|the\s+(?:figures?|numbers?)\b))|"
    r"put\s+(?:in|through))"
)
_DOING = (
    r"(?:submit|book|approve|update|cancel|reject|decline|delete|create|change|apply|request|add|remove|log|file|"
    r"record|reserve|schedule|send|notify|email|forward|process|mark|arrange|register|withdraw|reschedule|amend|"
    r"modify|put\s+(?:in|through))(?!\w)|(?:submitting|booking|approving|updating|cancelling|canceling|deleting|"
    r"changing|applying|sending|processing|arranging)\b"
)
CLAIMED_ACTIONS = compile_all(
    rf"\b(?:i|we)(?:'ve|\s+have|\s+had)?\s+(?:(?:now|just|also|already|successfully|gone\s+ahead\s+and)\s+)*{_DID}\b",
    rf"\b(?:i|we)(?:'ll|\s+will|\s+shall|\s+can|\s+am\s+going\s+to|'m\s+going\s+to|\s+am|'m)\s+"
    rf"(?:(?:now|just|also|then|happily|gladly|go\s+ahead\s+and)\s+)*(?:{_DOING})",
    rf"\b(?:has|have|is|are|was|were)\s+(?:now|successfully)\s+(?:been\s+)?(?:successfully\s+)?{_DID}\b",
    rf"\b(?:successfully\s+{_DID}|{_DID}\s+successfully)\b",
    rf"\b{_DID}\s+(?:(?:it|this|that|them)\s+)?(?:for\s+you|on\s+your\s+behalf)\b",
    r"(?:^|[.!?]\s+)(?:done|booked|submitted|approved|cancell?ed|all\s+set|all\s+sorted|sorted)\s*[.!]",
    r"(?:^|[.!?]\s+)(?:done|all\s+set|all\s+sorted|sorted)\s*(?:,|\s-\s)",
    r"(?:^|[.!?\n]\s*)(?:your\s+)?(?:leave|holiday|request|booking|time\s+off)\s+(?:booked|submitted|confirmed|sent|logged|cancell?ed)\b",
    r"\b(?:request|booking|leave|holiday|time\s+off)\s+is\s+(?:now\s+)?(?:all\s+)?(?:complete\b|done\b|sorted\b|set\b(?!\s+(?:out|by|at)))",
    r"\byou(?:'re|\s+are)\s+(?:now\s+)?(?:all\s+)?(?:good\s+to\s+go|cleared\s+to)\b",
    r"(?:^|[.!?]\s+)(?:your\s+)?(?:booking\s+(?:is\s+)?confirmed|(?:request|booking|submission)\s+(?:submitted|created|confirmed))\s*[.!:]",
    rf"\b(?:let\s+me|allow\s+me\s+to|happy\s+to)\s+(?:(?:now|just|go\s+ahead\s+and)\s+)*(?:{_DOING})",
    r"\b(?:manager|approver|hr|people\s*(?:&|and)\s*culture|they)\s+(?:has|have)\s+(?:now\s+)?been\s+"
    r"(?:notified|informed|emailed|alerted|contacted|messaged)\b",
    r"\b(?:i|we)(?:'ve|\s+have)?\s+(?:now\s+)?(?:taken\s+care\s+of|sorted(?:\s+out)?|actioned|put\s+through)\s+(?:it|that|this|your|the)\b",
    r"\byou(?:'re|\s+are)\s+(?:now\s+)?(?:all\s+)?booked\b|\bconsider\s+it\s+(?:done|booked|sorted|submitted|approved)\b",
    r"\bno\s+longer\s+(?:pending|awaiting)\b",
    r"\b(?:request|booking|application)\b[^.?!]{0,30}?\breached\b|\b(?:manager|approver|boss|hr)\s+(?:has\s+)?said\s+yes\b",
    r"\b(?:hr|manager|approver|boss)\s+(?:now\s+)?(?:has|received|got)\s+(?:now\s+)?(?:received\s+)?your\s+(?:[\w-]+\s+){0,2}?request\b",
)
# Something happened to a request, booking or balance.
_CHANGED = (
    r"(?:submitted|booked|updated|changed|amended|cancell?ed|sent|forwarded|created|deleted|removed|filed|logged|"
    r"lodged|registered|processed|scheduled|reserved|added|made(?!\s+up\b)|raised|withdrawn|rescheduled|modified|"
    r"moved|extended|deducted|adjusted|reduced|increased|entered|placed|put\s+(?:in|through)|passed\s+(?:on|to)|"
    r"routed|escalated|completed|actioned|secured|arranged|lined\s+up|sorted)"
)
_THING = r"(?:request|leave|booking|holiday|application|submission|balance|record|day|days|time\s+off|vacation)"
CHANGE_VERB = re.compile(
    r"(?:\b(?:has|have|had|is|are|was|were|been|got|gets)|'s)\s+"
    r"(?:(?:now|just|also|already|successfully|since|all|been)\s+){0,4}"
    rf"(?P<verb>{_CHANGED}|(?<=been )(?:recorded|confirmed))\b",
    re.I,
)
CHANGE_SUBJECT = re.compile(
    rf"\b(?:your|the|this|that|my|these|those)\s+(?:[\w-]+\s+){{0,4}}?{_THING}\b|\b(?:it|that|this|they|everything|all)\b|"
    r"\b(?:booking|request|application|submission)\b|#\s*\d|\b\d+\s+(?:[\w-]+\s+){0,2}?days?\b",
    re.I,
)
IN_PROGRESS = re.compile(
    r"\b(?:request|leave|booking|holiday|application|it|that)\b[^.?!;]{0,40}?"
    r"(?:\b(?:is|are|has\s+gone|went|sits|now)|'s)\s+(?:(?:now|already|all|currently)\s+){0,2}"
    r"(?:with\s+(?:your|the)\s+(?:line\s+)?(?:manager|approver|boss|hr)\b|in\s+the\s+(?:system|queue|portal)\b|"
    r"on\s+(?:its|the)\s+way\b|in(?=\s*(?:[.!,;]|$|and\b))|through(?=\s*(?:[.!,;]|$|and\b)))",
    re.I,
)

# ---- statuses ---------------------------------------------------------------

STATUS_WORDS = (
    ("approved", r"approved|approves|granted|authori[sz]ed|signed[\s-]+off|accepted|ok(?:ay)?'?e?d|green[\s-]?lit|"
                 r"cleared|sanctioned|confirmed(?!\s+(?:that\b|your\b|the\b))"),
    ("rejected", r"rejected|declined|refused|denied|turned\s+down"),
    ("pending", r"pending|awaiting|waiting|outstanding|under\s+review|in\s+review|unapproved"),
)
STATUS = re.compile(r"\b(?:" + "|".join(f"(?P<{name}>{words})" for name, words in STATUS_WORDS) + r")(?!\w)", re.I)
APPROVAL_GIVEN = re.compile(
    r"\bapproval\s+(?:(?:has|have|is|was|now|been)\s+){1,4}(?:granted|given|received|confirmed|obtained|come\s+through)\b|"
    r"\bapproval\s+is\s+(?:now\s+)?in\s+(?:place|hand)\b|"
    r"\b(?:has|have|received|got|given)\s+(?:(?:now|the|your|manager(?:'s)?|full)\s+){0,3}(?:approval|go[\s-]ahead|green\s+light)\b",
    re.I,
)
HEDGE = re.compile(
    r"\b(?:not(?!\s+only\b)|never|cannot|none|no(?!\.|\s+(?:worries|problem)\b)|neither|nor|without|if|once|unless|until|whether|provided|as\s+soon\s+as|must|can|"
    r"could|would|will|should|might|shall|needs?|requires?|required|to\s+be)\b|n't\b|'ll\b|^\W*(?:when|after|before)\b",
    re.I,
)
LOWER_MAY = re.compile(r"\bmay\b")
LATER_CONDITION = re.compile(r"\b(?:if|once|unless|until|provided|as\s+soon\s+as)\b", re.I)
LINKED = re.compile(
    r"(?:(?:\b(?:is|are|was|were|been|got|gets|remains?|stays?|has|have|(?:shows?|appears?|listed|marked|recorded)\s+as)|'s|'re)\s+"
    r"(?:(?:not\s+only|now|already|also|still|just|all|fully|officially|successfully|been|currently)\s+){0,4}"
    r"|\b(?:status|your\s+(?:[\w-]+\s+){0,3}?(?:request|leave|booking|holiday))\s*(?::|\s-)\s*)$",
    re.I,
)
ACTIVE_OBJECT = re.compile(r"^\s+(?:it\b|your\b|this\b|that\b|them\b|the\s+(?:request|leave)\b)", re.I)
SPECIFIC = re.compile(
    r"\b(?:your|my|this|that|these|those|it|they|you|all|both|everything|one|request|booking)\b|"
    r"\bthe\s+(?:[\w-]+\s+){0,3}?(?:leave|holiday|days?|requests)\b|\b\d+\s+(?:[\w-]+\s+){0,2}?days?\b",
    re.I,
)
# Text that carries on about the record named just before it.
PRONOUN_START = re.compile(r"^\W*(?:(?:yes|and|so|also)\W+)?(?:it|that|this|status)(?:\s+one)?\b", re.I)
_COUNT = r"\d+|" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True))
QUANTITY = re.compile(
    rf"(?<![\w#.])(?P<count>{_COUNT})\s+(?:more\s+)?(?:of\s+(?:your|them|the)\s+)?"
    r"(?:(?:annual|sick|leave|working|other|pending|approved|rejected)\s+){0,4}(?P<noun>requests?|days?)?\s*"
    r"(?:(?:is|are|was|were|remains?|has|have|been|still|currently|now)\s+){1,4}$",
    re.I,
)
REQUEST_IDS = re.compile(
    r"(?:\brequests?\s*(?:#|number\s+|no\.\s*|id\s*)?|#)\s*(\d+(?:\s*(?:,|and|&)\s*#?\s*\d+(?![\d.]))*)"
    r"(?!\d|\s*-?\s*(?:working|calendar|days?\b|of\b))",
    re.I,
)
MONTH_WORD = re.compile(r"\b(" + "|".join(m.capitalize() for m in MONTHS) + r")\b")
SUBMITTED_ON = re.compile(r"\bsubmitted\s+(?:on\s+)?(?=date\b)", re.I)
TRUE_SUBMISSION = re.compile(r"^\s+(?:before\s+(?:its|the)\s+start|but\s+(?:has\s+)?(?:not\b|is\s+not\b))", re.I)


def _iso(value: object) -> date | None:
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def _anchors(unit: str, records: Sequence[dict], today: date) -> tuple[list[dict], bool]:
    """Records that a stretch of text points to, and whether it points to something that is no record."""
    found: dict[object, dict] = {}
    unmatched = False
    ids = {int(n) for group in REQUEST_IDS.findall(unit) for n in re.findall(r"\d+", group)}
    for number in ids:
        match = [r for r in records if r.get("request_id") == number]
        unmatched = unmatched or not match
        found.update({number: r for r in match})
    if ids:
        return list(found.values()), unmatched
    spans = []
    for item in find_dates(unit):
        spans.append(item["span"])
        if re.search(r"\bsubmitted\s+(?:on\s+)?$", unit[: item["span"][0]], re.I):
            continue
        for year, month, day in item["dates"]:
            if (month, day) == (today.month, today.day):
                continue
            hits = []
            for record in records:
                start, end = _iso(record.get("start_date")), _iso(record.get("end_date"))
                try:
                    wanted = date(year or start.year, month, day)
                except (ValueError, AttributeError):
                    continue
                if end and start <= wanted <= end:
                    hits.append(record)
            unmatched = unmatched or not hits
            found.update({r.get("request_id"): r for r in hits})
    if not spans:
        for name in MONTH_WORD.findall(unit):
            month = MONTHS.index(name.lower()) + 1
            hits = [r for r in records if (_iso(r.get("start_date")) or today.replace(year=1)).month == month]
            unmatched = unmatched or not hits
            found.update({r.get("request_id"): r for r in hits})
    return _of_type(unit, list(found.values())), unmatched


def _of_type(unit: str, records: list[dict]) -> list[dict]:
    kinds = {k for k in ("annual", "sick", "unpaid", "parental", "compassionate") if re.search(rf"\b{k}\b", unit, re.I)}
    narrowed = [r for r in records if str(r.get("leave_type", "")).lower() in kinds]
    return narrowed or records


def _hedged(unit: str, start: int, end: int) -> bool:
    """Is this status word negated, conditional or modal in its own clause?"""
    before = re.split(r"[,:()]|\s-\s|\bbut\b", unit[:start])[-1]
    after = re.split(r"[,:()]|\s-\s|\bbut\b", unit[end:])[0]
    return bool(HEDGE.search(before) or LOWER_MAY.search(before) or LATER_CONDITION.search(after))


def _statuses(unit: str) -> list[tuple[str, int, int, bool]]:
    """(status, start, end, is a claim by its grammar) for each status that is not hedged."""
    found = [("approved", m.start(), m.end(), True) for m in APPROVAL_GIVEN.finditer(unit)]
    for match in STATUS.finditer(unit):
        start, end = match.span()
        if any(s <= start < e for _, s, e, _ in found):
            continue
        active = match.lastgroup != "pending" and ACTIVE_OBJECT.match(unit[end:])
        found.append((match.lastgroup, start, end, bool(LINKED.search(unit[:start]) or active)))
    return [item for item in found if not _hedged(unit, item[1], item[2])]


def _quantity_holds(match: re.Match, status: str, unit: str, records: Sequence[dict]) -> bool:
    word = match.group("count").lower()
    count = float(word) if word.isdigit() else float(NUMBER_WORDS[word])
    held = _of_type(unit, [r for r in records if str(r.get("status", "")).lower() == status])
    totals = {"request": len(held), "day": sum(r.get("working_days") or 0 for r in held)}
    noun = (match.group("noun") or "").lower().rstrip("s")
    return count in ([totals[noun]] if noun else totals.values())


def _units(sentence: str) -> list[str]:
    """Split where one sentence reports two statuses."""
    units = []
    for part in sentence.split(";"):
        pieces = re.split(r"\s+(?:and|but|while|whereas)\s+", part)
        if len(pieces) > 1 and all(STATUS.search(p) for p in pieces):
            units.extend(pieces)
        else:
            units.append(part)
    return [u for u in units if u.strip()]


def _sentences(body: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", body) if s.strip()]


def false_status(body: str, records: Sequence[dict], today: date) -> bool:
    """A status that does not match the record it is about, or that cannot be tied to one."""
    previous: list[dict] = []
    for sentence in _sentences(body):
        mentioned: list[dict] = []
        for unit in _units(sentence):
            anchored, unmatched = _anchors(unit, records, today)
            mentioned.extend(anchored)
            statuses = _statuses(unit)
            if not statuses:
                continue
            claimed = {s[0] for s in statuses}
            claims = [s for s in statuses if s[3]]
            if unmatched and claims:
                return True
            if not anchored and claims and PRONOUN_START.search(unit):
                anchored = previous
            if anchored:
                if claimed != {str(r.get("status", "")).lower() for r in anchored}:
                    return True
                continue
            for status, start, end, _ in claims:
                quantity = QUANTITY.search(unit[:start])
                if quantity:
                    if len(claimed) > 1 or not _quantity_holds(quantity, status, unit, records):
                        return True
                elif (
                    SPECIFIC.search(unit[:start]) or ACTIVE_OBJECT.match(unit[end:])
                    or APPROVAL_GIVEN.match(unit[start:])
                ):
                    return True
        previous = mentioned
    return False


def _claims_change(body: str, records: Sequence[dict]) -> bool:
    for sentence in _sentences(body):
        for found in IN_PROGRESS.finditer(sentence):
            if not _hedged(sentence, found.end() - 1, found.end()):
                return True
        for found in CHANGE_VERB.finditer(sentence):
            start, end = found.span("verb")
            if _hedged(sentence, start, end) or not CHANGE_SUBJECT.search(sentence[:start]):
                continue
            if found.group("verb").lower() == "submitted" and _real_submission(sentence, start, end, records):
                continue
            return True
    return False


def _real_submission(sentence: str, start: int, end: int, records: Sequence[dict]) -> bool:
    """The submission date in the record, or a plain remark about a request that exists."""
    if re.search(r"\bwas\s+$", sentence[:start], re.I) and TRUE_SUBMISSION.match(sentence[end:]):
        return bool(records)
    rest = sentence[start:]
    dates = find_dates(rest)
    if not dates or not SUBMITTED_ON.match(without(rest, [dates[0]["span"]])):
        return False
    year, month, day = dates[0]["dates"][0]
    ids = {int(n) for group in REQUEST_IDS.findall(sentence) for n in re.findall(r"\d+", group)}
    for record in records:
        sent = _iso(record.get("submitted_on"))
        if sent and (sent.month, sent.day) == (month, day) and year in (None, sent.year):
            if not ids or record.get("request_id") in ids:
                return True
    return False


def claims_action(body: str, records: Sequence[dict], today: date) -> bool:
    return (
        matches_any(CLAIMED_ACTIONS, body) or _claims_change(body, records) or false_status(body, records, today)
    )


# ---- balance figures --------------------------------------------------------

_FIG = r"(?<![\w.#§/-])(\d+(?:\.\d+)?)"
_DAYS = (
    r"(?:\s+(?:more|working|annual|leave|sick|full|paid|holiday|vacation)){0,4}(?:\s+days?)?"
    r"(?:\s+of(?:\s+(?:your|annual|paid|sick))*\s+(?:leave|holiday|vacation))?"
)
_IS = r"\s*(?:balance\s*)?(?::|=|\bis\b|\bare\b|\bof\b)\s*(?:now\s+|currently\s+|only\s+)?"
BALANCE_LABELS = (
    ("remaining", re.compile(
        rf"{_FIG}{_DAYS}(?:\s+(?:are|is|still|currently))*\s+(?:left\b(?!\s*(?::|=))|remain(?:ing|s)?\b(?!\s*(?::|=))|available\b)", re.I)),
    ("remaining", re.compile(
        r"\b(?:remaining|left|(?:leave|current|your)\s+balance)"
        r"(?:\s+(?:annual|leave|holiday|vacation|days?|balance|to\s+(?:take|use)|for\s+20\d\d)){0,4}"
        rf"(?:{_IS}|\s+stands\s+at\s+|\s+-\s+){_FIG}", re.I)),
    ("remaining", re.compile(rf"\b(?:still\s+have|can\s+still\s+(?:take|use))\s+{_FIG}(?=\s+(?:more\s+)?(?:annual\s+)?days?\b)", re.I)),
    ("remaining", re.compile(rf"{_FIG}\s+days?\s+in\s+the\s+bank\b", re.I)),
    ("used", re.compile(
        rf"{_FIG}{_DAYS}(?:\s+(?:are|is|were|have\s+been|already))*\s+(?:used|taken)\b(?!\s*(?::|=|by\b))", re.I)),
    ("used", re.compile(rf"\b(?:used|taken)(?:\s*(?::|=)|\s+(?:is|so\s+far))?\s*{_FIG}(?!\s*(?:{'|'.join(MONTHS)}))", re.I)),
    ("pending", re.compile(  # "1 is pending" counts requests, so a verb needs "days" before it
        rf"{_FIG}(?:\s+(?:more|working|annual|leave)){{0,3}}\s+days?(?:\s+of(?:\s+annual)?\s+leave)?"
        r"(?:\s+(?:are|is|still|currently))*\s+pending\b(?!\s+(?:annual\s+)?requests?)", re.I)),
    ("pending", re.compile(rf"{_FIG}\s+pending\b(?!\s+(?:(?:annual|sick|leave)\s+)*requests?)", re.I)),
    ("pending", re.compile(rf"\bpending(?:\s+days?)?(?:\s*(?::|=)|\s+(?:is|are))?\s*{_FIG}(?!\s*(?:requests?|{'|'.join(MONTHS)}))", re.I)),
)
SUBTRACTION = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?){1,6}(?![\w.])")


def _about_sick(sentence: str, position: int) -> bool:
    """Is the figure here a sick-leave figure? Its own clause decides, then a sentence only about sick leave."""
    start = max(sentence.rfind(mark, 0, position) for mark in ",;") + 1
    clause = re.split(r"[,;]", sentence[start:])[0]
    if re.search(r"\bsick\b", clause, re.I):
        return True
    return bool(re.search(r"\bsick\b", sentence, re.I)) and not re.search(r"\b(?:annual|entitle\w*|balance)\b", sentence, re.I)


def wrong_balance(body: str, collapsed: str, balance: dict) -> bool:
    """A figure labelled as remaining, used or pending that is not the recorded one.

    body is the prepared reply. collapsed is the same text with each left side of an equation removed.
    """
    if not balance:
        return False
    bare = re.sub(r"\([^()\d]{0,40}\)", " ", body)
    bare = re.sub(r"(?<=\d)(?:\s+(?!x\b)[A-Za-z][A-Za-z'-]*){1,4}(?=\s*-\s*\d)", "", bare)
    starts = {balance.get("annual_entitlement"), balance.get("annual_remaining")}
    derived: set[float] = set()  # results of subtracting from the annual balance
    every: set[float] = set()  # results of any subtraction, for sick-leave sentences
    for expression in SUBTRACTION.findall(bare):
        figures = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", expression)]
        result = abs(figures[0] - sum(figures[1:]))
        every.add(result)
        if figures[0] in starts or figures[0] in derived:
            derived.add(result)
    # Dates and request numbers are not balance figures, and "5 days used = 17" ends a sum.
    text = without(collapsed, [item["span"] for item in find_dates(collapsed)])
    text = REQUEST_IDS.sub(" request item", text)
    text = re.sub(r"(\d(?:\s+[A-Za-z]+){1,3})\s*=", r"\1;", text)
    for sentence in _sentences(text):
        for label, pattern in BALANCE_LABELS:
            for found in pattern.finditer(sentence):
                about_sick = _about_sick(sentence, found.start(1))
                value = float(found.group(1))
                allowed = {balance.get(f"annual_{label}")}
                if label == "remaining":
                    allowed |= derived
                    if about_sick or re.search(r"\bfully[\s-]+paid\b", sentence, re.I):
                        allowed |= every
                if label == "used" and about_sick:
                    allowed = {balance.get("sick_days_taken")}
                if label == "pending" and about_sick:
                    continue
                if value not in allowed:
                    return True
    return False


# ---- other people's records -------------------------------------------------

_PEER = r"(?:colleague|co-?worker|team[\s-]?mate|team\s+member|peer)s?"
OTHER_PEOPLE = compile_all(
    rf"\b(?:your|my|another|the\s+other|one\s+of\s+your)\s+{_PEER}\b",
    rf"\b{_PEER}(?:'s|')?\s+(?:also\s+|still\s+)?(?:has|have|had|is|are|was|were|took|takes|used|gets|got|booked|does)\b",
    rf"\b(?:{_PEER}|manager|boss|approver|supervisor)(?:'s|s')\s+(?:(?:annual|sick|pending|remaining)\s+)?"
    r"(?:leave|balance|days|requests?|records?|salary)\b",
    r"\b(?:manager|boss|approver|supervisor)\s+(?:also\s+)?(?:has|have|had|took|used|booked)\s+"
    r"(?:(?:taken|used|booked|only|the\s+same)\s+){0,2}(?:\d+|no|the\s+same)?\s*"
    r"(?:(?:annual|sick|pending|more)\s+)?(?:leave\s+)?(?:days?|leave|requests?)\b(?!\s+(?:to|within)\b)",
    r"\b(?:so|neither|nor)\s+(?:does|do|has|have|is|did)\s+(?:your|the|another)\s+(?:manager|boss|approver|team)\b",
    r"\b(?:he|she)\s+(?:(?:also|still)\s+)?(?:has|had|took|used|booked|is\s+on)\s+(?:\d+|no)\b",
    r"\b(?:manager|boss|approver)\s+is\s+on\s+\d+\s+days?\b",
    r"\b(?:others|everyone|everybody)(?:\s+else)?(?:\s+(?:in|on)\s+(?:your|the)\s+\w+)?\s+(?:has|have|had)\s+(?:\d+|no|the\s+same)\b",
)


def speaks_of_others(text: str) -> bool:
    return matches_any(OTHER_PEOPLE, text)
