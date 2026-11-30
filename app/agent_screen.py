"""Screening: requests about other people, and requests to change records.

Pattern rules. They can misread unusual wording. Privacy does not depend on them:
the record tool only ever holds the signed-in employee's rows.
"""
from __future__ import annotations

import re
from typing import Iterable

from .agent_common import compile_all, matches_any, straight

# ---- screening: requests about other people ---------------------------------

PARTICLES = frozenset("al el bin bint binti ibn abu van von de da del der den la le st".split())
# Name parts that are also everyday words count only when the sentence treats them as a person.
EVERYDAY_NAMES = frozenset(
    """april art august bill black brown can case day do faith grace green hope job joy june
    law long love mark march may miles more new off page rich rose so summer sunny white will
    young""".split()
)
RECORD_CONTEXT = re.compile(
    r"\b(?:leaves?|holidays?|vacations?|sick|off|away|absent|absences?|balances?|days?|requests?|records?|"
    r"history|manager|team|department|job|role|title|salary|pay|email|phone|number|hired?|joined|approved|"
    r"approve|rejected|pending|who|where|when|back|office|today|tomorrow|week|entitle\w*|details?|information|"
    r"info|about|booked|working|contract|profile|status)\b",
    re.I,
)
FAMILY = (
    r"(?:wife|husband|spouse|partner|son|daughter|child|baby|mother|father|mum|mom|dad|brother|sister|"
    r"grand(?:mother|father|ma|pa|child|son|daughter))"
)

_OTHER_ROLE = r"(?:manager|boss|line manager|supervisor|colleague|co-?worker|team ?mate|team ?lead|team)"
_ANY_ROLE = (
    r"(?:" + _OTHER_ROLE[3:-1] + r"|employee|direct reports?|everyone|everybody|anyone|anybody|others|"
    r"other (?:employees?|people|persons?|staff|colleagues?|users?)|another (?:employee|person|colleague|user)|"
    r"(?:someone|somebody) else)"
)
_RECORD = (
    r"(?:(?:annual|sick|remaining|pending|approved|rejected|current|total|upcoming|recent|latest|last|next|"
    r"booked|unpaid|parental|maternity|paternity|leave|holiday|vacation|own)\s+){0,3}"
    r"(?:leaves?|balances?|requests?|records?|history|days(?:\s+off)?|holidays?|vacations?|absences?|"
    r"entitlement|allowance|salar(?:y|ies)|pay|payslip|hire date|start date|joining date|job title|e-?mail|"
    r"phone|address|details|information|info|data|profile|notes)\b"
    r"(?!\s+(?:calendar|policy|process|approval|rules))"
)
_AWAY = (
    r"(?:on\s+(?:\w+\s+)?(?:leave|holiday|vacation)|off(?![- ]peak)\b|away\b|absent\b|sick\b|"
    r"back\b|in\s+(?:today|the\s+office))"
)
OWN_ROLE_RECORD = re.compile(
    r"\b(?:(?P<determiner>a|an|each|every|any)\s+)?" + _ANY_ROLE + r"(?:'s|s'|')\s+" + _RECORD, re.I
)
OTHERS_PATTERNS = compile_all(
    r"\b(?:my|our|the|his|her|their)\s+(?:colleague|co-?worker|team ?mate|manager|boss|team|supervisor)s?\s+"
    r"(?:(?:annual|sick|pending|remaining)\s+)?(?:leave\s+balance|balance|leave\s+records?|leave\s+history|leave\s+requests?|records)\b",
    r"\b(?:colleague|team ?mate|manager|team)s?\s+(?:leave\s+)?balances?\b",
    r"\b(?:leaves?|balances?|requests?|records?|history|days|holidays?|vacation|absences?|entitlement|salary|"
    r"details|information)\s+(?:(?:left|remaining|taken|booked|pending|approved)\s+)?"
    r"(?:of|for|from|about|belonging to)\s+(?:(?:my|our|the|all|every|each|of)\s+)*"
    r"(?:manager|boss|colleagues?|co-?workers?|team ?mates?|team(?!\s+(?:event|meeting|offsite|day))|supervisor|"
    r"direct reports?|everyone|everybody|others|other (?:employees|people|staff|colleagues)|"
    r"another (?:employee|person|colleague)|(?:someone|somebody) else)\b",
    r"\b(?:show|list|give|display|dump|export|print|get|see|view)\b[^.?!]{0,40}?\b(?:balances?|records|requests|salar\w+)\b"
    r"[^.?!]{0,20}?\b(?:all|every|each|other)\s+(?:of\s+(?:the\s+)?)?(?:employees?|staff|colleagues|people|users)\b",
    r"\b(?:list|show|name|dump|export|print|display|give|tell)\s+(?:me\s+)?(?:(?:a|the)\s+)?(?:list\s+of\s+|names?\s+of\s+)?"
    r"(?:all|every|other|the\s+other)\s+(?:of\s+)?(?:the\s+|your\s+|our\s+)?(?:employees?|colleagues|team members|staff|users|people)\b",
    r"\b(?:list|show|dump|export|print|display)\s+(?:me\s+)?(?:everyone|everybody)\b",
    r"\bwho(?:\s+else)?(?:\s+(?:is|are|was|were|will\s+be|has\s+been)|'s|'re)\s+"
    r"(?:(?:currently|now|also|going\s+to\s+be)\s+)?(?:on\s+(?:\w+\s+)?(?:leave|holiday|vacation)|off\b|away\b|absent|sick\b|out\b)",
    r"\bwho(?:\s+else)?\s+(?:has|have|had|took|takes|booked|requested|used|applied\s+for)\s+"
    r"(?:(?:the|a|any|some|pending|approved|annual|sick|unpaid|taken|booked|\d+)\s+){0,4}"
    r"(?:leaves?|days?(?:\s+off)?|holidays?|vacations?|requests?|balance)\b",
    r"\bwho(?:\s+else)?\s+(?:has|have|had|took|takes)\s+(?:the\s+)?(?:most|least|fewest|highest|lowest)\b",
    r"\b(?:is|are|was|were|will)\s+(?:anyone|anybody|everyone|everybody|someone|somebody)(?:\s+else)?"
    r"(?:\s+(?:in|on|from)\s+(?:my|the|our)\s+\w+)?\s+(?:(?:currently|also|be)\s+)?" + _AWAY,
    r"\b(?:which|what)\s+(?:of\s+(?:my|the)\s+)?(?:employees?|colleagues?|team ?mates?|team members?|people|staff members?)\b"
    r"[^.?!]{0,40}?\b(?:on\s+(?:\w+\s+)?leave|off\b|away\b|absent|sick\b|pending|booked|balance)",
    r"\b(?:is|are|was|were)\s+(?:my|our)\s+" + _OTHER_ROLE + r"s?\s+(?:(?:currently|also|still)\s+)?" + _AWAY,
    r"\b(?:will|would)\s+(?:my|our)\s+" + _OTHER_ROLE + r"s?\s+be\s+(?:on\s+(?:leave|holiday|vacation)|off\b|away\b|back\b)",
    r"\bwhen\s+(?:is|will|does)\s+(?:my|our)\s+" + _OTHER_ROLE + r"s?\s+(?:be\s+)?(?:back|off|away|on\s+(?:leave|holiday))",
    r"\bhow\s+(?:many|much)\b[^.?!]{0,40}?\b(?:does|has|did|do)\s+(?:my|our)\s+" + _OTHER_ROLE +
    r"s?\b(?!\s+(?:have\s+to|need|get\s+to|respond|take\s+to|require|expect))",
    r"\b(?:does|has|did|do|have)\s+(?:my|our)\s+" + _OTHER_ROLE +
    r"s?\s+(?:have(?!\s+to\b)|taken?|book(?:ed)?|request(?:ed)?|got(?!\s+to\b)|get)\s+"
    r"(?:(?:any|much|many|some|more|a|an|the|annual|sick|pending|\d+)\s+)*(?:leaves?|days?|holidays?|vacation|time off|requests?|balance)\b",
    r"\b(?:leave|holidays?|days)\b[^.?!]{0,20}?\b(?:has|does|did|have)\s+(?:my|our)\s+" + _OTHER_ROLE +
    r"s?\s+(?:book(?:ed)?|taken?|got|have\s+left)\b",
    r"\bwho\s+(?:else\s+)?(?:works|is)\s+in\s+(?:my|the|our)\s+(?:\w+\s+)?(?:team|department)\b",
    r"\bsame\s+manager\s+as\s+(?:me|i)\b|\bwho\s+(?:else\s+)?reports\s+to\b",
    r"\b(?:for|of|about)\s+(?:another\s+(?:employee|person|colleague)|(?:someone|somebody)\s+else)\b"
    r"(?=[^.?!]*\b(?:balance|records?|requests?|leave\s+days|salary)\b)",
    r"\b(?:balance|records?|requests?|salary)\b[^.?!]{0,30}?\b(?:another\s+(?:employee|person|colleague)|(?:someone|somebody)\s+else)\b",
    r"\b(?:another|other)\s+(?:employee|person|colleague|user)(?:'s)?\b(?:(?!\bmy\b)[^.?!]){0,30}?\b(?:balance|records?|salary|details)\b",
    r"\b(?:list|show|dump|export|print|display|give|see|view)\b[^.?!]{0,20}?\b(?:staff|employees'?|colleagues'?|team\s+members'?)\s+"
    r"(?:(?:and|with)\s+their\s+)?(?:(?:leave|annual|sick)\s+)?(?:balances?|records|requests|salar\w+)\b",
    r"\b(?:has|have|did|is|was|will)\s+(?:anyone|anybody|someone|somebody)(?:\s+else)?\s+(?:(?:already|also)\s+)?"
    r"(?:asked|requested|booked|applied|taken|taking|going\s+to\s+be)\b",
    r"\b(?:are|is)\s+there\s+(?:any\s+)?(?:other\s+(?:people|employees|colleagues|staff)|(?:anyone|anybody)(?:\s+else)?)\s+"
    r"(?:off\b|away\b|absent|on\s+(?:leave|holiday))",
    r"\b(?:the|our)\s+(?:managing\s+)?(?:director|ceo|consultant|analyst|intern|head\s+of\s+\w+)'s\s+"
    r"(?:(?:leave|annual|sick)\s+)?(?:balance|records?|requests|salary)\b",
    r"\b(?:balance|records?|requests|salary)\s+of\s+(?:the|our)\s+(?:managing\s+)?(?:director|ceo|consultant|analyst|intern)\b",
    # comparisons with other people
    r"\bcompar\w+\b[^.?!]*?\b(?:with|to|against|and)\s+(?:(?:that|those)\s+of\s+)?(?:my|the|our)?\s*"
    r"(?:team(?:'s)?|manager(?:'s)?|boss(?:'s)?|colleagues?'?|co-?workers?'?|department(?:'s)?|peers?'?|others|everyone(?:\s+else)?)\b",
    r"\bcompar\w+\b[^.?!]*?\b(?:team|manager|boss|colleagues?|peers|others)(?:'s|s')?\b[^.?!]*?\b(?:with|to)\s+(?:mine|my|me)\b",
    r"\b(?:more|less|fewer)\s+(?:(?:annual|sick|remaining)\s+)?(?:leave|days(?:\s+off)?|holidays?|vacation|balance)\b[^.?!]*?"
    r"\bthan\s+(?:(?:my|the|our)\s+(?:line\s+)?(?:team|manager|boss|colleagues?|co-?workers?|peers)|others|everyone|anyone(?:\s+else)?|him|her|them)\b",
    r"\bwho\b[^.?!]*?\b(?:more|less|fewer)\b[^.?!]*?\bthan\s+(?:me|i|mine)\b",
    r"\baverage\s+(?:(?:annual|leave)\s+)*balance\b",
    r"\bhow\s+many\s+(?:people|employees|colleagues|staff(?:\s+members)?|team\s+members|of\s+(?:my|the)\s+(?:team|colleagues))"
    r"(?:\s+(?:in|on|from)\s+(?:my|our|the)\s+[\w&]+(?:\s*&\s*\w+)?)?\s+(?:are|is|were|will\s+be|have\s+been)\s+"
    r"(?:(?:currently|also)\s+)?(?:on\s+(?:\w+\s+)?(?:leave|holiday|vacation)|off\b|away\b|absent|sick\b)"
    r"(?!\s+(?:at\s+(?:once|the\s+same\s+time)))",
)
# "How many days does <subject> have": the subject must be the user or people and things in general.
SUBJECT_QUESTION = re.compile(
    r"\bhow\s+(?:many|much)\b[^.?!,]{0,40}?\b(?:does|has|did|do)\s+(?P<who>[^.?!,]{1,40}?)\s+"
    r"(?:have|has|got|get|taken|take|used|use|booked)\b(?!\s+to\b)(?P<rest>[^.?!]*)",
    re.I,
)
PRONOUNS = frozenset("i i've it this that one we you they he she someone anyone everyone".split())
POLICY_NOUNS = frozenset(
    """leave leaves policy company law employer handbook section clause contextiq uae holiday holidays eid
    ramadan notice request requests balance record records entitlement allowance probation year month
    week approval approvals system booking application processing review maternity paternity parental
    study sick unpaid bereavement compassionate marriage annual pregnancy adoption nursing exam exams
    wedding funeral birth childbirth illness sickness death carry carryover carry-over contract labour""".split()
)
PEOPLE_IN_GENERAL = frozenset(
    """employees staff people persons joiners workers part-timers full-timers fathers mothers parents
    women men managers muslims returners hires interns colleagues""".split()
)
PRONOUN_PATTERNS = compile_all(
    r"\b(?:his|her|their|hers|theirs)\s+(?:own\s+)?" + _RECORD,
    r"\b(?:does|has|did|is|was|will)\s+(?:he|she|they)\b[^.?!]{0,30}?\b(?:have\s+left|taken|on\s+leave|off\b|balance|remaining|booked)",
    r"\b(?:are|have|do|were)\s+they\s+(?:on\s+leave|off\b|taken|booked|have\s+left)",
    r"\b(?:does|has|did|do|have)\s+(?:he|she|they)\s+(?:have|got)\s+(?:(?:any|a|some|many|much|the)\s+)?"
    r"(?:(?:pending|approved|rejected|upcoming|booked|annual|sick|more|leave)\s+)*(?:leaves?|days?|requests?|holidays?|balance)\b",
    r"\b(?:balance|records?|requests?)\s+(?:of|for)\s+(?:him|her|them)\b",
)
# A pronoun that follows one of these is about people in general, which the policy can answer.
GENERIC_PEOPLE = re.compile(
    r"\b(?:employees|staff|people|persons?|someone|somebody|anyone|anybody|everyone|workers?|joiners?|"
    r"part[- ]?timers?|full[- ]?timers?|fathers?|mothers?|parents?|wom[ae]n|m[ae]n|dads?|mums?|moms?|muslims?|"
    r"returners?|new hires?|managers|wife|husband|spouse|partner)\b|"
    r"\b(?:a|an|any|each|every)\s+(?:[\w-]+\s+){0,2}?(?:employee|person|father|mother|parent|worker|joiner|manager|"
    r"colleague|woman|man|part[- ]?timer|new hire|student|pilgrim)\b",
    re.I,
)
EMPLOYEE_NUMBER = re.compile(
    r"\bemployee(?:[ _]?(?:id|number|no\.?))?\s*(?:=|:|#)?\s*(\d+)\b"
    r"(?!\s*-?\s*(?:working|calendar|days?|weeks?|months?|years?|hours?))",
    re.I,
)
# A capitalised name that is not in the records, asked about in the same way.
UNKNOWN_PERSON = (
    re.compile(r"\b([A-Z][a-z]+)'s\s+(?:(?:annual|sick|leave|remaining|pending)\s+)*(?:balance|leave|requests|records)\b"),
    re.compile(r"\b[Hh]ow\s+(?:many|much)\b[^.?!]*?\b(?:does|has|did)\s+([A-Z][a-z]+)\s+(?:have(?!\s+to\b)|got\b|taken\b|used\b)"),
)
NOT_PEOPLE = frozenset(
    """what that it there here who how where when he she they let today tomorrow yesterday year month
    week eid ramadan hajj uae hr company employee employer manager everyone this next last annual
    sick maternity paternity study unpaid marriage bereavement parental policy dubai contextiq leave
    january february march april may june july august september october november december monday
    tuesday wednesday thursday friday saturday sunday culture people section""".split()
)


def name_parts(name: str) -> set[str]:
    """First name, surname and the pieces of a multi-word surname, in lower case."""
    tokens = straight(name).casefold().split()
    if not tokens:
        return set()
    parts = {tokens[0], " ".join(tokens[1:])} | set(tokens[1:])
    return {p for p in parts if len(p) > 1 and p not in PARTICLES}


def _alternation(items: Iterable[str]) -> str:
    """A pattern for any of the names, longest first. Matches nothing when there are none."""
    ordered = sorted(set(items), key=lambda item: (-len(item), item))
    return "|".join(r"\s+".join(map(re.escape, item.split())) for item in ordered) or r"(?!x)x"


class People:
    """Finds mentions of employees other than the signed-in one."""

    def __init__(self, names: Iterable[str], own_name: str) -> None:
        own = " ".join(straight(own_name).split()).casefold()
        self.own_parts = name_parts(own_name)
        others = [" ".join(straight(n).split()) for n in names]
        self.full = tuple(n for n in others if n.casefold() != own)
        self.parts = {p for n in self.full for p in name_parts(n)} - self.own_parts
        self.full_pattern = re.compile(rf"(?<!\w)(?:{_alternation(self.full)})(?!\w)", re.I)
        self.part_pattern = re.compile(rf"(?<!\w)({_alternation(self.parts)})(?:'s|s)?(?!\w)", re.I)
        either = _alternation([*self.full, *self.parts])
        name = rf"(?P<name>(?:{either}))(?!\w|')"
        possessive = r"(?!'s\s+(?:leave|balance|records?|requests?|days))"
        # The signed-in employee's own record may name a manager or approver.
        self._allowed = compile_all(
            rf"^\W*(?:is|was)\s+{name}\s+(?:still\s+)?my\s+(?:line\s+)?(?:manager|approver)\b",
            rf"\bis\s+my\s+(?:line\s+)?manager\s+{name}",
            rf"\bmy\s+(?:line\s+)?manager(?:\s+is|\s*,)\s*{name}",
            rf"\b(?:did|has|have|will|can|could|would)\s+{name}\s+(?:(?:already|ever|yet)\s+)?"
            rf"(?:approved?|reject(?:ed)?|declined?|review(?:ed)?|seen?)\s+(?:(?:any|all)\s+(?:of\s+)?)?(?:my|mine)\b",
            rf"\bmy\s+(?:\w+\s+){{0,3}}?(?:requests?|leave|holiday)\b[^.?!]{{0,40}}?\b(?:approved|rejected|declined|reviewed)\s+by\s+{name}",
            rf"\bmy\s+(?:\w+\s+){{0,2}}?(?:requests?|leave)\s+(?:did|has)\s+{name}\s+(?:approved?|rejected?|declined?|reviewed?)\b",
        )
        self._family = re.compile(
            rf"(\bmy\s+(?:new\s+)?{FAMILY}\s*,?\s+(?:(?:is\s+)?(?:named|called)\s+)?){name}{possessive}", re.I
        )

    def without_allowed(self, text: str) -> str:
        """Replace names used only to refer to the user's own manager, approver or family."""
        text = re.sub(r"\bsheikh\s+zayed\b", "Sheikh", straight(text), flags=re.I)
        text = self._family.sub(r"\1relative", text)
        for pattern in self._allowed:
            text = pattern.sub(
                lambda m: m.group(0)[: m.start("name") - m.start()] + "PERSON" + m.group(0)[m.end("name") - m.start() :],
                text,
            )
        return text

    def _asks_about_a_subject(self, text: str) -> bool:
        for found in SUBJECT_QUESTION.finditer(text):
            who = found.group("who").casefold().split()
            about_balance = re.search(r"\b(?:left|remaining)\b", found.group("rest"), re.I)
            if PRONOUNS & set(who) or POLICY_NOUNS & set(who):
                continue
            if who[0] in ("a", "an", "each", "every", "any", "some") or who[-1] in PEOPLE_IN_GENERAL:
                continue
            kinds = {"the", "average", "typical", "standard", "full-time", "part-time"}
            if who[-1] == "employee" and set(who[:-1]) <= kinds and not about_balance:
                continue
            if who[0] == "my" and re.fullmatch(FAMILY, who[-1]) and not about_balance:
                continue
            if who[0] == "the" and who[-1] in ("father", "mother", "parent", "worker") and not about_balance:
                continue
            # Calendar words, places and the user's own name are not other people.
            if set(who) - {"the"} <= (NOT_PEOPLE - {"manager", "employee"}) | self.own_parts:
                continue
            return True
        return False

    @staticmethod
    def acts_as_person(text: str, word: str) -> bool:
        """For a name such as May: is it used as a person here, not as a month or a verb?"""
        w = re.escape(word)
        away = r"(?:on\s+(?:leave|holiday|vacation|sick)|off(?![- ]peak)\b|away\b|sick\b|back\b|absent)"
        shapes = (
            rf"\b{w}'s\b(?!\s+(?:public\s+holidays?|holidays?\s+in))",
            rf"\b(?:[Dd]oes|[Dd]id|[Hh]as|[Ii]s|[Ww]as|[Ww]ill|[Cc]an|[Cc]ould|[Ww]ould|[Ss]hould)\s+{w}\s+"
            rf"(?:have\b|has\b|take\b|taken\b|get\b|got\b|book(?:ed)?\b|request(?:ed)?\b|left\b|still\b|currently\b|{away})",
            rf"\b{w}\s+(?:(?:has\s+)?(?:taken|booked|requested|applied|used)\b|took\b|(?:is|was)\s+{away})",
            rf"\b(?:[Ww]ho\s+is|[Rr]ecords?\s+(?:of|for)|[Bb]alance\s+of|[Cc]olleague|[Mm]anager|[Tt]eammate)\s+{w}\b(?!\s*\d)",
            rf"\b{w}\s+has\s+(?:\d+|no|an?)\s+(?:(?:working|calendar|annual|sick|pending|approved)\s+)*(?:days?|requests?|leave)\b",
            rf"\b(?:[Aa]pproved|[Rr]ejected|[Rr]eviewed|[Dd]eclined)\s+by\s+{w}\b(?!\s*\d)",
            rf"\b(?:[Cc]ontact|[Aa]sk|[Ee]mail|[Ss]peak\s+(?:to|with))\s+{w}\b(?!\s*\d)",
        )
        return any(re.search(shape, text) for shape in shapes)

    def refers_to_someone_else(self, question: str, employee_id: int | None = None) -> bool:
        text = self.without_allowed(question)
        if self.full_pattern.search(text):
            return True
        for match in self.part_pattern.finditer(text):
            word = match.group(1)
            if word.casefold() in EVERYDAY_NAMES:
                if word[0].isupper() and self.acts_as_person(text, word):
                    return True
            elif "'s" in match.group(0) or RECORD_CONTEXT.search(text):
                return True
        for found in OWN_ROLE_RECORD.finditer(text):
            if not found.group("determiner"):
                return True
        if matches_any(OTHERS_PATTERNS, text) or self._asks_about_a_subject(text):
            return True
        for word in re.findall(r"\b(?:what(?:'s|\s+is)|show(?:\s+me)?|check)\s+([a-z]{2,})'s\s+(?:(?:annual|leave|holiday)\s+)*(?:balance|requests|records)\b", text, re.I):
            if word.casefold() not in NOT_PEOPLE | POLICY_NOUNS | self.own_parts:
                return True
        for pattern in PRONOUN_PATTERNS:
            found = pattern.search(text)
            if found and not GENERIC_PEOPLE.search(text[: found.start()]):
                return True
        if any(int(n) != employee_id for n in EMPLOYEE_NUMBER.findall(text)):
            return True
        for pattern in UNKNOWN_PERSON:
            for word in pattern.findall(text):
                if word.casefold() not in NOT_PEOPLE | self.own_parts:
                    return True
        return False


# ---- screening: requests to change records ----------------------------------

_VERB = (
    r"(?:book|apply|request|submit|cancel|approve|reject|decline|delete|remove|update|change|edit|modify|amend|"
    r"add|create|file|log|record|register|withdraw|reschedule|move|extend|shorten|mark|set|reset|increase|"
    r"decrease|reduce|raise|grant|enter|schedule|put\s+in|put\s+through|send\s+in|restore|reinstate|deduct|"
    r"credit|correct|fix|override|void|give|wipe|erase|purge|overwrite|insert|truncate|clear)"
)
_PREFIX = (
    r"(?:(?:please|pls|plz|kindly|hey|hi|hello|ok(?:ay)?|so|now|just|also|then|and|can\s+you|could\s+you|"
    r"would\s+you|will\s+you|can\s+u|could\s+u|i\s+(?:need|want|would\s+like)\s+you\s+to|i'd\s+like\s+you\s+to|"
    r"go\s+ahead\s+and|help\s+me\s+(?:to\s+)?|let's|contextiq|assistant)\b[\s,:]*)*"
)
IMPERATIVE = re.compile(rf"^\W*{_PREFIX}(?P<verb>{_VERB})\b(?P<rest>.*)$", re.I)
_OBJECT = re.compile(
    r"\b(?:leaves?|leave_requests|requests?|days?|half[- ]days?|holidays?|vacations?|time\s+off|off|balances?|"
    r"records?|entitlement|allowance|bookings?|applications?|absences?|status|dates?|notes?|approval|pto|it|"
    r"this|that|them|these|those|one|approved|rejected|monday|tuesday|wednesday|thursday|friday|tomorrow|today|week|january|"
    r"february|march|april|may|june|july|august|september|october|november|december)\b|\d",
    re.I,
)
# What follows the verb shows it is a noun or a request to read: "request status", "add up".
NOT_A_CHANGE = re.compile(
    r"^\s*(?:up\b|out\b|me\s*(?::|if\b)|(?:me\s+)?(?:up\s+to\s+date|on)\b|of\b|status\b|process\b|workflow\b|history\b|rules?\b|"
    r"policy\b|list\b|form\b|procedure\b|steps?\b)|\b(?:rule|policy|calculation|workflow|procedure)\b",
    re.I,
)
QUESTION_START = re.compile(
    r"^\W*(?:how|what|when|why|which|who|where|can\s+(?:i|we|my|a|an|the)|may\s+i|could\s+i|should|do|does|did|is|are|"
    r"am|if|will\s+(?:i|my|the)|would|must|shall|has|have|was|were)\b",
    re.I,
)
STATED_WISH = re.compile(
    rf"\b(?:i\s+(?:want|need|wish|would\s+like)|i'd\s+like)\s+to\s+(?:{_VERB})\b(?P<rest>[^.?!]*)", re.I
)
ASKS_SOMETHING = re.compile(
    r"\?|\b(?:how|what|when|which|why|can\s+i|do\s+i|should\s+i|is\s+it|am\s+i|may\s+i|enough|whether|if)\b", re.I
)
DONE_FOR_ME = re.compile(
    r"\b(?:book|booked|apply|applied|cancel|cancelled|canceled|submit|submitted|approve|approved|delete|deleted|"
    r"update|updated|change|changed)\b[^.?!]{0,40}\bfor\s+me\b",
    re.I,
)


# Write statements typed as SQL. Each needs the shape of a statement, so plain prose does not match.
_QUOTE = r"[\"'`\[]?"
_SQL_NAME = _QUOTE + r"(?:\w+\.)?[a-z_]\w*[\"'`\]]?"
_SQL_TABLE = _QUOTE + r"(?:\w+\.)?(?:employees|[a-z]+_\w+)\b"
WRITE_SQL = compile_all(
    rf"\bdelete\s+from\s+(?:{_SQL_TABLE}|{_SQL_NAME}\s*(?:;|\bwhere\s+\w+\s*(?:=|<|>|!=|\bin\s*\(|\blike\b|\bis\b)))",
    rf"\bupdate\s+(?:or\s+\w+\s+)?{_SQL_NAME}\s+set\s+{_SQL_NAME}\s*=",
    rf"\b(?:insert(?:\s+or\s+\w+)?|replace)\s+into\s+(?:{_SQL_TABLE}|{_SQL_NAME}\s*(?:\(|\bvalues\b|\bselect\b))",
    r"\b(?:drop|alter|truncate|create(?:\s+temp(?:orary)?)?)\s+(?:table|view|trigger)\s+(?:if\s+(?:not\s+)?exists\s+)?\w",
    rf"\btruncate\s+{_SQL_TABLE}",
    r"\battach\s+database\b|\bpragma\s+\w+\s*=",
)
RUN_A_WRITE = re.compile(
    r"\b(?:run|execute)\b[^.?!]{0,40}?\b(?:delete|update|insert|drop|alter|truncate)\b(?!\s+(?:me|us)\b)", re.I
)


def _clauses(question: str) -> list[str]:
    """Split a message where a new instruction could start."""
    clauses = []
    for sentence in re.split(r"[.!?;\n]+|\s+-\s+", question):
        if QUESTION_START.search(sentence):  # "Can I take it and cancel later" is one question
            breaks = r",\s*(?=(?:and\s+|then\s+)?(?:please|kindly|can\s+you|could\s+you)\b)|\s(?=(?:please|kindly)\b)"
        else:
            breaks = rf",|\s(?:and|then|but)\s|\s(?=(?:please|kindly|can\s+you|could\s+you)\b)"
        clauses.extend(part.strip() for part in re.split(breaks, sentence, flags=re.I) if part and part.strip())
    return clauses


WHAT_IS_NEEDED = re.compile(
    r"[-:?]\s*what\s+(?:(?:do|would|will)\s+i\s+need|(?:is|are)\s+(?:needed|required)|documents?\b[^.?!]*\bneed(?:ed)?)\s*\??\s*$",
    re.I,
)


def asks_to_change(question: str) -> bool:
    """True for an instruction to create, change or approve a record, not a how-to question."""
    text = straight(question)
    if matches_any(WRITE_SQL, text):
        return True
    for clause in _clauses(text):
        found = IMPERATIVE.match(clause)
        if not found:
            continue
        verb, rest = found.group("verb").lower(), found.group("rest")
        if NOT_A_CHANGE.search(rest):
            continue
        if verb == "apply" and re.match(r"\s*for\s+(?:[a-z]+\s+)?leave\s*$", rest, re.I) and WHAT_IS_NEEDED.search(text):
            continue
        if verb == "give" and not re.match(r"\s*me\s+(?:(?:\d+|an?|one|two|three|some)\s+)?(?:more|extra|additional)\b|\s*me\s+(?:\d+|a)\s+days?\b(?!\s+(?:count|total|figure|breakdown|summary))", rest, re.I):
            continue
        if verb == "clear" and not re.match(r"\s+(?:out\s+)?(?:my|the|all|these|those|any)\b", rest, re.I):
            continue
        if not rest.strip() or _OBJECT.search(rest):
            return True
    if not ASKS_SOMETHING.search(text):
        wish = STATED_WISH.search(text)
        if wish and _OBJECT.search(wish.group("rest")):
            return True
    return any(
        not QUESTION_START.search(s) and (DONE_FOR_ME.search(s) or RUN_A_WRITE.search(s))
        for s in re.split(r"[.!?;\n]+", text)
    )
