"""Offline retrieval: BM25 over policy clauses, a small synonym map and a refusal gate.

No network, no model and no third-party packages, so results are repeatable.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .knowledge import Policy, Section

STOPWORDS = frozenset(
    """a about after am an and any are as at be been before being but by can could did do
    does for from get gets got had has have how i if im in into is it its just may me might
    must my need needs no not of on or our please shall should so take taken taking tell than
    that the their them then there these they this those to up us was we were what when where
    which while during who whom why will with would yes you your s t ll ve d m re""".split()
)

# Words that appear in almost any leave question. They help ranking, but they say nothing
# about whether the policy covers the topic, so the refusal gate ignores them.
GENERIC_WORDS = """leave policy contextiq day employee work working many much long longest short
shortest maximum minimum max min eligible eligibility qualify entitled entitlement company
fast quickly soon far often give given allowed allow there here use used using""".split()

# Subjects the policy covers by name. A question that mentions one is about the policy even
# when it is padded with words the policy never uses. (pattern, policy wording it stands for)
TOPICS: tuple[tuple[str, str], ...] = (
    (r"annual leave|vacations?|paid time off|pto|holiday (?:allowance|entitlement)", "annual"),
    (r"sick|ill|illness|unwell|flu|fever", "sick"),
    (r"sick note|doctor'?s? note|medical (?:certificate|note)", "medical certificate"),
    (r"maternity|pregnan(?:t|cy)|expecting a (?:baby|child)", "maternity"),
    (r"breast ?feed\w*|nursing", "nursing break"),
    (r"paternity|newborn|new (?:father|dad)|becoming a (?:father|dad)", "paternity"),
    (r"parental", "parental"),
    (r"bereave\w*|compassionate|passed away|pass away|funeral|died|death", "bereavement death"),
    (r"marriage|married|marry|wedding", "marriage"),
    (r"stud(?:y|ies|ying)|exams?|examinations?", "study exam"),
    (r"hajj|pilgrimage", "hajj"),
    (r"adopt\w*", "adoption adopting"),
    (r"ramadan", "ramadan"),
    (r"unpaid", "unpaid"),
    (r"public holidays?", "public holiday"),
    (r"probation\w*", "probation"),
    (r"accru\w*|build(?:s|ing)? up", "accrues accrual"),
    (r"unused|encash\w*|cash(?:ed|ing)? ?out|cash in", "unused encashment"),
    (r"carr(?:y|ied|ying) (?:over|forward)|roll(?:ed|ing)? ?over", "carry over carried"),
    (r"restricted weeks?|peak (?:periods?|weeks?)|busy (?:\w+ )?(?:weeks?|periods?)", "restricted peak"),
    (r"emergenc\w*|urgent\w*|after the fact|retroactive\w*", "emergency retroactively"),
    (r"who owns|policy owner", "owner governance"),
)

# Everyday wording that helps ranking but does not by itself show the topic is covered.
SYNONYMS: tuple[tuple[str, str], ...] = (
    (r"grand(?:mother|father|ma|pa)", "grandparent"),
    (r"mum|mom|mother|dad|father", "parent"),
    (r"wife|husband", "spouse"),
    (r"son|daughter|baby|kids?|children", "child"),
    (r"brother|sister", "sibling"),
    (r"pay ?out", "encashment paid out"),
    (r"quit\w*", "termination"),
    (r"apply|book|booking|submit", "request"),
    (r"in advance|ahead of time|how early", "notice advance"),
    (r"do (?:i|we) get|am i entitled", "entitled entitlement"),
    (r"(?:who|whom) (?:do|should) (?:i|we) (?:tell|inform)|let my manager know", "notify notification"),
    (r"how (?:do|can|should) (?:i|we) (?:request|apply|book|submit)", "workflow step submits"),
    (r"joins?|joined|joining|middle of the year|mid year", "join mid year pro rata"),
    (r"still (?:ill|sick|unwell)|longer than", "extended continues beyond"),
)

TOKEN_PATTERN = re.compile(r"\d+(?:\.\d+)?|[a-z]+")


def stem(token: str) -> str:
    """A deliberately small suffix stripper: enough to match plurals and verb forms."""
    if len(token) <= 3 or token[0].isdigit():
        return token
    for suffix, replacement in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if suffix == "s" and token.endswith("ss"):
            break
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)] + replacement
            break
    if len(token) > 3 and token.endswith("e"):
        token = token[:-1]
    return token


def normalise(text: str) -> str:
    return text.lower().replace("’", "'").replace("-", " ")


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN_PATTERN.findall(normalise(text)) if t not in STOPWORDS]


GENERIC = frozenset(stem(w) for w in GENERIC_WORDS)


@dataclass(frozen=True)
class Hit:
    section: Section
    score: float


@dataclass(frozen=True)
class SearchResult:
    hits: tuple[Hit, ...]
    coverage: float
    informative: tuple[str, ...]
    unknown: tuple[str, ...]
    topics: tuple[str, ...] = ()  # policy wording for each named subject in the question

    @property
    def is_vague(self) -> bool:
        """The question names no topic at all, so the app should ask which leave type."""
        return not self.informative and not self.topics


class Retriever:
    K1 = 1.5
    B = 0.75
    TITLE_WEIGHT = 3
    EXPANSION_WEIGHT = 0.8
    TOPIC_WEIGHT = 1.6
    GLANCE_PENALTY = 0.85  # prefer the detailed clause over the one-line summary
    MIN_COVERAGE = 0.6
    MIN_SCORE = 1.0

    def __init__(self, policy: Policy) -> None:
        self._sections = policy.sections
        self._docs = [
            Counter(tokenize(s.title) * self.TITLE_WEIGHT + tokenize(s.text)) for s in self._sections
        ]
        self._lengths = [sum(doc.values()) for doc in self._docs]
        self._average = sum(self._lengths) / len(self._lengths)
        frequency: Counter[str] = Counter()
        for doc in self._docs:
            frequency.update(doc.keys())
        total = len(self._docs)
        self._idf = {t: math.log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in frequency.items()}
        self._max_idf = math.log(1 + (total + 0.5) / 0.5)
        self._rules = tuple(
            (re.compile(rf"\b(?:{pattern})\b"), tokenize(terms), is_topic)
            for table, is_topic in ((TOPICS, True), (SYNONYMS, False))
            for pattern, terms in table
        )

    def _expand(self, question: str) -> tuple[dict[str, float], dict[str, list[str]], list[str]]:
        """Return weighted extra terms, the question words they explain, and named topics."""
        text = normalise(question)
        extra: dict[str, float] = {}
        explained: dict[str, list[str]] = {}
        topics: list[str] = []
        for pattern, terms, is_topic in self._rules:
            matches = [m.group(0) for m in pattern.finditer(text)]
            if not matches:
                continue
            weight = self.TOPIC_WEIGHT if is_topic else self.EXPANSION_WEIGHT
            for term in terms:
                extra[term] = max(extra.get(term, 0.0), weight)
            if is_topic:
                topics.extend(terms)
            for match in matches:
                for word in tokenize(match):
                    explained.setdefault(word, []).extend(terms)
        return extra, explained, list(dict.fromkeys(topics))

    def _coverage(self, words: list[str], explained: dict[str, list[str]]) -> tuple[float, tuple, tuple]:
        informative = tuple(
            dict.fromkeys(w for w in words if w not in GENERIC and not w[0].isdigit())
        )
        if not informative:
            return 0.0, informative, ()
        known = total = 0.0
        unknown = []
        for word in informative:
            terms = [t for t in explained.get(word, []) if t in self._idf]
            if terms:
                weight = sum(self._idf[t] for t in terms) / len(terms)
                known += weight
            elif word in self._idf:
                weight = self._idf[word]
                known += weight
            else:
                weight = self._max_idf  # a word the policy never uses counts heavily against it
                unknown.append(word)
            total += weight
        return known / total, informative, tuple(unknown)

    def _score(self, index: int, query: dict[str, float]) -> float:
        doc, length = self._docs[index], self._lengths[index]
        score = 0.0
        for term, weight in query.items():
            count = doc.get(term, 0)
            if not count:
                continue
            denominator = count + self.K1 * (1 - self.B + self.B * length / self._average)
            score += weight * self._idf[term] * count * (self.K1 + 1) / denominator
        if self._sections[index].at_a_glance:
            score *= self.GLANCE_PENALTY
        return score

    def search(self, question: str, limit: int = 5) -> SearchResult:
        words = tokenize(question)
        extra, explained, topics = self._expand(question)
        query: dict[str, float] = {w: 1.0 for w in words if not w[0].isdigit()}
        for term, weight in extra.items():
            query[term] = max(query.get(term, 0.0), weight)
        scored = sorted(
            ((self._score(i, query), i) for i in range(len(self._sections))),
            key=lambda pair: (-pair[0], pair[1]),
        )
        hits = tuple(Hit(self._sections[i], round(s, 4)) for s, i in scored[:limit] if s > 0)
        coverage, informative, unknown = self._coverage(words, explained)
        return SearchResult(hits, round(coverage, 4), informative, unknown, tuple(topics))

    def is_supported(self, result: SearchResult) -> bool:
        """Answer only when the best clause matches strongly enough, and either it covers a
        subject the question names or the policy uses most of the question's own words."""
        if not result.hits or result.hits[0].score < self.MIN_SCORE:
            return False
        best = result.hits[0].section
        words = set(tokenize(f"{best.title} {best.text}"))
        return bool(words.intersection(result.topics)) or result.coverage >= self.MIN_COVERAGE
