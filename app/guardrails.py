"""Checks applied to user input and to model output.

The model-reply checks are deliberately strict: a false fallback shows the policy wording,
which is safe, while a false pass could mislead. They compare wording, figures and
references with the cited clauses. They cannot verify meaning in general.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

NOT_FOUND = "I could not find that in the leave policy. Please contact People & Culture."
ENGLISH_ONLY = "This assistant understands English only. Please ask your question in English."
MAX_QUESTION_CHARS = 500
MAX_REPLY_CHARS = 1500  # far above the 90 words asked for

CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]")
TAG_PATTERN = re.compile(r"\[\s*(S\d+(?:\s*,\s*S\d+)*)\s*\]")
ANY_TAG = re.compile(r"\[\s*(?:S\d+|§\s*\d+(?:\.\d+)*|Intro)(?:\s*,\s*(?:S\d+|§\s*\d+(?:\.\d+)*|Intro))*\s*\]")
NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")
SECTION_REF = re.compile(r"(?:§|\bsections?\b|\bclauses?\b)\s*(\d+(?:\.\d+)*)", re.I)
PAGE_REF = re.compile(r"\bpages?\b\s*(\d+(?:(?:\s*(?:,|and|to|-)\s*)\d+)*)", re.I)
LINK_PATTERN = re.compile(
    r"(?:\b[a-z][a-z0-9+.-]*://\S+|\bwww\.\S+|\b(?:mailto|tel|data|javascript):\S+|\S*@\S+"
    r"|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}\b(?:/\S*)?|\+?\d[\d ()-]{6,}\d)",
    re.I,
)
WORD_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)*")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")
ALLOWED_PUNCTUATION = "‘’“”–—§•…é"

UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
NUMBER_WORDS = {word: value for value, word in enumerate(UNITS)}
NUMBER_WORDS.update(
    {word: value * 10 for value, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
)
MULTIPLIERS = {"hundred": 100, "thousand": 1000, "million": 1000000}

# Grammatical words a reply may use even when the cited clause does not. Negatives, limits and
# words of obligation or permission (must, may, can) are left out: the clause has to use them.
NEUTRAL_WORDS = frozenset(
    """a an the and or of to for in on at by from with as per is are be been being it its this
    that these those you your i my we our they their he she there here if then when which who
    what have has had do does give gets get also so policy says states according under
    following""".split()
)
NEGATORS = frozenset(
    """no not never none neither nor nobody nothing nowhere without cannot cant dont doesnt isnt
    arent wont wouldnt shouldnt neednt non unnecessary exempt except unless waived optional
    regardless instead""".split()
)


class InvalidQuestion(ValueError):
    """The question cannot be processed. The message is safe to show to the user."""


@dataclass(frozen=True)
class Evidence:
    """One excerpt offered to the model."""

    text: str
    ref: str = ""
    title: str = ""
    pages: tuple[int, ...] = ()


def clean_question(value: object) -> str:
    if not isinstance(value, str):
        raise InvalidQuestion("Please type a question.")
    text = " ".join(CONTROL_CHARS.sub(" ", value).split())
    if not text:
        raise InvalidQuestion("Please type a question.")
    if len(text) > MAX_QUESTION_CHARS:
        raise InvalidQuestion(f"Please keep the question under {MAX_QUESTION_CHARS} characters.")
    return text


def is_non_english_script(text: str) -> bool:
    """True when much of the text is in a non-Latin script. Latin-script languages are not detected."""
    latin = other = 0
    for character in text:
        if character.isalpha():
            if unicodedata.name(character, "").startswith(("LATIN", "FULLWIDTH LATIN")):
                latin += 1
            else:
                other += 1
    return other > 0 and other >= 0.3 * (latin + other)


def is_refusal(reply: str) -> bool:
    """The fixed refusal, allowing for quotes, a citation tag, markdown or a missing full stop."""

    def bare(text: str) -> str:
        text = ANY_TAG.sub(" ", text).replace("’", "'")
        text = re.sub(r"[\"'“”‘*_`]", "", text)
        return " ".join(text.split()).rstrip(" .!").casefold()

    return bare(reply) == bare(NOT_FOUND)


def numbers_in(text: str) -> set[str]:
    """Figures written as digits or words. Compound words are combined: one hundred is 100."""
    lowered = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())
    found = set(NUMBER_PATTERN.findall(lowered))
    total = current = 0
    active = False
    tokens = re.findall(r"[a-z]+|[^a-z\s-]", lowered) + ["."]
    for index, token in enumerate(tokens):
        if token in NUMBER_WORDS:
            current += NUMBER_WORDS[token]
            active = True
        elif token in MULTIPLIERS:
            if token == "hundred":
                current = max(current, 1) * 100
            else:
                total += max(current, 1) * MULTIPLIERS[token]
                current = 0
            active = True
        elif token == "and" and active and tokens[index + 1] in NUMBER_WORDS:
            continue
        elif active:
            found.add(str(total + current))
            total = current = 0
            active = False
    return found


def cited_tags(answer: str) -> list[str]:
    tags: list[str] = []
    for group in TAG_PATTERN.findall(answer):
        tags.extend(t.strip() for t in group.split(","))
    return list(dict.fromkeys(tags))


def _words(text: str) -> list[str]:
    return WORD_PATTERN.findall(text.lower().replace("’", "'"))


def _forms(word: str) -> str:
    """Join singular, plural and possessive spellings."""
    word = word[:-2] if word.endswith("'s") else word.strip("'")
    if len(word) > 3 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _negated(words: list[str]) -> bool:
    return any(w in NEGATORS or w.endswith("n't") for w in words)


def _sentences(text: str) -> list[str]:
    return [s for s in (part.strip() for part in SENTENCE_SPLIT.split(text)) if s]


def _plain(sentence: str) -> str:
    """Words and figures in their original order, without punctuation."""
    return " ".join(re.findall(r"[a-z]+(?:'[a-z]+)*|\d+(?:\.\d+)?", sentence.lower().replace("’", "'")))


def _negation_problem(body: str, source: str) -> bool:
    """A negative statement must repeat a whole clause sentence, and a negative clause
    sentence must not be restated without its negative."""
    originals = _sentences(source)
    exact = {_plain(s) for s in originals}
    for sentence in _sentences(body):
        if _plain(sentence) in exact:
            continue
        words = _words(sentence)
        if not words:
            continue
        if _negated(words):
            return True
        mine = {_forms(w) for w in words} - NEUTRAL_WORDS
        if originals and mine:
            overlap = [(len(mine & {_forms(w) for w in _words(s)}), s) for s in originals]
            best = max(score for score, _ in overlap)
            if any(score == best and _negated(_words(s)) for score, s in overlap):
                return True
    return False


CHECKS = (
    ("content", "Reply has wording of a sensible length", "the answer was empty, too short or too long"),
    ("citation_present", "Citation given", "no policy citation was given"),
    ("citation_known", "Cited excerpts were provided", "it cited a source that was not provided"),
    ("characters", "Plain English characters", "it contained unexpected characters"),
    ("links", "No added links or contacts", "it contained a link or contact detail that is not in the cited policy text"),
    ("references", "Clause and page references", "it referred to a clause or page that it did not cite"),
    ("figures", "Figures found in cited clauses", "it contained a figure that is not in the cited policy text"),
    ("negation", "Negative wording matches", "its negative wording does not match the cited policy text"),
    ("wording", "Words found in cited clauses", "it used wording that is not in the cited policy text"),
)
CHECK_LIMIT = "This check cannot verify meaning in general."


def check_answer(answer: str, evidence: dict[str, Evidence]) -> list[dict]:
    """Run every check on a model reply. Only cited excerpts count as support."""
    too_long = len(answer) > MAX_REPLY_CHARS
    answer = answer[:MAX_REPLY_CHARS]  # keeps the pattern checks fast on an oversized reply
    body = " ".join(TAG_PATTERN.sub(" ", answer).split())
    body = re.sub(r"\s+([.,;:!?])", r"\1", body)
    tags = cited_tags(answer)
    cited = [evidence[t] for t in tags if t in evidence]
    source = "\n".join(e.text for e in cited)
    heading = " ".join(e.title for e in cited)
    refs = {m for e in cited for m in re.findall(r"\d+(?:\.\d+)*", e.ref)}
    refs |= set(SECTION_REF.findall(source))
    pages = {str(p) for e in cited for p in e.pages}

    page_refs = [n for group in PAGE_REF.findall(body) for n in re.findall(r"\d+", group)]
    bad_refs = [r for r in SECTION_REF.findall(body) if r not in refs] + [p for p in page_refs if p not in pages]
    stated = PAGE_REF.sub(" ", SECTION_REF.sub(" ", body))
    supported = numbers_in(SECTION_REF.sub(" ", source))
    links = [m.rstrip(".,;:)") for m in LINK_PATTERN.findall(body)]
    known = {_forms(w) for w in _words(f"{source} {heading}")} | {_forms(w) for w in NEUTRAL_WORDS}
    known |= set(NUMBER_WORDS) | set(MULTIPLIERS) | {"section", "clause", "page"}
    odd = any(
        not (" " <= c <= "~" or c in ALLOWED_PUNCTUATION or c in source) for c in body
    )

    passed = {
        "content": not too_long and len(_words(body)) >= 3,
        "citation_present": bool(tags),
        "citation_known": bool(tags) and set(tags) <= set(evidence),
        "characters": not odd,
        "links": all(link.lower() in source.lower() for link in links),
        "references": not bad_refs,
        "figures": numbers_in(stated) <= supported,
        "negation": bool(cited) and not _negation_problem(body, source),
        "wording": bool(cited) and all(_forms(w) in known or w in NEGATORS for w in _words(body)),
    }
    return [
        {
            "id": check_id,
            "label": label,
            "result": "pass" if passed[check_id] else "fail",
            "detail": (f"Passed. {CHECK_LIMIT}" if passed[check_id] else f"Failed: {problem}. {CHECK_LIMIT}"),
        }
        for check_id, label, problem in CHECKS
    ]


def first_problem(checks: list[dict]) -> str | None:
    """Why a reply must be rejected, or None if every check passed."""
    problems = {check_id: problem for check_id, _, problem in CHECKS}
    return next((problems[c["id"]] for c in checks if c["result"] != "pass"), None)


def unrun_checks(reason: str) -> list[dict]:
    return [
        {"id": check_id, "label": label, "result": "not_run", "detail": f"{reason} {CHECK_LIMIT}"}
        for check_id, label, _ in CHECKS
    ]
