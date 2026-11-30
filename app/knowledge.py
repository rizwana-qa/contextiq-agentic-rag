"""The policy knowledge base: clause-level sections with page citations."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import DATA_DIR


@dataclass(frozen=True)
class Section:
    id: str
    ref: str
    title: str
    group: str
    pages: tuple[int, ...]
    text: str

    @property
    def at_a_glance(self) -> bool:
        return self.id.startswith("1.")

    def as_source(self) -> dict:
        return {
            "id": self.id,
            "ref": self.ref,
            "title": self.title,
            "pages": list(self.pages),
            "text": self.text,
        }


@dataclass(frozen=True)
class Policy:
    meta: dict
    sections: tuple[Section, ...]

    def get(self, section_id: str) -> Section:
        for section in self.sections:
            if section.id == section_id:
                return section
        raise KeyError(section_id)


def load_policy(path: Path | None = None) -> Policy:
    with open(path or DATA_DIR / "policy.json", encoding="utf-8") as handle:
        raw = json.load(handle)
    sections = tuple(
        Section(
            id=item["id"],
            ref=item["ref"],
            title=item["title"],
            group=item["group"],
            pages=tuple(item["pages"]),
            text=item["text"],
        )
        for item in raw["sections"]
    )
    if not sections:
        raise ValueError("The policy knowledge base is empty.")
    if len({s.id for s in sections}) != len(sections):
        raise ValueError("Duplicate section ids in the policy knowledge base.")
    return Policy(meta=raw["meta"], sections=sections)
