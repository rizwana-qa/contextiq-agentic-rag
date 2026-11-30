"""Rebuild data/policy.json from the source policy PDF.

Optional maintenance tool. The running app does not need it.
Requires: pypdf (pip install pypdf).

Usage: python tools/build_policy.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "source" / "ContextIQ_leave_policy.pdf"
TARGET = ROOT / "data" / "policy.json"

# (section id, heading exactly as it appears in the PDF text, title, group)
# A title of None marks a chapter heading that only ends the previous section.
MANIFEST: list[tuple[str, str, str | None, str]] = [
    ("0", "This policy defines", "About this policy", "General"),
    ("1", "1. Leave Entitlements at a Glance", None, "At a glance"),
    ("1.annual", "Annual leave:", "At a glance: Annual leave", "At a glance"),
    ("1.sick", "Sick leave:", "At a glance: Sick leave", "At a glance"),
    ("1.maternity", "Maternity leave:", "At a glance: Maternity leave", "At a glance"),
    ("1.paternity", "Paternity leave:", "At a glance: Paternity leave", "At a glance"),
    ("1.parental", "Parental leave (additional):", "At a glance: Parental leave", "At a glance"),
    ("1.bereavement", "Bereavement leave:", "At a glance: Bereavement leave", "At a glance"),
    ("1.marriage", "Marriage leave:", "At a glance: Marriage leave", "At a glance"),
    ("1.study", "Study leave:", "At a glance: Study leave", "At a glance"),
    ("1.hajj", "Hajj leave:", "At a glance: Hajj leave", "At a glance"),
    ("1.unpaid", "Unpaid leave:", "At a glance: Unpaid leave", "At a glance"),
    ("1.holidays", "Public holidays:", "At a glance: Public holidays", "At a glance"),
    ("2", "2. Definitions", "Definitions", "General"),
    ("3", "3. Annual Leave", None, "Annual leave"),
    ("3.1", "3.1 Entitlement", "Annual leave entitlement", "Annual leave"),
    ("3.2", "3.2 Accrual", "Annual leave accrual and probation", "Annual leave"),
    ("3.3", "3.3 Booking limits", "Annual leave booking limits", "Annual leave"),
    ("3.4", "3.4 Notice periods for annual leave requests", "Notice periods for annual leave requests", "Annual leave"),
    ("3.5", "3.5 Peak periods", "Peak periods and restricted weeks", "Annual leave"),
    ("4", "4. Carry-Over, Expiry and Encashment", None, "Carry-over"),
    ("4.1", "4.1 Carry-over", "Carry-over", "Carry-over"),
    ("4.2", "4.2 Expiry", "Expiry of carried-over days", "Carry-over"),
    ("4.3", "4.3 Encashment", "Encashment of unused leave", "Carry-over"),
    ("5", "5. Sick Leave", None, "Sick leave"),
    ("5.1", "5.1 Entitlement", "Sick leave entitlement", "Sick leave"),
    ("5.2", "5.2 Notification", "Sick leave notification", "Sick leave"),
    ("5.3", "5.3 Medical certificates", "Medical certificates", "Sick leave"),
    ("5.4", "5.4 Extended illness", "Extended illness", "Sick leave"),
    ("5.5", "5.5 Partial working", "Partial working when unwell", "Sick leave"),
    ("6", "6. Public Holidays", "Public holidays", "Public holidays"),
    ("7", "7. Maternity, Paternity and Parental Leave", None, "Family"),
    ("7.1", "7.1 Maternity leave", "Maternity leave", "Family"),
    ("7.2", "7.2 Nursing breaks", "Nursing breaks", "Family"),
    ("7.3", "7.3 Paternity leave", "Paternity leave", "Family"),
    ("7.4", "7.4 Parental leave (additional)", "Parental leave (additional)", "Family"),
    ("7.5", "7.5 Adoption", "Adoption", "Family"),
    ("7.6", "7.6 Return to work", "Return to work", "Family"),
    ("8", "8. Other Leave Types", None, "Other leave"),
    ("8.1", "8.1 Bereavement (compassionate) leave", "Bereavement (compassionate) leave", "Other leave"),
    ("8.2", "8.2 Marriage leave", "Marriage leave", "Other leave"),
    ("8.3", "8.3 Study and exam leave", "Study and exam leave", "Other leave"),
    ("8.4", "8.4 Hajj leave", "Hajj leave", "Other leave"),
    ("8.5", "8.5 Unpaid leave", "Unpaid leave", "Other leave"),
    ("9", "9. Religious Observance and Ramadan Working Hours", "Religious observance and Ramadan hours", "Observance"),
    ("10", "10. How to Request Leave (Workflow)", "How to request leave (workflow)", "Process"),
    ("11", "11. Misuse and Compliance", "Misuse and compliance", "Compliance"),
    ("12", "12. Governance", "Governance and contacts", "Governance"),
]


def clean(body: str) -> str:
    """Join wrapped PDF lines and keep bullets and workflow steps on their own lines."""
    body = body.replace("\x7f", "\n• ")
    lines: list[str] = []
    for raw in body.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("•") or not lines:
            lines.append(line)
        else:
            lines[-1] = f"{lines[-1]} {line}"
    text = "\n".join(lines)
    text = re.sub(r"\s+(?=Step \d:)", "\n", text)
    text = re.sub(r"\s+(?=Version history:)", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def build() -> dict:
    from pypdf import PdfReader  # imported here so the app never depends on it

    pages = [page.extract_text() for page in PdfReader(str(SOURCE)).pages]
    full = ""
    page_starts: list[int] = []
    for text in pages:
        page_starts.append(len(full))
        full += text if text.endswith("\n") else text + "\n"

    def page_of(offset: int) -> int:
        return sum(1 for start in page_starts if start <= offset)

    positions: list[int] = []
    cursor = 0
    for section_id, heading, _title, _group in MANIFEST:
        found = full.find(heading, cursor)
        if found < 0:
            raise SystemExit(f"Heading for section {section_id} not found: {heading!r}")
        positions.append(found)
        cursor = found + len(heading)

    sections = []
    for index, (section_id, heading, title, group) in enumerate(MANIFEST):
        if title is None:
            continue
        start = positions[index]
        end = positions[index + 1] if index + 1 < len(MANIFEST) else len(full)
        keep_heading = section_id == "0" or section_id.startswith("1.")
        body_start = start if keep_heading else start + len(heading)
        body = clean(full[body_start:end])
        if section_id == "3.4":
            body = re.sub(r"\s+(?=(3-9|10 or more) working days)", "\n", body)
        ref = "Intro" if section_id == "0" else "§" + section_id.split(".")[0] if section_id.startswith("1.") else "§" + section_id
        first, last = page_of(start), page_of(max(start, end - 2))
        sections.append(
            {
                "id": section_id,
                "ref": ref,
                "title": title,
                "group": group,
                "pages": list(range(first, last + 1)),
                "text": body,
            }
        )

    return {
        "meta": {
            "title": "Leave Policy",
            "organisation": "ContextIQ",
            "document_id": "ContextIQ-HR-POL-001",
            "version": "2.0",
            "effective_date": "1 July 2026",
            "classification": "Internal - Synthetic demo document for AI training purposes. Not legal advice.",
            "source_file": SOURCE.name,
            "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "page_count": len(pages),
        },
        "sections": sections,
    }


def main() -> int:
    data = build()
    TARGET.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {TARGET.relative_to(ROOT)} with {len(data['sections'])} sections")
    return 0


if __name__ == "__main__":
    sys.exit(main())
