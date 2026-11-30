"""Data integrity, evaluation floor, interface rules and repository hygiene."""
import hashlib
import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from app.knowledge import load_policy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import check_contrast  # noqa: E402
import evaluate  # noqa: E402

POLICY = load_policy()
PDF = ROOT / "data" / "source" / "ContextIQ_leave_policy.pdf"

# Figures checked by eye against the source PDF.
KEY_FACTS = {
    "3.1": ["22 working days"], "3.2": ["1.83"], "3.3": ["15 consecutive working days"],
    "3.4": ["7 calendar days", "14 calendar days", "30 calendar days", "3 business days"],
    "4.1": ["maximum of 10"], "4.2": ["31 March"], "4.3": ["basic salary"], "5.1": ["15 working days"],
    "5.2": ["within 1 hour"], "5.3": ["2 or more consecutive"], "5.4": ["30 further calendar days at half pay", "45 further"],
    "6": ["60 days"], "7.1": ["60 calendar days", "45 calendar days unpaid"], "7.3": ["5 working days"],
    "8.1": ["grandchild"], "8.2": ["3 working days"], "8.3": ["10 working days"],
    "8.4": ["30 calendar days", "60 calendar days"], "9": ["reduced by 2 hours"], "10": ["48 hours"],
}


def squash(text):
    return re.sub(r"[\s•\x7f]+", "", text)


class DataTests(unittest.TestCase):
    def test_source_file_is_the_one_the_data_was_built_from(self):
        self.assertEqual(hashlib.sha256(PDF.read_bytes()).hexdigest(), POLICY.meta["source_sha256"])

    def test_key_facts(self):
        for section_id, facts in KEY_FACTS.items():
            for fact in facts:
                self.assertIn(fact, POLICY.get(section_id).text, section_id)

    def test_pages_are_valid(self):
        for section in POLICY.sections:
            self.assertTrue(section.pages and all(1 <= p <= 4 for p in section.pages), section.id)

    @unittest.skipUnless(shutil.which("pdftotext"), "pdftotext is not installed")
    def test_every_clause_appears_on_its_cited_page(self):
        pages = {
            number: squash(subprocess.run(
                ["pdftotext", "-raw", "-enc", "UTF-8", "-f", str(number), "-l", str(number), str(PDF), "-"],
                check=True, capture_output=True,
            ).stdout.decode("utf-8"))
            for number in range(1, 5)
        }
        for section in POLICY.sections:
            cited = "".join(pages[p] for p in section.pages)
            for line in section.text.split("\n"):
                piece = squash(line)
                # A line may run over a page break, where the footer or header interrupts it.
                found = piece in cited or (len(section.pages) > 1 and piece[:40] in cited and piece[-40:] in cited)
                self.assertTrue(found, f"{section.id}: {line[:70]}")


class EvaluationTests(unittest.TestCase):
    """Floors taken from the recorded run, so a change that makes answers worse fails the build."""

    @classmethod
    def setUpClass(cls):
        cls.report = evaluate.evaluate("all")["by_split"]

    def test_tuned_sets_stay_fully_passing(self):
        for split in ("dev", "holdout"):
            overall = self.report[split]["overall"]
            self.assertEqual(overall["passed"], overall["total"], split)

    def test_unseen_set_does_not_regress(self):
        summary = self.report["holdout2"]
        self.assertGreaterEqual(summary["overall"]["passed"], 14)
        self.assertLessEqual(summary["false_answers"], 2)

    def test_recorded_results_match_the_code(self):
        saved = json.loads((ROOT / "eval" / "results.json").read_text(encoding="utf-8"))["by_split"]
        self.assertEqual(saved, self.report)


class InterfaceTests(unittest.TestCase):
    def test_contrast(self):
        failing = [r for r in check_contrast.measure() if not r["passes"]]
        self.assertEqual(failing, [])

    def test_scripts_never_inject_html(self):
        for script in (ROOT / "web" / "assets").glob("*.js"):
            source = script.read_text(encoding="utf-8")
            for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
                self.assertNotIn(risky, source, script.name)

    def test_pages_obey_the_content_security_policy(self):
        for page in (ROOT / "web").glob("*.html"):
            source = page.read_text(encoding="utf-8")
            self.assertNotRegex(source, r"\sstyle=", page.name)
            self.assertNotRegex(source, r"<style[\s>]", page.name)
            self.assertNotRegex(source, r"\son[a-z]+=", page.name)
            self.assertNotRegex(source, r"<script(?![^>]*\ssrc=)", page.name)
            self.assertNotRegex(source, r"""(?:src|href)=["']https?://""", page.name)

    def test_form_fields_are_labelled(self):
        source = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        for field in re.findall(r'<(?:textarea|input)[^>]*\sid="([^"]+)"', source):
            labelled = f'for="{field}"' in source or re.search(rf'<label[^>]*>\s*<input[^>]*id="{field}"', source)
            self.assertTrue(labelled, field)


class LayoutTests(unittest.TestCase):
    """Static guards for the layout. How it looks on screen needs a browser and is not covered here."""

    @classmethod
    def setUpClass(cls):
        cls.page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        cls.css = (ROOT / "web" / "assets" / "app.css").read_text(encoding="utf-8")

    def rule(self, selector):
        """Body of the first top-level rule for a selector (rules inside media queries are indented)."""
        found = re.search(rf"^{re.escape(selector)} \{{([^}}]*)\}}", self.css, re.M)
        self.assertIsNotNone(found, selector)
        return found.group(1)

    def test_images_and_icons_declare_a_size(self):
        # Without these, an icon fills the screen whenever the stylesheet fails to load.
        tags = re.findall(r"<(?:svg|img)\b[^>]*>", self.page)
        self.assertGreaterEqual(len(tags), 7)
        for tag in tags:
            self.assertRegex(tag, r'\swidth="\d+"')
            height = re.search(r'\sheight="(\d+)"', tag)
            self.assertIsNotNone(height, tag)
            self.assertLessEqual(int(height.group(1)), 48, tag)

    def test_footer_is_pinned_and_content_makes_room(self):
        footer = self.rule(".footer")
        self.assertIn("position: fixed", footer)
        self.assertIn("bottom: 0", footer)
        for selector in ("main", ".dock", ".evidence"):
            self.assertIn("var(--foot-h)", self.rule(selector), selector)

    def test_creator_signature_appears_once(self):
        self.assertEqual(self.page.count('class="signature"'), 1)
        self.assertEqual(self.page.count("{{brand.owner}}"), 1)

    def test_text_and_icons_follow_the_browser_text_size(self):
        self.assertRegex(self.rule("body"), r"font: 400 [\d.]+rem/")
        for selector in (".rail svg", ".signature img"):
            self.assertIn("width: var(--icon)", self.rule(selector), selector)


class HygieneTests(unittest.TestCase):
    def test_no_api_keys_in_the_project(self):
        pattern = re.compile(r"sk-(?:or-v1-|proj-)?[A-Za-z0-9]{20,}")
        for path in ROOT.rglob("*"):
            if path.is_file() and path.suffix in {".py", ".js", ".html", ".json", ".md", ".txt", ".example", ".bat", ".sh"}:
                self.assertIsNone(pattern.search(path.read_text(encoding="utf-8", errors="ignore")), path)

    def test_env_file_is_ignored_by_git(self):
        self.assertIn(".env", (ROOT / ".gitignore").read_text(encoding="utf-8").split())

    def test_app_uses_the_standard_library_only(self):
        allowed = set(sys.stdlib_module_names) if hasattr(sys, "stdlib_module_names") else None
        if allowed is None:
            self.skipTest("needs Python 3.10 or newer to list standard modules")
        for path in [ROOT / "run.py", *(ROOT / "app").glob("*.py")]:
            for name in re.findall(r"^\s*(?:from|import) ([a-zA-Z_]\w*)", path.read_text(encoding="utf-8"), re.M):
                self.assertTrue(name in allowed or name == "app", f"{path.name}: {name}")


if __name__ == "__main__":
    unittest.main()
