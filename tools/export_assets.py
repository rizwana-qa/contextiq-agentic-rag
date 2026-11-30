"""Export docs/playbook.pdf from local files.

Development tool only; the running app never imports it.
Requires: Playwright with a local Chrome.

Usage: python tools/build_playbook.py
       python tools/export_assets.py [--chrome /path/to/chrome]

Pages are served to the browser straight from disk, and every other request is
blocked, so no server and no network are needed. Nothing is published or uploaded.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
DOCS = ROOT / "docs"
ORIGIN = "http://assets.local"
PLACEHOLDER = re.compile(r"\{\{\s*([a-z_]+\.[a-z0-9_]+)\s*\}\}")
TYPES = {".css": "text/css", ".svg": "image/svg+xml", ".png": "image/png",
         ".ttf": "font/ttf", ".otf": "font/otf"}


def read_json(path: str):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def fill(template: str, brand: dict) -> str:
    def substitute(match: re.Match) -> str:
        key = match.group(1)
        if not key.startswith("brand.") or key[6:] not in brand:
            raise SystemExit(f"No value for placeholder {key}")
        return html.escape(str(brand[key[6:]]), quote=True)

    return PLACEHOLDER.sub(substitute, template)


def open_page(browser, markup: str, width: int, height: int):
    """Load markup under a local-only origin and wait for fonts and images."""
    page = browser.new_page(viewport={"width": width, "height": height})

    def handle(route):
        url = route.request.url
        if url == f"{ORIGIN}/page":
            return route.fulfill(status=200, content_type="text/html; charset=utf-8", body=markup)
        if url.startswith(f"{ORIGIN}/assets/"):
            file = (WEB / url[len(ORIGIN) + 1:]).resolve()
            if WEB.resolve() in file.parents and file.is_file() and file.suffix in TYPES:
                return route.fulfill(status=200, content_type=TYPES[file.suffix], body=file.read_bytes())
        return route.abort()

    page.route("**/*", handle)
    page.goto(f"{ORIGIN}/page", wait_until="networkidle")
    page.evaluate("async () => { await document.fonts.ready; }")
    broken = page.evaluate(
        "() => [...document.images].filter(i => !i.complete || !i.naturalWidth).map(i => i.src)"
        ".concat([...document.fonts].filter(f => f.status === 'error').map(f => f.family))"
    )
    if broken:
        raise SystemExit(f"Missing images or fonts: {broken}")
    return page


OVERFLOW_CHECK = """(selector) => [...document.querySelectorAll(selector)].flatMap((sheet, index) => {
  const box = sheet.getBoundingClientRect();
  const foot = sheet.querySelector('footer');
  const limit = foot ? foot.getBoundingClientRect().top : box.bottom;
  const body = sheet.querySelector('.body');
  const low = body ? Math.max(...[...body.children].map(k => k.getBoundingClientRect().bottom)) : 0;
  const wide = [...sheet.querySelectorAll('*')].some(k => {
    const r = k.getBoundingClientRect();
    return r.width && (r.right > box.right + 1 || r.left < box.left - 1 || r.bottom > box.bottom + 1);
  });
  const bad = low > limit - 4 || wide || sheet.scrollHeight > sheet.clientHeight + 1
    || sheet.scrollWidth > sheet.clientWidth + 1;
  return bad ? [index + 1] : [];
})"""


def export_playbook(browser, brand: dict) -> None:
    source = WEB / "playbook.html"
    if not source.is_file():
        raise SystemExit("Run tools/build_playbook.py first.")
    page = open_page(browser, fill(source.read_text(encoding="utf-8"), brand), 1000, 1300)
    page.emulate_media(media="print")
    overflow = page.evaluate(OVERFLOW_CHECK, ".page")
    if overflow:
        raise SystemExit(f"Content does not fit on playbook page(s): {overflow}")
    DOCS.mkdir(exist_ok=True)
    count = page.locator(".page").count()
    page.pdf(path=str(DOCS / "playbook.pdf"), prefer_css_page_size=True, print_background=True)
    page.close()
    print(f"docs/playbook.pdf: {count} pages, all fit")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chrome", default=shutil.which("google-chrome"))
    args = parser.parse_args()
    from playwright.sync_api import sync_playwright

    brand = read_json("data/brand.json")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chrome)
        export_playbook(browser, brand)
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
