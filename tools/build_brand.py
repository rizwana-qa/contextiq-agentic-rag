"""Generate the logo files from data/brand.json.

Optional design tool; the running app only needs the files it produces.
Requires: fontTools and Playwright with a local Chrome (for the PNG exports).

Usage: python tools/build_brand.py [--chrome /path/to/chrome]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRAND_DIR = ROOT / "web" / "assets" / "brand"
FONT_DIR = ROOT / "web" / "assets" / "fonts"

NAVY, IVORY, GOLD, GOLD_DEEP, TEAL = "#0C1B33", "#F4EFE4", "#D4AF63", "#8A6A22", "#5EEAD4"

# Concept: layers of context around a single answer.
MARK = (
    f'<rect width="64" height="64" rx="16" fill="{NAVY}"/>'
    f'<path d="M46.4 17.6 A20.4 20.4 0 1 0 46.4 46.4" fill="none" stroke="{GOLD}" stroke-width="5.5" stroke-linecap="round"/>'
    f'<path d="M39.8 24.2 A11 11 0 1 0 39.8 39.8" fill="none" stroke="{IVORY}" stroke-width="5" stroke-linecap="round"/>'
    f'<circle cx="46" cy="32" r="5" fill="{TEAL}"/>'
)
RING = '<rect x="0.5" y="0.5" width="63" height="63" rx="15.5" fill="none" stroke="#2B3D63"/>'


def svg(width: float, height: float, body: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:g}" height="{height:g}" '
        f'viewBox="0 0 {width:g} {height:g}" role="img" aria-label="{title}"><title>{title}</title>{body}</svg>\n'
    )


def outline(font, text: str, size: float, x: float, baseline: float, colour: str) -> tuple[str, float]:
    """Convert text to SVG paths so the logo renders without the font installed."""
    from fontTools.pens.svgPathPen import SVGPathPen

    glyphs = font.getGlyphSet()
    cmap = font.getBestCmap()
    scale = size / font["head"].unitsPerEm
    paths = []
    for character in text:
        name = cmap[ord(character)]
        pen = SVGPathPen(glyphs)
        glyphs[name].draw(pen)
        commands = pen.getCommands()
        if commands:
            paths.append(
                f'<path transform="translate({x:.2f} {baseline:.2f}) scale({scale:.5f} {-scale:.5f})" '
                f'd="{commands}" fill="{colour}"/>'
            )
        x += glyphs[name].width * scale
    return "".join(paths), x


def find_fonts() -> dict[str, Path]:
    candidates = {
        "Lora-Variable.ttf": ["/usr/share/fonts/truetype/google-fonts/Lora-Variable.ttf"],
        "Inter-Regular.otf": ["/usr/share/fonts/opentype/inter/Inter-Regular.otf"],
        "Inter-SemiBold.otf": ["/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"],
        "Inter-Bold.otf": ["/usr/share/fonts/opentype/inter/Inter-Bold.otf"],
    }
    found = {}
    for name, system_paths in candidates.items():
        options = [FONT_DIR / name, *map(Path, system_paths)]
        match = next((p for p in options if p.is_file()), None)
        if match is None:
            raise SystemExit(f"Font not found: {name}. Copy it into {FONT_DIR}.")
        found[name] = match
    return found


def build_vectors(brand: dict) -> dict[str, tuple[float, float]]:
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont

    fonts = find_fonts()
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    BRAND_DIR.mkdir(parents=True, exist_ok=True)
    for name, source in fonts.items():
        if source.parent != FONT_DIR:
            shutil.copyfile(source, FONT_DIR / name)

    serif = instantiateVariableFont(TTFont(fonts["Lora-Variable.ttf"]), {"wght": 600})
    sans = TTFont(fonts["Inter-Bold.otf"])
    name = brand["name"]
    lead, accent = brand["wordmark_lead"], brand["wordmark_accent"]

    sizes = {}
    (BRAND_DIR / "mark.svg").write_text(svg(64, 64, MARK, name), encoding="utf-8")
    sizes["mark"] = (64, 64)
    for variant, ink, highlight, extra in (
        ("light", NAVY, GOLD_DEEP, ""),
        ("dark", IVORY, GOLD, RING),
    ):
        first, end = outline(serif, lead, 42, 80, 46.5, ink)
        second, end = outline(sans, accent, 40, end + 1.5, 46.5, highlight)
        width = round(end + 4)
        body = MARK + extra + first + second
        (BRAND_DIR / f"lockup-{variant}.svg").write_text(svg(width, 64, body, name), encoding="utf-8")
        sizes[f"lockup-{variant}"] = (width, 64)
    return sizes


def build_pngs(sizes: dict, chrome: str | None) -> None:
    from playwright.sync_api import sync_playwright

    jobs = [("mark", "mark-512", 8), ("mark", "favicon-32", 0.5), ("mark", "apple-touch-180", 180 / 64),
            ("lockup-light", "lockup-light", 6), ("lockup-dark", "lockup-dark", 6)]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chrome)
        for source, target, scale in jobs:
            width, height = sizes[source]
            page = browser.new_page(
                viewport={"width": round(width * scale), "height": round(height * scale)}
            )
            markup = (BRAND_DIR / f"{source}.svg").read_text(encoding="utf-8")
            markup = markup.replace(
                f'width="{width:g}" height="{height:g}"',
                f'width="{round(width * scale)}" height="{round(height * scale)}"',
                1,
            )
            page.set_content(f'<body style="margin:0">{markup}</body>')
            page.screenshot(path=str(BRAND_DIR / f"{target}.png"), omit_background=True)
            page.close()
        browser.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chrome", default=shutil.which("google-chrome"))
    args = parser.parse_args()
    brand = json.loads((ROOT / "data" / "brand.json").read_text(encoding="utf-8"))
    sizes = build_vectors(brand)
    build_pngs(sizes, args.chrome)
    print("Logo files written to", BRAND_DIR.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
