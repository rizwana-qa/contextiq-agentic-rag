"""Measure WCAG 2.x contrast for the colour pairs the interface uses.

Reads the theme variables from web/assets/app.css. Usage: python tools/check_contrast.py [--save]
This checks colour pairs only. It is not a full accessibility audit.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSS = ROOT / "web" / "assets" / "app.css"
RESULTS = ROOT / "eval" / "contrast.json"

# (label, foreground, background, minimum ratio). 4.5 for text, 3.0 for controls and focus.
THEMED = (
    ("Body text on page", "--text", "--bg", 4.5),
    ("Body text on card", "--text", "--surface", 4.5),
    ("Headings on card", "--ink", "--surface", 4.5),
    ("Muted text on card", "--muted", "--surface", 4.5),
    ("Muted text on tinted panel", "--muted", "--surface-2", 4.5),
    ("Citation gold on card", "--accent", "--surface", 4.5),
    ("Citation gold on tinted panel", "--accent", "--surface-2", 4.5),
    ("Primary button label", "--button-text", "--button", 4.5),
    ("Your question bubble", "--mine-text", "--mine", 4.5),
    ("Badge: policy clause", "--ok-text", "--ok-bg", 4.5),
    ("Badge: not found", "--warn-text", "--warn-bg", 4.5),
    ("Badge: detail needed", "--info-text", "--info-bg", 4.5),
    ("Badge: AI worded", "--ai-text", "--ai-bg", 4.5),
    ("Input border on card", "--field", "--surface", 3.0),
    ("Focus ring on card", "--focus", "--surface", 3.0),
)
# Navy areas are the same in both themes. The lightest hero stop is the worst case.
FIXED = (
    ("Hero heading", "#F8F5EF", "#1B3766", 4.5),
    ("Hero gold heading", "#E0BF7A", "#1B3766", 4.5),
    ("Hero introduction", "#C6CEDF", "#1B3766", 4.5),
    ("Hero small print", "#B7C1D6", "#1B3766", 4.5),
    ("Eyebrow gold", "#D4AF63", "#1B3766", 4.5),
    ("Navigation link", "#DDE3EF", "#0B1426", 4.5),
    ("Footer text", "#C6CEDF", "#0B1426", 4.5),
    ("Footer fine print", "#99A5BE", "#0B1426", 4.5),
    ("Signature label", "#D4AF63", "#0B1426", 4.5),
)


def luminance(colour: str) -> float:
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def ratio(first: str, second: str) -> float:
    high, low = sorted((luminance(first), luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def themes(css: str) -> dict[str, dict[str, str]]:
    def variables(selector: str) -> dict[str, str]:
        block = re.search(re.escape(selector) + r"\s*\{(.*?)\n\}", css, re.S).group(1)
        return dict(re.findall(r"(--[a-z0-9-]+):\s*(#[0-9A-Fa-f]{6})", block))

    light = variables(":root")
    dark = {**light, **variables(':root[data-theme="dark"]')}
    return {"light": light, "dark": dark}


def measure() -> list[dict]:
    rows = []
    for theme, values in themes(CSS.read_text(encoding="utf-8")).items():
        for label, front, back, minimum in THEMED:
            rows.append((theme, label, values[front], values[back], minimum))
    rows += [("both", *pair) for pair in FIXED]
    return [
        {
            "theme": theme,
            "pair": label,
            "foreground": front,
            "background": back,
            "ratio": round(ratio(front, back), 2),
            "minimum": minimum,
            "passes": ratio(front, back) >= minimum,
        }
        for theme, label, front, back, minimum in rows
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    rows = measure()
    for row in rows:
        mark = "PASS" if row["passes"] else "FAIL"
        print(f"{mark} {row['ratio']:5.2f} (min {row['minimum']}) {row['theme']:5} {row['pair']}")
    if args.save:
        RESULTS.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0 if all(r["passes"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
