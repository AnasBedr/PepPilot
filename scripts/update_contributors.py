#!/usr/bin/env python3
"""Generate docs/assets/contributors.svg from GitHub's live contributors graph.

Usage:
    python scripts/update_contributors.py
"""
from __future__ import annotations

import base64
import html
import json
import subprocess
import urllib.request
from pathlib import Path

REPO = "YuyangSunshine/PepPilot"
ROOT = Path(__file__).resolve().parents[1]
OUT_SVG = ROOT / "docs" / "assets" / "contributors.svg"


def fetch_contributors() -> list[dict]:
    try:
        raw = subprocess.check_output(
            ["gh", "api", f"repos/{REPO}/contributors?per_page=100"],
            text=True,
            encoding="utf-8",
        )
        return json.loads(raw)
    except Exception:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{REPO}/contributors?per_page=100",
            headers={"User-Agent": "PepPilot-Contributor-Sync"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))


def fetch_avatar_data_uri(url: str) -> str:
    sep = "&" if "?" in url else "?"
    sized_url = f"{url}{sep}s=128"
    req = urllib.request.Request(sized_url, headers={"User-Agent": "PepPilot-Contributor-Sync"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        ctype = resp.headers.get("Content-Type", "image/png").split(";")[0].strip()
        raw = resp.read()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{ctype};base64,{b64}"


def build_svg(contributors: list[dict], cols: int = 8) -> str:
    radius = 30
    diam = radius * 2
    gap_x = 24
    gap_y = 32
    pad_x = 12
    pad_y = 10
    label_h = 18

    visible = [c for c in contributors if c.get("type") != "Bot"]
    n = len(visible)
    used_cols = max(1, min(cols, n))
    rows = (n + cols - 1) // cols if n else 1
    cell_w = diam + gap_x
    cell_h = diam + label_h + gap_y

    width = pad_x * 2 + used_cols * diam + max(0, used_cols - 1) * gap_x
    height = pad_y * 2 + rows * (diam + label_h) + max(0, rows - 1) * gap_y

    defs: list[str] = []
    items: list[str] = []
    for idx, c in enumerate(visible):
        row, col = divmod(idx, cols)
        cx = pad_x + col * cell_w + radius
        cy = pad_y + row * cell_h + radius
        login = str(c["login"])
        login_esc = html.escape(login)
        short_name = login if len(login) <= 13 else login[:12] + "…"
        data_uri = fetch_avatar_data_uri(c["avatar_url"])
        clip_id = f"clip-c{idx}"
        defs.append(
            f'    <clipPath id="{clip_id}"><circle cx="{cx}" cy="{cy}" r="{radius}"/></clipPath>'
        )
        items.append(
            f'  <g>\n'
            f'    <title>@{login_esc} ({c.get("contributions", 0)} commits)</title>\n'
            f'    <circle cx="{cx}" cy="{cy}" r="{radius + 1.5}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.5"/>\n'
            f'    <image href="{data_uri}" x="{cx - radius}" y="{cy - radius}" width="{diam}" height="{diam}" clip-path="url(#{clip_id})" preserveAspectRatio="xMidYMid slice"/>\n'
            f'    <text x="{cx}" y="{cy + radius + 15}" text-anchor="middle" font-family="-apple-system,BlinkMacSystemFont,\'Segoe UI\',Helvetica,Arial,sans-serif" font-size="10.5" fill="#475569">{html.escape(short_name)}</text>\n'
            f'  </g>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="PepPilot Community Contributors">\n'
        f'  <defs>\n'
        + "\n".join(defs)
        + "\n  </defs>\n"
        + "\n".join(items)
        + "\n</svg>\n"
    )


def main() -> None:
    contributors = fetch_contributors()
    svg = build_svg(contributors)
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text(svg, encoding="utf-8")
    print(f"Wrote {OUT_SVG} with {len(contributors)} contributors ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
