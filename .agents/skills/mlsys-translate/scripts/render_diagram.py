#!/usr/bin/env python3
"""Render standalone HTML/SVG diagram files to crisp 2x Retina PNGs via headless Chrome.

Adds extra outer window height to compensate for Chrome headless UI chrome inset,
then crops cleanly to exact (width*scale, height*scale) from top-left (0, 0).

Usage:
  python3 render_diagram.py input.html output.png --width 720 --height 480 [--scale 2]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
]

# Chrome --headless=new reserves ~87-140px of window height for browser UI frame on macOS.
CHROME_HEIGHT_PAD = 180


def find_chrome() -> str:
    for cand in CHROME_CANDIDATES:
        if Path(cand).exists():
            return cand
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    raise FileNotFoundError("Google Chrome / Chromium not found.")


def crop_top_left(png_path: Path, target_w: int, target_h: int) -> None:
    try:
        from PIL import Image
    except ImportError:
        # Fallback to repo .venv-mkdocs python if system python lacks PIL
        venv_py = Path(__file__).resolve().parents[4] / ".venv-mkdocs/bin/python"
        if venv_py.exists():
            code = (
                f"from PIL import Image; "
                f"im=Image.open({str(png_path)!r}); "
                f"im.crop((0,0,{target_w},{target_h})).save({str(png_path)!r})"
            )
            subprocess.run([str(venv_py), "-c", code], check=True)
            return
        raise
    im = Image.open(png_path)
    im.crop((0, 0, target_w, target_h)).save(png_path)


def render(html_path: Path, out_png: Path, width: int, height: int, scale: int = 2) -> None:
    chrome = find_chrome()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        f"--force-device-scale-factor={scale}",
        f"--window-size={width},{height + CHROME_HEIGHT_PAD}",
        f"--screenshot={out_png.resolve()}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out_png.exists():
        raise RuntimeError(f"Chrome screenshot failed ({res.returncode}): {res.stderr}")
    crop_top_left(out_png, width * scale, height * scale)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render HTML/SVG diagram to 2x PNG.")
    parser.add_argument("html", type=Path)
    parser.add_argument("png", type=Path)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--scale", type=int, default=2)
    args = parser.parse_args()

    render(args.html, args.png, args.width, args.height, args.scale)
    print(f"Rendered {args.png} ({args.width * args.scale}x{args.height * args.scale}px)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
