#!/usr/bin/env python3
"""Automated QA verifier for MLSys-Learning-Notes ZH -> EN translations.

Usage:
  Markdown note:
    python3 check_translation.py notes/04_RL/04_05_diffusionRL.md notes_en/04_RL/04_05_diffusionRL.md
  Jupyter notebook:
    python3 check_translation.py --notebook code/15_diffusion_grpo.ipynb code_en/15_diffusion_grpo.ipynb
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
IMG_SRC_RE = re.compile(r'<img\s+[^>]*src="([^"]+)"')
MD_IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")
HEADING_RE = re.compile(r"^(#{1,6})\s+", re.M)
FENCE_RE = re.compile(r"^```(\w*)", re.M)
TEX_ZH_RE = re.compile(r"\\text\{[^}]*[\u4e00-\u9fff][^}]*\}")

AI_SLOP_PATTERNS = [
    r"\bdelve(?:s|d|ing)?\s+into\b",
    r"\bit is worth noting that\b",
    r"\bnotably,\b",
    r"\bseamlessly\b",
    r"\beffortlessly\b",
    r"\bgame[- ]changing\b",
    r"\bparadigm shift\b",
    r"\bunlocks?\s+the\s+full\s+potential\b",
    r"\btapestry\b",
    r"\bplays?\s+a\s+(?:vital|crucial|pivotal)\s+role\b",
    r"\bdue to the fact that\b",
    r"\b(?:1\.\d+|[2-9](?:\.\d+)?)[x×]\s+faster\b",  # Speedup trap!
    r"\bincreased\s+by\s+(?:\d+(?:\.\d+)?)[x×]\b",
]
AI_SLOP_RES = [re.compile(p, re.I) for p in AI_SLOP_PATTERNS]

# URLs/paths allowed to contain CJK (mirroring notes/ folder names or zhihu links)
ALLOWED_CJK_IN_LINE_RE = re.compile(
    r'(?:\]\([^)]*[\u4e00-\u9fff][^)]*\)|src="[^"]*[\u4e00-\u9fff][^"]*"|zhihu\.com|知乎)'
)


def strip_allowed_cjk(line: str) -> str:
    """Remove CJK inside markdown link targets / img src where paths mirror notes/."""
    # Remove markdown link URLs: [text](url) -> [text]()
    cleaned = re.sub(r"(\[[^\]]*\])\([^)]*\)", r"\1()", line)
    # Remove HTML href/src attributes
    cleaned = re.sub(r'(?:href|src)="[^"]*"', "", cleaned)
    return cleaned


def check_markdown(src_path: Path, dst_path: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if not src_path.exists():
        return [f"Source file not found: {src_path}"], warnings
    if not dst_path.exists():
        return [f"Target file not found: {dst_path}"], warnings

    src = src_path.read_text(encoding="utf-8")
    dst = dst_path.read_text(encoding="utf-8")

    # 1. Frontmatter title check
    src_fm = src.startswith("---\n")
    dst_fm = dst.startswith("---\n")
    if src_fm and not dst_fm:
        errors.append("Missing YAML frontmatter (`---`) in translated file.")

    # 2. Leftover CJK check (excluding mirrored file paths in links/src)
    cjk_lines = []
    for idx, line in enumerate(dst.splitlines(), 1):
        stripped = strip_allowed_cjk(line)
        if CJK_RE.search(stripped):
            cjk_lines.append((idx, line.strip()[:90]))
    if cjk_lines:
        sample = "; ".join(f"L{n}: {t}" for n, t in cjk_lines[:8])
        errors.append(
            f"Found {len(cjk_lines)} line(s) with leftover CJK text: {sample}"
        )

    # 3. Leftover CJK inside LaTeX \text{...}
    tex_zh = TEX_ZH_RE.findall(dst)
    if tex_zh:
        errors.append(f"Found {len(tex_zh)} Chinese \\text{{...}} block(s): {tex_zh[:5]}")

    # 4. Structural parity: headings, code fences, images
    src_headings = [len(m.group(1)) for m in HEADING_RE.finditer(src)]
    dst_headings = [len(m.group(1)) for m in HEADING_RE.finditer(dst)]
    if len(src_headings) != len(dst_headings):
        warnings.append(
            f"Heading count differs: source={len(src_headings)}, target={len(dst_headings)}"
        )

    src_fences = FENCE_RE.findall(src)
    dst_fences = FENCE_RE.findall(dst)
    if len(dst_fences) % 2 != 0:
        errors.append(f"Unbalanced code fences in target: {len(dst_fences)} ``` markers.")
    if len(src_fences) != len(dst_fences):
        errors.append(
            f"Code fence count mismatch: source={len(src_fences)}, target={len(dst_fences)}"
        )

    src_imgs = IMG_SRC_RE.findall(src) + MD_IMG_RE.findall(src)
    dst_imgs = IMG_SRC_RE.findall(dst) + MD_IMG_RE.findall(dst)
    if src_imgs != dst_imgs:
        errors.append(
            f"Image src list mismatch: source={len(src_imgs)}, target={len(dst_imgs)}"
        )

    # 5. Internal .md link parity & target check
    src_md_links = [l for l in MD_LINK_RE.findall(src) if ".md" in l and not l.startswith("http")]
    dst_md_links = [l for l in MD_LINK_RE.findall(dst) if ".md" in l and not l.startswith("http")]
    if len(src_md_links) != len(dst_md_links):
        warnings.append(
            f"Internal .md link count differs: source={len(src_md_links)}, target={len(dst_md_links)}"
        )

    # 6. Display math $$ balance (outside fenced code blocks)
    in_fence = False
    display_math_markers = 0
    for line in dst.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            display_math_markers += line.count("$$")
    if display_math_markers % 2 != 0:
        errors.append(f"Unbalanced `$$` display math delimiters: count={display_math_markers}")

    # 7. AI-slop & speedup-trap scan (outside code blocks)
    in_fence = False
    slop_hits = []
    for idx, line in enumerate(dst.splitlines(), 1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for regex in AI_SLOP_RES:
            m = regex.search(line)
            if m:
                slop_hits.append(f"L{idx}: '{m.group(0)}'")
    if slop_hits:
        warnings.append(
            f"Flagged style/AI-slop/speedup phrases ({len(slop_hits)}): {', '.join(slop_hits[:10])}"
        )

    return errors, warnings


def check_notebook(src_path: Path, dst_path: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if not src_path.exists():
        return [f"Source notebook not found: {src_path}"], warnings
    if not dst_path.exists():
        return [f"Target notebook not found: {dst_path}"], warnings

    try:
        src_nb = json.loads(src_path.read_text(encoding="utf-8"))
        dst_nb = json.loads(dst_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"Invalid JSON: {exc}"], warnings

    src_cells = src_nb.get("cells", [])
    dst_cells = dst_nb.get("cells", [])
    if len(src_cells) != len(dst_cells):
        errors.append(f"Cell count mismatch: source={len(src_cells)}, target={len(dst_cells)}")

    for i, (sc, dc) in enumerate(zip(src_cells, dst_cells)):
        if sc.get("cell_type") != dc.get("cell_type"):
            errors.append(
                f"Cell {i} type mismatch: source={sc.get('cell_type')}, target={dc.get('cell_type')}"
            )
        text = "".join(dc.get("source", []))
        if CJK_RE.search(strip_allowed_cjk(text)):
            errors.append(f"Cell {i} ({dc.get('cell_type')}) still contains CJK characters.")

        if dc.get("cell_type") == "code":
            lines = text.splitlines()
            has_magic = any(
                l.lstrip().startswith(("%", "!", "%%")) for l in lines
            )
            if not has_magic and text.strip():
                try:
                    ast.parse(text)
                except SyntaxError as exc:
                    errors.append(f"Cell {i} Python syntax error: {exc}")

    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify MLSys-Learning-Notes ZH -> EN translation.")
    parser.add_argument("--notebook", action="store_true", help="Verify .ipynb notebook pair")
    parser.add_argument("source", type=Path, help="Chinese source file")
    parser.add_argument("target", type=Path, help="English translated file")
    args = parser.parse_args()

    if args.notebook or args.source.suffix == ".ipynb":
        errors, warnings = check_notebook(args.source, args.target)
    else:
        errors, warnings = check_markdown(args.source, args.target)

    print(f"Checked: {args.source} -> {args.target}")
    for w in warnings:
        print(f"  [WARN] {w}")
    for e in errors:
        print(f"  [FAIL] {e}")

    if not errors and not warnings:
        print("  [PASS] All checks clean.")
    elif not errors:
        print("  [PASS WITH WARNINGS] Review warnings above.")
    else:
        print(f"  [FAILED] {len(errors)} error(s) found.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
