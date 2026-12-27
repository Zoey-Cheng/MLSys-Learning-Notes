#!/usr/bin/env python3
"""Generate a rendered-Markdown + KaTeX side-by-side HTML diff viewer
comparing `git HEAD` vs. working-tree files under `notes/`.

Renders bold, inline code, links, headings, blockquotes, lists, and KaTeX math
(using the repo's self-hosted docs/katex/) with atomic math/code-safe inline
diff highlighting so formulas are never split by <mark> tags.

Usage:
  python3 build_zh_diff_html.py [--out notes_en/_review/zh-polish-diff.html]
"""

from __future__ import annotations

import argparse
import difflib
import html
import re
import subprocess
import sys
from pathlib import Path

# Tokenize into atomic units so diff highlights never split inside $...$, `...`, or **...**
TOKEN_RE = re.compile(
    r"(\$\$[\s\S]*?\$\$|\$[^$\n]+\$|`[^`\n]+`|\[[^\]]+\]\([^)]+\)|[A-Za-z0-9_./:-]+|\s+|.)"
)


def git_modified_notes(repo: Path) -> list[str]:
    res = subprocess.run(
        ["git", "-C", str(repo), "-c", "core.quotepath=false", "diff", "--name-only", "HEAD", "--", "notes/"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in res.stdout.splitlines() if line.strip().endswith(".md")]


def git_show_head(repo: Path, rel_path: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), "show", f"HEAD:{rel_path}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


def render_inline_md(raw: str) -> str:
    """Render inline Markdown (bold, code, links) while protecting $...$ math verbatim."""
    # Protect math and code spans with placeholders first
    placeholders: list[str] = []

    def stash(html_frag: str) -> str:
        idx = len(placeholders)
        placeholders.append(html_frag)
        return f"\x00PH{idx}\x00"

    # 1. Stash display & inline math untouched (HTML-escaped so KaTeX reads raw LaTeX)
    s = re.sub(r"\$\$[\s\S]*?\$\$|\$[^$\n]+\$", lambda m: stash(html.escape(m.group(0))), raw)
    # 2. Stash inline code
    s = re.sub(r"`([^`\n]+)`", lambda m: stash(f'<code class="md-code">{html.escape(m.group(1))}</code>'), s)
    # 3. Stash markdown links
    s = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: stash(f'<a class="md-link" href="{html.escape(m.group(2))}" target="_blank">{html.escape(m.group(1))}</a>'),
        s,
    )
    # 4. Escape remaining text, then apply **bold** and *italic*
    s = html.escape(s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)

    # Restore placeholders
    for idx, frag in enumerate(placeholders):
        s = s.replace(f"\x00PH{idx}\x00", frag)
    return s


def strip_md_prefix(line: str) -> tuple[str, str]:
    """Extract block-level markdown prefix (heading, quote, bullet) for clean visual rendering."""
    m = re.match(r"^(#{1,6})\s+(.*)$", line)
    if m:
        lvl = len(m.group(1))
        return f"md-h{min(lvl, 4)}", m.group(2)
    m = re.match(r"^>\s?(.*)$", line)
    if m:
        return "md-quote", m.group(1)
    m = re.match(r"^(\s*)[-*]\s+(.*)$", line)
    if m:
        cls = "md-li md-li-sub" if len(m.group(1)) >= 2 else "md-li"
        return cls, m.group(2)
    return "md-p", line


def render_token_html(tok: str) -> str:
    """Render a single diff token cleanly (math stays intact for KaTeX, code becomes <code>)."""
    if (tok.startswith("$") and tok.endswith("$")) or (tok.startswith("$$") and tok.endswith("$$")):
        return html.escape(tok)
    if tok.startswith("`") and tok.endswith("`") and len(tok) >= 2:
        return f'<code class="md-code">{html.escape(tok[1:-1])}</code>'
    m = re.match(r"^\[([^\]]+)\]\(([^)]+)\)$", tok)
    if m:
        return f'<a class="md-link" href="{html.escape(m.group(2))}" target="_blank">{html.escape(m.group(1))}</a>'
    return html.escape(tok)


def render_diff_line(old_line: str, new_line: str) -> tuple[str, str, str, str]:
    """Return (cls_l, html_l, cls_r, html_r) with rendered Markdown + atomic token diff."""
    cls_l, body_l = strip_md_prefix(old_line)
    cls_r, body_r = strip_md_prefix(new_line)

    # Convert **bold** into balanced markers outside tokens by stripping ** before token diff
    # and applying bold on full-span matches cleanly
    def prep(text: str) -> list[tuple[str, bool]]:
        """Split text into [(token, is_bold)] preserving $...$ and `...` atomically."""
        out: list[tuple[str, bool]] = []
        bold = False
        # Split on ** first (outside math/code)
        parts = re.split(r"(\*\*)", text)
        for p in parts:
            if p == "**":
                bold = not bold
                continue
            if not p:
                continue
            for t in TOKEN_RE.findall(p):
                out.append((t, bold))
        return out

    toks_l = prep(body_l)
    toks_r = prep(body_r)
    seq_l = [t for t, _ in toks_l]
    seq_r = [t for t, _ in toks_r]

    sm = difflib.SequenceMatcher(None, seq_l, seq_r, autojunk=False)
    parts_l: list[str] = []
    parts_r: list[str] = []

    def emit(items: list[tuple[str, bool]], mark_cls: str | None) -> str:
        buf = []
        for t, is_b in items:
            frag = render_token_html(t)
            if is_b:
                frag = f"<strong>{frag}</strong>"
            buf.append(frag)
        joined = "".join(buf)
        if mark_cls and joined.strip():
            return f'<mark class="{mark_cls}">{joined}</mark>'
        return joined

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            parts_l.append(emit(toks_l[i1:i2], None))
            parts_r.append(emit(toks_r[j1:j2], None))
        elif tag == "delete":
            parts_l.append(emit(toks_l[i1:i2], "del"))
        elif tag == "insert":
            parts_r.append(emit(toks_r[j1:j2], "ins"))
        elif tag == "replace":
            parts_l.append(emit(toks_l[i1:i2], "del"))
            parts_r.append(emit(toks_r[j1:j2], "ins"))

    return cls_l, "".join(parts_l), cls_r, "".join(parts_r)


def render_plain_line(line: str) -> tuple[str, str]:
    cls, body = strip_md_prefix(line)
    if not body.strip():
        return "md-empty", "&nbsp;"
    return cls, render_inline_md(body)


def count_prose_chars(text: str) -> int:
    """Count non-code, non-whitespace characters for an honest prose compression metric."""
    in_code = False
    total = 0
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        total += len(re.sub(r"\s+", "", line))
    return total


def build_rows(old_text: str, new_text: str) -> tuple[list[dict], dict]:
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)

    old_chars = count_prose_chars(old_text)
    new_chars = count_prose_chars(new_text)
    pct = round((new_chars - old_chars) / old_chars * 100, 1) if old_chars else 0.0

    rows: list[dict] = []
    stats = {
        "changed": 0, "added": 0, "deleted": 0, "hunks": 0,
        "old_chars": old_chars, "new_chars": new_chars, "char_pct": pct,
    }

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                cls, rendered = render_plain_line(old_lines[i1 + offset])
                rows.append(
                    {
                        "kind": "equal",
                        "ln_l": i1 + offset + 1,
                        "ln_r": j1 + offset + 1,
                        "cls_l": cls,
                        "cls_r": cls,
                        "left": rendered,
                        "right": rendered,
                    }
                )
        elif tag == "replace":
            stats["hunks"] += 1
            n_old = i2 - i1
            n_new = j2 - j1
            n_max = max(n_old, n_new)
            for k in range(n_max):
                has_l = k < n_old
                has_r = k < n_new
                if has_l and has_r:
                    stats["changed"] += 1
                    cls_l, hl_l, cls_r, hl_r = render_diff_line(old_lines[i1 + k], new_lines[j1 + k])
                    rows.append(
                        {
                            "kind": "replace",
                            "ln_l": i1 + k + 1,
                            "ln_r": j1 + k + 1,
                            "cls_l": cls_l,
                            "cls_r": cls_r,
                            "left": hl_l,
                            "right": hl_r,
                        }
                    )
                elif has_l:
                    stats["deleted"] += 1
                    cls_l, body_l = render_plain_line(old_lines[i1 + k])
                    rows.append(
                        {
                            "kind": "delete",
                            "ln_l": i1 + k + 1,
                            "ln_r": "",
                            "cls_l": cls_l,
                            "cls_r": "md-empty",
                            "left": f'<mark class="del">{body_l}</mark>',
                            "right": "&nbsp;",
                        }
                    )
                else:
                    stats["added"] += 1
                    cls_r, body_r = render_plain_line(new_lines[j1 + k])
                    rows.append(
                        {
                            "kind": "insert",
                            "ln_l": "",
                            "ln_r": j1 + k + 1,
                            "cls_l": "md-empty",
                            "cls_r": cls_r,
                            "left": "&nbsp;",
                            "right": f'<mark class="ins">{body_r}</mark>',
                        }
                    )
        elif tag == "delete":
            stats["hunks"] += 1
            for idx in range(i1, i2):
                stats["deleted"] += 1
                cls_l, body_l = render_plain_line(old_lines[idx])
                rows.append(
                    {
                        "kind": "delete",
                        "ln_l": idx + 1,
                        "ln_r": "",
                        "cls_l": cls_l,
                        "cls_r": "md-empty",
                        "left": f'<mark class="del">{body_l}</mark>',
                        "right": "&nbsp;",
                    }
                )
        elif tag == "insert":
            stats["hunks"] += 1
            for idx in range(j1, j2):
                stats["added"] += 1
                cls_r, body_r = render_plain_line(new_lines[idx])
                rows.append(
                    {
                        "kind": "insert",
                        "ln_l": "",
                        "ln_r": idx + 1,
                        "cls_l": "md-empty",
                        "cls_r": cls_r,
                        "left": "&nbsp;",
                        "right": f'<mark class="ins">{body_r}</mark>',
                    }
                )

    changed_indices = {i for i, r in enumerate(rows) if r["kind"] != "equal"}
    for i, r in enumerate(rows):
        r["near"] = any((i + d) in changed_indices for d in range(-2, 3))
    return rows, stats


def render_html(files_data: list[dict]) -> str:
    sidebar_items = []
    sections = []

    for idx, f in enumerate(files_data):
        fid = f"file-{idx}"
        rel = html.escape(f["rel_path"])
        short = html.escape(Path(f["rel_path"]).name)
        st = f["stats"]
        active_cls = " active" if idx == 0 else ""

        pct_sign = "+" if st["char_pct"] > 0 else ""
        sidebar_items.append(
            f'<button class="nav-item{active_cls}" data-target="{fid}" onclick="showFile(\'{fid}\', this)">'
            f'<div class="nav-title">{short}</div>'
            f'<div class="nav-meta">正文字数 {pct_sign}{st["char_pct"]}% · {st["hunks"]} 处改动</div>'
            f"</button>"
        )

        tr_list = []
        prev_shown_compact = True
        for r in f["rows"]:
            kind = r["kind"]
            near_attr = "1" if r["near"] else "0"
            if not r["near"] and prev_shown_compact:
                tr_list.append(
                    '<tr class="sep-row"><td colspan="4">⋯ 未改动段落已折叠（点右上角「全文对照」展开） ⋯</td></tr>'
                )
                prev_shown_compact = False
            elif r["near"]:
                prev_shown_compact = True

            tr_list.append(
                f'<tr class="row-{kind}" data-near="{near_attr}">'
                f'<td class="ln">{r["ln_l"]}</td>'
                f'<td class="cell left"><div class="md-block {r["cls_l"]}">{r["left"] or "&nbsp;"}</div></td>'
                f'<td class="ln">{r["ln_r"]}</td>'
                f'<td class="cell right"><div class="md-block {r["cls_r"]}">{r["right"] or "&nbsp;"}</div></td>'
                f"</tr>"
            )

        revert_cmd = html.escape(f'git checkout -- "{f["rel_path"]}"')
        sections.append(
            f'<section id="{fid}" class="file-section{active_cls}">'
            f'<div class="file-header">'
            f'<div><h2>{rel}</h2>'
            f'<span class="badge">正文 {st["old_chars"]} → {st["new_chars"]} 字（{pct_sign}{st["char_pct"]}%）</span> '
            f'<span class="badge mod">改写 {st["changed"]} 行</span> '
            f'<span class="badge add">+{st["added"]}</span> '
            f'<span class="badge del">-{st["deleted"]}</span></div>'
            f'<div class="revert-box">回退单篇：<code>{revert_cmd}</code></div>'
            f"</div>"
            f'<table class="diff-table">'
            f"<colgroup><col class='c-ln'><col class='c-txt'><col class='c-ln'><col class='c-txt'></colgroup>"
            f"<thead><tr><th>#</th><th>中文原稿（git HEAD）</th><th>#</th><th>打磨后中文（渲染预览）</th></tr></thead>"
            f"<tbody>{''.join(tr_list)}</tbody>"
            f"</table>"
            f"</section>"
        )

    total_files = len(files_data)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>中文原稿打磨左右对照（渲染版）— MLSys-Learning-Notes</title>
<link rel="stylesheet" href="../../docs/katex/katex.min.css" />
<script defer src="../../docs/katex/katex.min.js"></script>
<script defer src="../../docs/katex/auto-render.min.js"></script>
<link rel="stylesheet" href="../../docs/katex/katex.min.css" />
<script defer src="../../docs/katex/katex.min.js"></script>
<script defer src="../../docs/katex/auto-render.min.js"></script>
<style>
  :root {{
    --bg: #f8fafc;
    --panel: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --del-bg: #fee2e2;
    --del-mark: #fecaca;
    --ins-bg: #dcfce7;
    --ins-mark: #bbf7d0;
    --accent: #3b82f6;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", "Segoe UI", sans-serif;
    background: var(--bg); color: var(--text); display: flex; height: 100vh; overflow: hidden;
  }}
  aside {{
    width: 268px; flex-shrink: 0; background: var(--panel); border-right: 1px solid var(--border);
    display: flex; flex-direction: column; overflow: hidden;
  }}
  .brand {{ padding: 16px; border-bottom: 1px solid var(--border); }}
  .brand h1 {{ margin: 0 0 4px; font-size: 15px; }}
  .brand p {{ margin: 0; font-size: 12px; color: var(--muted); }}
  .nav-list {{ overflow-y: auto; padding: 8px; flex: 1; }}
  .nav-item {{
    width: 100%; text-align: left; border: 1px solid transparent; background: transparent;
    padding: 10px 12px; border-radius: 8px; cursor: pointer; margin-bottom: 4px;
  }}
  .nav-item:hover {{ background: #f1f5f9; }}
  .nav-item.active {{ background: #eff6ff; border-color: #bfdbfe; }}
  .nav-title {{ font-size: 13px; font-weight: 600; color: var(--text); word-break: break-all; }}
  .nav-meta {{ font-size: 11px; color: var(--muted); margin-top: 3px; }}

  main {{ flex: 1; display: flex; flex-direction: column; overflow: hidden; }}
  .topbar {{
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 10px 20px; background: var(--panel); border-bottom: 1px solid var(--border);
  }}
  .controls {{ display: flex; gap: 8px; align-items: center; }}
  .btn {{
    padding: 6px 12px; border-radius: 6px; border: 1px solid var(--border); background: #fff;
    font-size: 12.5px; cursor: pointer; font-weight: 500; color: var(--text);
  }}
  .btn.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .content {{ flex: 1; overflow-y: auto; padding: 16px 20px 48px; }}
  .file-section {{ display: none; }}
  .file-section.active {{ display: block; }}
  .file-header {{
    display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap;
    gap: 8px; margin-bottom: 12px;
  }}
  .file-header h2 {{ margin: 0 0 6px; font-size: 16px; }}
  .badge {{
    display: inline-block; font-size: 11.5px; padding: 2px 8px; border-radius: 999px;
    background: #e2e8f0; color: #334155; font-weight: 500;
  }}
  .badge.mod {{ background: #fef3c7; color: #92400e; }}
  .badge.add {{ background: var(--ins-bg); color: #166534; }}
  .badge.del {{ background: var(--del-bg); color: #991b1b; }}
  .revert-box {{ font-size: 12px; color: var(--muted); }}
  .revert-box code {{
    background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 11.5px; color: #334155;
  }}

  .diff-table {{
    width: 100%; border-collapse: collapse; table-layout: fixed;
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden;
    font-size: 14.5px; line-height: 1.75;
  }}
  .diff-table col.c-ln {{ width: 44px; }}
  .diff-table col.c-txt {{ width: calc(50% - 44px); }}
  .diff-table thead th {{
    background: #f1f5f9; color: #334155; font-size: 12.5px; font-weight: 600;
    padding: 9px 14px; text-align: left; border-bottom: 1px solid var(--border);
    position: sticky; top: 0; z-index: 2;
  }}
  .diff-table td {{
    padding: 6px 14px; vertical-align: top; border-bottom: 1px solid #f1f5f9;
    word-break: break-word;
  }}
  .diff-table td.ln {{
    padding: 6px 8px; color: #94a3b8; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px; text-align: right; background: #f8fafc; user-select: none;
    border-right: 1px solid var(--border);
  }}
  .diff-table td.left {{ border-right: 1px solid var(--border); }}
  tr.row-replace td.left, tr.row-delete td.left {{ background: #fff7f7; }}
  tr.row-replace td.right, tr.row-insert td.right {{ background: #f2fdf5; }}
  mark.del {{ background: var(--del-mark); color: #7f1d1d; padding: 1px 3px; border-radius: 3px; text-decoration: line-through; }}
  mark.ins {{ background: var(--ins-mark); color: #14532d; padding: 1px 3px; border-radius: 3px; }}
  tr.sep-row td {{
    background: #f8fafc; color: #94a3b8; text-align: center; font-size: 12px; padding: 6px;
    border-top: 1px dashed var(--border); border-bottom: 1px dashed var(--border);
  }}
  body.compact-mode tr.row-equal[data-near="0"] {{ display: none; }}
  body:not(.compact-mode) tr.sep-row {{ display: none; }}

  /* Rendered Markdown block styling */
  .md-h1 {{ font-size: 18px; font-weight: 700; margin: 2px 0; }}
  .md-h2 {{ font-size: 16.5px; font-weight: 700; margin: 2px 0; color: #1e293b; }}
  .md-h3 {{ font-size: 15.5px; font-weight: 600; margin: 2px 0; color: #1e293b; }}
  .md-h4 {{ font-size: 14.5px; font-weight: 600; margin: 2px 0; }}
  .md-quote {{
    border-left: 3px solid #94a3b8; padding-left: 10px; color: #334155;
  }}
  .md-li {{ padding-left: 16px; position: relative; }}
  .md-li::before {{ content: "•"; position: absolute; left: 4px; color: #64748b; }}
  .md-li-sub {{ padding-left: 32px; }}
  .md-li-sub::before {{ left: 18px; content: "◦"; }}
  .md-code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px;
    background: #f1f5f9; border: 1px solid #e2e8f0; padding: 1px 5px; border-radius: 4px; color: #0f172a;
  }}
  .md-link {{ color: #2563eb; text-decoration: none; }}
  .md-link:hover {{ text-decoration: underline; }}
  .katex {{ font-size: 1.02em; }}
</style>
</head>
<body class="compact-mode">
  <aside>
    <div class="brand">
      <h1>中文打磨左右对照（渲染版）</h1>
      <p>共 {total_files} 篇有中文改动（对比 git HEAD）</p>
    </div>
    <div class="nav-list">
      {''.join(sidebar_items)}
    </div>
  </aside>
  <main>
    <div class="topbar">
      <div style="font-size:13px;color:var(--muted)">左列：原版中文（git HEAD） ｜ 右列：打磨后中文（已渲染 Markdown + KaTeX 公式）</div>
      <div class="controls">
        <button id="btn-compact" class="btn active" onclick="setMode(true)">只看改动块 (±2行)</button>
        <button id="btn-full" class="btn" onclick="setMode(false)">全文对照</button>
      </div>
    </div>
    <div class="content">
      {''.join(sections)}
    </div>
  </main>
<script>
  function showFile(id, btn) {{
    document.querySelectorAll('.file-section').forEach(s => s.classList.remove('active'));
    document.querySelectorAll('.nav-item').forEach(b => b.classList.remove('active'));
    document.getElementById(id).classList.add('active');
    btn.classList.add('active');
    document.querySelector('.content').scrollTop = 0;
  }}
  function setMode(compact) {{
    document.body.classList.toggle('compact-mode', compact);
    document.getElementById('btn-compact').classList.toggle('active', compact);
    document.getElementById('btn-full').classList.toggle('active', !compact);
  }}
  window.addEventListener('DOMContentLoaded', () => {{
    if (typeof renderMathInElement === 'function') {{
      renderMathInElement(document.querySelector('.content'), {{
        delimiters: [
          {{ left: '$$', right: '$$', display: true }},
          {{ left: '$', right: '$', display: false }}
        ],
        throwOnError: false
      }});
    }}
  }});
</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Build rendered side-by-side HTML diff for polished Chinese notes.")
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("/Users/bytedance/Desktop/Study/web/MLSys-Learning-Notes"),
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    repo = args.repo.resolve()
    out_path = args.out or (repo / "notes_en/_review/zh-polish-diff.html")

    modified = git_modified_notes(repo)
    if not modified:
        print("No modified files under notes/ compared to HEAD.")
        return 0

    files_data = []
    for rel in modified:
        old_txt = git_show_head(repo, rel)
        new_txt = (repo / rel).read_text(encoding="utf-8")
        rows, stats = build_rows(old_txt, new_txt)
        files_data.append({"rel_path": rel, "rows": rows, "stats": stats})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_html(files_data), encoding="utf-8")
    print(f"Wrote rendered side-by-side HTML diff for {len(files_data)} file(s) -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
