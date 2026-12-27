"""Inject a polite AI-translation disclaimer banner at the top of every English page,
and enforce canonical 01..07 sidebar section order across both zh and en builds.

To remove the banner from a specific English note after manual human review, add
`en_reviewed: true` to that note's YAML frontmatter.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import quote

from mkdocs.plugins import event_priority

# Canonical folder order (matches 01_ .. 07_)
SECTION_ORDER = [
    "首页",
    "Home",
    "模型基础",
    "Model Foundations",
    "训练策略",
    "Training Parallelism",
    "训练方法",
    "Training Methods",
    "RL",
    "推理优化",
    "Inference Optimization",
    "算子",
    "Kernels & Ops",
    "♪ 手写题 Quick Ref",
    "♪ Coding Quick Ref",
]
_ORDER_INDEX = {name: i for i, name in enumerate(SECTION_ORDER)}


def _is_english_build(config, page=None) -> bool:
    if Path(config["site_dir"]).name == "en":
        return True
    if page is not None and getattr(page.file, "locale", None) == "en":
        return True
    if page is not None and str(getattr(page.file, "src_uri", "")).startswith("en/"):
        return True
    return False


@event_priority(-200)
def on_nav(nav, config, files, **kwargs):
    """Guarantee identical Home -> 01..07 section order AFTER awesome-pages & i18n."""
    nav.items.sort(key=lambda item: (_ORDER_INDEX.get(item.title, 999), item.title or ""))
    return nav


def on_page_markdown(markdown, page, config, files, **kwargs):
    """Prepend a concise AI-assisted translation notice on every unreviewed English page."""
    if not _is_english_build(config, page):
        return markdown
    if page.meta.get("en_reviewed") is True:
        return markdown

    # page.url in en build may be "en/01_模型基础/..." or "01_模型基础/..."
    rel_url = page.url or "index.html"
    if rel_url.startswith("en/"):
        rel_url = rel_url[3:]
    depth = rel_url.count("/")
    # From /en/<rel_url> back to /<rel_url>: go up (depth + 1) levels
    zh_href = ("../" * (depth + 1)) + quote(rel_url, safe="/%")

    notice = (
        '!!! note "English Edition"\n'
        f'    Originally written in <a href="{zh_href}">Chinese</a> to keep learning velocity high, '
        "and translated into English with AI assistance (still being polished).\n"
    )

    m = re.search(r"^(#\s+.+\n)", markdown, re.M)
    if m:
        pos = m.end()
        return markdown[:pos] + "\n" + notice + "\n" + markdown[pos:].lstrip("\n")
    return notice + "\n" + markdown
