"""Populate `site/en/assets/` from `assets/` and overlay English redrawn PNGs from `assets_en/`.

All English notes keep `<img src="../assets/<slug>/fig-XX.png" ... />` identical to their
Chinese counterparts. At build time this hook copies `assets/` into `site/en/assets/` as
a fallback base and overlays any redrawn files from `assets_en/` (skipping `_src/`), so
newly redrawn figures take effect automatically with zero Markdown edits.
"""

from __future__ import annotations

import shutil
from pathlib import Path


def _copy_tree(src: Path, dst: Path, skip_names: set[str] | None = None) -> None:
    skip = skip_names or set()
    if not src.exists():
        return
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        if any(part in skip or part.startswith(".") for part in rel.parts):
            continue
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def on_post_build(config, **kwargs):
    site_dir = Path(config["site_dir"])
    repo_root = Path(config["config_file_path"]).parent
    en_dir = site_dir / "en"
    if not en_dir.exists():
        return

    en_assets = en_dir / "assets"
    _copy_tree(repo_root / "assets", en_assets)
    _copy_tree(repo_root / "assets_en", en_assets, skip_names={"_src"})
