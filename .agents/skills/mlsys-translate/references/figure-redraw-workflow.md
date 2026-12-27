# Chinese-Labeled Figure Handling & Redraw Workflow

Figures under `assets/<slug>/` fall into two categories:
1. **Paper / English-labeled figures** (e.g., `assets/01-transformer/fig-01.png`): already in English — **reuse directly, no redraw needed**.
2. **Self-drawn Chinese-labeled diagrams** (e.g., `assets/15-diffusion-rl/fig-01.png`): contain Chinese titles, axis labels, or annotations baked into the PNG — **redraw cleanly into `assets_en/<slug>/fig-XX.png`**.

Because `hooks/merge_assets_en.py` copies `assets/` → `site/en/assets/` and overlays `assets_en/` (skipping `assets_en/_src/`) at build time, both `notes/` and `notes_en/` keep the exact same `<img src="../assets/<slug>/fig-XX.png" ... />` path.

---

## Visual Style Specification
- **Background**: pure white (`#FFFFFF`), 2× Retina resolution (`--scale 2`), clean margins.
- **Typography**: `-apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, sans-serif` + monospace (`SF Mono`, `Menlo`, `Consolas`) for tensor shapes, formulas, and identifiers.
- **Palette**: restrained slate grays (`#1E293B`, `#475569`, `#CBD5E1`) with 2–3 semantic accents matching the original figure's color semantics (follow flat-visual-color-palette; keep EN and CN color coding aligned).
- **Terminology**: every label MUST match `references/glossary.md` and the translated note in `notes_en/`.

---

## End-to-End Redraw Pipeline

1. **Inspect original PNG** via `read_file` (`MediaResolution: "high"`) and inventory every box, arrow direction, formula, sign, dimension, and legend entry.
2. **Author editable HTML+SVG source** at `assets_en/_src/<slug>/fig-XX.html` (and `.zh.html` if also redrawing a crowded/buggy CN figure into `assets/<slug>/fig-XX.png`).
3. **Render at 2× Retina** via the bundled Chrome renderer (automatically handles macOS headless viewport inset padding + exact PIL crop):
   ```bash
   .venv-mkdocs/bin/python .agents/skills/mlsys-translate/scripts/render_diagram.py \
     assets_en/_src/<slug>/fig-XX.html assets_en/<slug>/fig-XX.png --width <W> --height <H> --scale 2
   ```
4. **Fix Image Display Sizing (`zoom` → explicit `width`) — CRITICAL**:
   - CSS `zoom: X%` scales relative to intrinsic PNG pixels. Whenever a redrawn PNG has a different pixel width than the original `assets/` PNG, `zoom` causes the rendered size on screen to shrink or blow up!
   - Replace `style="zoom: X%;"` in **BOTH `notes/` and `notes_en/`** with:
     ```html
     style="width: <W>px; max-width: 100%;"
     ```
     where `<W> = round(orig_pixel_width * X / 100)` (clamped to `[260, 920]`). This keeps ZH and EN rendered widths identical, preserves crisp 2× Retina downsampling, and stays mobile-responsive.
5. **HTML Attribute Guardrails**:
   - Translate `alt="..."` into concise, accurate English describing what is actually in the diagram.
   - **Never put ASCII `->` inside `alt="..."`** (use Unicode `→`), so HTML parsers/regexes never misread `>` as tag close.
   - For external hotlinked images from anti-hotlink hosts (`zhimg.com`, `mdpi.com`), add `referrerpolicy="no-referrer"` on both ZH and EN `<img>` tags.
6. **Mandatory Visual QA**:
   - Inspect EVERY rendered PNG with `read_file` (`MediaResolution: "high"`) side-by-side against the original:
     - Exact arrow directions, counts, formulas, signs, dimensions, and legend color consistency
     - Zero text/arrow/border collisions, zero edge clipping, zero leftover Chinese characters in EN figures
7. **Update Manifest**: record/mark `Done` in `notes_en/FIGURE_REDRAW_MANIFEST.md`.
