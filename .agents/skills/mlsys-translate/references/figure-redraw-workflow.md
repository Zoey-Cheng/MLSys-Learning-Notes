# Chinese-Labeled Figure Handling & Redraw Workflow

The repository contains ~174 PNG images across 14 directories under `assets/`. They fall into two categories:
1. **Paper / English-labeled figures** (e.g., `assets/01-transformer/fig-01.png` — Vaswani et al. Transformer diagram): already in English, **reuse directly, no redraw needed**.
2. **Self-drawn Chinese-labeled diagrams** (e.g., `assets/15-diffusion-rl/fig-01.png`): contain Chinese titles, axis labels, and annotations baked into the PNG.

Handle them in two clean phases so text translation ships fast while visual localization stays tracked and lossless.

---

## Phase 1 — During Text Translation (Fast Ship + Manifest)

When translating a note that embeds `<img src="../assets/<slug>/fig-XX.png" alt="..." width="..." />`:

1. **Keep `src` and `width` unchanged**:
   - The `hooks/merge_assets_en.py` build hook overlays `assets_en/` on top of `assets/` in `site/en/assets/`, so `../assets/<slug>/fig-XX.png` works before AND after redraw without touching the Markdown again.
2. **Translate `alt="..."`** into a clear, self-contained English description.
3. **Triage the PNG** (inspect via `read_file` with `MediaResolution: "low"` if unsure whether it contains Chinese text):
   - **If English-only / no text**: done. Do not add to the redraw manifest.
   - **If Chinese-labeled**:
     a. Add a concise 1-line English caption directly beneath the `<img>` tag (so English readers can follow the figure immediately even before Phase 2 redraw):
        ```html
        <img src="../assets/15-diffusion-rl/fig-01.png" alt="Noising paths, step spacing, and sampling differences across DDPM, DDIM, and flow matching" width="860" />
        <p class="fig-caption"><em>Figure: Forward noising paths, step density, and sampling differences across DDPM (SDE), DDIM (ODE, step-skipping), and flow matching (straight-line ODE).</em></p>
        ```
     b. Append an entry to `notes_en/FIGURE_REDRAW_MANIFEST.md` using this table format:
        ```markdown
        | Asset Path | Source Note | Priority | Status | Visual Summary & Key Labels to Translate |
        | --- | --- | --- | --- | --- |
        | `assets/15-diffusion-rl/fig-01.png` | `04_RL/04_05_diffusionRL.md` | High | Pending | 3-column comparison: DDPM / DDIM / flow matching; axes: Data coeff (`x_0`) vs Noise coeff (`\epsilon`); bottom step-density bars & formula rows |
        ```
        - **Priority**: `High` = central architecture/math diagram where prose depends on labels; `Medium` = supplementary comparison; `Low` = minor annotation.

---

## Phase 2 — English Diagram Redraw (`assets_en/<slug>/fig-XX.png`)

When redrawing entries from `notes_en/FIGURE_REDRAW_MANIFEST.md`:

### Visual Style Specification (Match the Author's Existing Clean Diagrams)
Match the clean editorial/technical style of existing custom diagrams (like `assets/15-diffusion-rl/fig-01.png`):
- **Background**: pure white (`#FFFFFF`), crisp 2× Retina resolution (`deviceScaleFactor: 2`), width matching original aspect ratio.
- **Typography**: clean sans-serif (`Inter`, `-apple-system`, `Helvetica Neue`, `Arial`) + monospace (`JetBrains Mono`, `SF Mono`) for tensor shapes / formulas / code identifiers.
- **Palette**: restrained slate grays (`#1E293B`, `#475569`, `#CBD5E1`) with 2–3 functional accents (blue `#2563EB`, orange/amber `#D97706`, teal `#0D9488`) — match the original figure's color semantics so readers switching between zh and en recognize the same color coding.
- **Terminology**: every label MUST match `references/glossary.md` and the corresponding translated note in `notes_en/`.

### Recommended Redraw Pipeline
1. **Inspect original PNG** via `read_file` (`MediaResolution: "high"`) and extract every label, equation, arrow, and layout relationship.
2. **Author a clean standalone SVG or HTML/CSS+SVG template** (stored in a scratch directory or `assets_en/_src/<slug>/fig-XX.html` if worth keeping editable).
   - Prefer **SVG / HTML rendered via headless Chromium / Playwright** for crisp vector-quality diagrams, math alignment, and pixel-exact text (much cleaner than raster image editing for dense technical charts).
   - Use **matplotlib** only for plotted curves/distributions where exact numerical curves matter.
3. **Render to PNG** at `assets_en/<slug>/fig-XX.png` using the bundled Chrome renderer (2× Retina DPI):
   ```bash
   python3 .agents/skills/mlsys-translate/scripts/render_diagram.py \
     assets_en/_src/<slug>/fig-XX.html assets_en/<slug>/fig-XX.png --width <W> --height <H>
   ```
4. **Visually verify** the rendered `assets_en/<slug>/fig-XX.png` using `read_file` (`MediaResolution: "medium"` or `"high"`):
   - Zero text clipping, overlap, or truncation
   - Zero leftover Chinese characters
   - Exact math/variable parity with the original figure and English note
5. **Update manifest**: mark status `Done` in `notes_en/FIGURE_REDRAW_MANIFEST.md`.
   *(Keep the helpful `<p class="fig-caption">` if it adds clarity, or trim any temporary "Chinese labels" caveat.)*
