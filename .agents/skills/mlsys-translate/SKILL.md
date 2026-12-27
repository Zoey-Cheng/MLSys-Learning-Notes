---
name: mlsys-translate
description: >-
  Translate MLSys-Learning-Notes (MkDocs Material notes, index/README, Jupyter
  notebooks, and Chinese-labeled diagrams) from Chinese to publication-grade
  technical English and keep the bilingual ZH/EN site in sync. Use whenever
  the user says "出英文版", "生成英文版", "同步英文版", "翻译成英文",
  "中译英", "画英文图", "双语发布", "/mlsys-translate", or asks to translate
  any note under notes/, docs/zh/index.md, README.md, code/*.ipynb, or redraw
  Chinese figures into assets_en/.
---

# MLSys-Learning-Notes Bilingual Translation & Publishing Skill

Turn any Chinese note (and its companion figures, notebook, and homepage entry)
in `MLSys-Learning-Notes` into a publication-grade English edition that matches
the author's engineering voice and passes strict MkDocs / KaTeX / visual QA.

**Repository root**: `/Users/bytedance/Desktop/Study/web/MLSys-Learning-Notes`

---

## Quick Routing (Load References On Demand)

| Task | Load Reference |
| --- | --- |
| Always (any translation) | [references/glossary.md](references/glossary.md) + [references/style-and-guardrails.md](references/style-and-guardrails.md) |
| Stage 0 Chinese polish & Stage 2 adversarial review | [references/review-rubric.md](references/review-rubric.md) |
| Site i18n layout, `.pages`, `docs/en/index.md`, `README.en.md` | [references/site-i18n-architecture.md](references/site-i18n-architecture.md) |
| Translating `code/*.ipynb` → `code_en/*.ipynb` | [references/notebook-rules.md](references/notebook-rules.md) |
| Redrawing Chinese PNGs → `assets_en/` (+ Retina sizing rules) | [references/figure-redraw-workflow.md](references/figure-redraw-workflow.md) |
| Automated QA / diagram rendering / ZH diff viewer | `scripts/check_translation.py`, `scripts/render_diagram.py`, `scripts/build_zh_diff_html.py` |

---

## Fast Path: New Chinese Article → Complete English Edition (1-Shot)

When the user finishes a new Chinese note (typically right after `doc-to-notes`
publishes `notes/<chapter>/<file>.md`, `assets/<slug>/`, and `code/<nb>.ipynb`),
run this complete 6-step pipeline end-to-end:

1. **Optional Stage 0 — Chinese Clarity Polish ("说人话")**
   - Skip for handwritten personal notes (`01_01_Transformer.md`, `02_01_分布式训练基础.md`, `05_01_CUDA入门.md`) or whenever the user already finalized the Chinese prose.
   - If requested, apply a Tier B clarity pass per `references/review-rubric.md`, preserving 100% technical/numerical facts and crisp 3–8 char inline cross-note progression anchors; optionally generate `notes_en/_review/zh-polish-diff.html` via `scripts/build_zh_diff_html.py` for rendered side-by-side review.
2. **Translate Note (`notes/<chapter>/<file>.md` → `notes_en/<chapter>/<file>.md`)**
   - Mirror the exact relative path under `notes_en/` (1:1 path parity makes `mkdocs-static-i18n` switch pages automatically).
   - Keep relative `.md` cross-doc links identical (`01_04_Diffusion基础.md`, `../01_模型基础/...`); NEVER hardcode production `.html` URLs.
   - Point `ipynb` links to `https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/<nb>.ipynb` and `colab` links to `https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/<nb>.ipynb` (NEVER reuse Chinese Google Drive links).
   - Label Zhihu links as `Zhihu (CN)`.
   - Never put `->` inside HTML `alt="..."` attributes (use Unicode `→` so HTML parsers/regexes never misread `>`).
   - On external images from anti-hotlink hosts (e.g., `zhimg.com`, `mdpi.com`), add `referrerpolicy="no-referrer"` on both ZH and EN `<img>` tags.
3. **Translate Companion Notebook (`code/<nb>.ipynb` → `code_en/<nb>.ipynb`)**
   - Follow `references/notebook-rules.md`: translate markdown cells, code comments, docstrings, print strings, and plot titles without changing executable logic or tensor shapes.
   - **Strip CJK font setup** (`!apt-get -y install fonts-wqy-zenhei`, `WenQuanYi`, `PingFang SC` font lists).
   - **Clear stale Chinese saved outputs** (`outputs: []`, `execution_count: null`) or re-execute cleanly in English so zero Chinese stdout or tofu-box PNGs remain.
   - Use full GitHub / GitHub-Colab URLs for companion-note and prerequisite links inside cell 0 (never relative links or Chinese Drive IDs).
4. **Redraw Chinese-Labeled Figures (`assets/<slug>/fig-XX.png` → `assets_en/<slug>/fig-XX.png`)**
   - Triage every figure in the new note via `read_file`: English-only/paper diagrams reuse `assets/` directly (zero work); Chinese-labeled diagrams are redrawn as clean HTML+SVG in `assets_en/_src/<slug>/fig-XX.html` and rendered at 2× Retina via:
     ```bash
     .venv-mkdocs/bin/python .agents/skills/mlsys-translate/scripts/render_diagram.py \
       assets_en/_src/<slug>/fig-XX.html assets_en/<slug>/fig-XX.png --width <W> --height <H> --scale 2
     ```
   - **Critical Retina Sizing Rule**: whenever a redrawn PNG's intrinsic pixel width differs from the original `assets/` PNG, convert `style="zoom: X%;"` on that `<img>` tag in **BOTH `notes/` and `notes_en/`** to explicit `style="width: <W>px; max-width: 100%;"` (where `<W> = round(orig_width * X / 100)`). This guarantees identical rendered display size across ZH/EN and crisp 2× Retina rendering.
   - Visually inspect EVERY rendered PNG with `read_file` (`MediaResolution: "high"`) against the original for factual/arrow/formula accuracy, zero clipping/overlap, and zero leftover CJK.
   - Update `notes_en/FIGURE_REDRAW_MANIFEST.md`.
5. **Update Site Index & README**
   - Update `docs/en/index.md` and `README.en.md` (table row + changelog top entry, using `code_en/` GitHub & GitHub-Colab URLs; match canonical titles in `references/site-i18n-architecture.md`).
   - If a brand-new chapter folder was added, create `notes_en/<chapter>/.pages`, symlink it under `docs/en/<chapter>`, and verify canonical ordering in `hooks/en_translation_notice.py`.
6. **Parallel Adversarial Review & Automated QA**
   - Run **two independent read-only subagents in parallel** per `references/review-rubric.md`:
     - **Reviewer A (MLSys Terminology & Semantic/Code/Math Fidelity)**
     - **Reviewer B (Native Technical English Fluency & Visual Figure Check)**
   - Fix all Blocker / High / Medium issues, update `references/glossary.md` if new terms were introduced, then run:
     ```bash
     .venv-mkdocs/bin/python .agents/skills/mlsys-translate/scripts/check_translation.py \
       notes/<chapter>/<file>.md notes_en/<chapter>/<file>.md
     .venv-mkdocs/bin/python .agents/skills/mlsys-translate/scripts/check_translation.py \
       --notebook code/<nb>.ipynb code_en/<nb>.ipynb
     .venv-mkdocs/bin/mkdocs build --strict
     ```
   - Verify the built EN HTML page renders with 0 KaTeX errors, 0 broken images, and aligned ZH/EN image widths (`site/en/assets/` overlay intact).

---

## Core Principles (Non-Negotiable)

1. **Inherit the author's `study-writing` ethos in English**:
   - **Cool, concise, technical — zero hype.** Cut marketing fluff and AI clichés (*delve, leverage, pivotal, seamless, comprehensive, it is worth noting*).
   - **One sentence, one information unit.** Break nested Chinese multi-clause sentences into crisp SVO English sentences or short Q&A chains.
   - **Anchor rule preserved.** Keep explicit `concept = known primitive` definitions, expand acronyms on first appearance, and keep abstract terms paired with their concrete computable form.
   - **1-line telegraphic bullets.** Compress list items; never pad bullets with filler prose.
   - **Two-tier voice**: crisp objective engineering prose in technical bodies; light, authentic engineer voice in personal sections (`index.md`, `README`, and `前言`/asides of handwritten notes).

2. **Strict Technical & Numerical Integrity**:
   - **Zero claim drift**: never upgrade *suggests / approximates / in this setup* into *proves / always / guarantees*; preserve all qualifiers.
   - **Zero number drift**: preserve all numbers, tensor shapes (`[16, 64, 64]`), hyperparams, dimensions, and commit hashes verbatim.
   - **Speedup / ratio trap**: translate "提升 1.3 倍" as `1.3× speedup` (or `30% faster`), NEVER `1.3× faster`.
   - **Source bugs/typos**: fix verified factual/code/math typos in both EN and ZH (keeping handwritten ZH prose style untouched) and log them in the report.

3. **Zero Structural Damage (MkDocs / KaTeX / Code / Links)**:
   - **Frontmatter**: translate `title:` while keeping numbering prefixes (`"05-Diffusion RL vs. LLM RL"`). Notice: `hooks/en_translation_notice.py` automatically prepends the single-sentence `English Edition` note to every EN page unless `en_reviewed: true` is set in frontmatter.
   - **KaTeX math (`$...$`, `$$...$$`)**: NEVER alter math symbols/operators — ONLY translate Chinese strings inside `\text{...}`.
   - **Mermaid diagrams**: translate Chinese labels; quote labels containing parentheses, colons, or brackets.
   - **HTML `<details>` & admonitions**: translate titles and bodies; preserve exact indentation and tags.

---

## Commit Hygiene
- Default: leave edits uncommitted unless the user asks to push.
- When committing/pushing, **always use the user's GitHub identity (`Ziyun Cheng <ziyun_cheng@outlook.com>`)** — NEVER use an AI identity or add `Co-Authored-By:` / AI generator trailers.
