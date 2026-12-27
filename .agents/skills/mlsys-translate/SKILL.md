---
name: mlsys-translate
description: >-
  Translate MLSys-Learning-Notes (MkDocs Material notes, index/README, Jupyter
  notebooks, and Chinese-labeled diagrams) from Chinese to publication-grade
  technical English. Use when translating any note under notes/, docs/index.md,
  README.md, code/*.ipynb, or redrawing Chinese figures into assets_en/, or
  when configuring/verifying the bilingual MkDocs site.
---

# MLSys-Learning-Notes Chinese-to-English Translation Skill

Translate the `MLSys-Learning-Notes` knowledge base into idiomatic, concise,
technically precise English that preserves the author's engineering voice and
all MkDocs / KaTeX / code / link mechanics.

**Repository root**: `/Users/bytedance/Desktop/Study/web/MLSys-Learning-Notes`

---

## Quick Routing (Load References On Demand)

Before translating, load only the reference files needed for the current task:

| Task | Load Reference |
| --- | --- |
| Always (any translation) | [references/glossary.md](references/glossary.md) + [references/style-and-guardrails.md](references/style-and-guardrails.md) |
| Stage 0 Chinese pre-polish & Stage 2 dual-agent review | [references/review-rubric.md](references/review-rubric.md) |
| Translating notes / index / `.pages` / MkDocs setup | [references/site-i18n-architecture.md](references/site-i18n-architecture.md) |
| Translating `code/*.ipynb` notebooks | [references/notebook-rules.md](references/notebook-rules.md) |
| Handling / redrawing Chinese-labeled PNG figures | [references/figure-redraw-workflow.md](references/figure-redraw-workflow.md) |
| Post-translation automated verification | Run `python3 .agents/skills/mlsys-translate/scripts/check_translation.py` |

---

## Core Principles (Non-Negotiable)

1. **Inherit the author's `study-writing` ethos in English**:
   - **Cool, concise, technical — zero hype.** Cut marketing fluff and AI clichés (*delve, leverage, pivotal, seamless, comprehensive, it is worth noting*).
   - **One sentence, one information unit.** Break nested Chinese multi-clause sentences into crisp SVO English sentences or short Q&A chains (`Why float4? PTX caps vectorized loads at LDG.128, and 128 / 32 = 4.`).
   - **Anchor rule preserved.** Keep explicit `concept = known primitive` definitions, expand acronyms on first appearance, and keep abstract terms paired with their concrete computable form.
   - **1-line telegraphic bullets.** Compress list items; never pad bullets with explanatory filler prose.
   - **Two-tier voice**:
     - Technical body (all 17 notes): crisp, objective engineering prose (think Lil'Log / Horace He / upstream SGLang & PyTorch design docs).
     - Personal sections (`docs/index.md`, `README.md`, `About Me`, and the `前言` / personal asides in the 3 handwritten notes: `01_01_Transformer.md`, `02_01_分布式训练基础.md`, `05_01_CUDA入门.md`): keep a light, authentic, self-deprecating engineer voice (do not sterilize personality into corporate boilerplate).

2. **Strict Technical & Numerical Integrity**:
   - **Zero claim drift**: never upgrade *suggests / approximates / in this setup* into *proves / always / guarantees*. Never drop qualifiers (model size, precision, GPU count, step count, commit hash).
   - **Zero number drift**: preserve all numbers, tensor shapes (`[16, 64, 64]`), hyperparams (`CFG 4.5`, `LoRA rank 32`), dimensions, and commit hashes verbatim.
   - **Speedup / ratio trap**: translate "提升 1.3 倍" as `1.3× speedup` (or `30% faster`), NEVER `1.3× faster` / `increased by 1.3×`. Always preserve baseline→target numbers when present.
   - **Source typos**: if you spot a clear technical typo in the Chinese source (e.g., `threadIdx.y` written twice for row and col, or `Outout: O`), **do not silently hide it** — fix obvious spelling typos in English, and for technical typos keep the correct technical meaning in English while logging it in the translation report so the author can backport the fix to Chinese.

3. **Zero Structural Damage (MkDocs / KaTeX / Code / Links)**:
   - **Frontmatter**: translate `title:` while keeping numbering prefixes (`"05-Diffusion RL vs. LLM RL"`).
   - **Stage headers `[xxx]`**: translate cleanly (e.g., `**[框架：加噪与去噪]**` → `**[Framework: Forward Noising vs. Reverse Denoising]**`).
   - **KaTeX math (`$...$`, `$$...$$`)**: NEVER alter math symbols, operators, subscripts, or spacing — **EXCEPT** translate Chinese strings inside `\text{...}` (e.g., `\text{ref 基础概率}` → `\text{ref base prob}`). Check `\text{}` carefully; there are 60+ instances across the repo.
   - **Mermaid diagrams**: translate Chinese node/edge labels; keep diagram type, node IDs, arrows, and formatting untouched. Quote labels containing parentheses, colons, or brackets (`A["Label (detail)"]`).
   - **Code blocks**: translate Chinese **comments** and **string labels/print headers** ONLY when they are explanatory comments; NEVER rename identifiers, variables, function names, tensor names, CLI flags, or change logic.
   - **HTML `<details>` & admonitions (`!!!` / `???`)**: translate `<summary>` / admonition titles and bodies; preserve exact indentation and HTML tags.
   - **Internal `.md` links**: keep identical relative paths in `notes_en/` (see `references/site-i18n-architecture.md`) so `mkdocs-static-i18n` pairs zh/en pages 1:1 automatically.
   - **External Zhihu links**: keep the URL intact; label as `Zhihu (CN)` so English readers know it points to the Chinese post.
   - **Images (`<img src="../assets/..." ... />`)**: keep `src` and `width` unchanged; translate `alt` into concise descriptive English. For Chinese-labeled self-drawn PNGs, follow `references/figure-redraw-workflow.md`.

---

## Standard 5-Stage Pipeline (Translating a Note)

For each source file `notes/<chapter>/<file>.md` → target `notes_en/<chapter>/<file>.md`:

### Stage 0 — Optional Chinese Clarity Pre-Polish ("说人话")
- For the 3 handwritten notes (`01_01_Transformer.md`, `02_01_分布式训练基础.md`, `05_01_CUDA入门.md`), skip aggressive rewriting (keep the author's voice; only flag/fix verified typos).
- For the remaining 14 notes (where sentences are dense or overly AI-styled), run a bounded Chinese clarity pass per `references/review-rubric.md` (split multi-clause sentences, strip filler/hype, keep 100% technical/numerical fidelity) BEFORE translating so both ZH and EN stay aligned and readable.

### Stage 1 — Pre-Flight Scan & Meaning-First Translation
1. Read the full Chinese source file (never translate blind or chunk without reading the whole outline first).
2. Identify voice tier, domain terms not yet in `references/glossary.md`, and special blocks (`\text{中文}`, Mermaid, `<details>`, code blocks, cross-doc links, PNG figures).
3. If the note is long (> 700 lines), translate section-by-section (by `##` headings) while keeping the locked per-file glossary in context.
4. Restructure Chinese topic-comment sentences into direct English SVO; keep `src="../assets/..."` untouched, translate `alt="..."`, and triage Chinese-labeled PNGs for redraw into `assets_en/`.

### Stage 2 — Parallel Dual-Agent Adversarial Review
Launch **two independent read-only subagents in parallel** per `references/review-rubric.md`:
- **Reviewer A (MLSys Terminology & Meaning-Parity Auditor)**: audits proper nouns, MLSys/paper terminology, semantic parity vs. Chinese source, math/numbers/qualifiers, and code comments.
- **Reviewer B (Native Technical English & Naturalness Critic)**: audits English fluency, Chinglish/translationese, AI-slop, sentence rhythm, and voice calibration.

### Stage 3 — Targeted Revision & Figure Redraw
- Apply all Blocker / High / Medium fixes from Reviewer A and Reviewer B (fidelity takes precedence on conflicts; rephrase until both fidelity and naturalness pass).
- Update `references/glossary.md` with any newly locked terms.
- Redraw any Chinese-labeled PNGs into `assets_en/<slug>/fig-XX.png` via `scripts/render_diagram.py` and visually inspect each output PNG.

### Stage 4 — Automated QA & Report
Run the verification script:
```bash
python3 .agents/skills/mlsys-translate/scripts/check_translation.py \
  notes/<chapter>/<file>.md notes_en/<chapter>/<file>.md
```
Fix every reported error before marking the file done.

Report concisely to the user:
- Output path + QA script status (pass / warnings)
- Key fixes caught by Reviewer A (terminology/fidelity) & Reviewer B (naturalness)
- Figures redrawn into `assets_en/` (count)
- Any Chinese pre-polish edits or source typos spotted

---

## Additional Workflows

### Translating Site Shell (`docs/index.md`, `.pages`, `README.md`)
- Follow `references/site-i18n-architecture.md` for `docs/en/index.md`, `notes_en/<chapter>/.pages`, and `README.en.md` (with a language badge link at the top of `README.md` ↔ `README.en.md`).

### Translating Notebooks (`code/*.ipynb` → `code_en/*.ipynb`)
- Follow `references/notebook-rules.md`.
- Translate markdown cells and code comments only; never alter executable logic, imports, tensor shapes, or test assertions.
- Run `check_translation.py --notebook code/<name>.ipynb code_en/<name>.ipynb` to verify valid JSON, cell count parity, and zero leftover CJK.

### Redrawing Chinese Figures (`assets/<slug>/fig-XX.png` → `assets_en/<slug>/fig-XX.png`)
- Follow `references/figure-redraw-workflow.md` (Phase 1: reuse + English alt/caption + manifest; Phase 2: redraw to matching visual style and resolution in `assets_en/`, then visually inspect the rendered PNG with `read_file`).

---

## Commit Hygiene
- Never add `Co-Authored-By: Claude` or AI generator trailers to commits in this repository.
