# Stage 0 Chinese Pre-Polish & Stage 2 Dual-Agent Review Rubric

## Stage 0 — Chinese Clarity Pre-Polish ("说人话" + `study-writing` §1.7)

Run before translating any Chinese note that has overly dense sentences, stiff AI phrasing, or "不说人话" wording.

### Which Notes Get Stage 0?
- **3 handwritten ground-truth notes** (`01_01_Transformer.md`, `02_01_分布式训练基础.md`, `05_01_CUDA入门.md`): **Skip aggressive rewriting.** Only fix verified technical typos (and log them). Preserve the author's personal voice.
- **Remaining 14 notes** (AI-assisted / dense prose): Run **bounded Chinese clarity polish** before translating, so both `notes/` and `notes_en/` stay 1:1 aligned and crisp.

### Tier B Chinese Simplification Rules (`shuorenhua` + `study-writing`)
**Goal**: Cut ~30%–40% redundant prose while preserving 100% of technical substance and cross-note progression.
1. **Cut intra-article repetition & bloat**:
   - Remove repeated recaps of the same mechanism across intro / body / callout / summary; explain each core mechanism once, sharply.
   - Collapse redundant multi-paragraph comparisons (e.g., retired baselines, parallel variants) into compact tables or `<details>` blocks.
   - Compress verbose bullets to 1 crisp line (`- **Lead**：...`) and break any dense wall of text (≥150 chars) into short 1–2 sentence units.
   - Strip AI/filler transitions (`值得注意的是`, `归根结底`, `综上所述`, `本质上来说`, `到这里…全齐`), hype metaphors, and anthropomorphic verbs (`吃/吐/喂/塞`).
2. **PROTECT cross-note progressive anchors (NEVER cut!)**:
   - This series is intentionally cumulative (`01_01 LLM` → `01_02 MoE` → `01_03 VLM` → `01_04/05 Diffusion` → `03_01 Pretrain` → `03_02 SFT` → `04_01..05 RL` → `05_01 Inference`).
   - Always preserve **delta framing from prior notes** ("相比 LLM / MoE / SFT / LLM RL 哪不动、哪改了", analogies to prior minimal cores like `MiniLlama` / `BasicMoE`, and `known primitive → new concept` bridges per `study-writing` §2).
   - Keep cross-doc links (`[01_01_Transformer.md]`, `[01_02_MoE.md]`, etc.) and explicit design-style callbacks across chapters as **crisp inline tags** (`相比 LLM，只加两步` / `类比 [01_02] BasicMoE` / `同 LLM LM head`) — NEVER inflate them into wordy wind-up sentences (`站在已熟悉…的视角` / `沿用…的讲法` / `答完这两问`).
3. **Zero meaning drift**: never add new facts, drop qualifiers, alter numbers/formulas/shapes, or change code logic.
4. **Preserve protected spans**: all math (`$...$`, `$$...$$`), code blocks, `[xxx]` stage tags, `<img>` tags, and cross-doc links stay structurally untouched.
5. **User sign-off via rendered HTML diff**: review every simplified Chinese note in `notes_en/_review/zh-polish-diff.html` before committing, and keep `notes_en/` synced 1:1.

---

## Stage 2 — Dual-Agent Adversarial Review (Mandatory for Every Note)

After translating a note (`notes/<ch>/<file>.md` → `notes_en/<ch>/<file>.md`), launch **two independent read-only reviewer agents in parallel** before finalizing:

### Reviewer A — MLSys Terminology & Meaning-Parity Auditor
**Job**: Catch wrong/non-idiomatic proper nouns, mistranslated technical concepts, dropped qualifiers, and meaning drift between ZH and EN.

Audit checklist:
1. **Proper nouns & MLSys jargon**: verify every technical term against standard papers and production codebases (PyTorch, SGLang, vLLM, Megatron-LM, FlashAttention, NVIDIA CUDA/PTX, DeepSeek, Qwen, SD3/FLUX). Flag literal/non-standard translations (e.g., *value network* vs *critic*, *broadcast* vs *AllGather*, *padding* vs *alignment*, *speedup* vs *X× faster*).
2. **Semantic parity (ZH ↔ EN)**: compare section by section. Flag any omitted point, added claim, weakened/strengthened qualifier (*can/typically* turned into *always/proves*), or subtle shift in causal direction.
3. **Numbers, shapes, formulas, `\text{...}`, code comments**: verify every constant, dimension (`[B, H, T, d]`), equation, and code comment matches the source and is technically accurate.
4. **Glossary sync**: list any newly standardized term that should be added to `references/glossary.md`.

Output format: concise bulleted table with `[Severity: Blocker | Medium | Nit]`, `Line / Section`, `Current EN`, `Issue (vs. ZH / MLSys convention)`, `Suggested Fix`.

### Reviewer B — Native Technical English & Naturalness Critic
**Job**: Read the English note like a native principal ML systems engineer / Lil'Log technical editor—WITHOUT excusing "translationese".

Audit checklist:
1. **Chinglish & translationese**: flag sentences whose syntax still mirrors Chinese topic-comment order, awkward prepositions, literal idioms, or unnatural collocations.
2. **AI-slop & tone drift**: flag LLM clichés (*delve, crucial, leverage, seamlessly, it is worth noting, serves as, plays a role in*), robotic transitions, or hype adjectives.
3. **Sentence rhythm & conciseness**: flag overloaded sentences (> 1 parenthetical/em-dash), bloated bullets, or wordy phrasing that can be cut by 30% without losing meaning.
4. **Voice calibration**: ensure technical body is crisp and objective (Tier 1), while Preface / personal asides in the 3 handwritten notes sound authentically human (Tier 2), not corporate or stiff.

Output format: concise bulleted table with `[Severity: High | Medium | Nit]`, `Line / Section`, `Current EN`, `Why it reads unnatural`, `Natural Rewrite` (must preserve exact technical meaning!).

---

## Resolution Rule (Stage 3)
- Fix **all Blocker / High / Medium** issues from both reviewers.
- Where Reviewer A (fidelity) and Reviewer B (naturalness) conflict, **technical fidelity wins**, then rephrase cleanly until both hold.
- Re-run `check_translation.py` after applying fixes.
