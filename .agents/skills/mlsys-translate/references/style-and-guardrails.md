# English Style Guide & Quality Guardrails

English counterpart to the author's `study-writing` norms. The goal is technical notes that read as if written natively by an MLSys engineer — crisp, grounded, scannable, and free of AI-generated padding.

---

## 1. Voice & Register (Two-Tier Rule)

### Tier 1 — Technical Body (All 17 Notes)
- **Objective, direct, high signal-to-noise.** Think Lil'Log, Horace He's GPU blogs, or SGLang/PyTorch design docs.
- **Active voice by default**: *"The router dispatches each token to the top-k experts"* instead of *"Each token is dispatched by the router to the top-k experts."*
- **No hype or promotional framing**:
  - Ban: *groundbreaking, revolutionary, remarkable, seamlessly, effortlessly, game-changing, unlocks the full potential, paradigm shift, cornerstone, masterpiece*.
  - Use plain technical facts: *reduces memory traffic by 2×*, *eliminates the critic network*, *replaces U-Net with DiT*.
- **No condescending / tutorial-marketing phrasing**:
  - Ban: *"This is a great talking point in interviews!"*, *"Interviewers love when you mention X"*.
  - Keep factual notes from source neutral: *"Commonly asked in ML systems interviews"*.
- **No anthropomorphic / sloppy verbs in technical prose**:
  - Ban: *feeds into (when overused), spits out tokens, eats memory, swallows padding*.
  - Use: *takes as input, emits / outputs / generates tokens, consumes memory, processes*.
- **Bold sparingly**: at most 1–2 **bold** anchor terms per paragraph (lead-in label or key concept), mirroring the Chinese source.

### Tier 2 — Personal Sections (Preserve Personality)
Applies ONLY to:
- `docs/en/index.md` & `README.en.md` (`About Planning`, `Why write this?`, `About Me`, `Changelog`)
- The `Preface` (`前言`) and personal asides in the 3 handwritten notes:
  - `01_01_Transformer.md`
  - `02_01_分布式训练基础.md`
  - `05_01_CUDA入门.md`

Guidelines for Tier 2:
- Keep the author's warm, candid, slightly self-deprecating tone (first-person `"I"` is natural here).
- Adapt Chinese cultural idioms rather than translating literally:
  - "过年的饺子" (a holiday staple everyone expects) → *"a perennial staple"* / *"almost guaranteed to come up (like LeetCode Two Sum for MLSys)"*.
  - "半小白" → *"semi-beginner"* / *"starting mostly from scratch"*.
  - "菜狗自学笔记" → *"Self-Study Notes (from an MLSys rookie)"* or *"MLSys Self-Study Notes"*.
  - Keep occasional emojis (`😠`, `🤔`, `🎉`) only where the author placed them in personal sections; do not invent new emojis.

---

## 2. Sentence Rhythm (One Sentence = One Idea)

This is the #1 differentiator between native systems writing and clunky translation:

1. **Break long Chinese compound sentences.** Chinese strings 3–4 clauses with commas (`，……，……，从而……`). Split into 2–3 tight English sentences with clear subject-verb-object flow.
2. **Cap inline asides**: at most **one** em-dash pair or parenthetical per sentence. Never nest parentheses or stack multiple parentheticals in one sentence.
3. **Preserve short Q&A momentum**:
   - Source: `为什么是 float4？PTX 指令集仅定义了 LDG.32、LDG.64 和 LDG.128，128 是最大的。`
   - Good: `Why float4? PTX only provides LDG.32, LDG.64, and LDG.128—so 128 bits is the widest vectorized load (128 / 32 = 4 floats).`
4. **Telegraphic 1-line bullets**:
   - Source: `- **去噪**：时钟拨回 $\Delta t$，位置走 $x \leftarrow x - \hat v\,\Delta t$`
   - Good: `- **Denoising**: step the clock back by $\Delta t$ and update $x \leftarrow x - \hat v\,\Delta t$.`
   - Do not bloat a 1-line Chinese bullet into a 3-sentence English paragraph.

---

## 3. Anchor & Technical Precision Rules

1. **Keep explicit anchors (`=`)**:
   - *"A patch = one output position of a non-overlapping `Conv2d(kernel=16, stride=16)`."*
2. **Keep computable bridge forms**:
   - Never drop the formula or shape next to a conceptual description (`loss = -ELBO ≈ MSE + KL`, `512×512 → [16, 64, 64]`).
3. **Acronyms**: expand on first appearance in a note if the Chinese source expands it, e.g., `Grouped-Query Attention (GQA)`, `Classifier-Free Guidance (CFG)`.
4. **Cross-section symbol consistency**: keep exact variable names (`x_t`, `\hat v`, `\pi_\theta`, `\pi_{\text{ref}}`, `d`, `r_{\text{RM}}`) identical to the Chinese source so formulas cross-check across languages.

---

## 4. AI-Slop Banlist (Checked Automatically by `check_translation.py`)

Avoid these telltale LLM translation/writing phrases:

| Banned / Flagged Phrase | Cleaner Replacement |
| --- | --- |
| `delve into` | `examine`, `cover`, `walk through` |
| `it is worth noting that` / `notably,` | *(delete; state the point directly)* |
| `crucial` / `pivotal` / `paramount` (overused) | `key`, `primary`, `required`, or state the exact impact |
| `leverage` (as a verb for "use") | `use`, `rely on`, `exploit` (for hardware/locality) |
| `seamlessly` / `effortlessly` | `directly`, `cleanly`, or state *why* it fits |
| `comprehensive` / `holistic` | `end-to-end`, `full`, or name what is covered |
| `tapestry` / `landscape` / `realm` / `ecosystem` (metaphorical) | `space`, `stack`, `set of methods` |
| `in summary,` / `to summarize,` at the end of a subsection | *(omit — `study-writing` forbids subsection wrap-up fluff)* |
| `plays a vital/crucial role in` | `handles`, `drives`, `controls` |
| `serves as` (when `is` works) | `is`, `acts as` |
| `in order to` | `to` |
| `due to the fact that` | `because`, `since` |
| `facilitate` | `enable`, `support`, `run` |

---

## 5. Technical & Structural Integrity Guardrails

1. **Claim-strength lock**: never strengthen *can / typically / in this experiment* into *always / guarantees / proves*. Never drop experimental scope (`SD3.5-Medium`, `512×512`, `10 denoising steps`, `fp16`, `2 GPUs colocated`, commit hash).
2. **Typo handling protocol**:
   - Spelling typo in English terms in the Chinese source (e.g., `Outout: O`, `ceilling`, `leedcode`): fix silently in English (`Output: O`, `ceiling`, `LeetCode`) and optionally note it.
   - Technical bug in Chinese source (e.g., `threadIdx.y` written for both row and col in `05_01_CUDA入门.md` line 63): write the **technically accurate** version in English (`threadIdx.y` → row, `threadIdx.x` → col) AND explicitly list it under **"Source Typos Spotted"** in the delivery report so the author can decide whether to patch the Chinese original.
3. **Preserve exact Markdown/MkDocs structure**:
   - Frontmatter `---` block (`title: "..."`)
   - Heading levels (`#`, `##`, `###`) and numbering (`§1`, `§1.1`, `1.2`)
   - `[xxx]` stage headers
   - Table column counts and cell alignment
   - Code fence language tags (`python`, `c++`, `bash`, `mermaid`, etc.)
   - Raw HTML `<img src="..." alt="..." width="..." />` and `<details><summary>...</summary>...</details>`
   - KaTeX delimiters (`$...$`, `$$...$$`) — zero broken `$` pairs.
