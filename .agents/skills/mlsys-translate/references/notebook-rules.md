# Jupyter Notebook Translation Rules (`code/*.ipynb` → `code_en/*.ipynb`)

Applies to all notebooks under `code/`.

---

## 1. Target Path & Naming
- Mirror filenames 1:1 from `code/<name>.ipynb` to `code_en/<name>.ipynb`.
- Never modify Chinese prose in `code/` (only backport verified executable code bugs, e.g., API/runtime crashes).

---

## 2. What to Translate, Strip, or Keep Untouched

| Notebook Element | Action | Details |
| --- | --- | --- |
| `markdown` cells | **Translate** | Apply `references/glossary.md` and `references/style-and-guardrails.md`. Preserve math (`$...$`, `$$...$$`, translating only `\text{中文}`), headings, and code spans. |
| Companion note / prerequisite / Colab links in cell 0 | **Update to EN absolute URLs** | Use full GitHub URLs (`https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/notes_en/...` or `.../code_en/...`) and GitHub-Colab URLs (`https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/<name>.ipynb`). **Never** use relative links (404 in Colab) or Chinese Google Drive file IDs. |
| `code` cell comments & docstrings | **Translate** | Keep inline comments tight. Preserve `# %%` / `%magic` / `!shell` directives verbatim. |
| `print(...)` / `assert ..., "msg"` / plot labels | **Translate** | Translate human-readable display messages and `plt.title` / `xlabel` / `legend` strings. Never alter dict keys, model IDs, tokenizer test strings, or regexes. |
| CJK font setup (`fonts-wqy-zenhei`, `WenQuanYi`, `PingFang SC`, `font_manager._load_fontmanager`) | **Remove** | EN plots use ASCII / standard symbols natively supported by `DejaVu Sans`; keeping `apt-get` CJK font installs breaks local macOS/non-Debian runs and triggers `findfont` warnings. Keep `plt.rcParams["axes.unicode_minus"] = False`. |
| Identifiers, imports, logic, math, shapes, seeds | **NEVER change** | Keep executable logic and assertions identical (unless fixing a verified code bug in both `code/` and `code_en/`). |
| Cell `outputs` & `execution_count` | **Clear stale Chinese outputs (or re-run in EN)** | **Never** leave copied Chinese stdout, Chinese plot PNGs, or CJK missing-glyph tofu warnings in `code_en/`. Set `outputs: []` and `execution_count: null` on affected cells (or re-execute cleanly in English on CPU/Colab). |
| Notebook metadata & `nbformat` | **Preserve** | Keep kernel spec, Colab metadata, and `nbformat` / `nbformat_minor` untouched. |

---

## 3. Safe Editing Mechanics
- Always parse and write `.ipynb` using Python's `json` module (`json.dump(..., ensure_ascii=False, indent=1)`).
- Preserve trailing newline conventions in each cell's `source` list (`"line\n"` for all lines except the last).

---

## 4. Verification Checklist
Run:
```bash
.venv-mkdocs/bin/python .agents/skills/mlsys-translate/scripts/check_translation.py \
  --notebook code/<name>.ipynb code_en/<name>.ipynb
```
Verify:
1. Valid JSON, identical cell count and cell-type sequence (`markdown` / `code`).
2. Zero leftover CJK characters in markdown cells, comments, docstrings, AND saved `outputs`.
3. Every pure-Python code cell passes `ast.parse()`.
4. Zero `fonts-wqy-zenhei` / `drive.google.com` / broken relative links remain in `code_en/<name>.ipynb`.
