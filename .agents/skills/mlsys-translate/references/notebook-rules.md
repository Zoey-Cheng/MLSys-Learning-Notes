# Jupyter Notebook Translation Rules (`code/*.ipynb` → `code_en/*.ipynb`)

Applies to all 14 notebooks under `code/`.

---

## 1. Target Path & Naming
- Mirror filenames 1:1 from `code/<name>.ipynb` to `code_en/<name>.ipynb`.
- Never modify the original Chinese notebooks in `code/`.

---

## 2. What to Translate vs. Keep Untouched

| Notebook Element | Action | Details |
| --- | --- | --- |
| `markdown` cells | **Translate** | Apply `references/glossary.md` and `references/style-and-guardrails.md`. Preserve math (`$...$`, `$$...$$`, translating only `\text{中文}`), headings, and code spans. |
| `code` cell comments (`# ...`, `// ...`, `/* ... */`) | **Translate** | Keep inline comments tight so they don't wrap awkwardly. Preserve `# %%` or `%magic` / `!shell` directives verbatim. |
| `code` cell docstrings (`"""..."""`) | **Translate** | Keep parameter names, types, and tensor shape annotations (`[B, T, D]`) intact. |
| `print(...)` / `assert ..., "msg"` explanatory strings | **Translate** | Only translate human-readable display messages / plot titles (`plt.title(...)`, `plt.xlabel(...)`). **Never** alter string literals used as dict keys, config values, model IDs, tokenizer prompts used for exact-match tests, or regexes. |
| Identifiers, imports, logic, math, shapes, seeds | **NEVER change** | Every variable name, class/function signature, hyperparameter, random seed, and assertion condition must stay byte-for-byte identical. |
| Cell `outputs` & `execution_count` | **Preserve** (or clear if print strings changed and re-run) | Do not fabricate fake stdout/outputs. If `print(...)` labels were translated and you do not re-run the cell on GPU, note in the report that stored outputs reflect the prior run (or re-run CPU-only notebooks to refresh outputs). |
| Notebook metadata & `nbformat` | **Preserve** | Keep kernel spec, Colab metadata, and `nbformat` / `nbformat_minor` untouched. |

---

## 3. Safe Editing Mechanics
- Always parse and write `.ipynb` using Python's `json` module (`json.dump(..., ensure_ascii=False, indent=1)` matching source formatting) — never regex-edit raw JSON strings, which risks breaking escapes (`\n`, `\"`, `\\`).
- Preserve trailing newline conventions in each cell's `source` list (`"line\n"` for all lines except the last).

---

## 4. Verification Checklist
Run:
```bash
python3 .agents/skills/mlsys-translate/scripts/check_translation.py \
  --notebook code/<name>.ipynb code_en/<name>.ipynb
```
Verify:
1. Valid JSON and identical total cell count + cell-type sequence (`markdown` / `code`).
2. Zero leftover CJK characters in `markdown` cells and `code` cell comments/docstrings.
3. For Python code cells: `ast.parse()` succeeds on every pure-Python code cell (skipping cells with IPython magics `%`, `!`, `%%writefile`).
4. Zero unintended diff in non-comment AST logic.
