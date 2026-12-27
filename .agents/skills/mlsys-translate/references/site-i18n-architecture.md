# Bilingual MkDocs Site Architecture (`zh` + `en`)

Defines the exact directory layout, file mapping, URL behavior, and MkDocs Material i18n configuration for `MLSys-Learning-Notes`.

---

## 1. Directory & Build Layout

Keep Chinese (`zh`) as the default root site (`/`) so all existing links, Zhihu backlinks, and Google Search Console URLs stay 100% intact. Serve English (`en`) under `/en/` with a header language switcher (`中文` ↔ `English`).

```
MLSys-Learning-Notes/
├── notes/                  # Chinese source notes (unchanged)
├── notes_en/               # English translated notes (mirrors notes/ paths 1:1)
│   ├── FIGURE_REDRAW_MANIFEST.md
│   ├── 01_模型基础/
│   │   ├── .pages          # title: Model Foundations
│   │   ├── 01_01_Transformer.md
│   │   └── ...
│   ├── 02_训练策略/
│   ├── 03_训练方法/
│   ├── 04_RL/
│   ├── 05_推理优化/
│   ├── 06_算子/
│   └── 07_面试手写题/
├── assets/                 # Original figures (unchanged)
├── assets_en/              # Redrawn English PNGs (mirrors assets/<slug>/fig-XX.png)
├── code/                   # Original Chinese Jupyter notebooks (unchanged)
├── code_en/                # Translated English Jupyter notebooks (mirrors code/*.ipynb)
├── docs/
│   ├── index.md            # Chinese homepage (unchanged)
│   ├── index.en.md         # OR docs/en/index.md (see §2)
│   └── ...
├── README.md               # Chinese README (add top link to README.en.md)
└── README.en.md            # English README (add top link to README.md)
```

### Why `notes_en/` Mirrors `notes/` Relative Paths 1:1
1. **Native page-to-page language switching**: `mkdocs-static-i18n` pairs `zh` and `en` pages by identical relative path. Clicking the header switcher on `04_RL/04_05_diffusionRL.html` jumps straight to `en/04_RL/04_05_diffusionRL.html` with zero slug-mapping hacks.
2. **Zero broken cross-doc links**: All 60+ internal `.md` links (e.g., `../01_模型基础/01_04_Diffusion基础.md`, `04_01_RL训练基础.md`) continue working identically inside `notes_en/` without rewriting paths.
3. **100% English sidebar nav**: Every folder in `notes_en/` has its own `.pages` with an English `title:`, and every note has an English frontmatter `title:`. The MkDocs sidebar displays clean English everywhere.

*(Optional future upgrade: if pure ASCII English URLs like `/en/01_model_foundations/...` are later desired, introduce a 1:1 slug map + small `on_post_page` hook to rewrite the alternate-language link.)*

---

## 2. MkDocs Material + `mkdocs-static-i18n` Wiring

When ready to activate the bilingual site in `mkdocs.yml` + `requirements.txt`:

1. **Dependency** (`requirements.txt`):
   ```
   mkdocs-static-i18n>=1.2
   ```
2. **Folder structure under `docs/`** (using `docs_structure: folder`):
   - `docs/zh/` holds symlinks to `../../notes/*`, `../../assets`, `../../code`, plus `index.md` and `.pages` (`首页: index.md`).
   - `docs/en/` holds symlinks to `../../notes_en/*`, `../../code_en`, plus `index.md` and `.pages` (`Home: index.md`).
   - Shared static assets (`katex/`, `javascripts/`, `stylesheets/`, `google0fda44ed4f15d877.html`) stay at `docs/` root (shared by both locales via `docs_structure: folder`).
3. **Seamless `assets_en/` overlay hook (`hooks/merge_assets_en.py`)**:
   - Every note in `notes_en/` keeps `<img src="../assets/<slug>/fig-XX.png" ... />`.
   - At `on_post_build`, a tiny hook populates `site/en/assets/` from `assets/` and overlays `assets_en/` on top.
   - Result: untranslated figures automatically fall back to `assets/`; the moment a redrawn English PNG is saved to `assets_en/<slug>/fig-XX.png`, the English site serves it automatically with **zero edits to Markdown**.
4. **Canonical hook update (`hooks/fix_canonical.py`)**:
   - Extend homepage canonical rewrite to handle both `index.html` → `<site>/` and `en/index.html` → `<site>/en/`.
5. **Plugin config (`mkdocs.yml`)**:
   ```yaml
   plugins:
     - search:
         lang:
           - zh
           - en
     - i18n:
         docs_structure: folder
         fallback_to_default: true
         reconfigure_material: true
         reconfigure_search: true
         languages:
           - locale: zh
             default: true
             name: 中文
             build: true
           - locale: en
             name: English
             build: true
             site_name: MLSys Self-Study Notes
             site_description: MLSys self-study notes with runnable code
             nav_translations:
               首页: Home
     - awesome-pages
   ```
   > Note: place `awesome-pages` BEFORE `i18n` in `plugins:`, and disable `navigation.instant` (incompatible with `mkdocs-static-i18n` contextual page switching). Verify with `mkdocs build --strict`.
   > Also update `.github/workflows/deploy-docs.yml` `paths:` trigger to include `notes_en/**`, `assets_en/**`, and `code_en/**`.

---

## 3. Canonical Chapter & Note Title Mapping

Use these exact titles in `notes_en/<chapter>/.pages` and each note's YAML frontmatter `title:` (and keep `docs/en/index.md` + `README.en.md` tables synchronized).

### Chapter `.pages` Titles

| Folder | Chinese `.pages` `title:` | English `.pages` `title:` |
| --- | --- | --- |
| `01_模型基础` | `模型基础` | `Model Foundations` |
| `02_训练策略` | `训练策略` | `Training Parallelism` |
| `03_训练方法` | `训练方法` | `Training Methods` |
| `04_RL` | `RL` | `RL` |
| `05_推理优化` | `推理优化` | `Inference Optimization` |
| `06_算子` | `算子` | `Kernels & Ops` |
| `07_面试手写题` | `♪ 手写题 Quick Ref` | `♪ Coding Quick Ref` |

### Note Frontmatter Titles & Voice Tier

| Relative Path | English Frontmatter `title:` | Voice Tier |
| --- | --- | --- |
| `01_模型基础/01_01_Transformer.md` | `"01-Transformer Architecture: LLaMA Walkthrough"` | Tier 2 in Preface; Tier 1 in body |
| `01_模型基础/01_02_MoE.md` | `"02-MoE Architecture: From Basics to DeepSeek & Qwen3"` | Tier 1 |
| `01_模型基础/01_03_VLM.md` | `"03-VLM: From ViT/CLIP to Qwen2-VL & DeepSeek-OCR"` | Tier 1 |
| `01_模型基础/01_04_Diffusion基础.md` | `"04-Diffusion (Part 1): From VAE to DDPM & DDIM"` | Tier 1 |
| `01_模型基础/01_05_Diffusion进阶.md` | `"05-Diffusion (Part 2): From Latent Diffusion to DiT & FLUX"` | Tier 1 |
| `02_训练策略/02_01_分布式训练基础.md` | `"01-Distributed Training Fundamentals: Collectives & Single-GPU Flow"` | Tier 2 in Preface; Tier 1 in body |
| `03_训练方法/03_01_Pretrain.md` | `"01-Pre-training"` | Tier 1 |
| `03_训练方法/03_02_SFT.md` | `"02-Supervised Fine-Tuning (SFT)"` | Tier 1 |
| `04_RL/04_01_RL训练基础.md` | `"01-RL Training Fundamentals: Loop & RLHF-PPO"` | Tier 1 |
| `04_RL/04_02_算法演化.md` | `"02-Algorithm Evolution: DPO / GRPO / DAPO / OPD"` | Tier 1 |
| `04_RL/04_03_训推协同.md` | `"03-Train-Infer Coordination: Sync vs. Async"` | Tier 1 |
| `04_RL/04_05_diffusionRL.md` | `"05-Diffusion RL vs. LLM RL"` | Tier 1 |
| `05_推理优化/05_01_推理基础.md` | `"01-Inference Fundamentals: Prefill/Decode, Metrics & KV Cache"` | Tier 1 |
| `06_算子/05_01_CUDA入门.md` | `"01-CUDA Kernel Basics (Handwritten Ops)"` | Tier 2 in Preface; Tier 1 in body |
| `07_面试手写题/07_01_模型.md` | `"01-Models"` | Tier 1 |
| `07_面试手写题/07_02_推理.md` | `"02-Inference"` | Tier 1 |
| `07_面试手写题/07_03_算子CUDA.md` | `"03-CUDA Kernels"` | Tier 1 |

---

## 4. Handling `code/` & `Colab` Links in English Notes

- **GitHub `.ipynb` links**: once `code_en/<name>.ipynb` exists, point English notes' `ipynb` link to `https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/<name>.ipynb` (or `../code_en/<name>.ipynb` where relative links are used). Before `code_en/` is translated, keep the `code/` link intact.
- **Colab links**: keep existing Google Drive Colab links intact (add `(CN comments)` only if `code_en/` hasn't been uploaded to a separate Colab yet; replace once English Colab URLs exist).
- **Zhihu links**: keep the URL in the index table; rename column header `知乎` → `Zhihu (CN)`.
