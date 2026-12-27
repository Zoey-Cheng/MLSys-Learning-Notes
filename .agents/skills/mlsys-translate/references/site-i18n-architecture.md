# Bilingual MkDocs Site Architecture (`zh` + `en`)

Defines the exact directory layout, file mapping, URL behavior, hooks, and MkDocs Material i18n setup for `MLSys-Learning-Notes`.

---

## 1. Directory & Build Layout

Chinese (`zh`) is the default root site (`/`) so all existing links, Zhihu backlinks, and Google Search Console URLs stay 100% intact. English (`en`) is served under `/en/` with a 1-click segmented `中文 | EN` pill switcher in the header (`docs/javascripts/lang-switch.js` + `docs/stylesheets/extra.css`).

```
MLSys-Learning-Notes/
├── notes/                  # Chinese source notes (assets -> ../assets symlink)
├── notes_en/               # English translated notes (mirrors notes/ paths 1:1; assets -> ../assets symlink)
│   ├── FIGURE_REDRAW_MANIFEST.md
│   ├── 01_模型基础/         # .pages -> title: Model Foundations
│   ├── 02_训练策略/         # .pages -> title: Training Parallelism
│   ├── 03_训练方法/         # .pages -> title: Training Methods
│   ├── 04_RL/              # .pages -> title: RL
│   ├── 05_推理优化/         # .pages -> title: Inference Optimization
│   ├── 06_算子/             # .pages -> title: Kernels & Ops
│   └── 07_面试手写题/       # .pages -> title: ♪ Coding Quick Ref
├── assets/                 # Original + redrawn CN figures
├── assets_en/              # Redrawn EN PNGs + editable HTML+SVG sources in assets_en/_src/
├── code/                   # Chinese Jupyter notebooks
├── code_en/                # English Jupyter notebooks
├── docs/
│   ├── zh/                 # index.md, .pages, symlinks to ../../notes/*, ../../assets, ../../code
│   ├── en/                 # index.md, .pages, symlinks to ../../notes_en/*, ../../assets, ../../code_en
│   ├── javascripts/        # katex.js, lang-switch.js
│   ├── stylesheets/        # extra.css
│   └── katex/              # local KaTeX bundle
├── hooks/
│   ├── fix_canonical.py         # Canonical URLs for / and /en/
│   ├── merge_assets_en.py       # Populates site/en/assets/ from assets/ + overlays assets_en/ (skips _src/)
│   └── en_translation_notice.py # Locks 01->07 nav order (@event_priority(-200)) + single-sentence EN notice
├── README.md               # Chinese README (links to README.en.md)
└── README.en.md            # English README (links to README.md)
```

### Key Architectural Invariants
1. **1:1 relative path mirroring** (`notes/` ↔ `notes_en/`): `mkdocs-static-i18n` (`docs_structure: folder`) pairs ZH and EN pages natively so switching languages jumps to the exact same article, and relative `.md` links stay identical across ZH and EN.
2. **Plugin order & instant nav**: `awesome-pages` MUST appear BEFORE `i18n` in `mkdocs.yml`, and `navigation.instant` stays disabled (incompatible with `mkdocs-static-i18n`).
3. **Canonical `01 → 07` sidebar ordering & EN notice**: handled automatically by `hooks/en_translation_notice.py` (supports `en_reviewed: true` frontmatter opt-out on any reviewed EN note).
4. **GitHub direct viewing**: `notes_en/assets -> ../assets` ensures Markdown files viewed directly on GitHub resolve local image paths; MkDocs serves redrawn EN PNGs via `hooks/merge_assets_en.py`.
5. **CI deploy trigger**: `.github/workflows/deploy-docs.yml` watches `notes/**`, `notes_en/**`, `assets/**`, `assets_en/**`, `code/**`, `code_en/**`, `docs/**`, `hooks/**`, `mkdocs.yml`, `requirements.txt`.

---

## 2. Canonical Chapter & Note Title Mapping

Keep `notes_en/<chapter>/.pages`, note YAML frontmatter `title:`, `docs/en/index.md`, and `README.en.md` synchronized:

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
| `06_算子/05_01_CUDA入门.md` | `"01-CUDA Kernel Basics (From-Scratch Ops)"` | Tier 2 in Preface; Tier 1 in body |
| `07_面试手写题/07_01_模型.md` | `"01-Models"` | Tier 1 |
| `07_面试手写题/07_02_推理.md` | `"02-Inference"` | Tier 1 |
| `07_面试手写题/07_03_算子CUDA.md` | `"03-CUDA Kernels"` | Tier 1 |

---

## 3. Link Conventions in English Notes, Index, and README

- **Cross-note links**: always relative `.md` paths (e.g., `../01_模型基础/01_04_Diffusion基础.md`, `04_03_训推协同.md`) — never hardcoded `.html` production URLs.
- **GitHub `.ipynb` links**: `https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/<name>.ipynb` (never relative `../code/...`, which 404s on GitHub).
- **Colab links**: `https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/<name>.ipynb` (GitHub-backed Colab loader; never reuse Chinese Google Drive file IDs).
- **Zhihu links**: keep the Chinese Zhihu URL intact; rename column header `知乎` → `Zhihu (CN)`.
