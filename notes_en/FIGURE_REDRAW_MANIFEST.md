# English Figure Redraw Manifest

Tracks all Chinese-labeled PNGs across `assets/` that were redrawn into `assets_en/`.
- **Build mechanism**: `hooks/merge_assets_en.py` copies `assets/` into `site/en/assets/` and overlays `assets_en/` (excluding `_src/`) on top during `mkdocs build` / `mkdocs serve`.
- **Editable sources**: standalone HTML+SVG sources live under `assets_en/_src/<slug>/` and render at 2× Retina via `.agents/skills/mlsys-translate/scripts/render_diagram.py`.

## Full-Site Summary (94 / 94 Redrawn & Visually Verified)

| Asset Directory | Source Note | Total PNGs | Untouched EN/Paper | Redrawn EN PNGs | Status |
| --- | --- | ---: | ---: | ---: | --- |
| `01-transformer` | `01_模型基础/01_01_Transformer.md` | 29 | 24 | 5 (`fig-04, 18, 20, 22, 25`) | Done |
| `02-cuda-ops` | `06_算子/05_01_CUDA入门.md` | 10 | 10 | 0 | N/A (all EN) |
| `03-distributed-training` | `02_训练策略/02_01_分布式训练基础.md` | 19 | 17 | 2 (`fig-16, 17`) | Done |
| `04-pretrain` | `03_训练方法/03_01_Pretrain.md` | 3 | 3 | 0 | N/A (all EN) |
| `05-sft` | `03_训练方法/03_02_SFT.md` | 4 | 1 | 3 (`fig-01..03`) | Done |
| `06-moe` | `01_模型基础/01_02_MoE.md` | 8 | 2 | 6 (`fig-01..05, 08`) | Done |
| `07-diffusion` | `01_模型基础/01_04_Diffusion基础.md` | 10 | 5 | 5 (`fig-01, 04, 06, 09, 10`) | Done |
| `08-inference-basics` | `05_推理优化/05_01_推理基础.md` | 5 | 2 | 3 (`fig-01, 02, 05`) | Done |
| `09-vlm` | `01_模型基础/01_03_VLM.md` | 9 | 0 | 9 (`fig-01..09`) | Done |
| `10-diffusion-2` | `01_模型基础/01_05_Diffusion进阶.md` | 19 | 3 | 16 (`fig-01..16`) | Done |
| `11-rl-basics` | `04_RL/04_01_RL训练基础.md` | 13 | 1 | 12 (`fig-01..04, 06..12, 14`) | Done |
| `12-rl-algorithms` | `04_RL/04_02_算法演化.md` | 12 | 1 | 11 (`fig-02, 03, 05..09, 11..14`) | Done |
| `13-rl-sync-async` | `04_RL/04_03_训推协同.md` | 7 | 0 | 7 (`fig-01..07`) | Done |
| `15-diffusion-rl` | `04_RL/04_05_diffusionRL.md` | 15 | 0 | 15 (`fig-01..15`) | Done |
| **Total** | **17 notes** | **163** | **69** | **94** | **100% Done** |

## External Image Hotlinks to Watch
- `01_模型基础/01_01_Transformer.md` embeds two external Zhihu images (`pic4.zhimg.com` SwiGLU, `pic1.zhimg.com` RoPE). Consider downloading locally to `assets/01-transformer/` if hotlinks ever break.
