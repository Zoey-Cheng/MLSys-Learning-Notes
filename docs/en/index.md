# MLSys Self-Study Notes

Self-study notes on Machine Learning Systems (MLSys)—paired with runnable from-scratch code whenever possible, cross-posted on Zhihu (CN).

**[About Planning]**

Planned coverage spans pre-training, post-training, inference, CUDA kernels, and heterogeneous compute:

- **Model Foundations**: understand core architectures and code minimal reference implementations from scratch
- **Training Parallelism**: forward/backward execution flow, DP/EP/SP/CP/TP/PP parallelism, and communication volume analysis
- **Inference**: prefill/decode disaggregation & colocation, plus KV Cache optimizations
- **Kernels & Ops**: basic CUDA kernels, FlashAttention 1/2, architecture-aware optimizations, and MoE kernels
- **RL**: algorithm evolution (DPO/GRPO), train-infer coordination & consistency, Diffusion RL, Agentic RL, and RL framework comparisons
- **Coding Quick Ref** ([Models](07_面试手写题/07_01_模型.md) / [Inference](07_面试手写题/07_02_推理.md) / [CUDA Kernels](07_面试手写题/07_03_算子CUDA.md))

I actually wanted to start writing this back in 2025, kept procrastinating, and am now slowly updating it after starting full-time work.

## Notes Index

Each note has a Markdown version in the repo and a Zhihu (CN) link; accompanying code is available as downloadable `.ipynb` notebooks and runnable Google Colab links.

| Topic | Note | Zhihu (CN) | Code | Summary |
| --- | --- | --- | --- | --- |
| Model Foundations | [01-Transformer Architecture (LLaMA Walkthrough)](01_模型基础/01_01_Transformer.md) | [link](https://zhuanlan.zhihu.com/p/28364382951) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/01-mini-llama.ipynb) \| [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/01-mini-llama.ipynb) | mini Llama |
| | [02-MoE Architecture (DeepSeek V1 / Qwen3)](01_模型基础/01_02_MoE.md) | [link](https://zhuanlan.zhihu.com/p/2039331127815557840) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/06_mini_moe_qwen3.ipynb) \| [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/06_mini_moe_qwen3.ipynb) | mini MoE / Qwen3 |
| | [03-VLM (Qwen2-VL / DeepSeek-OCR)](01_模型基础/01_03_VLM.md) | [link](https://zhuanlan.zhihu.com/p/2054938508905690163) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/09_mini_vlm.ipynb) \| [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/09_mini_vlm.ipynb) | mini VLM / Qwen2-VL |
| | [04-Diffusion (Part 1) - VAE to DDPM / DDIM](01_模型基础/01_04_Diffusion基础.md) | [link](https://zhuanlan.zhihu.com/p/2051913285751005547) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/07_basic_ddim.ipynb) \| [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/07_basic_ddim.ipynb) | Basic DDIM |
| | [05-Diffusion (Part 2) - Latent Diffusion to DiT / FLUX](01_模型基础/01_05_Diffusion进阶.md) | [link](https://zhuanlan.zhihu.com/p/2059961968686118508) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/10_mini_sd_flux.ipynb) \| [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/10_mini_sd_flux.ipynb) | mini SD / FLUX |
| Training Parallelism | [01-Distributed Training Fundamentals (Collectives / Single-GPU Flow)](02_训练策略/02_01_分布式训练基础.md) | [link](https://zhuanlan.zhihu.com/p/1897578451143221835) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/03-distributed-demo.ipynb) \| [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/03-distributed-demo.ipynb) | Collectives + DDP demo |
| | 02-Data Parallelism (DP) *WIP* | | | |
| Training Methods | [01-Pre-training](03_训练方法/03_01_Pretrain.md) | [link](https://zhuanlan.zhihu.com/p/2033923074630870192) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/04_mini_pretrain.ipynb) \| [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/04_mini_pretrain.ipynb) | mini pretrain |
| | [02-Supervised Fine-Tuning (SFT)](03_训练方法/03_02_SFT.md) | [link](https://zhuanlan.zhihu.com/p/2034286003767218701) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/05_mini_lora_sft.ipynb) \| [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/05_mini_lora_sft.ipynb) | mini LoRA SFT |
| RL | [01-RL Training Fundamentals (Loop & RLHF-PPO)](04_RL/04_01_RL训练基础.md) | [link](https://zhuanlan.zhihu.com/p/2062167864627443180) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/11_basic_ppo.ipynb) \| [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/11_basic_ppo.ipynb) | Basic PPO |
| | [02-Algorithm Evolution (DPO / GRPO / DAPO / OPD)](04_RL/04_02_算法演化.md) | [link](https://zhuanlan.zhihu.com/p/2087874696385771286) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/12_dpo_grpo_opd.ipynb) \| [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/12_dpo_grpo_opd.ipynb) | DPO / GRPO / OPD |
| | [03-Train-Infer Coordination (Sync vs. Async)](04_RL/04_03_训推协同.md) | [link](https://zhuanlan.zhihu.com/p/2092069360126924782) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/13_sync_async_ray.ipynb) \| [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/13_sync_async_ray.ipynb) | Simplified Ray sync/async scheduling |
| | 04-Train-Infer Consistency *WIP* | | | |
| | [05-Diffusion RL (vs. LLM RL)](04_RL/04_05_diffusionRL.md) | | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/15_diffusion_grpo.ipynb) \| [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/15_diffusion_grpo.ipynb) | Minimal Diffusion GRPO |
| | 06-Agentic RL *WIP* | | | |
| | 07-RL Framework Comparison *WIP* | | | |
| Inference Optimization | [01-Inference Fundamentals (PD / Metrics / KV Cache)](05_推理优化/05_01_推理基础.md) | [link](https://zhuanlan.zhihu.com/p/2052410872912418496) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/08_mini_inference.ipynb) \| [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/08_mini_inference.ipynb) | mini inference |
| Kernels & Ops | [01-CUDA Kernel Basics (From-Scratch Ops)](06_算子/05_01_CUDA入门.md) | [link](https://zhuanlan.zhihu.com/p/1892487783110644443) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/02-cuda-ops.ipynb) \| [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/02-cuda-ops.ipynb) | Core CUDA kernels |
| | 02-FlashAttention (Part 1) - FA1/2 *WIP* | | | |
| ♪ Coding Quick Ref | Separate sheets for [Models](07_面试手写题/07_01_模型.md) / [Inference](07_面试手写题/07_02_推理.md) / [CUDA Kernels](07_面试手写题/07_03_算子CUDA.md) | | | |

**[Why write this?]**

There are plenty of great resources on Zhihu and GitHub, but few felt systematic enough, self-contained enough to close my own mental loops, and paired with enough runnable code demos. So I decided to derive everything myself from first principles—filling in details and attaching from-scratch code and interview coding prompts I've actually run into.

**[About Me]** '26 Master NG, MLSys rookie &middot; [Homepage & Portfolio &nearr;](https://zoey-cheng.github.io/)

- **Internships**: ByteDance CN @ AML (Scientific Computing) → NVIDIA CN @ cuTile → NVIDIA US @ XLA
- **Full-time**: ByteDance US @ AI Search, ML Infra (Training & Inference)

## Changelog

- **11/15/2026**: RL → 05-Diffusion RL (vs. LLM RL) [[link]](04_RL/04_05_diffusionRL.md), published on web
- **10/10/2026**: RL → 03-Train-Infer Coordination (Sync vs. Async) [[link]](04_RL/04_03_训推协同.md), published on web & Zhihu
- **09/27/2026**: RL → 02-Algorithm Evolution (DPO / GRPO / DAPO / OPD) [[link]](04_RL/04_02_算法演化.md), published on web & Zhihu
- **07/19/2026**: RL → 01-RL Training Fundamentals (Loop & RLHF-PPO) [[link]](04_RL/04_01_RL训练基础.md), published on web & Zhihu
- **07/12/2026**: Model Foundations → 05-Diffusion (Part 2) [[link]](01_模型基础/01_05_Diffusion进阶.md), published on web & Zhihu
- **06/28/2026**: Model Foundations → 03-VLM [[link]](01_模型基础/01_03_VLM.md), published on web & Zhihu
- **06/21/2026**: Added "♪ Coding Quick Ref" section 🐶🐶
- **06/21/2026**: Inference Optimization → 01-Inference Fundamentals (PD / Metrics / KV Cache) [[link]](05_推理优化/05_01_推理基础.md), published on web & Zhihu
- **06/20/2026**: Model Foundations → 04-Diffusion (Part 1) [[link]](01_模型基础/01_04_Diffusion基础.md), published on web & Zhihu
- **05/16/2026**: Model Foundations → 02-MoE Architecture [[link]](01_模型基础/01_02_MoE.md), published on web & Zhihu
- **05/03/2026**: Training Methods → 02-SFT [[link]](03_训练方法/03_02_SFT.md), published on web & Zhihu
- **05/02/2026**: Training Methods → 01-Pre-training [[link]](03_训练方法/03_01_Pretrain.md), published on web & Zhihu
- **04/25/2026**: Created GitHub repo and migrated posts to the web edition! 🎉🎉
- **04/20/2025**: Training Parallelism → 01-Distributed Training Fundamentals [[link]](02_训练策略/02_01_分布式训练基础.md), published on Zhihu
- **04/06/2025**: Kernels & Ops → 01-CUDA Kernel Basics [[link]](06_算子/05_01_CUDA入门.md), published on Zhihu
- **03/06/2025**: Model Foundations → 01-Transformer Architecture [[link]](01_模型基础/01_01_Transformer.md), published on Zhihu

## Visitor Map

<div id="mmv-holder" style="width:100%;max-width:480px;margin:0 auto;text-align:center"></div>
