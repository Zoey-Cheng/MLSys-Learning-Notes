# MLSys 菜狗自学笔记

MLSys 自学笔记，每篇尽量带可运行代码，知乎同步更新。

**[About Planning]**

计划覆盖 pre-training、post-training、inference、算子与异构计算。大致目标：

- 基础模型：了解结构，能手写简化版模型代表
- 训练：前后向计算流程，DP/EP/SP/CP/TP/PP 并行 + 通信量分析
- 推理：prefill / decode 分离合并，以及 KV Cache 各类相关优化
- 算子：基础 CUDA 算子，FA 1/2，进阶 - 架构相关优化、MoE 相关算子
- RL：算法演化（DPO/GRPO）、训推协同与一致性、Diffusion RL、Agentic RL，最后对比各家框架
- 手写题 Quick Ref ([模型](07_面试手写题/07_01_模型.md) / [推理](07_面试手写题/07_02_推理.md) / [算子](07_面试手写题/07_03_算子CUDA.md))

qwq 其实 25 年就想写了，一直在拖，上班了继续慢慢更新中（

## 笔记列表

每篇笔记有 repo 内的 md 版本和对应的知乎 link；相关 code 有可下载的 ipynb，也有可以直接运行的 Google Colab 版本。

| Topic | 笔记 | 知乎 | code link | code简介 |
|---|------|------|-----------|----------|
| 模型基础 | [01-Transformer 详解 (Llama为例)](01_模型基础/01_01_Transformer.md) | [link](https://zhuanlan.zhihu.com/p/28364382951) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/01-mini-llama.ipynb) ｜ [colab](https://drive.google.com/file/d/1_R9oORTHsXZTkbW9OEUmRz8azSxLGtmW/view?usp=drive_link) | mini Llama |
|  | [02-MoE 详解 (DeepSeek V1 / Qwen3为例)](01_模型基础/01_02_MoE.md) | [link](https://zhuanlan.zhihu.com/p/2039331127815557840) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/06_mini_moe_qwen3.ipynb) ｜ [colab](https://drive.google.com/file/d/19DwqNBulYpXuyedOMbglgauXsB183Oil/view?usp=sharing) | mini MoE / Qwen3 |
|  | [03-VLM (Qwen2-VL / DeepSeek-OCR 为例)](01_模型基础/01_03_VLM.md) | [link](https://zhuanlan.zhihu.com/p/2054938508905690163) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/09_mini_vlm.ipynb) ｜ [colab](https://drive.google.com/file/d/1XvnV8GDKcBRJ7viE3p9bfzrMWbXcDuwV/view?usp=sharing) | mini VLM / Qwen2-VL |
|  | [04-Diffusion(上) - VAE 到 DDPM / DDIM](01_模型基础/01_04_Diffusion基础.md) | [link](https://zhuanlan.zhihu.com/p/2051913285751005547) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/07_basic_ddim.ipynb) ｜ [colab](https://drive.google.com/file/d/1R8kfN8Qv2SQFy7XefKuEW2lebmiElTbP/view?usp=sharing) | Basic DDIM |
|  | [05-Diffusion(下) - Latent Diffusion 到 DiT / FLUX](01_模型基础/01_05_Diffusion进阶.md) | [link](https://zhuanlan.zhihu.com/p/2059961968686118508) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/10_mini_sd_flux.ipynb) ｜ [colab](https://drive.google.com/file/d/1f3LFn-5BRBN_ED6DBPwcMd81wxUtSf-G/view?usp=sharing) | mini SD / FLUX |
| 训练策略 | [01-分布式背景知识(通信/单卡计算流)](02_训练策略/02_01_分布式训练基础.md) | [link](https://zhuanlan.zhihu.com/p/1897578451143221835) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/03-distributed-demo.ipynb) ｜ [colab](https://drive.google.com/file/d/15V25khFs8M8Ui3LW-_zDXUkquQytvBgq/view?usp=drive_link) | 通信原语 + DDP demo |
|  | 02-数据并行 DP *WIP* | | | |
| 训练方法 | [01-预训练 Pretrain](03_训练方法/03_01_Pretrain.md) | [link](https://zhuanlan.zhihu.com/p/2033923074630870192) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/04_mini_pretrain.ipynb) ｜ [colab](https://drive.google.com/file/d/1VUB1WrZx9KkHBrY9N8E3-Dfmql7aHnjw/view?usp=sharing) | mini pretrain |
|  | [02-监督微调 SFT](03_训练方法/03_02_SFT.md) | [link](https://zhuanlan.zhihu.com/p/2034286003767218701) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/05_mini_lora_sft.ipynb) ｜ [colab](https://drive.google.com/file/d/1NrDWiGrWPoRrk2yszFXIkDe-DeyKW7B0/view?usp=drive_link) | mini lora SFT |
| RL | [01-RL训练基础 (loop 与 RLHF-PPO)](04_RL/04_01_RL训练基础.md) | [link](https://zhuanlan.zhihu.com/p/2062167864627443180) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/11_basic_ppo.ipynb) ｜ [colab](https://drive.google.com/file/d/1h7c6Tdk-xz8QPxnmZ1wRN9KxTDVWNGN7/view?usp=sharing) | Basic PPO |
|  | [02-算法演化 (DPO / GRPO / DAPO / OPD)](04_RL/04_02_算法演化.md) | [link](https://zhuanlan.zhihu.com/p/2087874696385771286) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/12_dpo_grpo_opd.ipynb) ｜ [colab](https://drive.google.com/file/d/1dzNP4RzIoox-Ef29yuW48fRInDXdq5pU/view?usp=drive_link) | DPO / GRPO / OPD |
|  | [03-训推协同 (同步与异步)](04_RL/04_03_训推协同.md) | [link](https://zhuanlan.zhihu.com/p/2092069360126924782) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/13_sync_async_ray.ipynb) ｜ [colab](https://drive.google.com/file/d/1eB5z35b3FmrS82_4zVPINg28eNT_zuU9/view?usp=sharing) | Ray 同步 / 异步简化调度 |
|  | 04-训推一致性 *WIP* | | | |
|  | [05-Diffusion RL (对比 LLM RL)](04_RL/04_05_diffusionRL.md) | | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/15_diffusion_grpo.ipynb) ｜ [colab](https://drive.google.com/file/d/1sPemXovEHHu0XGlfFuFEYPVyuRBo6QN8/view?usp=sharing) | Diffusion GRPO 简化实现 |
|  | 06-Agentic RL *WIP* | | | |
|  | 07-RL框架对比 *WIP* | | | |
| 推理优化 | [01-推理基础(PD / 指标 / KV Cache)](05_推理优化/05_01_推理基础.md) | [link](https://zhuanlan.zhihu.com/p/2052410872912418496) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/08_mini_inference.ipynb) ｜ [colab](https://drive.google.com/file/d/1Zlicq3BShtFv4iWECkbHSqJ2iNZT42xW/view?usp=sharing) | mini inference |
| 算子 | [01-算子手写(1) - CUDA 入门 op](06_算子/05_01_CUDA入门.md) | [link](https://zhuanlan.zhihu.com/p/1892487783110644443) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/02-cuda-ops.ipynb) ｜ [colab](https://drive.google.com/file/d/1tcFq7B5rouZHKX239F4514f-_INscfvm/view?usp=drive_link) | 一些基础CUDA算子 |
|  | 02-Flash Attention (上) - FA1/2 *WIP* | | | |
| ♪ 手写题 Quick Ref | 包含 [模型](07_面试手写题/07_01_模型.md) / [推理](07_面试手写题/07_02_推理.md) / [算子](07_面试手写题/07_03_算子CUDA.md) 分开篇章 | | | |

**[Why write this?]**

知乎/Github 好资源很多，但感觉没有特别系统性 + 满足个人逻辑闭环的 + code demo 足够的，所以想自己推一遍，每个 topic 从基础出发，补足细节，配上手写的可运行代码 / 遇到过的面试题。

**[About Me]** 26 Master NG 菜狗 · [个人主页 ↗](https://zoey-cheng.github.io/zh/)

- **Intern**：ByteDance CN @ AML 科学计算 → NVIDIA CN @ cuTile → NVIDIA US @ XLA
- **Fulltime**：ByteDance US @ AI Search, ML infra - 训推支持

## 更新历史

- **11/15/2026**: RL → 05-Diffusion RL (对比 LLM RL) [[link]](04_RL/04_05_diffusionRL.md)，网页版发布
- **10/10/2026**: RL → 03-训推协同 (同步与异步) [[link]](04_RL/04_03_训推协同.md)，网页版和知乎同步发布
- **09/27/2026**: RL → 02-算法演化 (DPO / GRPO / DAPO / OPD) [[link]](04_RL/04_02_算法演化.md)，网页版和知乎同步发布
- **07/19/2026**: RL → 01-RL训练基础 (loop 与 RLHF-PPO) [[link]](04_RL/04_01_RL训练基础.md)，网页版和知乎同步发布
- **07/12/2026**: 模型基础 → 05-Diffusion(下) [[link]](01_模型基础/01_05_Diffusion进阶.md)，网页版和知乎同步发布
- **06/28/2026**: 模型基础 → 03-VLM [[link]](01_模型基础/01_03_VLM.md)，网页版和知乎同步发布
- **06/21/2026**: 新增「♪ 手写题 Quick Ref」部分 🐶🐶
- **06/21/2026**: 推理优化 → 01-推理基础(PD / 指标 / KV Cache) [[link]](05_推理优化/05_01_推理基础.md)，网页版和知乎同步发布
- **06/20/2026**: 模型基础 → 04-Diffusion(上) [[link]](01_模型基础/01_04_Diffusion基础.md)，网页版和知乎同步发布
- **05/16/2026**: 模型基础 → 02-MoE详解 [[link]](01_模型基础/01_02_MoE.md)，网页版和知乎同步发布
- **05/03/2026**: 训练方法 → 02-SFT [[link]](03_训练方法/03_02_SFT.md)，网页版和知乎同步发布
- **05/02/2026**: 训练方法 → 01-Pretrain [[link]](03_训练方法/03_01_Pretrain.md)，网页版和知乎同步发布
- **04/25/2026**: 新开 GitHub repo，帖子迁移到网页版了！🎉🎉
- **04/20/2025**: 训练策略 → 01-分布式背景知识(通信/单卡计算流) [[link]](02_训练策略/02_01_分布式训练基础.md)，发布在知乎
- **04/06/2025**: 算子 → 01-常见CUDA手写实现 [[link]](06_算子/05_01_CUDA入门.md)，发布在知乎
- **03/06/2025**: 模型结构 → 01-Transformer详解 [[link]](01_模型基础/01_01_Transformer.md)，发布在知乎

## 访客地图

<div id="mmv-holder" style="width:100%;max-width:480px;margin:0 auto;text-align:center"></div>
