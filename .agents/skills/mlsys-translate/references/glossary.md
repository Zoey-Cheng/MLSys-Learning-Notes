# MLSys-Learning-Notes ZH → EN Glossary & Expression Guide

Canonical English translations for all 7 chapters of `MLSys-Learning-Notes`.
**Rule**: Once a term is mapped here, use it consistently across every note, table, diagram, and notebook. Add new terms here whenever translating a chapter that introduces domain vocabulary not yet covered.

---

## 1. Site & Recurring Note Elements

| Chinese | Canonical English | Notes |
| --- | --- | --- |
| MLSys 菜狗自学笔记 | **MLSys Self-Study Notes** (subtitle/tagline can keep a light personal touch, e.g., *"Self-study notes from an MLSys rookie, with runnable code"*) | Avoid literal *"vegetable dog"*; use *"rookie"* / *"from scratch"* |
| 前言 | **Preface** / **Overview** | Use `Preface` for personal intros, `Overview` for structured technical intros |
| 速查 / 快速参考 | **Quick Ref** | Keep `[Quick Ref]` / `♪ Coding Quick Ref` |
| 手写 code / 手写实现 | **from-scratch implementation** / **minimal implementation** | In Quick Ref header: `Runnable code` or `From-scratch code` |
| 可能会考的面试手写题 | **Common interview coding prompts** | Keep neutral, avoid hype |
| 模型基础 | **Model Foundations** | Chapter 01 `.pages` title |
| 训练策略 | **Training Parallelism** | Chapter 02 `.pages` title |
| 训练方法 | **Training Methods** | Chapter 03 `.pages` title |
| RL | **RL** | Chapter 04 `.pages` title |
| 推理优化 | **Inference Optimization** | Chapter 05 `.pages` title |
| 算子 | **Kernels & Ops** | Chapter 06 `.pages` title |
| ♪ 手写题 Quick Ref | **♪ Coding Quick Ref** | Chapter 07 `.pages` title |
| 访客地图 | **Visitor Map** | `docs/index.md` |
| 更新历史 | **Changelog** | `docs/index.md` & `README.md` |
| 知乎同步更新 | **Cross-posted on Zhihu (CN)** | Keep Zhihu URLs, mark `(CN)` |

---

## 2. Chapter 01 — Model Foundations (Transformer, MoE, VLM, Diffusion)

| Chinese | Canonical English | Notes |
| --- | --- | --- |
| 词嵌入 / 位置编码 | **token (word) embedding** / **positional encoding (PE)** | |
| 旋转位置编码 | **Rotary Position Embedding (RoPE)** | |
| 残差连接 / 跳跃连接 | **residual connection** / **skip connection** | |
| 前置归一化 / 后置归一化 | **Pre-Norm** / **Post-Norm** | |
| 因果掩码 / 自回归 | **causal mask** / **autoregressive** | |
| 多头注意力 / 分组查询注意力 | **Multi-Head Attention (MHA)** / **Grouped-Query Attention (GQA)** / **MQA** / **MLA** | Expand on first use per doc |
| 门控 / 路由 / 专家 | **gate (gating network)** / **router** / **expert** | |
| 共享专家 / 细粒度专家 | **shared expert** / **fine-grained expert** | DeepSeekMoE terms |
| 负载均衡损失 / 辅助损失 | **load-balancing loss** / **auxiliary loss (aux loss)** | |
| 专家坍缩 / 路由坍缩 | **routing collapse** / **expert collapse** | |
| 容量因子 / 丢弃 token | **capacity factor** / **token dropping** | |
| 视觉编码器 / 连接器 / 投影层 | **Vision Encoder** / **Connector (Projector / Adapter)** | Keep component vs. role distinct |
| 切 patch / 动态分辨率 | **patchify (patch embedding)** / **dynamic resolution (AnyRes / Naive Dynamic Resolution)** | |
| 图文语义对齐 / 空间对齐 | **vision-language semantic alignment** / **spatial alignment** | |
| 光学压缩 / 视觉 token 压缩 | **optical compression** / **visual token compression** | DeepSeek-OCR / PatchMerger |
| 潜空间 / 潜变量 | **latent space** / **latent (representation)** | |
| 前向加噪 / 反向去噪 | **forward noising (diffusion)** / **reverse denoising** | |
| 重参数化技巧 | **reparameterization trick** | |
| 重建损失 / 证据下界 | **reconstruction loss** / **ELBO (Evidence Lower Bound)** | |
| 噪声预测 / 速度预测 / 流匹配 | **noise prediction ($\epsilon$-prediction)** / **velocity prediction ($v$-prediction)** / **flow matching** | |
| 无分类器引导 | **Classifier-Free Guidance (CFG)** | |
| 跳步采样 / 确定性采样 | **step-skipping sampling** / **deterministic (ODE) sampling** | vs. **stochastic (SDE) sampling** |
| 整句向量 | **pooled text embedding** | SD3 / FLUX context |

---

## 3. Chapter 02 & 03 — Distributed Training, Pre-training & SFT

| Chinese | Canonical English | Notes |
| --- | --- | --- |
| 集合通信 / 通信原语 | **collective communication** / **collective primitives** | Keep `AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`, `Broadcast`, `P2P` capitalized |
| 单卡计算流 / 计算图 | **single-GPU execution flow** / **computation graph** | |
| 数据并行 / 张量并行 / 流水线并行 | **Data Parallelism (DP)** / **Tensor Parallelism (TP)** / **Pipeline Parallelism (PP)** | |
| 序列并行 / 上下文并行 / 专家并行 | **Sequence Parallelism (SP)** / **Context Parallelism (CP)** / **Expert Parallelism (EP)** | |
| 梯度累积 / 激活重计算 | **gradient accumulation** / **activation checkpointing (recomputation)** | |
| 混合精度 / 损失缩放 | **mixed-precision training** / **loss scaling** | |
| 计算通信重叠 / 掩盖通信延迟 | **overlap communication with computation** / **hide communication latency** | Never *cover latency* |
| 显存占用 / 峰值显存 / 显存碎片 | **memory footprint** / **peak memory** / **memory fragmentation** | |
| 预训练 / 监督微调 / 后训练 | **pre-training** / **Supervised Fine-Tuning (SFT)** / **post-training** | |
| 下一词预测 / 交叉熵 / 困惑度 | **next-token prediction (NTP)** / **cross-entropy (CE)** / **perplexity (PPL)** | |
| 仅对回复计算损失 | **assistant-only loss masking** / **response-only loss** | SFT label masking (`-100`) |
| 序列打包 / 变长注意力 | **sequence packing** / **varlen attention** | |
| 低秩适配 | **LoRA (Low-Rank Adaptation)** | |
| 灾难性遗忘 / 词表扩展 | **catastrophic forgetting** / **vocabulary expansion** | |

---

## 4. Chapter 04 — RL, Post-Training & Diffusion RL

| Chinese | Canonical English | Notes |
| --- | --- | --- |
| 策略模型 / 参考模型 / 奖励模型 / 价值模型 | **policy (actor) model** / **reference (ref) model** / **reward model (RM)** / **critic (value) model** | |
| 采样 / 生成轨迹 | **rollout** / **trajectory generation** | Keep `rollout` |
| 优势函数 / 广义优势估计 | **advantage** / **GAE (Generalized Advantage Estimation)** | |
| 重要性采样 / 重要性比率 / 截断 | **importance sampling** / **importance ratio** / **clipping (PPO clip)** | |
| KL 惩罚 / KL 散度 | **KL penalty** / **KL divergence** | |
| 组内相对优势 | **group-relative advantage** | GRPO |
| 偏好对（正/负样本） | **preference pair (chosen / rejected)** | DPO |
| 同策略 / 异策略 | **on-policy** / **off-policy** | |
| 策略蒸馏 / 在线策略蒸馏 | **On-Policy Distillation (OPD)** | |
| 训推协同 / 训推一致性 | **train-infer coordination** / **train-infer consistency (mismatch)** | |
| 同步调度 / 异步调度 / 流水线异步 | **synchronous scheduling** / **asynchronous scheduling** / **async pipelining** | |
| 共卡 / 共池 / 推训分离 | **colocated (shared GPU pool)** vs. **disaggregated (separate pools)** | |
| 权重同步 / 参数下发 | **weight sync** / **parameter broadcast (refit)** | |
| 池间传输 | **cross-pool transfer** | e.g., weight transfer vs. trajectory transfer |
| 策略过时度 / 滞后步数 | **policy staleness** / **off-policy lag (staleness)** | Async RL |
| 优化窗口 / mini-batch 更新 | **optimization window** / **PPO update epochs / mini-batches** | |
| 打分模型 / 人类偏好打分 | **reward scorer** / **HPS (Human Preference Score)** | Diffusion RL |
| 轨迹（含中间潜变量） | **denoising trajectory** | Diffusion RL |

---

## 5. Chapter 05 — Inference Optimization & Serving Systems

| Chinese | Canonical English | Notes |
| --- | --- | --- |
| 预填充 / 解码 | **prefill** / **decode** | Keep lowercase or Title Case consistently |
| 推演分离 / PD 分离 / PD 混部 | **prefill-decode disaggregation (PD disaggregation)** / **colocated prefill-decode** | |
| 首字延迟 / 单 token 延迟 / 吞吐 | **TTFT (Time to First Token)** / **TPOT (Time Per Output Token)** / **ITL (Inter-Token Latency)** / **throughput** | |
| 尾延迟 / 有效吞吐 | **tail latency (P99)** / **goodput** | |
| 算力受限 / 访存带宽受限 | **compute-bound** / **memory-bandwidth-bound (memory-bound)** | |
| 算术强度 / 屋顶线模型 | **arithmetic intensity** / **Roofline model** | |
| 连续批处理 / 动态合批 | **continuous batching** / **dynamic batching** | |
| 分页注意力 / 前缀缓存 | **PagedAttention** / **prefix caching (RadixAttention)** | |
| 分块预填充 | **chunked prefill** | |
| 投机解码 | **speculative decoding** | |
| 整段捕获 / 分段捕获 / 图打断 / 回退 | **whole-graph capture** / **piecewise capture** / **graph break** / **fall back to eager** | CUDA Graph |
| 分桶 / 补齐 / 去补齐 | **bucketing** / **padding** / **unpadding (unpad)** | |

---

## 6. Chapter 06 — CUDA Kernels & GPU Hardware

| Chinese | Canonical English | Notes |
| --- | --- | --- |
| 流多处理器 / 线程束 / 线程块 / 网格 | **SM (Streaming Multiprocessor)** / **warp** / **thread block (CTA)** / **grid** | |
| 全局显存 / 共享内存 / 寄存器 | **global memory (HBM / DRAM)** / **shared memory (SMEM)** / **registers** | |
| 合并访存 / 向量化访存 | **coalesced memory access** / **vectorized memory access (`float4` / `LDG.128`)** | |
| 储存体冲突 / 分支发散 | **bank conflict** / **warp divergence** | |
| 规约 / 折半规约 / 束内洗牌 | **reduction** / **tree (halving) reduction** / **warp shuffle (`__shfl_down_sync`)** | |
| 分块矩阵乘 / 算子融合 | **tiled GEMM (MatMul)** / **kernel fusion** | |
| 寄存器溢出 / 占用率 | **register spilling** / **occupancy** | |
| 发射开销 / 同步 | **kernel launch overhead** / **synchronization (`__syncthreads()`, `cudaDeviceSynchronize`)** | |
| 逐元素算子 | **elementwise op (kernel)** | |
| 在线 Softmax / 分块注意力 | **online softmax** / **FlashAttention (tiled attention)** | |

---

## 7. Math `\text{...}` Translation Conventions

Inside `$...$` and `$$...$$`, keep **short, lowercase-or-label-style** English inside `\text{...}` so formulas stay compact and don't overflow mobile widths:

| Chinese inside `\text{...}` | English inside `\text{...}` |
| --- | --- |
| `\text{ref 基础概率}` | `\text{ref base prob}` |
| `\text{ref 对同一 pair 的相对偏好}` | `\text{ref relative preference on the pair}` |
| `\text{噪声}` / `\text{原图}` | `\text{noise}` / `\text{clean image}` |
| `\text{重建项}` / `\text{正则项}` | `\text{reconstruction}` / `\text{regularization}` |
| `\text{梯度}` / `\text{均值}` / `\text{方差}` | `\text{grad}` / `\text{mean}` / `\text{var}` |
| `\text{通信量}` / `\text{计算量}` | `\text{comm volume}` / `\text{compute}` |

---

## 8. High-Frequency Chinglish vs. Native MLSys English

| Chinese Pattern | Avoid (Chinglish / Wordy) | Use Instead (Native MLSys) |
| --- | --- | --- |
| 性能下降严重 / 有明显开销 | *performance drops seriously* | **incurs a severe perf regression** / **adds significant overhead** |
| 同口径对比 | *under the same standard* | **apples-to-apples comparison** / **aligned benchmark setup** |
| 提升 1.3 倍 / 快 2 倍 | *1.3× faster* / *increased by 1.3×* | **1.3× speedup** (= 30% faster) / **2× speedup** (always show `from X to Y` if given) |
| 结论先行 | *Let's give the conclusion first.* | **Key takeaway:** / **In short:** / **Bottom line:** |
| 剩下全从这儿来 | *The rest all come from here.* | **Every other difference follows from this single change.** |
| 这一篇把 X 换到 Y 上 | *This article replaces X onto Y.* | **This note adapts X to Y.** |
| 完整推导放在下面折叠区 | *The full derivation is put in the folding area below.* | **The full derivation is in the collapsible section below.** |
| 本质上是 X | *Essentially it is X* / *In essence, it is...* | **Under the hood, it is X.** / **This reduces to X.** |
| 容易理解 / 很直观 | *It is easy to understand* | **Intuitively,** / *(drop the filler and state the mechanism directly)* |
| 需要注意的是 / 值得一提的是 | *It is worth noting that...* | **Note:** / *(state the fact directly)* |
| 既要…又要… | *not only ... but also ...* (overused) | **balances X against Y** / **simultaneously achieves X and Y** |
| 踩坑 / 避坑 | *step into a pit* | **pitfall** / **gotcha** / **edge case** |
| 零侵入 / 不影响其他路径 | *zero invasion / does not affect others* | **non-intrusive** / **preserves existing behavior** |
