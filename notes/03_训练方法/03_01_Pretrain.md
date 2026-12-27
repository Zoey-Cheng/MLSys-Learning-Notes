---
title: "01-预训练 Pretrain"
---

<style>
/* Pretrain 这页的 mermaid 比 SFT 大一档 */
.md-typeset .mermaid {
  max-width: 780px !important;
}
</style>

# 01-预训练 Pretrain

> **TL;DR**：完整梳理预训练 pipeline：数据清洗 / tokenize / chunk → 对齐 label 算 loss → lr 调度与监控 → base model 能力边界。

- **[Quick Ref — 手写 code]**：mini-pretrain ｜ [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/04_mini_pretrain.ipynb) ｜ [Colab](https://drive.google.com/file/d/1VUB1WrZx9KkHBrY9N8E3-Dfmql7aHnjw/view?usp=sharing)
- **[面试重点]**：主要考 tokenize；流程本身是后续 SFT / RL 训练的基础。

## 前言

进入 SFT 前先过一遍预训练全貌。本文不展开模型结构（默认已熟 LLaMA 类 Decoder，见 [01_01_Transformer.md](../01_模型基础/01_01_Transformer.md)），也不讲并行策略（见“训练策略”系列）。按数据流梳理：**原始数据 → Tensor → 模型 → Loss → 参数更新 → base model**。

- **§1–§2 位置与数据**：Pretrain 定位、语料来源与清洗管线
- **§3 数据转输入**：Tokenize、Concat+Chunk、文档级 mask、Label shift（对比 SFT）
- **§4 训练与评估**：logits → cross-entropy loss、lr 调度、Loss/PPL 与 benchmark
- **§5–§6 产物与代码**：base model 能力边界 + 50 行可跑 `mini-pretrain`

## 1. Pretrain 位置

LLM 训练经典三阶段：

```mermaid
flowchart LR
    P("⭐ <span style=color:#fff>Pretrain<br/><br/>海量无标注语料<br/>1T ~ 15T tokens<br/>自监督 (next token)<br/>lr ~ 1e-4<br/>训练几个月</span>")
    S("SFT<br/><br/>(prompt, response)<br/>1M ~ 10M 条<br/>监督 (response 监督)<br/>lr ~ 1e-5<br/>训练几天 ~ 几周")
    R("RLHF / DPO<br/><br/>(prompt, chosen, rejected)<br/>100K ~ 1M 条<br/>RL / 比较学习<br/>lr ~ 5e-7<br/>训练几天")
    O("aligned model")

    P -->| base model | S
    S -->| instruct model | R
    R --> O

    style P fill:#3f51b5,stroke:#1a237e,stroke-width:2px,color:#fff
    style S fill:#e8eaf6,stroke:#3f51b5,stroke-width:1.5px,color:#1a237e
    style R fill:#e8eaf6,stroke:#3f51b5,stroke-width:1.5px,color:#1a237e
    style O fill:#f5f5f5,stroke:#9e9e9e,stroke-width:1px,color:#424242
```

Pretrain 产出 **base model**（GPT-3、Llama-3-Base、Qwen2.5-Base），占总训练算力 **>99%**，决定后续聊天、推理、代码能力的上限。后续 SFT / RLHF 只在其上调整行为习惯，不再注入新世界知识。

## 2. 数据

各家模型结构已趋同，**数据质量**是决定 base model 上限的主变量；预训练数据缺陷无法在 SFT / RLHF 弥补。

### 2.1 原始数据来源

工业语料通常存为 JSONL（每行一篇文档），原始字段示例如下：

```json
{
  "text": "中国的传统戏曲在其漫长的发展过程中，主要靠口传心授的传承方式...",
  "url": "http://example.com/article/12345",
  "timestamp": "2024-03-15T08:30:00Z",
  "language": "zh",
  "industry_type": "文学_情感"
}
```

其中 `text` 是唯一核心字段——预训练直接对 `text` 做 next-token prediction，无人工标注与 prompt-response 配对，即**自监督**（标签来自文本自身）。

数据来源大致八大类（各家混合配比通常不公开）：

| 类别 | 代表数据集 | 特点 |
| --- | --- | --- |
| 网页 | Common Crawl, RefinedWeb | 量大，需严格清洗 |
| 书籍 | BookCorpus, Gutenberg | 长文本，质量高 |
| 学术 | arXiv, S2ORC, PubMed | 专业领域知识 |
| 代码 | The Stack, GitHub | 编程能力来源 |
| 百科 | Wikipedia, 百度百科 | 权威知识 |
| 平行语料 | ParaCrawl, MultiUN | 多语言 / 翻译 |
| 社交 | Reddit, StackExchange | 对话感、问答 |
| 多类别混合 | The Pile, Dolma | 开源研究 baseline |

### 2.2 预处理流程

主流程为 **Collect → Filter → Dedup → Tokenize**。CommonCrawl 原始 ~PB 级，清洗后仅留约 1/10（Tokenize 见 §3）：

```mermaid
flowchart LR
    C("Collect<br/><br/>采集<br/>各种来源<br/>原始 ~PB")
    F("Filter<br/><br/>质量过滤<br/>规则 + 模型分类器<br/>去广告 / 低质 / 敏感")
    D("Dedup<br/><br/>去重<br/>MinHash / SimHash<br/>文档 / 段落级近重复")
    T("Tokenize<br/><br/>分词<br/>BBPE 等<br/>见 §3")

    C -->|"~50TB"| F
    F -->|"过滤 ~76%"| D
    D -->|"~5TB 高质量"| T

    classDef step fill:#e8eaf6,stroke:#3f51b5,stroke-width:1.5px,color:#1a237e
    class C,F,D,T step
```

- **Filter**：启发式规则（长度、字符比例、重复 n-gram、黑名单）+ 小模型分类器，全量筛除广告、导航栏与垃圾页。
- **Dedup**：重复语料浪费算力、拖慢训练效率。工业标配 **MinHash + LSH**——MinHash 将文档压为保留相似度的哈希指纹（近重复文档指纹相近），LSH 再将相近指纹归桶，避免万亿 token 上 $O(N^2)$ 两两比较。分三档粒度：**文档级**（整页重复）、**段落级**（导航栏/版权声明）、**n-gram 级**（样板 footer）。

### 2.3 Prepared 后的数据

清洗去重后仍是变长纯文本（几十至数万字不等），字段精简至仅剩 `text`（或纯文本流）：

```
prepared/
├── shard_0001.jsonl    每行: {"text": "..."}
├── shard_0002.jsonl
├── ...
└── shard_9999.jsonl
```

## 3. 数据 -> 模型 input

### 3.1 期望的 input

每 step 输入固定形状 `[B, T]` int tensor：

```
input_ids:      shape = [batch_size, seq_len]    元素是 token ID (int)
labels:         shape = [batch_size, seq_len]    见 3.4
attention_mask: shape = [batch_size, seq_len]    见 3.3
position_ids:   shape = [batch_size, seq_len]    [0, 1, ..., seq_len-1]
```

变长文档转 `[B, T]` 分两步：**Tokenize**（§3.2）+ **Concat & Chunk**（§3.3）。

### 3.2 Tokenize：文本 -> token ID

粒度选择：

- **char-level**：词表极小但序列过长，长上下文成本高。
- **word-level**：词表易破百万，未见词成为 **OOV**（Out-Of-Vocabulary，映射 `<unk>` 丢信息）。
- **subword（主流）**：词表 30K~150K，常见词整词成 token，罕见词拆子词（如 `"ChatGPT"` → `Chat` + `G` + `PT`），兜底拆至字节，近乎无 OOV。

**[主流算法、词表大小、特殊 token]**

| 算法 | 代表模型 | 思路 |
| --- | --- | --- |
| **BPE** | GPT 系、Llama | 从字符出发，反复合并最高频对 |
| **WordPiece** | BERT | BPE 变种，用似然增益代替频次 |
| **Unigram** | T5, ALBERT | 反向：从大词表删词，最大化 likelihood |
| **SentencePiece** | Llama1/2, Baichuan | BPE / Unigram 实现框架，支持原始字节级 |
| **tiktoken (BBPE)** | GPT-3.5/4, Qwen | OpenAI 实现的字节级 BPE，速度极快 |

现代 LLM 主流为**字节级 BPE（BBPE）**：按 UTF-8 字节切分，任何 Unicode 字符最多拆为数个字节，彻底消除 OOV。

词表越大单 token 信息密度越高（训推更快），但 embedding 与 `lm_head` 矩阵同步增大：

| 模型 | vocab_size |
| --- | --- |
| GPT-2 | 50,257 |
| Llama 1/2 | 32,000 |
| Llama 3 | 128,256 |
| Qwen2.5 | 151,936 |
| GPT-4 | ~100,000 |
| DeepSeek-V3 | 129,280 |

特殊 token（pretrain 通常只用前两个）：

| token | 用途 |
| --- | --- |
| `<bos>` / `<s>` | 序列开始 |
| `<eos>` / `</s>` | 序列结束（也作多文档分隔） |
| `<pad>` | padding（pretrain 因 packing 几乎不用） |
| `<unk>` | 未知（BBPE 用不到） |

**[Plus：SFT 阶段的 tokenizer 扩展]**

SFT 需新增角色/工具特殊 token（如 `<|im_start|>`、`<|im_end|>`、`<tool_call>`，详见 SFT 篇 §2.2），确保边界为单 token、不被拆碎导致 attention / loss mask 无法对齐边界。词表由 $V$ 扩至 $V+k$ 后，模型调用 `resize_token_embeddings(V+k)` 新增行并以原 embedding 均值初始化，再由 SFT loss 更新。

**[Tokenize Pipeline]**

`tokenizer.encode("The cat sat.")` 内部走 4 步（现代 LLM 多跳过 Normalization）：

```mermaid
flowchart LR
    R("原始文本<br/>'The cat sat.'")
    N("Normalization<br/><br/>(可选, 现代多跳过)<br/>清空格 / Unicode")
    P("Pre-tokenize<br/><br/>按规则切块<br/>数字按位拆")
    M("Model<br/><br/>BPE / WordPiece /<br/>Unigram")
    PP("Post-process<br/><br/>加 &lt;bos&gt; / &lt;eos&gt;")
    O("token IDs<br/>[464, 3797, 3332, 13]")

    R --> N --> P --> M --> PP --> O

    classDef io fill:#f5f5f5,stroke:#9e9e9e,stroke-width:1px,color:#424242
    classDef step fill:#e8eaf6,stroke:#3f51b5,stroke-width:1.5px,color:#1a237e

    class R,O io
    class N,P,M,PP step
```

**[Tokenize 之后的数据]**

每篇文档转为变长 int 列表：

```
原文档:    "你好，世界！I love LLM."   (17 个字符)
   │
   ▼ tokenize

token ids: [108386, 3837, 99489, 6313, 40, 2948, 444, 10994, 13]
对应 token: ['你好', '，', '世界', '！', 'I', ' love', ' L', 'LM', '.']
            ↑ 9 个 token，比字符数少（中文常用词整词成 token）
```

### 3.3 切 batch、保持文档连接

**[Concat + Chunk]**

1. 每篇尾部补 `<eos>` 作分隔，首尾拼成一条连续长流：

```
[ t₁ ... t₁₂  <eos>  t₁₃ ... t₂₀  <eos>  t₂₁ ... t₃₀  <eos>  ...... ]
  └─── doc_1 ───┘    └─── doc_2 ──┘     └─── doc_3 ──┘
```

2. 按 `block_size`（如 2048）等距切块，每块为一条 `[2048]` 定长样本：

```
长流:   [ ────────── 一条几亿 token 的长序列 ────────────────── ]
            │              │              │              │
            ▼              ▼              ▼              ▼
        ┌─ chunk 0 ─┐ ┌─ chunk 1 ─┐ ┌─ chunk 2 ─┐ ┌─ chunk 3 ─┐  ...
        │  2048 tok │ │  2048 tok │ │  2048 tok │ │  2048 tok │
        └───────────┘ └───────────┘ └───────────┘ └───────────┘
```

结尾不足一块直接丢弃（损失不足一个 `block_size` 的 token），故 pretrain 几乎不用 `<pad>`；对比 SFT，样本不能跨边界直接拼接，往往需要 padding。

**[文档边界：跨文档 attention 污染]**

单个 chunk 常混有多篇无关文档：

```
chunk_0: [....doc_1 末尾.... <eos> doc_2 全部 <eos> doc_3 开头....]
```

标准 causal attention 只屏蔽未来，导致 `doc_2` attend 到无关的 `doc_1`，产生轻微但持续的信号污染。两种处理：

- **方式 A（GPT-2/3 早期）**：不额外屏蔽，仅靠 `<eos>` 软分隔，数据流零改动。
- **方式 B（Llama 3 / DeepSeek-V3 现代默认）**：加 **document-level attention mask** 显式禁止跨 `<eos>` attend，形成 per-document **block-diagonal 下三角** mask（左：标准 causal；右：跨文档屏蔽）：

<img src="../assets/04-pretrain/fig-01.png" alt="fig-01" width="60%" />

**工程实现**：直接存 `[T, T]` mask 开销过大（$T=8192$ 达 64M 元素）。实践改传紧凑的 **`cu_seqlens`**（cumulative sequence lengths）给 FlashAttention varlen kernel，NeMo 与 TransformerEngine 均原生支持：

```
chunk 里 3 篇 doc 的边界:
   位置 0    4         7              11
    │ doc_1  │  doc_2  │     doc_3    │
    └────────┴─────────┴──────────────┘

cu_seqlens = [0, 4, 7, 11]    ← 累积长度，长度 = num_docs + 1
```

FlashAttention 根据 `cu_seqlens` 在每篇文档内部（长度 $L_i$）独立执行 causal attention，跨文档不交互，复杂度从 $O(T^2)$ 降至 $O(\sum L_i^2)$；既避免跨文档信号污染，速度和显存开销也几乎为零。

### 3.4 Labels 怎么构造

Pretrain 目标为 next-token prediction（前 $t$ 个预测第 $t+1$ 个），目标序列即 `input_ids` 左移一位：

```
位置:           0    1    2    3    4    5    6    7
input_ids:    [t_0, t_1, t_2, t_3, t_4, t_5, t_6, t_7]   ← 模型实际看到的输入
                ↓    ↓    ↓    ↓    ↓    ↓    ↓
                t_1  t_2  t_3  t_4  t_5  t_6  t_7  ?     ← 每个位置应该预测的 token
                ↑                                   ↑
              位置 0 的 logits                  最后一位没有"下一个"
              对照 t_1 算 loss                  → -100，跳过 loss
```

工程约定：`DataCollatorForLanguageModeling(mlm=False)` 直接设 `labels = input_ids.clone()`，**shift-by-1 留在模型 forward 算 loss 时做**（解耦数据侧与模型侧），如 HF `ForCausalLMLoss`：

```python
# HF Transformers 内部 (loss_utils.py)
labels = nn.functional.pad(labels, (0, 1), value=-100)   # 末尾补 -100
shift_labels = labels[..., 1:].contiguous()               # 左移一位（切片非连续，需 contiguous 才能 view）
loss = cross_entropy(logits.view(-1, V),
                     shift_labels.view(-1),
                     ignore_index=-100)
```

**对比 SFT**（详见 SFT 篇）：数据与 loss 层唯一差异是是否把 prompt mask 为 `-100`，其余（shift、cross-entropy、optimizer）完全一致。

```
Pretrain:
  input_ids: [t_0, t_1, t_2, ..., t_n]
  labels:    [t_0, t_1, t_2, ..., t_n]                     ← 整段都算 loss

SFT:
  input_ids: [<bos>, p_1, ..., p_k, r_1, ..., r_m, <eos>]
                     └─ prompt ─┘  └─ response ─┘
  labels:    [-100,  -100,  ..., -100, r_1, ..., r_m, <eos>]  ← 仅 response 算 loss
```

## 4. 从 logits 到参数更新

基于 [01_01_Transformer.md §4](../01_模型基础/01_01_Transformer.md) 的 MiniLlama：输入 `input_ids`，模型输出未归一化词表得分 `logits` $\in \mathbb{R}^{B \times T \times V}$。

### 4.1 logits → loss → gradient

每个位置 $t$ 的 $V$ 维 `logits` 先经 **softmax** 归一化为概率分布 $p_t$（元素 $\ge 0$，总和 $= 1$）：

$$
p_t = \text{softmax}(\text{logits}_t), \quad p_{t,i} = \frac{\exp(\text{logits}_{t,i})}{\sum_j \exp(\text{logits}_{t,j})}
$$

```
logits[t]:  [-0.2, 1.8, 0.5, ..., 3.2, ..., -1.0]    shape: [V]
                                       ↑
       │                        假设这位对应真实 token "world"
       ▼ softmax
       │
p_t:        [ 0.01, 0.08, 0.02, ..., 0.45, ..., 0.005]   元素 ≥ 0，总和 = 1
                                       ↑
                                  p_t["world"] = 0.45
```

真实 label $k_t$ 等价于 one-hot 分布 $q_t$（第 $k_t$ 位为 1）。用**交叉熵（cross-entropy）**衡量两分布距离，因 $q_t$ 仅第 $k_t$ 项非零，单步 loss 化简为真实 token 的负对数概率：

$$
\mathcal{L}_t = H(q_t, p_t) = -\sum_i q_{t,i} \log p_{t,i} = -\log p_t[k_t]
$$

整段序列取平均：

$$
\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log p_t[k_t]
$$

```python
loss = F.cross_entropy(logits.view(-1, V), labels.view(-1), ignore_index=-100)
```

从标量 $\mathcal{L}$ 沿链式法则反传（`lm_head` → final norm → 各层 Transformer block → embedding）算出每个参数的 `W.grad`，交由 **AdamW** 更新权重。

### 4.2 学习率调度：Warmup + Cosine Decay

更新步长由学习率 `lr` 控制（过大易越过最优点，过小收敛慢）。预训练标配两段调度：

- **Warmup**：前 1%~3% steps 从 0 线性升至 `peak_lr`
- **Cosine Decay**：沿余弦曲线从 `peak_lr` 降至 `end_lr`（通常 `peak/10`）

```
lr
 │       ╱─────╲
 │      ╱       ╲___
 │     ╱            ╲___
 │    ╱                 ╲___
 │   ╱                      ╲__
 │  ╱                          ╲_
 │ ╱                              ╲
 │╱                                 ╲___
 └──────────────────────────────────────────► step
   └warmup┘                            ↑
   1%~3%  ↑                          end_lr
        peak_lr                      (peak/10)
```

### 4.3 评估：训得怎么样

监控分两层：**实时 Loss / PPL 曲线**（每 step 低开销判健康）+ **定期 Evaluate**（高开销测真实能力）。

**[A. 实时监控：Loss + PPL 曲线]**

- **Loss 曲线**（wandb 实时记录）：健康曲线高起点（随机猜 ~11），前几千至数万步指数降至 3~4，后期每万步降 0.01~0.05，单步噪声在 ±0.1 内。若出现突刺（loss spike）、持续震荡或过早在高位停滞，需立即停训排查。

左：健康曲线（平滑下降收敛）；右：异常曲线（剧烈震荡）。

<p align="center">
  <img src="../assets/04-pretrain/fig-02.png" alt="fig-02" width="46%" />
  &nbsp;
  <img src="../assets/04-pretrain/fig-03.png" alt="fig-03" width="46%" />
</p>

- **PPL（Perplexity，困惑度）**：直觉上是每步在多少个等概率候选间犹豫。序列联合概率分解为 $P(w_1, \ldots, w_n) = \prod_{i=1}^{n} P(w_i \mid w_{<i})$，每项即 §4.1 的真实 token 概率。PPL 定义为 loss 的指数，等价于单 token 概率几何平均的倒数：

$$
\text{PPL} = \exp(\mathcal{L}) = \frac{1}{\sqrt[n]{P(w_1, w_2, \ldots, w_n)}}
$$

完美预测时 PPL = 1，完全瞎猜则 $\approx V$。常见 Loss 与 PPL 的对应关系如下：

| Loss | PPL | 含义 |
| --- | --- | --- |
| 0.0 | 1 | 完美预测（实际不可能） |
| 0.5 | 1.65 | 几乎确定 |
| 1.0 | 2.7 | 约二选一 |
| 2.0 | 7.4 | 约 7 选 1 |
| 3.0 | 20.1 | 约 20 选 1 |
| 4.0 | 54.6 | 约 55 选 1 |
| 10.0 | 22026 | 接近瞎猜（数万词表） |

大模型训练后期，loss 每降 0.5 已是显著提升，常对应数百 B token 的训练增量。

**[B. 定期 Evaluate：两类未见数据]**（SFT / RLHF 沿用同结构，仅换数据集与榜单）

| 评估来源 | 数据与频率 | 核心目的与注意事项 |
| --- | --- | --- |
| **(a) 同分布 Held-out** | 训前从训练语料随机切 0.1%~1%；每 1K~10K steps 算 loss / PPL | 查**过拟合**（train loss 降但 holdout PPL 反弹）；须与训练集**同分布**才能直接对比 |
| **(b) 公共 Benchmark** | 外部独立测试集；每 10K~100K steps 用 zero/few-shot 跑中间 ckpt | 测**真实能力与跨模型对比**（model card 报告项）；必做 n-gram **decontamination** 剔除泄漏样本 |

常见公共 benchmark：

| Benchmark | 来源 | 评估维度 |
| --- | --- | --- |
| **MMLU** | UC Berkeley 等 | 综合知识（57 学科多选） |
| **HellaSwag** | UW / AI2 | 常识推理（句子续写） |
| **ARC-c / ARC-e** | AI2 | 科学问答 |
| **GSM8K** | OpenAI | 小学数学应用题 |
| **MATH** | UC Berkeley | 高中数学竞赛 |
| **HumanEval** | OpenAI | 代码生成（函数补全） |
| **MBPP** | Google | Python 编码 |
| **BBH** | Google 等 | Big-Bench Hard 综合推理 |

## 5. 训完的 base model

预训练产物没有对话能力，只会**续写文本**（从 logits 采样的 greedy / top-k / top-p / temperature / beam search 属推理侧，见“推理优化”系列）。

| 能力 | 具体表现 |
| --- | --- |
| **能做：续写** | 输入 `"The capital of France is"` 续写 `" Paris. It is one of..."`；给 `Q: ... A:` 会延续问答格式 |
| **能做：In-Context Learning** | 给 few-shot 示例（`apple => pomme / bread => pain / cat =>`）可免梯度更新直接模仿输出 ` chat` |
| **不能做（留给 SFT / RLHF）** | 听指令（给“翻译这句”可能继续生成指令）、多轮角色对话、拒绝不当请求、无 few-shot 时稳定按格式输出 |

## 6. 代码实现：可跑的 pretrain

串联 §1–§5 的最小可跑版本：`wikitext-2` + tiny Qwen2（~40M params，单卡或 CPU 可跑）：

```python
import torch
from itertools import chain
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, Qwen2Config,
    Trainer, TrainingArguments, DataCollatorForLanguageModeling,
)

# 1. Tokenizer (复用 Qwen，免去自己训词表)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
tokenizer.pad_token = tokenizer.eos_token
EOS, VOCAB_SIZE = tokenizer.eos_token, len(tokenizer)

# 2. Tiny 模型（~40M params，从头随机初始化）
config = Qwen2Config(
    hidden_size=128, intermediate_size=512,
    num_hidden_layers=4, num_attention_heads=4,
    num_key_value_heads=2, vocab_size=VOCAB_SIZE,
    max_position_embeddings=512,
)
model = AutoModelForCausalLM.from_config(config)

# 3. 数据：load → tokenize → concat → chunk（§3.2 + §3.3）
raw = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
raw = raw.filter(lambda x: len(x["text"].strip()) > 0)
BLOCK = 256

def tokenize_and_chunk(examples):
    texts = [t + EOS for t in examples["text"]]
    tok = tokenizer(texts, add_special_tokens=False)
    flat = {k: list(chain(*v)) for k, v in tok.items()}
    total = (len(flat["input_ids"]) // BLOCK) * BLOCK
    return {k: [v[i:i+BLOCK] for i in range(0, total, BLOCK)]
            for k, v in flat.items()}

dataset = raw.map(tokenize_and_chunk, batched=True, remove_columns=raw.column_names)

# 4. Collator: labels = input_ids.clone()（§3.4）
collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# 5. 训练（warmup + cosine，§4.2）
args = TrainingArguments(
    output_dir="./pt_out",
    learning_rate=1e-3,                  # demo 放大 10x，几百步就能看到 loss 降
    warmup_steps=15, lr_scheduler_type="cosine",
    max_steps=300, per_device_train_batch_size=8,
    logging_steps=20, save_strategy="no", report_to="none",
)
trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=collator)
trainer.train()
```

不到 50 行跑通全流程（规模过小无实用能力）。完整 notebook 见 [`ipynb`](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/04_mini_pretrain.ipynb) 或 [Colab](https://drive.google.com/file/d/1VUB1WrZx9KkHBrY9N8E3-Dfmql7aHnjw/view?usp=sharing)（T4 全程约 2 分钟）。
