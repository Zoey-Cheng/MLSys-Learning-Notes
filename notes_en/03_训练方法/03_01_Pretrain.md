---
title: "01-Pre-training"
---

<style>
/* Make Mermaid diagrams on the Pre-training page one size wider than on SFT */
.md-typeset .mermaid {
  max-width: 780px !important;
}
</style>

# 01-Pre-training

> **TL;DR**: End-to-end walkthrough of the pre-training pipeline: data cleaning / tokenization / chunking → aligning labels to compute loss → LR schedule and monitoring → base model capabilities and limits.

- **[Quick Ref — From-Scratch Code]**: mini-pretrain | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/04_mini_pretrain.ipynb) | [Colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/04_mini_pretrain.ipynb)
- **[Interview Focus]**: mostly tokenization; the full pipeline is the foundation for downstream SFT and RL stages.

## Overview

This note walks through the full LLM pre-training pipeline end to end. It skips model architecture—assuming familiarity with Llama-style decoders from [01_01_Transformer.md](../01_模型基础/01_01_Transformer.md)—and leaves distributed parallelism to the Training Parallelism chapter. Instead, we trace the data flow end to end: **raw data → tensors → model → loss → weight updates → base model**.

- **§1–§2 Role & Data**: where pre-training fits, corpus sources, and the cleaning pipeline
- **§3 Data to Model Input**: tokenization, concat+chunk, document-level masking, and label shifting (vs. SFT)
- **§4 Training & Evaluation**: logits → cross-entropy loss, LR schedule, loss/PPL, and benchmarks
- **§5–§6 Artifact & Code**: base model capability boundaries + a 50-line runnable `mini-pretrain`

## 1. Where Pre-training Fits

The classic three-stage LLM training pipeline:

```mermaid
flowchart LR
    P("⭐ <span style=color:#fff>Pre-training<br/><br/>Massive unlabeled corpus<br/>1T–15T tokens<br/>Self-supervised (next token)<br/>lr ~ 1e-4<br/>Trains for months</span>")
    S("SFT<br/><br/>(prompt, response)<br/>1M–10M examples<br/>Supervised (response-only)<br/>lr ~ 1e-5<br/>Trains for days–weeks")
    R("RLHF / DPO<br/><br/>(prompt, chosen, rejected)<br/>100K–1M examples<br/>RL / preference learning<br/>lr ~ 5e-7<br/>Trains for days")
    O("aligned model")

    P -->| base model | S
    S -->| instruct model | R
    R --> O

    style P fill:#3f51b5,stroke:#1a237e,stroke-width:2px,color:#fff
    style S fill:#e8eaf6,stroke:#3f51b5,stroke-width:1.5px,color:#1a237e
    style R fill:#e8eaf6,stroke:#3f51b5,stroke-width:1.5px,color:#1a237e
    style O fill:#f5f5f5,stroke:#9e9e9e,stroke-width:1px,color:#424242
```

Pre-training produces the **base model** (GPT-3, Llama-3-Base, Qwen2.5-Base). It accounts for **>99%** of total training compute and sets the capability ceiling for downstream chat, reasoning, and coding. SFT and RLHF build on this checkpoint to shape behavior rather than inject new world knowledge.

## 2. Data

With model architectures largely converged across labs, **data quality** is the primary variable determining a base model's ceiling; pre-training data defects cannot be patched during SFT or RLHF.

### 2.1 Raw Data Sources

Production corpora are typically stored as JSONL (one document per line), for example:

```json
{
  "text": "Traditional opera evolved over centuries primarily through oral transmission and apprenticeship...",
  "url": "http://example.com/article/12345",
  "timestamp": "2024-03-15T08:30:00Z",
  "language": "en",
  "industry_type": "literature_arts"
}
```

Here `text` is the only core field—pre-training runs next-token prediction directly on `text` with no human labels or prompt–response pairs. This is **self-supervised** learning: the text itself provides the labels.

Data sources fall into eight main categories (mixture ratios are typically proprietary):

| Category | Representative Datasets | Characteristics |
| --- | --- | --- |
| Web | Common Crawl, RefinedWeb | Massive volume; requires strict cleaning |
| Books | BookCorpus, Gutenberg | Long-form text, high quality |
| Academic | arXiv, S2ORC, PubMed | Domain-specific technical knowledge |
| Code | The Stack, GitHub | Source of programming capability |
| Encyclopedias | Wikipedia, Baidu Baike | Authoritative factual knowledge |
| Parallel Text | ParaCrawl, MultiUN | Multilingual and translation data |
| Social / Q&A | Reddit, StackExchange | Conversational tone and Q&A patterns |
| Mixed Corpora | The Pile, Dolma | Open-source research baselines |

### 2.2 Preprocessing Pipeline

The core pipeline is **Collect → Filter → Dedup → Tokenize**. Raw Common Crawl starts at petabyte scale and shrinks to roughly a tenth after cleaning (tokenization is covered in §3):

```mermaid
flowchart LR
    C("Collect<br/><br/>Ingestion<br/>Diverse sources<br/>Raw ~PB")
    F("Filter<br/><br/>Quality filtering<br/>Rules + model classifiers<br/>Drop ads / low-quality / unsafe")
    D("Dedup<br/><br/>Deduplication<br/>MinHash / SimHash<br/>Doc / paragraph near-dups")
    T("Tokenize<br/><br/>Tokenization<br/>BBPE, etc.<br/>See §3")

    C -->|"~50TB"| F
    F -->|"Filter out ~76%"| D
    D -->|"~5TB high-quality"| T

    classDef step fill:#e8eaf6,stroke:#3f51b5,stroke-width:1.5px,color:#1a237e
    class C,F,D,T step
```

- **Filter**: combines heuristic rules (length, character ratios, repeated n-grams, blocklists) with a small classifier to strip ads, navigation bars, and spam.
- **Dedup**: duplicate text wastes compute and reduces training efficiency. The industry standard is **MinHash + LSH**—MinHash compresses each document into a locality-preserving signature (so near-duplicates share similar signatures), and LSH buckets matching signatures to avoid $O(N^2)$ pairwise comparisons over trillions of tokens. Deduplication runs at three granularities: **document-level** for duplicate pages, **paragraph-level** for navbars and copyright notices, and **n-gram-level** for boilerplate footers.

### 2.3 Prepared Data

After cleaning and deduplication, documents remain variable-length plain text—ranging from tens to tens of thousands of characters—stripped down to the `text` field or stored as raw text streams:

```
prepared/
├── shard_0001.jsonl    Each line: {"text": "..."}
├── shard_0002.jsonl
├── ...
└── shard_9999.jsonl
```

## 3. Data -> Model Input

### 3.1 Expected Input Format

Each step takes fixed-shape `[B, T]` integer tensors:

```
input_ids:      shape = [batch_size, seq_len]    integer token IDs
labels:         shape = [batch_size, seq_len]    see §3.4
attention_mask: shape = [batch_size, seq_len]    see §3.3
position_ids:   shape = [batch_size, seq_len]    [0, 1, ..., seq_len-1]
```

Converting variable-length documents to `[B, T]` takes two steps: **Tokenize** (§3.2) + **Concat & Chunk** (§3.3).

### 3.2 Tokenize: Text -> Token IDs

Granularity trade-offs:

- **char-level**: tiny vocabulary, but sequences grow too long, making long-context compute and memory expensive.
- **word-level**: vocabulary easily exceeds a million tokens; unseen words become **OOV** (out-of-vocabulary, mapped to `<unk>`, losing information).
- **subword (standard)**: a 30K–150K vocabulary keeps frequent words intact and splits rare words into subwords (e.g., `"ChatGPT"` → `Chat` + `G` + `PT`), falling back to bytes to virtually eliminate OOV.

**[Standard Algorithms, Vocab Size, Special Tokens]**

| Algorithm | Representative Models | Core Idea |
| --- | --- | --- |
| **BPE** | GPT family, Llama | Start from characters; iteratively merge the most frequent pair |
| **WordPiece** | BERT | BPE variant using likelihood gain instead of raw frequency |
| **Unigram** | T5, ALBERT | Top-down: prune a large vocab to maximize likelihood |
| **SentencePiece** | Llama 1/2, Baichuan | BPE / Unigram framework supporting raw byte-level fallback |
| **tiktoken (BBPE)** | GPT-3.5/4, Qwen | OpenAI's fast byte-level BPE implementation |

Modern LLMs converge on **Byte-level BPE (BBPE)**: operating on UTF-8 bytes decomposes any Unicode character into at most a few bytes, eliminating OOV completely.

Larger vocabularies pack more information per token (reducing sequence length for both training and inference), at the cost of larger embedding and `lm_head` matrices:

| Model | vocab_size |
| --- | --- |
| GPT-2 | 50,257 |
| Llama 1/2 | 32,000 |
| Llama 3 | 128,256 |
| Qwen2.5 | 151,936 |
| GPT-4 | ~100,000 |
| DeepSeek-V3 | 129,280 |

Special tokens (pre-training typically uses only the first two):

| Token | Purpose |
| --- | --- |
| `<bos>` / `<s>` | Beginning of sequence |
| `<eos>` / `</s>` | End of sequence (also delimits packed documents) |
| `<pad>` | Padding (rarely needed in pre-training due to packing) |
| `<unk>` | Unknown token (unused in BBPE) |

**[Aside: Extending the Tokenizer in SFT]**

SFT adds special tokens for roles and tool calls (such as `<|im_start|>`, `<|im_end|>`, and `<tool_call>`; see the SFT note §2.2) so turn boundaries stay single atomic tokens instead of splitting into subwords and misaligning attention or loss masks. When expanding the vocabulary from $V$ to $V+k$, call `resize_token_embeddings(V+k)` to append new rows initialized to the mean of existing embeddings, then update them under the SFT loss.

**[Tokenization Pipeline]**

Under the hood, `tokenizer.encode("The cat sat.")` runs four steps (modern LLMs typically skip Normalization):

```mermaid
flowchart LR
    R("Raw text<br/>'The cat sat.'")
    N("Normalization<br/><br/>(Optional; often skipped)<br/>Whitespace / Unicode")
    P("Pre-tokenize<br/><br/>Rule-based split<br/>Split digits individually")
    M("Model<br/><br/>BPE / WordPiece /<br/>Unigram")
    PP("Post-process<br/><br/>Add &lt;bos&gt; / &lt;eos&gt;")
    O("Token IDs<br/>[464, 3797, 3332, 13]")

    R --> N --> P --> M --> PP --> O

    classDef io fill:#f5f5f5,stroke:#9e9e9e,stroke-width:1px,color:#424242
    classDef step fill:#e8eaf6,stroke:#3f51b5,stroke-width:1.5px,color:#1a237e

    class R,O io
    class N,P,M,PP step
```

**[Tokenized Output]**

Each document becomes a variable-length integer list:

```
Raw doc:    "I love LLM."   (11 characters)
   │
   ▼ tokenize (Qwen2.5 BBPE)

token IDs:  [40, 2948, 444, 10994, 13]
tokens:     ['I', ' love', ' L', 'LM', '.']
            ↑ 5 tokens, fewer than the 11 characters (common words stay intact;
              uncommon acronyms split into subwords)
```

### 3.3 Batch Chunking and Document Boundaries

**[Concat + Chunk]**

1. Append `<eos>` to each document as a delimiter and concatenate all documents into one continuous stream:

```
[ t₁ ... t₁₂  <eos>  t₁₃ ... t₂₀  <eos>  t₂₁ ... t₃₀  <eos>  ...... ]
  └─── doc_1 ───┘    └─── doc_2 ──┘     └─── doc_3 ──┘
```

2. Slice the stream at fixed `block_size` intervals (e.g., 2048); each slice is a fixed-length `[2048]` sample:

```
Stream: [ ────────── One stream of hundreds of millions of tokens ────────── ]
            │              │              │              │
            ▼              ▼              ▼              ▼
        ┌─ chunk 0 ─┐ ┌─ chunk 1 ─┐ ┌─ chunk 2 ─┐ ┌─ chunk 3 ─┐  ...
        │  2048 tok │ │  2048 tok │ │  2048 tok │ │  2048 tok │
        └───────────┘ └───────────┘ └───────────┘ └───────────┘
```

The pipeline drops any trailing partial block (losing fewer than `block_size` tokens), so pre-training rarely needs `<pad>`. By contrast, SFT examples cannot be naively concatenated across boundaries and typically require padding.

**[Document Boundaries: Cross-Document Attention Contamination]**

A single chunk often contains multiple unrelated documents:

```
chunk_0: [....end of doc_1.... <eos> full doc_2 <eos> start of doc_3....]
```

Standard causal attention only masks future tokens, letting `doc_2` attend to unrelated `doc_1` tokens and introducing mild, persistent cross-document noise. Two options:

- **Option A (Early GPT-2/3)**: no extra mask; rely on `<eos>` as a soft separator with zero pipeline changes.
- **Option B (Modern default: Llama 3 / DeepSeek-V3)**: apply a **document-level attention mask** to block attention across `<eos>`, yielding a per-document **block-diagonal lower-triangular** mask (left: standard causal; right: cross-document entries masked out):

<img src="../assets/04-pretrain/fig-01.png" alt="Standard causal attention mask vs. block-diagonal document-level causal mask" width="60%" />

**Implementation**: materializing a `[T, T]` mask is too expensive (64M entries at $T=8192$). In practice, frameworks pass compact **`cu_seqlens`** (cumulative sequence lengths) to FlashAttention's varlen kernel; NeMo and TransformerEngine support this natively:

```
Boundaries of 3 docs inside a chunk:
   pos 0     4         7              11
    │ doc_1  │  doc_2  │     doc_3    │
    └────────┴─────────┴──────────────┘

cu_seqlens = [0, 4, 7, 11]    ← cumulative lengths, size = num_docs + 1
```

FlashAttention uses `cu_seqlens` to run independent causal attention within each document segment of length $L_i$ without cross-document interaction. Attention complexity drops from $O(T^2)$ to $O(\sum L_i^2)$, eliminating cross-document contamination at near-zero overhead.

### 3.4 Constructing Labels

Pre-training optimizes next-token prediction (using the first $t$ tokens to predict token $t+1$), so the target sequence is simply `input_ids` shifted left by one position:

```
Position:       0    1    2    3    4    5    6    7
input_ids:    [t_0, t_1, t_2, t_3, t_4, t_5, t_6, t_7]   ← actual input to the model
                ↓    ↓    ↓    ↓    ↓    ↓    ↓
                t_1  t_2  t_3  t_4  t_5  t_6  t_7  ?     ← target token at each position
                ↑                                   ↑
              logits at pos 0                   last position has no "next" token
              scored against t_1                → -100, excluded from loss
```

By convention, `DataCollatorForLanguageModeling(mlm=False)` sets `labels = input_ids.clone()` and leaves the **shift-by-1** to the model's forward pass—decoupling data loading from the model—as in Hugging Face's `ForCausalLMLoss`:

```python
# Inside HF Transformers (loss_utils.py)
labels = nn.functional.pad(labels, (0, 1), value=-100)   # append -100 at the end
shift_labels = labels[..., 1:].contiguous()               # shift left by 1 (contiguous required for view)
loss = cross_entropy(logits.view(-1, V),
                     shift_labels.view(-1),
                     ignore_index=-100)
```

**Comparison with SFT** (detailed in the SFT note): the only data/loss difference is masking prompt tokens to `-100`; shifting, cross-entropy, and the optimizer stay identical.

```
Pre-training:
  input_ids: [t_0, t_1, t_2, ..., t_n]
  labels:    [t_0, t_1, t_2, ..., t_n]                       ← loss over the entire sequence

SFT:
  input_ids: [<bos>, p_1, ..., p_k, r_1, ..., r_m, <eos>]
                     └─ prompt ─┘  └─ response ─┘
  labels:    [-100,  -100,  ..., -100, r_1, ..., r_m, <eos>]  ← response-only loss
```

## 4. From Logits to Weight Updates

Building on MiniLlama in [01_01_Transformer.md §4](../01_模型基础/01_01_Transformer.md): given `input_ids`, the model outputs unnormalized vocabulary scores `logits` $\in \mathbb{R}^{B \times T \times V}$.

### 4.1 Logits → Loss → Gradients

At each position $t$, the $V$-dimensional `logits` vector passes through **softmax** to form a probability distribution $p_t$ (entries $\ge 0$, sum $= 1$):

$$
p_t = \text{softmax}(\text{logits}_t), \quad p_{t,i} = \frac{\exp(\text{logits}_{t,i})}{\sum_j \exp(\text{logits}_{t,j})}
$$

```
logits[t]:  [-0.2, 1.8, 0.5, ..., 3.2, ..., -1.0]    shape: [V]
                                       ↑
       │                        suppose this index is ground-truth token "world"
       ▼ softmax
       │
p_t:        [ 0.01, 0.08, 0.02, ..., 0.45, ..., 0.005]   entries >= 0, sum = 1
                                       ↑
                                  p_t["world"] = 0.45
```

The ground-truth label $k_t$ corresponds to a one-hot distribution $q_t$ (1 at index $k_t$). We measure the distance between $q_t$ and $p_t$ with **cross-entropy**. Because only the $k_t$ term in $q_t$ is non-zero, the per-position loss reduces to the negative log-probability of the ground-truth token:

$$
\mathcal{L}_t = H(q_t, p_t) = -\sum_i q_{t,i} \log p_{t,i} = -\log p_t[k_t]
$$

Averaging over the sequence:

$$
\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log p_t[k_t]
$$

```python
loss = F.cross_entropy(logits.view(-1, V), labels.view(-1), ignore_index=-100)
```

Backpropagation applies the chain rule from scalar $\mathcal{L}$ (`lm_head` → final norm → Transformer blocks → embedding) to compute `W.grad` for every parameter; **AdamW** then updates the weights.

### 4.2 Learning Rate Schedule: Warmup + Cosine Decay

The learning rate `lr` controls update step size (too high overshoots the optimum; too low slows convergence). Standard pre-training uses a two-phase schedule:

- **Warmup**: linearly ramp from 0 to `peak_lr` over the first 1%–3% of steps
- **Cosine Decay**: decay along a cosine curve from `peak_lr` down to `end_lr` (typically `peak/10`)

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
   1%–3%  ↑                          end_lr
        peak_lr                      (peak/10)
```

### 4.3 Evaluation: Measuring Training Progress

Training monitoring uses two tiers: **real-time loss / PPL curves** for cheap per-step health checks, and **periodic evaluation** (higher cost) to track actual capability.

**[A. Real-Time Monitoring: Loss + PPL Curves]**

- **Loss curve** (logged live in W&B): a healthy curve starts around 11 at random init and drops exponentially to 3–4 over the first few thousand to tens of thousands of steps. Later in training, it flattens to a 0.01–0.05 drop per 10K steps with ±0.1 per-step batch noise. Stop and investigate immediately on loss spikes, sustained oscillations, or early high-loss plateaus.

Left: healthy curve (smooth decay and convergence); right: erratic curve (severe oscillations).

<p align="center">
  <img src="../assets/04-pretrain/fig-02.png" alt="Healthy training loss curve with smooth exponential decay and convergence" width="46%" />
  &nbsp;
  <img src="../assets/04-pretrain/fig-03.png" alt="Erratic training loss curve with severe oscillations" width="46%" />
</p>

- **PPL (Perplexity)**: intuitively, how many equally likely candidate tokens the model effectively chooses among at each step. The sequence joint probability factors as $P(w_1, \ldots, w_n) = \prod_{i=1}^{n} P(w_i \mid w_{<i})$, where each factor is the ground-truth token probability from §4.1. Defined as the exponential of the loss, PPL equals the reciprocal of the geometric mean of per-token probabilities:

$$
\text{PPL} = \exp(\mathcal{L}) = \frac{1}{\sqrt[n]{P(w_1, w_2, \ldots, w_n)}}
$$

Perfect prediction gives PPL = 1; uniform guessing gives $\approx V$. Representative Loss-to-PPL values:

| Loss | PPL | Interpretation |
| --- | --- | --- |
| 0.0 | 1 | Perfect prediction (impossible in practice) |
| 0.5 | 1.65 | Nearly certain |
| 1.0 | 2.7 | Choosing between ~2–3 candidates |
| 2.0 | 7.4 | Choosing among ~7 candidates |
| 3.0 | 20.1 | Choosing among ~20 candidates |
| 4.0 | 54.6 | Choosing among ~55 candidates |
| 10.0 | 22026 | Near random guessing (vocab of tens of thousands) |

Late in large-scale pre-training, even a 0.5 loss reduction often requires hundreds of billions of additional training tokens.

**[B. Periodic Evaluation: Two Unseen Data Sources]** (SFT / RLHF reuse this same structure with different datasets and benchmarks)

| Source | Data & Cadence | Purpose & Key Requirement |
| --- | --- | --- |
| **(a) In-Distribution Held-Out** | Randomly hold out 0.1%–1% of the training corpus before training; compute loss / PPL every 1K–10K steps | Detects **overfitting** (training loss drops while held-out PPL rises); must match the **training distribution** for direct comparison |
| **(b) Public Benchmarks** | Independent external test sets; evaluate intermediate checkpoints every 10K–100K steps with zero/few-shot prompts | Measures **real capability** and enables **cross-model comparison** (reported in model cards); requires n-gram **decontamination** to remove leaked items |

Common public benchmarks:

| Benchmark | Creator | What It Measures |
| --- | --- | --- |
| **MMLU** | UC Berkeley et al. | General knowledge (57-subject multiple choice) |
| **HellaSwag** | UW / AI2 | Commonsense reasoning (sentence completion) |
| **ARC-c / ARC-e** | AI2 | Science Q&A |
| **GSM8K** | OpenAI | Grade-school math word problems |
| **MATH** | UC Berkeley | High-school competition math |
| **HumanEval** | OpenAI | Code generation (function completion) |
| **MBPP** | Google | Python programming |
| **BBH** | Google et al. | BIG-Bench Hard general reasoning |

## 5. The Resulting Base Model

A pre-trained checkpoint cannot hold conversations; it only **continues text**. Decoding strategies over logits (greedy, top-k, top-p, temperature, beam search) belong to inference and are covered in the Inference Optimization chapter.

| Capability | Behavior |
| --- | --- |
| **Can do: Text completion** | Prompted with `"The capital of France is"`, continues `" Paris. It is one of..."`; given `Q: ... A:`, continues generating Q&A pairs |
| **Can do: In-Context Learning** | Given few-shot examples (`apple => pomme / bread => pain / cat =>`), mimics the pattern and outputs ` chat` with zero gradient updates |
| **Cannot do (left to SFT / RLHF)** | Follow instructions (given `"Translate this sentence"`, may generate more instructions), hold multi-turn user/assistant dialogue, refuse unsafe requests, or emit structured formats reliably without few-shot prompts |

## 6. Runnable Code: Mini Pre-training

A minimal runnable pipeline connecting §1–§5: `wikitext-2` + tiny Qwen2 (~40M params, runs on a single GPU or CPU):

```python
import torch
from itertools import chain
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, Qwen2Config,
    Trainer, TrainingArguments, DataCollatorForLanguageModeling,
)

# 1. Tokenizer (reuse Qwen's to skip training a vocab from scratch)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
tokenizer.pad_token = tokenizer.eos_token
EOS, VOCAB_SIZE = tokenizer.eos_token, len(tokenizer)

# 2. Tiny model (~40M params, randomly initialized from scratch)
config = Qwen2Config(
    hidden_size=128, intermediate_size=512,
    num_hidden_layers=4, num_attention_heads=4,
    num_key_value_heads=2, vocab_size=VOCAB_SIZE,
    max_position_embeddings=512,
)
model = AutoModelForCausalLM.from_config(config)

# 3. Data: load -> tokenize -> concat -> chunk (§3.2 + §3.3)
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

# 4. Collator: labels = input_ids.clone() (§3.4)
collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# 5. Train (warmup + cosine, §4.2)
args = TrainingArguments(
    output_dir="./pt_out",
    learning_rate=1e-3,                  # 10x higher for demo so loss drops within a few hundred steps
    warmup_steps=15, lr_scheduler_type="cosine",
    max_steps=300, per_device_train_batch_size=8,
    logging_steps=20, save_strategy="no", report_to="none",
)
trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=collator)
trainer.train()
```

The full pipeline runs in under 50 lines (the ~40M model is too small for practical use). See the full notebook in [`ipynb`](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/04_mini_pretrain.ipynb) or [Colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/04_mini_pretrain.ipynb) (~2 minutes end to end on a T4).
