---
title: "01-Transformer Architecture: LLaMA Walkthrough"
---

# 01-Transformer Architecture: LLaMA Walkthrough

> **TL;DR**: Traces the path from the original Transformer to **LLaMA**—the industry-standard decoder-only architecture (Pre-Norm RMSNorm, SwiGLU, RoPE)—paired with a minimal from-scratch `MiniLlama` implementation.

- **[Quick Ref — Runnable Code]**: `MiniLlama` | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/01-mini-llama.ipynb) | [Colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/01-mini-llama.ipynb)
- **[Common Interview Coding Prompts]**: FFN | MHA / GQA (Grouped-Query Attention) | Full Transformer / `MiniLlama` from scratch (actually got asked this once 😠)

## Preface

In ML systems interviews, the Transformer is practically a given—almost guaranteed to come up. Sure, an interviewer might occasionally skip it as too basic, but nearly everything else builds on it, and you never know when someone will ask you to code one from scratch on the spot.

So my self-study notes start here. What follows is the walkthrough I pieced together back when I was still mostly a beginner, written up the way it finally clicked for me. Corrections and feedback are always welcome.

## 1. Core Concepts

Start with the building blocks:

- **Core mechanisms**: Self-Attention, Multi-Head Attention (MHA)
- **Supporting components**: Token (Word) Embedding, Positional Encoding, Add (Residual Connection), Norm (LayerNorm / BatchNorm), Feed-Forward Network (FFN), Softmax

<img src="../assets/01-transformer/fig-01.png" alt="Original Transformer encoder-decoder architecture diagram" width="35%" />

### 1.1 Token Embedding & Positional Encoding

**What is an Embedding?**

A text embedding maps discrete tokens into fixed-dimensional vectors (e.g., 512 dimensions). By placing semantically related words near each other in vector space, the model captures relationships such as:

`queen = king - man + woman`

The embedding matrix is initialized randomly and learned during training. Given a 4-token input sequence $(x^1, x^2, x^3, x^4)$, the embedding layer maps it to a matrix of shape `[4, 512]`, denoted $(a^1, a^2, a^3, a^4)$.

<img src="../assets/01-transformer/fig-02.png" alt="Input tokens x1..x4 mapped to embeddings a1..a4 and projected to Q, K, V" width="40%" />

You can initialize embeddings from pre-trained models like Word2Vec or GloVe, or learn them end-to-end from scratch. In a Transformer, the embedding layer outputs a tensor of shape `[batch_size, seq_len, embedding_dim]`.

**Positional Encoding (PE)**

Word order matters—shuffling a sentence changes its meaning. Before passing tokens into attention, we inject explicit position information via **Positional Encoding**.

The original Transformer paper uses deterministic sine and cosine functions across dimensions:

<img src="../assets/01-transformer/fig-03.png" alt="Sinusoidal positional encoding formulas for even and odd dimensions" width="30%" />

Each input representation is the elementwise sum of its **Word Embedding** and **Positional Encoding**:

`input_vector = Word Embedding + Positional Encoding`

### 1.2 Self-Attention

Traditional sequence models like RNNs process tokens sequentially. That data dependency blocks parallelization across sequence positions and limits hardware utilization.

**Self-Attention removes this sequential bottleneck**:

- **All-to-all interaction**: computes pairwise interactions across all tokens simultaneously instead of step-by-step.
- **GEMM-friendly**: expresses attention as batched matrix multiplications that map well onto GPUs and distributed hardware.

Here is the forward pass step-by-step.

**Step 1: Query, Key, and Value (Q, K, V)**

Think of QKV like a key-value store or database lookup:

- **Query ($Q$)**: what the current token is looking for.
- **Key ($K$) and Value ($V$)**: the index and payload representing every token in the sequence.

Where do $Q, K, V$ come from? Three learned projection matrices ($W_Q, W_K, W_V$), typically using Xavier or normal initialization:

$$
\begin{aligned}
q^i &= W_Q a^i \\
k^i &= W_K a^i \\
v^i &= W_V a^i
\end{aligned}
$$

**Step 2: $Q$–$K$ Similarity and Scaling**

Take the first output token $b_1$ as an example:

- $b_1$ aggregates context from $a_1$ and its interactions with $a_2, a_3, a_4$.
- Compute attention scores by taking dot products between $q_1$ and $k_1, k_2, k_3, k_4$.
- Divide by $\sqrt{d}$ (where $d$ is the key/embedding dimension) to keep dot-product magnitudes bounded and prevent softmax saturation.

<img src="../assets/01-transformer/fig-04.png" alt="Scaled dot-product attention scores between query q1 and keys k1..k4" width="40%" />

Next, apply Softmax across the scores so the attention weights sum to 1:

<img src="../assets/01-transformer/fig-05.png" alt="Applying softmax to attention scores to obtain normalized weights" width="40%" />

**Step 3: Weighted Sum over $V$**

Each $v_i$ corresponds to $k_i$ and holds that token's feature vector. The output $b_1$ is the weighted sum of all $v_i$ using the normalized attention weights:

<img src="../assets/01-transformer/fig-06.png" alt="Computing output b1 as the attention-weighted sum of value vectors" width="40%" />

**Step 4: Batched Matrix Form**

Computing all tokens at once turns these vector operations into matrix multiplications. Let:

- Input (post-embedding): $I$
- Output: $O$
- Pre- and post-softmax attention matrices: $A, \hat{A}$

The diagram below shows how the matrices line up:

<img src="../assets/01-transformer/fig-07.png" alt="Matrix formulation of attention output O from V and attention weights A-hat" width="50%" />

**Resulting formulation (pure GEMMs—fast on GPUs)**:

$$
\begin{aligned}
A &= \frac{QK^T}{\sqrt{d}} \\
\hat{A} &= \text{Softmax}(A) \\
O &= \hat{A}V
\end{aligned}
$$

*(Note: the YouTube lecture I followed used column-vector convention—$K^T Q$ and $V \hat{A}$—so I manually swapped the factor order below to match standard row-vector notation $QK^T$ and $\hat{A}V$.)*

<img src="../assets/01-transformer/fig-08.png" alt="Matrix multiplication forms A = Q K^T and O = A-hat V" width="40%" />

### 1.3 Multi-Head Attention (MHA)

Multi-Head Attention splits the embedding dimension across $H$ independent heads so each head attends to a different representation subspace.

- Number of attention heads: $H$
- Model embedding dimension: $d_{\text{model}}$
- Per-head QKV dimension: $d_k = d_{\text{model}} / H$

To produce $b_i$, each head $h$ computes $b_{i,h}$ in parallel; we then concatenate and project their outputs.

<img src="../assets/01-transformer/fig-09.png" alt="Two-head self-attention splitting Q, K, V and combining head outputs via W^O" width="40%" />

**Step 1: Parallel Per-Head Attention**

All $H$ heads run in parallel using the exact same attention formula, just over a smaller per-head width:

- Per-head output $b_{i,h}$ has shape `[d_k]`, where $d_k = d_{\text{model}} / H$.
- Single-head attention output $b_i$ has shape `[d_model]`.

**Step 2: Concatenation and Output Projection**

First, concatenate all $H$ head outputs along the hidden dimension: $H \times [d_k] \rightarrow [d_{\text{model}}]$, restoring the original width.

<img src="../assets/01-transformer/fig-10.png" alt="Concatenating per-head outputs back to d_model" width="30%" />

Because each head operates in isolation, concatenation alone does not mix information across heads. We apply a learned linear projection $W^O \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$ to mix their outputs:

<img src="../assets/01-transformer/fig-11.png" alt="Applying output projection W^O to concatenated multi-head outputs" width="30%" />

### 1.4 Layer Normalization (LayerNorm)

BatchNorm vs. LayerNorm is another classic interview question.

**Core idea of normalization**:

- Rescale activations to zero mean and unit variance (ignoring the learnable scale $\gamma$, shift $\beta$, and $\epsilon$ for simplicity).
- Here is the standard normalization formula from the PyTorch docs:

<img src="../assets/01-transformer/fig-12.png" alt="PyTorch normalization formula: y = (x - E[x]) / sqrt(Var[x] + eps) * gamma + beta" width="30%" />

Consider a tensor of shape $(N, C, H, W)$ (or more generally $(N, C, \dots)$):

- $N$: sample / sequence position axis
- $C$: channel / embedding feature dimension

**LayerNorm**:

- Normalizes **per $N$** (across all features of a single sample/token).
- Normalizes all elements in slice $N = 1$ together, then $N = 2$, and so on.
- For text, this normalizes across every feature of **one token** independently.

<img src="../assets/01-transformer/fig-13.png" alt="3D tensor slice illustrating LayerNorm across C, H, W per sample N" width="20%" />

**BatchNorm**:

- Normalizes **per $C$** (across all samples/tokens in the batch for one feature channel).
- Normalizes all elements in channel $C = 1$ across the batch together, then $C = 2$, and so on.

For variable-length sequences in NLP, normalizing each token across its own embedding features (**LayerNorm**) avoids cross-sequence coupling and padding artifacts, making it far better suited than BatchNorm.

## 2. Transformer Architecture

<img src="../assets/01-transformer/fig-14.png" alt="Full Transformer architecture with Encoder on the left and Decoder on the right" width="35%" />

### 2.1 Input

Each input token is mapped to a vector via **Word Embedding**, then summed with its **Positional Encoding** to inject token order.

### 2.2 Encoder

The Encoder stacks $N$ identical Encoder blocks.

<img src="../assets/01-transformer/fig-15.png" alt="Single Transformer Encoder block" width="20%" />

**[Add & Norm]**

Pairs LayerNorm with a **Residual Connection** (popularized by ResNet to mitigate vanishing gradients in deep networks):

<img src="../assets/01-transformer/fig-16.png" alt="Post-Norm residual equations: LayerNorm(X + Sublayer(X))" width="30%" />

**[Feed-Forward Network (FFN)]**

A two-layer MLP applied independently to each token position. It expands the hidden dimension (typically by `4×`), applies ReLU, and projects back down to $d_{\text{model}}$ with no final activation:

<img src="../assets/01-transformer/fig-17.png" alt="Feed-Forward Network formula with ReLU activation" width="30%" />

Why do we need the FFN? Attention aggregates information across tokens via weighted sums of values; the FFN adds per-token nonlinear transformations, strengthens local feature representation, and expands model capacity.

**[Full Encoder Stack]**

Each Encoder block takes an input matrix of shape `[seq_len, d_model]`. Stacking $N$ blocks produces the final **encoded representation $C$**, which every Decoder block attends to.

<img src="../assets/01-transformer/fig-18.png" alt="Stacked Encoder producing encoded representation C consumed by the Decoder stack" width="40%" />

### 2.3 Decoder

The Decoder also stacks $N$ blocks, each conditioning on the **Encoder's final encoded representation $C$**.

<img src="../assets/01-transformer/fig-19.png" alt="Single Transformer Decoder block with masked self-attention and cross-attention" width="20%" />

**[First MHA — Masked Self-Attention]**

Generation is causal: when predicting token $t$, the model must not see future tokens (positions $> t$). The first MHA enforces this with a **lower-triangular causal mask** that blocks attention to future positions.

<img src="../assets/01-transformer/fig-20.png" alt="Input matrix X alongside lower-triangular causal mask matrix" width="38%" />

**Where does the mask go?** $QK^T$ → Mask → Softmax → $\times V$:

- Compute $QK^T$:

<img src="../assets/01-transformer/fig-21.png" alt="Matrix multiplication Q times K^T producing raw attention scores" width="38%" />

- Apply the causal mask (set future entries to $-\infty$ before Softmax so their weights become 0):

<img src="../assets/01-transformer/fig-22.png" alt="Applying additive causal mask (setting future entries to -infinity) to QK^T" width="45%" />

- Apply Softmax.
- Multiply by $V$:

<img src="../assets/01-transformer/fig-23.png" alt="Multiplying masked attention weights by value matrix V to produce Z" width="35%" />

**[Second MHA — Cross-Attention]**

In the second MHA, **$K$ and $V$ come from the Encoder output $C$**, while **$Q$ comes from the previous Decoder sublayer**. No causal mask is needed here.

Why? Every target position in the Decoder should be able to attend to the entire source sequence from the Encoder. Context from the first MHA isn't lost either—the `Add & Norm` residual connection carries it forward.

### 2.4 Linear + Softmax + Output

The Decoder's final job is **next-token prediction**: picking the most probable token from the vocabulary.

The last Decoder block outputs hidden states of shape `[L, d_model]`. Two final steps turn this into token probabilities:

1. Project from $d_{\text{model}}$ to vocabulary size $V$ via a Linear layer.
2. Apply Softmax to obtain a probability distribution over the vocabulary.

**[Linear Projection]**

Suppose:

- **Vocabulary size**: $V = 30{,}000$
- **Hidden dimension**: $d_{\text{model}} = 512$

A fully connected projection (`lm_head`) maps the final hidden state $O$ into vocabulary logits $Z$:

<img src="../assets/01-transformer/fig-24.png" alt="Linear projection Z = O W^T + b" width="20%" />

- $O \in \mathbb{R}^{L \times d_{\text{model}}}$
- $W \in \mathbb{R}^{V \times d_{\text{model}}}$
- $b \in \mathbb{R}^{V}$
- $Z \in \mathbb{R}^{L \times V}$

**[Softmax]**

The linear layer outputs unnormalized logits $Z$. Applying Softmax row-wise produces next-token probabilities. During generation, the Decoder selects the next token iteratively until it emits `<EOS>`.

<img src="../assets/01-transformer/fig-25.png" alt="Row-wise softmax over vocabulary logits predicting tokens 1 through 5" width="35%" />

## 3. Key Architectural Extensions

### 3.1 Training vs. Inference

**[Training]**

- Input sequence: `["I", "like", "apples"]`
- Target sequence (shifted by 1): `["like", "apples", "<END>"]`

During training, the full ground-truth sequence is known upfront. All positions run **in parallel** in a single forward pass, with the **causal mask** preventing each position from peeking at future tokens.

**[Inference]**

At inference time, future tokens do not exist yet, so the model must generate **one token at a time**:

- Input `"I"` → predict `"like"`
- Input `"I like"` → predict `"apples"`
- Input `"I like apples"` → predict `<END>`

This **autoregressive** loop is inherently sequential and slow. The primary lossless speedup is **KV caching**—reusing previously computed keys and values across decode steps—which is universal in production LLMs like GPT-4 and LLaMA.

### 3.2 Encoder-Only, Encoder-Decoder, and Decoder-Only

Three architectural families dominate Transformer models:

- **Encoder-Only** (e.g., BERT): strong at representation and understanding tasks, weak at open-ended generation.
- **Encoder-Decoder** (e.g., T5, BART): well suited for sequence-to-sequence tasks like translation.
- **Decoder-Only** (e.g., GPT, LLaMA): the dominant architecture for modern LLMs.

**Why did modern LLMs converge on Decoder-Only?**

- **Low-rank attention bottleneck in bidirectional encoders**: in an Encoder, every token attends to the full sequence over shared Keys/Values, which can push attention matrices toward lower rank and reduce representation diversity.
- **Stronger zero-shot generalization**: a Decoder-Only model predicts continuations directly from the prompt without requiring separate encoder-decoder task formatting, making it a natural fit for zero-shot and few-shot prompting.
- **KV Cache efficiency**: because each token depends only on prior tokens, Decoder-Only models reuse the KV Cache across decode steps and multi-turn conversations, which Encoder-Decoder architectures cannot easily match.

### 3.3 LLaMA

LLaMA is the canonical open-weight **Decoder-Only** LLM architecture. It keeps the core Transformer design with four key changes for training stability, compute efficiency, and long-context modeling:

- **RMSNorm (Pre-Norm)**: replaces LayerNorm with RMSNorm (dropping mean-centering to cut overhead) and moves normalization **before** each sublayer (`Norm -> Sublayer -> Add`) instead of Post-Norm (`Add -> Norm`).
- **SwiGLU**: replaces ReLU in the FFN with SwiGLU for smoother gradients and better convergence.
- **RoPE (Rotary Position Embedding)**: injects relative position directly inside MHA (rotating $Q$ and $K$) rather than adding static positional encodings at the input.
- **Final output norm**: applies a final `RMSNorm` right before the vocabulary projection (`RMSNorm -> lm_head`).

**[Pre-Norm RMSNorm]**

Moving from Post-Norm to **Pre-Norm** stabilizes gradients in deep Transformers. Replacing LayerNorm with **RMSNorm** (Root Mean Square Layer Normalization) removes mean subtraction; in the original RMSNorm paper's benchmarks, this cut running time by roughly 7%–64% across models.

<img src="../assets/01-transformer/fig-26.png" alt="RMSNorm formula" width="50%" />

**[SwiGLU Activation]**

LLaMA replaces ReLU with **SwiGLU** (a gated variant built on Swish / SiLU). Compared to ReLU, SwiGLU has smoother gradients, improving training stability and model quality.

<img src="https://pic4.zhimg.com/v2-0d644ecd419bbdfdae9be5a8c076b9f7_1440w.jpg" alt="SwiGLU and Swish activation curve" width="40%" referrerpolicy="no-referrer" />

**[Rotary Position Embedding (RoPE)]**

RoPE's core idea: **encode relative position via absolute rotation angles**.

It keeps the implementation simplicity of absolute positions while making dot products $q_m^T k_n$ depend only on the relative offset $(m - n)$, generalizing far better to long contexts. Unlike the original Transformer (which adds PE to token embeddings at the input), RoPE **rotates $Q$ and $K$ directly inside MHA**:

<img src="https://pic1.zhimg.com/v2-befa6058db4177c657538775446ebfc8_1440w.jpg" alt="Rotary Position Embedding (RoPE) rotation diagram" width="50%" referrerpolicy="no-referrer" />

## 4. Coding a Minimal Transformer (MiniLlama)

With the architecture clear, let's code a Transformer from scratch.

To keep it concise enough for an interview, we implement a **minimal LLaMA** (Decoder-Only, so we don't need an Encoder). Special thanks to my friend at Hugging Face for pointers on keeping this clean!

Each LLaMA Decoder Block follows `Input → RMSNorm → Attention → (+ Residual) → RMSNorm → MLP → (+ Residual)`, stacked $N$ layers deep:

<img src="../assets/01-transformer/fig-29.png" alt="Pre-normalization LLaMA Decoder block with RMSNorm, Attention, and MLP" width="20%" />

Rather than hand-coding every utility from scratch, we import two small building blocks:

- RoPE: `rotary_embedding_torch.RotaryEmbedding`
- RMSNorm: `x_transformers.RMSNorm`

### 4.1 Multi-Head Attention (MHA)

Implementing MHA from scratch is a frequent interview prompt.

The only difference between standard MHA and LLaMA's MHA here is RoPE:

- **Standard MHA**: positional encoding is added once at the model input.
- **LLaMA MHA**: RoPE is applied to $Q$ and $K$ inside MHA.

To turn this into plain MHA, just delete the 3 RoPE lines.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from rotary_embedding_torch import RotaryEmbedding  # because I don't want to hand-code RoPE

class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads  # per-head dimension

        # Q, K, V, and output linear projections
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.rope = RotaryEmbedding(dim=self.head_dim)  # LLaMA RoPE

    def forward(self, x, mask=None):
        B, T, _ = x.shape  # batch_size, seq_len, hidden_size

        # Project inputs to Q, K, V
        q = self.q_proj(x)  # [B, T, hidden_size]
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Split into attention heads
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B, num_heads, T, head_dim]
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B, num_heads, T, head_dim]
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B, num_heads, T, head_dim]

        # Apply RoPE (LLaMA)
        q = self.rope.rotate_queries_or_keys(q)
        k = self.rope.rotate_queries_or_keys(k)

        # Scaled dot-product attention (batched matmul on last two dims)
        attn_scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # [B, num_heads, T, T]

        # Apply optional attention / causal mask
        if mask is not None:
          mask = mask.unsqueeze(1)      # [B, T, T] -> [B, 1, T, T], broadcasts across num_heads
          attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        # Softmax weights and weighted sum of V
        attn_weights = F.softmax(attn_scores, dim=-1)  # [B, num_heads, T, T]
        attn_output = attn_weights @ v                  # [B, num_heads, T, head_dim]

        # Merge heads: transpose -> contiguous (required before .view()) -> [B, T, hidden_size]
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, -1)

        return self.out_proj(attn_output)

```

### 4.2 Feed-Forward Network (MLP)

A standard Transformer FFN uses two linear layers (`dim -> 4 * dim -> dim`) with ReLU. LLaMA replaces ReLU with **SwiGLU**, built on **SiLU** plus a multiplicative gate:

**SiLU (Sigmoid Linear Unit)**

<img src="../assets/01-transformer/fig-27.png" alt="SiLU formula: x * sigmoid(x)" width="20%" />

**SwiGLU (Swish-Gated Linear Unit)**

SwiGLU is a Gated Linear Unit (GLU) variant pairing SiLU with a parallel gating branch:

<img src="../assets/01-transformer/fig-28.png" alt="SwiGLU formula" width="30%" />

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

"""
class SimpleMLP(nn.Module):
    def __init__(self, dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or 4 * dim

        self.fc1 = nn.Linear(dim, hidden_dim, bias=False)  # hidden layer
        self.fc2 = nn.Linear(hidden_dim, dim, bias=False)  # output layer

    def forward(self, x):
        x = F.relu(self.fc1(x))  # ReLU
        x = self.fc2(x)          # output
        return x
"""


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or 4 * dim

        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)  # gate branch
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)    # up projection
        self.out_proj = nn.Linear(hidden_dim, dim, bias=False)   # down projection

    def forward(self, x):
        x1 = F.silu(self.gate_proj(x))  # gate
        x2 = self.up_proj(x)            # up
        x = x1 * x2                     # SwiGLU
        return self.out_proj(x)

```

### 4.3 Decoder Block

Key difference vs. the original Transformer Decoder block:

- **Original Transformer (Post-Norm)**: `Add -> Norm`
- **LLaMA (Pre-Norm)**: `Norm -> Sublayer -> Add`

```python
class DecoderBlock(nn.Module):
    # Pre-Norm: RMSNorm -> Attention -> Residual -> RMSNorm -> MLP -> Residual
    def __init__(self, dim=512, num_heads=8):
        super().__init__()
        self.attn = MultiHeadAttention(dim, num_heads)
        self.ffn = MLP(dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x, mask=None):
        x = x + self.attn(self.norm1(x), mask)
        x = x + self.ffn(self.norm2(x))
        return x

```

### 4.4 Full MiniLlama Model

Because each Pre-Norm block ends with an unnormalized residual addition, LLaMA applies a final `RMSNorm` right before projecting to vocabulary logits (`RMSNorm -> final_proj`).

```python
class MiniLlama(nn.Module):
    def __init__(self, vocab_size=32000, dim=512, depth=8, num_heads=8):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([DecoderBlock(dim, num_heads) for _ in range(depth)])
        self.norm = RMSNorm(dim)
        self.final_proj = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, x, mask=None):
        # embedding -> decoder blocks -> final norm -> vocab projection
        x = self.embed(x)
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x)  # final RMSNorm before lm_head
        return self.final_proj(x)

```

### **Testing the Implementation**

I included a quick test function so you can verify `MiniLlama`'s output shapes—download the [`ipynb` notebook](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/01-mini-llama.ipynb) or run it directly on [Colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/01-mini-llama.ipynb).

That's it for this note—see you in the next one 👋
