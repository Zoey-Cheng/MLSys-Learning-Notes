---
title: "05-Diffusion (Part 2): From Latent Diffusion to DiT & FLUX"
---

# 05-Diffusion (Part 2): From Latent Diffusion to DiT & FLUX

> **TL;DR**: Fill in the diffusion noise-prediction backbone and trace two generations of text-to-image models: the **U-Net era** (LDM / SD1.x / SDXL = U-Net + latent space + cross-attention + CFG) → the **Transformer era** (DiT → MMDiT, where SD3 / FLUX also switch the training target from $\epsilon$ to $v$).

- **[Quick Ref — From-scratch code]**: MiniSD (§2.5) + MiniFLUX (§4.2) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/10_mini_sd_flux.ipynb) | [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/10_mini_sd_flux.ipynb)
  - MiniSD = `BasicDDIM` + three framework diffs (U-Net called directly, internals omitted); MiniFLUX = $v$-prediction + from-scratch DiT / MMDiT blocks
- **[Interview focus]**: Evolution of text conditioning (cross-attention → concatenation), DiT & MMDiT architectures, Flow Matching straight-line paths
- **Prerequisites**: DDPM / DDIM ([04-Diffusion (Part 1)](01_04_Diffusion基础.md)) | Transformer / LLaMA ([01-Transformer](01_01_Transformer.md)) | ViT / LLaVA ([03-VLM](01_03_VLM.md))

## Overview

A diffusion implementation splits into two layers. Part 1 ([04-Diffusion (Part 1)](01_04_Diffusion基础.md)) built only the minimal framework core (**BasicDDIM**), treating the noise network $\epsilon_\theta$ as a black box. This note evolves both layers together across two generations of models:

- **U-Net era (SD1.x / SDXL)**: §1 U-Net backbone + §2 three LDM framework additions (latent space + cross-attention + CFG)
- **Transformer era (SD3 / FLUX)**: §3 DiT → MMDiT backbone + §4 Flow Matching objective ($\epsilon \to v$)

Regardless of backbone, the network keeps the same three-input signature $\epsilon_\theta(z_t, t, c)$: noisy image $z_t$ (a spatial tensor in U-Net, or conv-patchified tokens in a Transformer), scalar timestep $t$, and text condition $c$ (introduced in §2.2).

**Notation**: $x$ is a pixel-space image; $z = \text{VAE.encode}(x)$ is a VAE latent (§2.1); subscripts denote timestep ($z_0$ is clean, max $t$ is pure noise).

## 1. Foundational Backbone: U-Net

SD1.x and SDXL adopt **U-Net** (Ronneberger et al., 2015), originally a biomedical image segmentation architecture, as the noise-prediction network $\epsilon_\theta$.

> If you only care about the FLUX / SD3 lineage, you can skip the SD U-Net internals in §1.2–§1.3.

### 1.1 Original U-Net

The original U-Net is a pure-CNN, U-shaped symmetric encoder–decoder with same-level skip connections. It has **no attention, no normalization layers (BN/GN), and no conditioning**:

<img src="../assets/10-diffusion-2/fig-01.png" alt="Original U-Net symmetric encoder-decoder architecture" style="width: 621px; max-width: 100%;" />

- **Two ops per level**: two `Conv 3×3 + ReLU` layers (valid padding shrinks spatial size by `2` per conv: `572→570→568`); the encoder downsamples with `Max Pool 2×2` (`÷2`), and the decoder upsamples with `Up-Conv 2×2` (`×2`).
- **Skip connections (copy & crop)**: center-crop level-$i$ encoder feature maps and concatenate them channel-wise with decoder level $i$, routing high-resolution details past the bottleneck to fuse with global semantics. Valid padding makes encoder maps larger than decoder maps (`568×568` vs. `392×392`), requiring cropping; SD switches to same padding for direct concatenation.
- **Channel schedule**: channels double per encoder stage (`64→128→256→512→1024`) and halve per decoder stage, trading spatial resolution for semantic depth.

<img src="../assets/10-diffusion-2/fig-02.png" alt="Max Pool 2×2 downsampling and Up-Conv 2×2 upsampling in U-Net" style="width: 626px; max-width: 100%;" />

### 1.2 Adapting U-Net for Stable Diffusion

Stable Diffusion keeps the U-shaped encoder–decoder and skip skeleton intact, upgrading only the per-level block from two plain convolutions to a CNN/Transformer hybrid (**ResNet + Transformer + dual conditioning**).

<img src="../assets/10-diffusion-2/fig-03.png" alt="Modifications from original U-Net to Stable Diffusion U-Net" style="width: 920px; max-width: 100%;" />

### 1.3 SD U-Net Architecture in Detail

The network retains its three-input, one-output signature. The three inputs follow separate injection paths so every level integrates both noise scale ($t$) and text semantics ($c$):

<img src="../assets/10-diffusion-2/fig-04.png" alt="SD U-Net function signature with three inputs (z_t, t, c) and one output" style="width: 318px; max-width: 100%;" />

- **Main data stream $z_t$**: image features running through the entire network
- **Timestep $t$**: injected into every **ResNet Block**
- **Text $c$**: injected into every **Transformer Block**

<img src="../assets/10-diffusion-2/fig-05.png" alt="SD U-Net internal block structure and conditioning injection points" style="width: 742px; max-width: 100%;" />

**[① ResNet Block: Injecting Timestep $t$]**

<img src="../assets/10-diffusion-2/fig-06.png" alt="SD ResNet block timestep injection: shared MLP vs. per-block projection" style="width: 713px; max-width: 100%;" />

Scalar $t$ (shape `[B]`) is injected into the first conv output `[C, H, W]` in four steps:

1. **Sinusoidal positional encoding**: scalar $t \to$ `[320]`
2. **Network-wide shared MLP**: `Linear → SiLU → Linear` $\to$ `[1280]` (widths mirror backbone channels, not a hard constraint)
3. **Per-block linear projection**: `[1280] → [C]`, matching the block's channel count
4. **Broadcast addition**: reshape to `[C, 1, 1]` and add to `[C, H, W]`

Because noise level is a global property, every spatial position in a given channel receives the same scalar offset. The shared PE + MLP extracts a general time representation, while each block's own projection adapts denoising granularity (coarse structure at large $t$, fine texture at small $t$).

**[② Transformer Block (Spatial Transformer): Self-Attention + Cross-Attention]**

To run attention on 2D feature maps, SD uses a "flatten → attention → unflatten" pattern (the same idea as DiT's patchify in §3.1). It flattens `[C, H, W]` to `[H·W, C]` (e.g., `32×32 → 1024` tokens), applies attention, and reshapes back to `[C, H, W]` to rejoin the CNN.

<img src="../assets/10-diffusion-2/fig-07.png" alt="Spatial Transformer flatten, attention, and reshape workflow" style="width: 655px; max-width: 100%;" />

The two internal attention layers differ only in **where Q, K, and V come from**:

- **Self-Attention**: Q, K, and V all come from image tokens
- **Cross-Attention**: Q comes from image tokens; **K and V come from CLIP text condition $c$** (`[77, 768]`)

<img src="../assets/10-diffusion-2/fig-08.png" alt="Self-Attention vs. Cross-Attention Q/K/V sources in SD U-Net" style="width: 725px; max-width: 100%;" />

**[SD 1.5 Per-Level Configuration]**

| Level   | Spatial Resolution | Channels | Down Block         | Up Block           | Has Transformer?            |
| ------- | ------------------ | -------- | ------------------ | ------------------ | --------------------------- |
| Level 1 | 64×64              | 320      | ResNet×2 + Trans×2 | ResNet×3 + Trans×3 | ✓                           |
| Level 2 | 32×32              | 640      | ResNet×2 + Trans×2 | ResNet×3 + Trans×3 | ✓                           |
| Level 3 | 16×16              | 1280     | ResNet×2 + Trans×2 | ResNet×3 + Trans×3 | ✓                           |
| Level 4 | 8×8                | 1280     | ResNet×2           | ResNet×3           | ✗                           |
| Mid     | 8×8                | 1280     | —                  | —                  | ✓ (ResNet + Trans + ResNet) |

- **Up Blocks have one more ResNet than Down Blocks (3 vs. 2)**: needed to fuse the doubled channels after skip concatenation.
- **Level 4 has no Transformer**: text cross-attention is omitted at the lowest `8×8` resolution.

### 1.4 Limitations

Starting in 2023, standard Transformers (DiT, §3.1) replaced U-Net for three reasons:

- **Weak CNN inductive-bias returns on latents**: locality and translation equivariance target raw pixels, whereas latents are already compressed representations.
- **Irregular structure**: per-level ResNet/Transformer counts and cross-attention placement are heuristic, lacking clean Transformer-style scaling laws.
- **Poor scalability**: scaling a multi-resolution pyramid is costly (SDXL at ~2.6B already hits the practical ceiling), unlike stacking uniform Transformer blocks.

## 2. Latent Diffusion / Stable Diffusion

> Canonical U-Net-era lineage; the open-source release of Latent Diffusion (Rombach et al., Dec 2021) is **Stable Diffusion**.

Running $T$-step diffusion directly on `512×512×3` pixels is too expensive. Building on `BasicDDIM` ([01_04](01_04_Diffusion基础.md)) + U-Net, production text-to-image requires three additions:

| Missing Piece      | Addition                        | Core Role                                             |
| ------------------ | ------------------------------- | ----------------------------------------------------- |
| **Compute**        | §2.1 Move into VAE latent space | Shrinks dimensionality to ~1/48 for consumer GPUs     |
| **Text**           | §2.2 Text conditioning          | CLIP encodes prompt → injected via cross-attention    |
| **Adherence**      | §2.3 CFG                        | Extrapolates the cond–uncond difference to boost adherence |

### 2.1 Moving into VAE Latent Space

Reuses the VAE from Part 1 §2.3, but **only as a pixel ↔ latent codec; diffusion handles generation**:

<img src="../assets/10-diffusion-2/fig-09.png" alt="Latent Diffusion pipeline with frozen VAE encoder and decoder" style="width: 703px; max-width: 100%;" />

- **~1/48 dimensionality reduction**: moving from `512×512×3` pixels to `64×64×4` latents cuts compute sharply, enabling SD on consumer GPUs.
- **Separation of concerns**: the frozen pre-trained VAE handles high-frequency pixel reconstruction; diffusion models only the latent distribution.
- **Upgraded VAE**: a modified loss preserves sharp high-frequency textures; the encoder uses `ResNet + 3× stride-2 Conv + bottleneck attention`.

> Same "compute in a low-dimensional space" principle: LDM compresses spatial dimensions, while LoRA compresses weight updates via low-rank `nn.Linear` products $A\cdot B$.

### 2.2 Text Conditioning: Cross-Attention

**[Two-Step Wiring]**

- **Text → $c$**: pass the prompt through a **CLIP text encoder** to get `[T, 768]` embeddings. Because CLIP is pre-trained via vision-language contrastive learning ([01_03](01_03_VLM.md) §1.3), text embeddings already align with visual semantics, so diffusion avoids learning grounding from scratch. SD1.x uses CLIP ViT-L/14, SD2.x switches to OpenCLIP, and SDXL concatenates two encoders.
- **$c$ → network**: injected via U-Net cross-attention (§1.3 ②; Q from image latents, K/V from $c$). The signature becomes $\epsilon_\theta(z_t, t, c)$ with unchanged training and sampling loops.

**[Why Cross-Attention]**

Cross-attention is the original 2017 Transformer encoder–decoder attention layer (absent in decoder-only LLMs). Mainstream VLMs and SD fuse vision and text differently:

|                   | Mainstream VLM ([01_03](01_03_VLM.md) LLaVA Paradigm C) | SD (LDM)                                                 |
| ----------------- | ------------------------------------------------------- | -------------------------------------------------------- |
| Backbone          | Decoder-only LLM (token sequence)                       | SD U-Net (2D spatial latent; image is the main stream)   |
| Cross-modal fusion | Vision → MLP → **concatenated into text sequence** (self-attn) | Explicit **cross-attention layers** inside U-Net   |
| Rationale         | Lossless, stable, data-efficient sequence concatenation | 2D feature maps have no token sequence to concatenate into |

Early VLMs (Flamingo, Qwen-VL v1; see [03-VLM](01_03_VLM.md) §1.4 Paradigm A) tried cross-attention and later dropped it. **SD1.x and SDXL stick to cross-attention only because U-Net's 2D feature maps cannot use sequence concatenation**—once §3 switches the backbone to a Transformer, sequence concatenation becomes viable again.

### 2.3 Classifier-Free Guidance (CFG)

Conditioning on $c$ alone often produces weak prompt adherence. CFG (Ho & Salimans, 2021) runs both conditional $\epsilon(c)$ and unconditional $\epsilon(\varnothing)$ predictions at every step, then extrapolates along their difference (the text direction) by scale $w$:

$$
d = \epsilon_\theta(x_t,t,c) - \epsilon_\theta(x_t,t,\varnothing)
$$

$$
\tilde\epsilon = \epsilon_\theta(x_t,t,\varnothing) + w\cdot d
$$

Setting $w=1$ recovers standard conditional prediction; $w>1$ extrapolates past it (SD defaults to `w ≈ 7.5`; overly high values cause oversaturation and lower diversity).

- **Training**: drop $c \to \varnothing$ with ~10% probability so one network learns both modes.
- **Sampling & cost**: two forward passes per step → **2× inference cost**.
- **Negative prompt**: same formula with $\varnothing$ replaced by $c_{\text{neg}}$ (e.g., `"blurry, low quality, extra fingers"`), steering $d$ away from $c_{\text{neg}}$ and toward $c$.

### 2.4 Overall Architecture

Combining the U-Net (§1) with the three additions (§2.1–§2.3) yields SD1.x, where **only the U-Net is trained from scratch**:

<img src="../assets/10-diffusion-2/fig-10.png" alt="Full Stable Diffusion 1.x architecture combining CLIP, U-Net, and VAE" style="width: 878px; max-width: 100%;" />

| Module            | Parameters | Responsibility                                           | Training Status          |
| ----------------- | ---------- | -------------------------------------------------------- | ------------------------ |
| CLIP Text Encoder | ≈123M      | Text → semantic vectors $c$ (§2.2)                       | Pre-trained, frozen      |
| U-Net             | ≈860M      | Dual-conditioned ($t, c$) denoising in latent space (§1) | **Trained from scratch** |
| VAE               | ≈84M       | Pixel ↔ latent (§2.1); inference uses decoder only       | Pre-trained, frozen      |

### 2.5 Minimal Code: MiniSD

Relative to Part 1 §7 `BasicDDIM`: three framework diffs (§2.1–§2.3), with the SD U-Net called directly (internals omitted). Throughout this note, `# ←` marks new lines over the baseline:

```python
# ---- Training step (vs. Part 1 §4.1) ----
def train_step_sd(x0_pixel, prompt, model, vae, text_enc):
    z0 = vae.encode(x0_pixel).detach()          # ← latent: pixel -> latent (VAE frozen, §2.1)
    c  = text_enc(prompt)                       # ← cond: text -> conditioning vectors (§2.2)

    B = z0.size(0)
    drop = (torch.rand(B) < 0.1).view(B, 1, 1)  # ← CFG: 10% condition dropout (§2.3)
    c    = torch.where(drop, null_c, c)         #        replace with null condition

    t   = torch.randint(0, T, (B,))
    eps = torch.randn_like(z0)
    a   = abar[t].view(B, 1, 1, 1)
    zt  = a.sqrt() * z0 + (1 - a).sqrt() * eps  # Identical to Part 1 §4.1 noising formula, just x -> z
    eps_pred = model(zt, t, c)                  # ← cond: eps_theta now also takes c
    return F.mse_loss(eps_pred, eps)

# ---- Sampling step (vs. Part 1 §5.2 DDIM; written in DDPM form for brevity) ----
@torch.no_grad()
def sample_sd(model, vae, text_enc, prompt, shape, w=7.5):
    c = text_enc(prompt)                         # ← cond: text -> conditioning vectors
    z = torch.randn(shape)                       # Same as Part 1, starting in latent space
    for t in reversed(range(T)):
        t_batch = torch.full((shape[0],), t, dtype=torch.long)
        eps_c  = model(z, t_batch, c)            # ← cond: conditional prediction (with c)
        eps_un = model(z, t_batch, null_c)       # ← CFG: unconditional prediction (extra forward pass)
        eps    = eps_un + w * (eps_c - eps_un)   # ← CFG: extrapolation (§2.3 formula)
        # Mean and variance terms below match Part 1 §4.2 verbatim
        mean = (z - (1 - alphas[t]) / (1 - abar[t]).sqrt() * eps) / alphas[t].sqrt()
        z = mean + (betas[t].sqrt() * torch.randn_like(z) if t > 0 else 0)
    return vae.decode(z)                          # ← latent: latent -> pixel
```

Three diffs over `BasicDDIM`:

- **Latent space**: `(B, 3, 512, 512) → (B, 4, 64, 64)`, cutting compute without altering diffusion equations.
- **Text conditioning**: $\epsilon_\theta(z_t, t, c)$, inserting CLIP cross-attention into U-Net blocks ([01_03](01_03_VLM.md)).
- **CFG**: 10% training dropout + two sampling passes extrapolated by $w$, trading **2× inference cost** for prompt adherence.

Because the training/sampling loop is decoupled from `model`, switching to a Transformer in §3 swaps only `model`.

## 3. Advanced Backbones: The Transformer Family

To overcome U-Net's limitations (§1.4), diffusion backbones moved to Transformers in two steps starting in 2023:

- **§3.1 DiT**: U-Net → standard Transformer (conv patchify + adaLN-Zero)
- **§3.2 MMDiT**: text cross-attention → sequence concatenation + joint self-attention (converging with mainstream VLMs)

### 3.1 DiT

DiT (Peebles & Xie, 2023) replaces $\epsilon_\theta$ entirely with a standard Transformer. This aligns the generative modeling stack with LLMs and ViTs, so the building blocks from [01-Transformer](01_01_Transformer.md) and [03-VLM](01_03_VLM.md) carry over directly.

DiT still operates in the latent space from §2 with the same $\epsilon_\theta(z_t, t, c)$ signature, except **the original paper targets ImageNet 1,000-class generation** ($c$ is a class label with no text encoder; see §3.2 for text-to-image):

- **$z_t$**: VAE latent (e.g., `32×32×4`) converted to tokens via conv patchify + 2D sin-cos PE (same as ViT; note that the VAE only compresses spatially—it neither tokenizes nor adds PE).
- **$t$ and $c$**: $t$ reuses §1.3 sinusoidal PE + MLP; $c$ maps to a single class embedding via lookup; their sum forms one conditioning vector injected via adaLN-Zero.

<img src="../assets/10-diffusion-2/fig-11.png" alt="Architectural comparison of ViT, DiT, and LLaMA blocks" style="width: 750px; max-width: 100%;" />

Comparing LLaMA, ViT, and DiT (all map inputs to `[B, T, d]` through $N$ Transformer blocks):

| Stage        | LLaMA ([01_01](01_01_Transformer.md)) | ViT ([01_03](01_03_VLM.md))   | DiT                                                        |
| ------------ | ------------------------------------- | ----------------------------- | ---------------------------------------------------------- |
| **Input**    | Tokenizer → ID embedding lookup       | Pixel conv patchify           | **VAE latent** conv patchify + 2D sin-cos PE               |
| **Backbone** | $N$ causal blocks                     | $N$ bidirectional blocks      | $N$ bidirectional blocks + **adaLN-Zero**                  |
| **Output**   | LM head → per-token logits            | `[CLS]` → classification head | Final Layer → per-patch latent ($\hat\epsilon$ / $\hat v$) |

<img src="../assets/10-diffusion-2/fig-12.png" alt="End-to-end DiT architecture with patchify, DiT blocks, and unpatchify" style="width: 832px; max-width: 100%;" />

**[adaLN-Zero]**

Where U-Net injected $t$ via broadcast addition and $c$ via cross-attention, DiT injects the merged conditioning vector into every block using **adaLN-Zero** (adaptive LayerNorm with zero initialization):

1. Regress 6 modulation vectors (`shift / scale / gate` × 2) from conditioning vector $c$.
2. Apply `shift / scale` affine modulation after parameter-free LayerNorm.
3. Multiply attention / FFN outputs by `gate` before adding to the residual stream.

**Zero** means zero-initializing the final adaLN linear layer so training starts at `gate = 0` (identity blocks), stabilizing deep-network optimization.

<img src="../assets/10-diffusion-2/fig-13.png" alt="adaLN-Zero affine modulation and residual gating inside DiTBlock" style="width: 334px; max-width: 100%;" />

Line-by-line diff over a standard ViT block (`# ←` marks additions):

```python
def modulate(x, shift, scale):                       # ← new: adaLN affine modulation applied after LN
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class DiTBlock(nn.Module):
    def __init__(self, d, n_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)  # ← disable built-in affine; delegate to adaLN
        self.attn  = SelfAttention(d, n_heads)        # Standard Multi-Head Attention (MHA); see 01_01_Transformer.md
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)  # ← same as above
        self.mlp   = MLP(d, int(d * mlp_ratio))       # Standard FFN
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))  # ← new: regress 6 modulation vectors from c
        nn.init.zeros_(self.adaLN[-1].weight)         # ← new (Zero): zero initialization
        nn.init.zeros_(self.adaLN[-1].bias)           #   initial gate=0 -> block starts as identity

    def forward(self, x, c):                          # x: [B, T, d] image tokens; ← extra condition c: [B, d]
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN(c).chunk(6, dim=-1)  # ← new
        x = x + gate1.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift1, scale1))  # ← modulation + gating
        x = x + gate2.unsqueeze(1) * self.mlp (modulate(self.norm2(x), shift2, scale2))  # ← same as above
        return x
```

### 3.2 MMDiT

Injecting text prompts into DiT evolved through two designs:

**[Transition: PixArt-α (Oct 2023)]**

Because adaLN takes only a single global vector, pooling text tokens loses detail. PixArt splits conditioning into two paths: $t$ stays on adaLN, while per-token text features re-enter every block via cross-attention (§2.2). The cross-attention limitation remains: text tokens are only **queried one-way** by image tokens, never attending to each other or to the image.

**[MMDiT (SD3 / FLUX, 2024): Two Independent Weight Sets, Concatenated Only at Attention]**

<img src="../assets/10-diffusion-2/fig-14.png" alt="Comparison of cross-attention DiT and dual-stream MMDiT" style="width: 801px; max-width: 100%;" />

- **Entry**: text passes through CLIP / T5 (T5 encoder only), and images pass through VAE + patchify, forming two token sequences.
- **Inside each block**: each stream runs its own adaLN ($t$ + pooled text embedding) and QKV projections → Q, K, and V are concatenated along the sequence dimension for one joint `softmax(QKᵀ)V` (bidirectional cross-modal attention) → outputs are split back into separate output projections and FFNs.
- **Split vs. merge rule**: parameterized ops stay modality-specific (adaLN, QKV, output projection, FFN); only **parameter-free** attention mixes the two streams.

**[Comparison with Mainstream VLMs: Dual-Stream vs. Single-Stream]**

This parallels [03-VLM](01_03_VLM.md) §1.4 LLaVA Paradigm C, differing in weight sharing (matching FLUX's `DoubleStreamBlock` / `SingleStreamBlock` classes):

|                     | Mainstream VLM (LLaVA Paradigm C)                    | MMDiT (SD3 / FLUX)                                               |
| ------------------- | ---------------------------------------------------- | ---------------------------------------------------------------- |
| Transformer stacks  | 1 set; shared weights (**single-stream**)            | 2 independent sets; per-modality weights (**dual-stream**)       |
| Concatenation point | Once at input; one sequence throughout               | At attention inside every block; split back afterward            |
| Image entry         | Vision encoder → MLP → concatenated into LLM sequence | VAE + patchify → dedicated image stream                         |

At this point, image generation and VLMs converge on the same sequence-concatenation paradigm.

## 4. Flow Matching

> Switches the integration path from a curve to a straight line (constant derivative).

Beyond MMDiT, SD3 / FLUX (2024) replace DDPM's noise target $\epsilon$ with a velocity field $v$ ($\epsilon \to v$).

### 4.1 Straight-Line Paths

**[Problem: DDPM Paths Are Curved]**

In Part 1 ([01_04](01_04_Diffusion基础.md) §3.1), $z_t=\sqrt{\bar\alpha_t}\,z_0+\sqrt{1-\bar\alpha_t}\,\epsilon$ uses nonlinear coefficients, tracing a curved path. Because the tangent direction shifts with $t$, large sampling steps drift off the curve, forcing many small steps.

<img src="../assets/10-diffusion-2/fig-15.png" alt="Curved DDPM trajectory vs. straight-line Flow Matching trajectory" style="width: 507px; max-width: 100%;" />

**[Linear Interpolation + Velocity Target $v$]**

Over continuous time $t\in[0,1]$ ($t=0$ clean latent $z_0$, $t=1$ pure noise $\epsilon$), linear interpolation replaces curved noising:

$$
z_t = (1-t)\,z_0 + t\,\epsilon
$$

The constant velocity along this straight line is simply $\text{end} - \text{start}$:

$$
v = \frac{dz_t}{dt} = \epsilon - z_0,\qquad L = \mathbb E\;\big\|\,v_\theta(z_t,t) - (\epsilon - z_0)\,\big\|^2
$$

Training stays plain MSE; $z_0$, $\epsilon$, and $v$ are linearly interchangeable via the forward equation (equivalent parameterizations).

**[Euler ODE Sampling]**

- **ODE (Ordinary Differential Equation)**: takes the form $\frac{dz}{dt}=v(z,t)$. The trained $v_\theta$ supplies the derivative at every $t$, so **sampling is solving an ODE**.
- **Euler's method**: steps along the current derivative (Part 1 §5 DDIM step-skipping also solves an ODE). Starting from pure noise at $t=1$, each step updates $z \leftarrow z - v_\theta(z,t)\,\Delta t$.

Straight paths tolerate large steps without drift: 20 steps approach 50-step DDIM quality and distill cleanly to 1–4 steps.

<img src="../assets/10-diffusion-2/fig-16.png" alt="Few-step Euler ODE sampling: curved-path drift vs. straight-line accuracy" style="width: 570px; max-width: 100%;" />

- **Logit-normal $t$ sampling (SD3)**: passes standard Gaussian draws through a sigmoid into $(0,1)$ to sample mid-timesteps densely. Both $\epsilon$- and $v$-prediction reduce to estimating $\mathbb E[z_0|z_t]$: near $t\approx0$ the answer is already visible, near $t\approx1$ it collapses to the dataset mean, and mid-timesteps (comparable signal and noise) are hardest—so training focuses there.
- **Naming**: the straight-line formulation was originally published as **Rectified Flow** (the name SD3 adopts); **flow matching** is the broader framework, used uniformly here.

### 4.2 Minimal Code: MiniFLUX

Relative to `MiniSD` (§2.5): switches the target to $v$ and the sampler to Euler ODE, and replaces `model` with a from-scratch dual-stream MMDiT (two §3.1 `DiTBlock` parameter sets + joint attention per layer; full code in §7).

```python
# ---- Training step (vs. §2.5 MiniSD: only t sampling and target change) ----
def train_step_fm(x0_pixel, prompt, model, vae, text_enc):
    z0 = vae.encode(x0_pixel).detach()
    c  = text_enc(prompt)
    B  = z0.size(0)
    drop = (torch.rand(B) < 0.1).view(B, 1, 1)
    c    = torch.where(drop, null_c, c)

    # ← FM: sample continuous t in (0, 1) (SD3 uses logit-normal to focus on mid-timesteps)
    t   = torch.sigmoid(torch.randn(B))
    t_bc = t.view(B, 1, 1, 1)
    eps = torch.randn_like(z0)
    zt  = (1 - t_bc) * z0 + t_bc * eps           # ← FM: linear interpolation replaces DDPM noising
    v_gt   = eps - z0                             # ← FM: target switches from eps to velocity v
    v_pred = model(zt, t, c)                      # ← backbone is now a Transformer (§3); call signature unchanged
    return F.mse_loss(v_pred, v_gt)

# ---- Sampling (vs. §2.5 sample_sd / DDIM back-solving: Euler ODE solver) ----
@torch.no_grad()
def sample_fm(model, vae, text_enc, prompt, shape, steps=20, w=7.5):
    c  = text_enc(prompt)
    z  = torch.randn(shape)                       # Start from t=1 (pure noise)
    dt = 1.0 / steps
    for i in range(steps):                        # ← FM: 20 steps suffice
        t       = 1.0 - i * dt
        t_batch = torch.full((shape[0],), t)
        v_c     = model(z, t_batch, c)
        v_un    = model(z, t_batch, null_c)
        v     = v_un + w * (v_c - v_un)           # CFG equation identical to §2.3
        z     = z - v * dt                        # ← FM: first-order Euler ODE step, dz/dt = v
    return vae.decode(z)
```

Four changes over `MiniSD`:

- **Target $\epsilon \to v$**: same MSE loss with $v = \epsilon - z_0$.
- **Continuous $t$ + logit-normal**: dense sampling in the middle, sparse at the endpoints.
- **Euler ODE solver**: constant $dz/dt = v$ along straight paths; 20 steps approach 50-step DDIM quality and distill well to 1–4 steps.
- **From-scratch Transformer backbone**: `DiTBlock` in §3.1; full dual-stream MMDiT + patchify/unpatchify in §7.

## 5. Generational Comparison

| Model            | Release | Backbone                                  | Training Target         | Key Diff                                  |
| ---------------- | ------- | ----------------------------------------- | ----------------------- | ----------------------------------------- |
| **SD 1.4 / 1.5** | 2022.08 | U-Net                                     | $\epsilon$ (DDPM)       | Open-source LDM (~0.9B)                   |
| **SD 2.x**       | 2022.11 | U-Net                                     | $\epsilon$              | Switched to open-source OpenCLIP; same scale |
| **SDXL**         | 2023.07 | Scaled-up U-Net + refiner                 | $\epsilon$              | ~2.6B; practical ceiling of U-Net lineage |
| **SD3**          | 2024.03 | **MMDiT** (dual-stream)                   | **flow matching ($v$)** | New backbone + new target (0.8B–8B)       |
| **FLUX.1**       | 2024.08 | **MMDiT + trailing single-stream blocks** | flow matching ($v$)     | Scaled-up SD3 lineage (~12B)              |

> **Refiner** (SDXL): optional second U-Net that runs low-noise refinement on the base model's output latents.

- **Shared framework**: all five generations reuse the §2 skeleton (MSE regression + iterative sampling + latent space + text conditioning + CFG).
- **Backbone evolution**: U-Net (§1) → scaled U-Net → dual-stream MMDiT → MMDiT + trailing single-stream blocks (§3).
- **Objective evolution**: $\epsilon$ (DDPM) → $v$ (flow matching, from SD3 onward, §4).
- **Naming**: SD is Stability AI's line (SD1→SD3); FLUX comes from Black Forest Labs (including original LDM authors), sharing the same generation and architectural lineage as SD3.

## 6. Summary (Both Parts Combined)

- **Minimal framework core (Part 1)**: one-step VAEs produce blurry outputs → DDPM breaks generation into $T$ denoising steps, DDIM compresses paths; black-box network = `BasicDDIM`.
- **Framework additions (Part 2, §2 & §4)**: VAE latent space (compute) + text conditioning + CFG (adherence); SD3 / FLUX switch target $\epsilon \to v$.
- **Backbone evolution (Part 2, §1 & §3)**: U-Net → Transformer (DiT, MMDiT).
- **Model mapping (Part 2, §5)**: SD1.x / SD2.x / SDXL = U-Net + $\epsilon$; SD3 / FLUX = MMDiT + $v$.

## 7. Implementation

Runs end-to-end on MNIST: [10_mini_sd_flux.ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/10_mini_sd_flux.ipynb) | [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/10_mini_sd_flux.ipynb) (~7 min on a single T4 GPU):

- **MiniSD (§2)**: `BasicDDIM` + tiny AE latent + class-label conditioning + CFG (U-Net called directly, internals omitted).
- **MiniFLUX (§3 + §4)**: $v$-prediction + from-scratch dual-stream MMDiT (patchify + adaLN-Zero + joint attention).

**Results**:

- **MiniSD** (1.14M, 2 min training): 50-step DDIM with CFG `w=3`; ~80% of digits are legible.

<img src="../assets/10-diffusion-2/fig-17.png" alt="MiniSD MNIST generation results at 50 DDIM steps" style="zoom:50%;" />

- **MiniFLUX** (2.45M, 3 min training): 20 Euler steps produce sharp, label-aligned digits, and dropping to 8 steps barely degrades quality (reproducing the few-step advantage of straight paths); overall quality beats MiniSD, though parameter counts are unmatched (2.45M vs. 1.14M), so treat the cross-model comparison as directional only.

<img src="../assets/10-diffusion-2/fig-18.png" alt="MiniFLUX MNIST generation results at 20 Euler steps" style="zoom:50%;" />

<img src="../assets/10-diffusion-2/fig-19.png" alt="MiniFLUX MNIST generation results at 8 Euler steps" style="zoom:60%;" />
