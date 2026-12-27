---
title: "04-Diffusion (Part 1): From VAE to DDPM & DDIM"
---

# 04-Diffusion (Part 1): From VAE to DDPM & DDIM

> **TL;DR**: Math crash course → VAE (single-step mapping from Gaussian noise to an image) → DDPM ($T$-step fixed noising + noise predictor $\epsilon_\theta$) → DDIM (same training, cutting 1000 sampling steps to dozens).

- **[Quick Ref — From-scratch code]**: BasicDDIM (training + inference + toy U-Net / MNIST) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/07_basic_ddim.ipynb) | [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/07_basic_ddim.ipynb)
- **[Interview focus]**: BasicDDIM training / inference loops (§4 + §5.2).

## Overview

LLMs and VLMs ([01_01](01_01_Transformer.md), [01_03](01_03_VLM.md)) generate discrete tokens autoregressively. Images, by contrast, are continuous, high-dimensional signals with no natural ordering, so image generation uses **Diffusion**: split "generating an image from noise in one shot" into multi-step denoising, where the network predicts only the noise at each step.

A diffusion stack splits into two layers. This note covers only the **framework layer**: noising schedule, training objective, and sampler (minimal core **BasicDDIM**, like BasicMoE in [01_02](01_02_MoE.md)). The **noise network $\epsilon_\theta$** (U-Net / DiT / MMDiT) stays a black box here; see [Diffusion (Part 2)](01_05_Diffusion进阶.md) for backbones and production text-to-image systems.

- **§1 Math crash course**: Gaussian distribution, MLE, KL divergence, ELBO, Monte Carlo, reparameterization, SNR (skip if familiar)
- **§2 VAE precursor**: separate encoder / decoder for one-step generation; leaping directly to a complex image is too hard, producing blurry outputs
- **§3–§4 DDPM**: fixed parameter-free forward noising + learned reverse noise predictor $\epsilon_\theta$ decomposed into $T$ denoising steps, at the cost of $T$ sequential inference steps
- **§5 DDIM**: same training, compressed sampling trajectory cutting 1000 steps to dozens

## 1. Math Crash Course

> Skip straight to §2 if you are already comfortable with probability, likelihood, KL divergence, and ELBO.

### 1.1 Gaussian (Normal) Distribution

A 1D Gaussian $\mathcal N(\mu, \sigma^2)$ is fully defined by its **mean** $\mu$ and **variance** $\sigma^2$. A multivariate standard Gaussian $\mathcal N(0, I)$ has independent zero-mean, unit-variance coordinates whose density depends only on Euclidean distance $|x|_2$ from the origin (circles in 2D, spheres in 3D). Sampling takes one line (`torch.randn`), and draws from this distribution form the starting point for reverse denoising from §2 onward.

<img src="../assets/07-diffusion/fig-01.png" alt="Standard isotropic Gaussian N(0, I) noise distribution" style="width: 415px; max-width: 100%;" />

Diffusion models rely on Gaussians for three reasons:

- **Cheap to sample**: a single `torch.randn` call.
- **Closed under linear combinations**: any linear combination of Gaussians remains Gaussian.
- **Closed-form KL divergence between two Gaussians** (expressible via finite elementary operations without numerical integration or sampling), making the §1.4 ELBO tractable.

### 1.2 Maximum Likelihood Estimation (MLE)

Given samples $\{x_i\}$, find parameters $\theta$ that maximize their joint probability (taking $\log$ converts products to sums for numerical stability—the **log-likelihood**):

$$
\theta^* = \arg\max_\theta \prod_i p_\theta(x_i) \;\;=\;\; \arg\max_\theta \sum_i \log p_\theta(x_i)
$$

Mainstream generative models follow this principle: maximize data likelihood directly or maximize a lower bound (ELBO). Both VAE and DDPM losses are instances of it.

### 1.3 KL Divergence

KL divergence measures how far apart two distributions are: it is 0 when $q = p$ and $\ge 0$ otherwise (familiar from knowledge distillation as $D_{\mathrm{KL}}(\text{teacher} \,\|\, \text{student})$):

$$
D_{\mathrm{KL}}(q \,\|\, p) = \mathbb E_{x \sim q}\!\left[\log \tfrac{q(x)}{p(x)}\right]
$$

- **Asymmetric**: $D_{\mathrm{KL}}(q \,\|\, p) \ne D_{\mathrm{KL}}(p \,\|\, q)$.
- **Closed-form between two Gaussians**: makes ELBO and DDPM losses tractable (see §1.1).

### 1.4 ELBO (Evidence Lower Bound) (!)

> Mainly used for the §2.3 VAE loss; largely bypassed by the simplified DDPM MSE loss later.

Following §1.2 MLE, we want to maximize the marginal log-likelihood $\log p_\theta(x)$—integrating over all latents $z$ that could generate $x$, weighted by the prior $p(z)$:

$$
\log p_\theta(x) \;=\; \log \int p_\theta(x|z)\,p(z)\,dz
$$

<img src="../assets/07-diffusion/fig-02.png" alt="Autoencoder-style latent variable diagram: input x → encoder → latent variable z → decoder → generated x_hat" style="zoom:60%;" />

This integral has **no closed form** and cannot be evaluated directly. First, $z$ spans tens to hundreds of dimensions, making numerical integration intractable. Second, the decoder neural network $\mu_\theta(z)$ sits inside the integral, leaving no analytic antiderivative.

Instead, we introduce an auxiliary distribution $q_\phi(z|x)$ (the VAE encoder) to build a computable lower bound, the **ELBO**. Pushing the ELBO upward lifts $\log p(x)$ along with it:

<img src="../assets/07-diffusion/fig-03.png" alt="Relationship between ELBO and log p(x)" style="zoom:50%;" />

$$
\begin{aligned}
\text{ELBO}(\theta, \phi;\, x)
&= \underbrace{\log p(x)}_{\text{target}} \;\;-\; \underbrace{D_{\mathrm{KL}}\!\big(q_\phi(z|x) \,\|\, p(z|x)\big)}_{\text{posterior-KL gap in figure}} && \text{(geometric form; both intractable)} \\[4pt]
&= \underbrace{\mathbb E_{q_\phi(z|x)}[\log p_\theta(x|z)]}_{\text{reconstruction: decoder recovers } x} - \underbrace{D_{\mathrm{KL}}\!\big(q_\phi(z|x) \,\|\, p(z)\big)}_{\text{KL regularization = prior-KL}} && \text{(loss form)}
\end{aligned}
$$

- **Line 1 (geometry)**: $\text{ELBO} = \log p(x) - \text{gap}$ with $\text{gap} \ge 0$; neither term is computable.
- **Line 2 (training loss)**: both terms are computable. **Reconstruction** $\approx -\text{MSE}(x, \hat x)$ ($\le 0$; higher means better reconstruction); **prior-KL** $= D_{\mathrm{KL}}(q_\phi(z|x) \,\|\, \mathcal N(0,I))$ has a Gaussian closed form that pulls encoder outputs toward the standard Gaussian.

<details>
<summary>Derivation: Two Equivalent Paths via Bayes' Rule and Jensen's Inequality</summary>

- **Path 1 (Bayes → Line 1)**: start from $D_{\mathrm{KL}}(q_\phi(z|x) \| p(z|x))$, substitute $p(z|x) = p(x,z)/p(x)$, and rearrange:

$$
\log p(x) \;=\; \underbrace{\text{ELBO}}_{\text{lower bound}} \;+\; \underbrace{D_{\mathrm{KL}}(q_\phi(z|x) \| p(z|x))}_{\text{posterior-KL gap}}
$$

- **Path 2 (Jensen → Line 2)**: rewrite the integral as an expectation under $q$, apply **Jensen's inequality** to concave $\log$, and split the $\log$ into "reconstruction − prior-KL":

$$
\log p(x) = \log \mathbb E_{q_\phi(z|x)}\!\left[\frac{p(x|z)\,p(z)}{q_\phi(z|x)}\right] \;\;\overset{\text{Jensen}}{\ge}\;\; \mathbb E_{q_\phi(z|x)}\!\left[\log \frac{p(x|z)\,p(z)}{q_\phi(z|x)}\right] \;=\; \text{ELBO}
$$

</details>

### 1.5 Monte Carlo Estimation

Evaluating $\mathbb E_{x \sim p}[f(x)]$ over infinitely many draws is impossible, so we approximate it with a **mini-batch average** that converges over many steps. In the §3.1 DDPM loss $\mathbb E_{t, x_0, \epsilon}[\dots]$, each training image $x_0 \sim p_{\text{data}}$ in a batch gets an independent uniform timestep $t \sim \text{Uniform}\{1, \dots, T\}$ and noise $\epsilon \sim \mathcal N(0, I)$, and we average the resulting losses.

### 1.6 Reparameterization Trick

Sampling directly from $\mathcal N(\mu, \sigma^2)$ blocks gradients. Rewriting sampling as follows isolates randomness in parameter-free $\epsilon$, letting gradients backpropagate through deterministic $\mu$ and $\sigma$ (used by both the VAE encoder and §3.1 forward noising):

$$
z = \mu + \sigma \cdot \epsilon, \qquad \epsilon \sim \mathcal N(0, I)
$$

### 1.7 Signal-to-Noise Ratio (SNR)

Given $y = a\cdot\text{signal} + \sigma\cdot\text{noise}$ (unit-variance signal, $\text{noise} \sim \mathcal N(0,I)$):

$$
\text{SNR} = \frac{\text{signal var}}{\text{noise var}} = \frac{a^2}{\sigma^2}
$$

$\text{SNR} \to \infty$ means clean signal; $\text{SNR} \to 0$ means signal buried in noise. DDPM forward noising $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$ gives $\text{SNR} = \bar\alpha_t/(1-\bar\alpha_t)$, which drops monotonically from $\infty$ to $\approx 0$ as $t: 0 \to T$, tracking signal decay.

## 2. From VAE to Diffusion

> Narrative adapted from Stanley Chan's *Tutorial on Diffusion Models for Imaging and Vision* (arXiv 2403.18103): diffusion extends the VAE lineage of latent generative models.

### 2.1 What Are We Actually Learning?

Given samples $\{x_i\}$, a generative model aims to learn the data distribution $p(x)$ and draw new images. Rather than parameterizing $p(x)$ directly, standard models fix a parameter-free prior $p(z) = \mathcal N(0, I)$ and train only the **mapping from $z$ to $x$** (a VAE decoder or diffusion noise predictor). Sampling takes two steps: $z \sim \mathcal N(0,I) \to \text{mapping} \to x$.

$z$ has far fewer dimensions than raw pixels (tens of dims in a toy VAE, $\approx 16\text{k}$ in SD's VAE vs. hundreds of thousands of pixels)—a compact **latent space**.

### 2.2 Starting Point: AutoEncoder (AE)

A vanilla **Autoencoder (AE)** compresses and reconstructs with MSE loss $\|x - \hat x\|^2$:

```
x ──Encoder──► z ──Decoder──► x̂
(image)    (low-dim vector)  (reconstructed)
```

An AE learns compact features but **cannot generate**: with no constraint on latent geometry, decoding a random $z \sim \mathcal N(0,I)$ produces meaningless output. A VAE solves this by aligning the latent space to $\mathcal N(0,I)$.

### 2.3 VAE = AE + Key Modifications

A VAE adds three changes to an AE so any draw $z \sim \mathcal N(0,I)$ decodes into a coherent image:

<img src="../assets/07-diffusion/fig-04.png" alt="VAE encoder-decoder architecture with reparameterization" style="width: 621px; max-width: 100%;" />

- **Distributional encoder**: predicts $(\mu(x), \sigma(x))$ defining $\mathcal N(\mu, \sigma^2)$, which the KL term pulls toward $\mathcal N(0, I)$.
- **Reparameterization**: uses $z = \mu + \sigma\epsilon$ (§1.6) so gradients flow through sampling.
- **Loss = $-\text{ELBO}$** (§1.4): expands to $\text{MSE}(x,\hat x) + D_{\mathrm{KL}}(q_\phi(z|x)\,\|\,\mathcal N(0,I))$, using Monte Carlo for reconstruction and the closed form for KL. KL shapes training latents to cover the standard Gaussian ball so random samples at inference land inside the decoder's trained support.

| | AE | **VAE** |
|---|---|---|
| Encoder output | Single point $z$ | Distribution $\mathcal N(\mu, \sigma^2)$ |
| Before decoder | Pass $z$ directly | Reparameterize $z = \mu + \sigma\epsilon$ |
| Loss | Reconstruction MSE | **−ELBO** = reconstruction MSE + KL |
| Generate from $\mathcal N(0,I)$ | **No** | **Yes** |

**[Training and Inference]**

<img src="../assets/07-diffusion/fig-03.png" alt="Relationship between ELBO and log p(x)" style="zoom:50%;" />

- **Training**: jointly optimize both parameter sets to maximize ELBO. $\theta$ (VAE decoder / DDPM noise predictor) lifts both $\log p$ and ELBO so $\hat x$ matches real images; $\phi$ (encoder) moves only the lower curve to shrink the gap between ELBO and $\log p$.
- **Inference**: discard the encoder, draw a vector $z \sim \mathcal N(0,I)$, and run the decoder to output an image tensor $\hat x$ (no ELBO or KL is computed at inference). For text-to-image, condition on a text embedding $c$ from CLIP or T5 (cross-attention / adaLN injection covered in Part 2):

```
text ── Text Encoder──► c ─┐
                           ├──► Decoder(z, c) ──► x̂
z ~ N(0, I) ───────────────┘
```

**The VAE's weakness is single-step generation**: mapping $\mathcal N(0,I)$ directly to a complex image in one pass is too hard, producing blurry outputs. Diffusion (§2.4) splits that jump into $T$ steps.

> Latent Diffusion (Part 2) **reuses this exact VAE as-is**, using its encoder and decoder purely for image compression while leaving generation to diffusion.

### 2.4 From VAE to Diffusion

Diffusion breaks the VAE's single leap into **$T$ small denoising steps**, each a simple conditional Gaussian that is far easier to learn:

| | Left side (image) | Right side (noise) | Forward params | Reverse params |
| --- | --- | --- | --- | --- |
| VAE | Training image $x$ | Latent $z$ (low-dim) | Yes (learned encoder) | Yes (learned decoder) |
| Diffusion | Training image $x_0$ | Pure noise $x_T \approx \mathcal N(0,I)$ (same dim as image) | **None** (fixed noising) | Yes (learned noise predictor) |

Two main differences:
- **Dimensionality**: a VAE's $z$ is low-dimensional, whereas diffusion's $x_T$ has the same shape as the image.
- **How $\mathcal N(0,I)$ is reached**: a VAE relies on a parameterized encoder to place each image in latent space; diffusion uses a fixed noise schedule to drive SNR (§1.7) down to $\sim 4\times 10^{-5}$, erasing the image until every input degrades into $\mathcal N(0,I)$. **The forward pass has zero parameters; all learned information lives in the reverse weights.**

<img src="../assets/07-diffusion/fig-05.png" alt="Forward noising and reverse denoising chain in diffusion models" style="zoom:40%;" />

- **Forward encoder (parameter-free)**: the $T$-step chain collapses to $x_T = \sqrt{\bar\alpha_T}\,x_0 + \sqrt{1-\bar\alpha_T}\,\epsilon$ ($\epsilon \sim \mathcal N(0,I)$). Under default $T=1000$, $\sqrt{\bar\alpha_T} \approx 0.007$, so $x_T \approx \mathcal N(0,I)$.
- **Reverse decoder (learned)**: steps from $x_t$ back to $x_{t-1}$; inference starts from random $x_T$ and runs $T$ steps to generate a new image.

> **Note**: the diagram reuses $x_t$ for both directions only to mark the same **noise level**; training adds noise to real images forward, whereas sampling denoises backward and accumulates approximation error.

Diffusion can be viewed as a **special hierarchical VAE**: $T$ equal-dimension latent layers with a fixed forward pass and learned reverse denoising.

## 3. DDPM

DDPM (Ho et al., 2020) formalized §2.4's $T$-step framework: a fixed, parameter-free forward chain paired with a learned noise predictor $\epsilon_\theta(x_t, t)$.

Notation: the total step count $T$ is a fixed hyperparameter (conventionally 1000); the noise schedule $\beta_1 < \dots < \beta_T$ increases linearly from `1e-4` to `0.02`, with $\alpha_t = 1-\beta_t$ and $\bar\alpha_t = \prod_{s=1}^t \alpha_s$. The current step $t \in \{1,\dots,T\}$ is an input variable telling the network the noise level ($x_0$ clean, $x_T$ pure noise).

<img src="../assets/07-diffusion/fig-06.png" alt="Single-step vs multi-step closed-form Gaussian noising" style="width: 767px; max-width: 100%;" />

| Noising steps | Formula |
| --- | --- |
| 1 step ($x_{t-1} \to x_t$) | $x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon_t,\;\;\epsilon_t \sim \mathcal N(0,I)$ |
| $t$ steps fused ($x_0 \to x_t$) | $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\;\;\epsilon \sim \mathcal N(0,I)$ |

By **additive closure of Gaussians** (§1.1), $t$ independent noise terms merge into one equivalent $\epsilon \sim \mathcal N(0,I)$, letting us skip intermediate steps and compute any $x_t$ directly from $x_0$ ($\bar\alpha_t: 1 \to \approx 0$). This closed form drives both forward sample generation during training and reverse denoising at inference.

### 3.1 Training and Inference Formulas

**[Training: Regressing Noise $\epsilon_\theta$]**

<img src="../assets/07-diffusion/fig-07.png" alt="Diffusion training schematic (x0-prediction view from Stanley Chan's tutorial) with shared network across noise levels" style="zoom:50%;" />

> Note: The schematic diagrams here (`fig-07` and `fig-08` below) use the equivalent $\hat{x}_\theta(x_t)$ ($x_0$-prediction) notation from Stanley Chan's tutorial, while DDPM trains the equivalent $\epsilon_\theta(x_t, t)$ noise-prediction parameterization in the formula below.

- **Input**: noisy image $x_t$ + uniformly sampled timestep $t \in \{1,\dots,T\}$ (for each $x_0$, sample an independent $t$ and $\epsilon$ to compute $x_t$ in one closed-form step).
- **Ground truth**: the sampled noise $\epsilon$ (self-supervised via `torch.randn`).
- **Loss**: plain MSE with no adversarial or KL terms; batch averaging gives the §1.5 Monte Carlo estimate:

$$
L = \mathbb E_{t,\,x_0,\,\epsilon}\Big[\big\|\,\epsilon - \epsilon_\theta(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\;t)\,\big\|^2\Big]
$$

**[Inference: Reverse Denoising with the Same Network]**

<img src="../assets/07-diffusion/fig-08.png" alt="Diffusion reverse denoising inference loop (x0-prediction view from Stanley Chan's tutorial)" style="zoom:50%;" />

Start from $x_T \sim \mathcal N(0, I)$. At each step, predict the current noise with $\epsilon_\theta(x_t, t)$, compute one reverse step, and add stochastic noise $\sigma_t z$ (omit $z$ on the final step to output $x_0$):

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\Big) + \sigma_t z,\qquad z\sim\mathcal N(0,I),\;\; \sigma_t=\sqrt{\beta_t}
$$

> Note: $T$ sequential steps come from the Markov assumption in the reverse update ($x_{t-1}$ depends only on $x_t$), not from training. Training only teaches $\epsilon_\theta$ to predict $\epsilon$ at any $t$, which lets DDIM (§5) take larger steps.

### 3.2 Early Limitation: Slow Sampling

DDPM already achieved practical image quality, but inference requires $T=1000$ sequential network calls—making sampling expensive. The most direct fix is **DDIM (§5)**: leave training untouched and swap only the sampler.

## 4. Minimal DDPM From Scratch

Precompute the noise schedule (fixed throughout):

```python
T = 1000
betas  = torch.linspace(1e-4, 0.02, T)      # Linear beta schedule (standard; can swap for cosine)
alphas = 1.0 - betas
abar   = torch.cumprod(alphas, dim=0)        # ᾱ_t = Π α_s, drops monotonically from ~1 to ~0
```

### 4.1 Training Loop

This function implements the §3.1 closed-form noising + MSE objective in three steps: sample $t$, add noise, and regress the noise.

```python
def train_step(x0, model):                   # x0: a batch of clean images [B, C, H, W]
    B = x0.size(0)
    t   = torch.randint(0, T, (B,))           # Independent random timestep per sample
    eps = torch.randn_like(x0)                # Target noise to predict (ground truth)

    # (1) Forward: one-shot noising without iteration (reshape abar[t] to [B,1,1,1] to broadcast)
    a = abar[t].view(B, 1, 1, 1)
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps

    # (2) Predict noise -> MSE
    eps_pred = model(xt, t)
    return F.mse_loss(eps_pred, eps)          # Entire training objective
```

Compared to a VAE, dropping the KL and variance terms reduces training to plain regression, making it stable and easy to scale.

### 4.2 Inference Loop

This loop implements the §3.1 reverse update, running $T$ sequential denoising steps from pure noise:

```python
@torch.no_grad()
def sample(model, shape):                     # shape: [B, C, H, W]
    x = torch.randn(shape)                     # Start from x_T ~ N(0, I)
    for t in reversed(range(T)):               # T sequential steps — sampling overhead in §3.2
        t_batch = torch.full((shape[0],), t, dtype=torch.long)
        eps  = model(x, t_batch)
        mean = (x - (1 - alphas[t]) / (1 - abar[t]).sqrt() * eps) / alphas[t].sqrt()
        if t > 0:
            x = mean + betas[t].sqrt() * torch.randn_like(x)   # Re-inject stochastic noise
        else:
            x = mean                           # Final step: no noise, return clean image
    return x
```

### 4.3 Network: Noise Predictor

`model` is the black box $\epsilon_\theta(x_t, t)$ performing a same-resolution image-to-image mapping with two interface requirements:

- **Matching input/output shape**: predicts pixel-wise noise.
- **Timestep conditioning $t$**: encodes $t$ with sinusoidal positional encoding (same idea as PE in [Transformer](01_01_Transformer.md)) and injects it into every layer to signal the noise level.

The backbone is **decoupled** from the diffusion framework. Early models used **U-Net** (downsampling–upsampling with skip connections), while post-2023 systems shifted to **DiT** (Transformer)—both covered in Part 2.

This **BasicDDPM** ($\epsilon$-prediction + iterative sampling + pluggable noise predictor) is the shared minimal core of later models; see §7 for the per-model deltas.

## 5. DDIM: Sampling in Dozens of Steps

DDIM (Song et al., Oct 2020) targets the §3.2 sampling cost by **keeping training unchanged and replacing only the §4.2 sampling formula**.

### 5.1 Compressing the Sampling Path

<img src="../assets/07-diffusion/fig-09.png" alt="DDIM non-Markovian step-skipping sampling trajectory" style="width: 748px; max-width: 100%;" />

**[Relaxing the Markov Assumption]**

DDPM's reverse chain is bound by a first-order Markov constraint, forcing all $T=1000$ single-step updates. However, the training loss constrains only the forward marginals $q(x_t|x_0)$ (whose closed form already jumps directly from $x_0$ to any $t$) and never requires a Markovian reverse chain. The reverse pass can therefore jump straight to any earlier state $x_{t'}$ from $(\hat x_0, \hat\epsilon)$ along a sparse subsequence such as $\{1000, 980, \dots, 20, 0\}$, finishing in dozens of steps with **no retraining of $\epsilon_\theta$**.

**[DDIM Reverse Formula]**

Compared to §4.2, DDIM makes two changes: pick a sparse subsequence of $\{1,\dots,T\}$ (typically 50 steps), and zero out or shrink the random perturbation $\sigma_t z$. Each reverse step splits into two sub-steps:

- **Estimate $\hat x_0$ by inverting the §3.1 closed form**:

$$
\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}}
$$

- **Plug back into the same closed form to synthesize $x_{t'}$ (any $t' < t$)**:

$$
x_{t'} = \sqrt{\bar\alpha_{t'}}\,\hat x_0 + \sqrt{1-\bar\alpha_{t'}-\sigma^2}\,\epsilon_\theta(x_t,t) + \sigma\,z, \qquad z \sim \mathcal N(0, I)
$$

The hyperparameter $\eta$ controls the noise scale $\sigma$:
- **$\sigma = 0$ ($\eta = 0$, deterministic DDIM)**: deterministic reverse path equivalent to discretizing the probability-flow ODE (ODE view in Part 2 §4.1); $x_T \leftrightarrow x_0$ is invertible, enabling noise-space interpolation and editing.
- **$\sigma > 0$ ($0 < \eta \le 1$)**: interpolates between deterministic sampling and DDPM ($\eta = 1$ recovers DDPM).

### 5.2 Minimal Code

Compared to §4.2, only the sampling loop changes (`# !=§4.2` marks modified lines):

```python
@torch.no_grad()
def ddim_sample(model, shape, steps=50, eta=0.0):        # !=§4.2: steps << T
    seq = torch.linspace(T - 1, 0, steps).long()         # !=§4.2: pick a subsequence from 1000 steps
    x = torch.randn(shape)
    for i in range(len(seq)):
        t  = seq[i].item()
        tp = seq[i + 1] if i + 1 < len(seq) else -1       # Next (earlier) timestep
        t_batch = torch.full((shape[0],), t, dtype=torch.long)
        eps     = model(x, t_batch)
        x0_pred = (x - (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()   # !=§4.2: estimate x_0 first
        a_prev  = abar[tp] if tp >= 0 else torch.tensor(1.0)
        # !=§4.2: jump directly to t'; eta=0 sets sigma=0 -> deterministic; eta=1 recovers DDPM
        sigma  = eta * ((1 - a_prev) / (1 - abar[t]) * (1 - abar[t] / a_prev)).sqrt()
        dir_xt = (1 - a_prev - sigma**2).clamp(min=0).sqrt() * eps
        noise  = sigma * torch.randn_like(x) if eta > 0 and tp >= 0 else 0
        x = a_prev.sqrt() * x0_pred + dir_xt + noise
    return x
```

In practice, 20–50 DDIM steps approach 1000-step DDPM quality. Production defaults now use DDIM or higher-order ODE solvers like DPM-Solver; reaching single-digit steps requires distillation or Flow Matching (Part 2).

### 5.3 Timeline Recap

| Date | Work | Core Contribution | Notes |
| --- | --- | --- | --- |
| 2013–14 | VAE (Kingma & Welling) | Latent generative model + ELBO | Precursor to diffusion |
| 2015 | Sohl-Dickstein et al. | Early diffusion probabilistic model (non-equilibrium thermodynamics) | Toy scale |
| 2019 | Song & Ermon (SMLD) | Score matching + Langevin sampling | Origin of continuous-time view |
| Jun 2020 | **DDPM** | Established $\epsilon$-prediction + simplified MSE; first practical image quality | Pixel space, 1000 steps |
| Oct 2020 | **DDIM** | Non-Markovian sampling: deterministic + step-skipping | Same training, dozens of steps |
| 2020–21 | Song et al. (Score SDE) | Unified DDPM and score matching via SDEs | Probability-flow ODE |

> Systems-level evolution (CFG → Latent Diffusion / SD → DiT → SD3 / FLUX) continues in [Diffusion (Part 2)](01_05_Diffusion进阶.md).

## 6. Summary (Part 1)

- **VAE (§2)**: single-step Encoder + Decoder; mapping $\mathcal N(0,I)$ directly to complex images in one shot is too hard, yielding blurry outputs.
- **DDPM (§3–§4)**: splits generation into $T$ steps—fixed parameter-free forward noising (one-shot closed form for $x_t$), learned $\epsilon_\theta$ trained with MSE, and $T$ sequential reverse denoising steps.
- **DDIM (§5)**: uses forward marginals and additive closure to relax the Markov constraint, cutting sampling to dozens of steps without retraining.
- **Next — [Diffusion (Part 2)](01_05_Diffusion进阶.md)**: this note kept $\epsilon_\theta$ as a black box; Part 2 covers network backbones and production systems (Latent Diffusion / SD + CFG → DiT → Flow Matching / SD3 & FLUX).

## 7. Code Implementation

The runnable implementation follows the §4 three-part skeleton (training + sampling + noise predictor) and swaps in the §5.1 compressed sampling trajectory, with `eta` and `steps` covering both DDIM and DDPM. To keep the demo runnable end-to-end, it uses a minimal setup: a toy U-Net (`28×28 → 14×14 → 7×7` + skip connections + sinusoidal time embedding) on MNIST.

Full notebook: [07_basic_ddim.ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/07_basic_ddim.ipynb) | [colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/07_basic_ddim.ipynb).

On a single T4 GPU, training finishes in ~4 minutes (0.87M parameters, 10 epochs, loss dropping from ~0.09 to ~0.03). Below are DDPM samples (`eta=1, steps=1000`):

<img src="../assets/07-diffusion/fig-10.png" alt="DDPM toy MNIST sampling results" style="width: 465px; max-width: 100%;" />

Roughly 60% of digits are recognizable while the rest are blurry, due to three toy-scale trade-offs:

- **Tiny model**: 0.87M parameters, far below the 5–50M range used for production MNIST diffusion.
- **Short training**: 10 epochs is well short of convergence (typically 50+ epochs).
- **Simplified U-Net**: only 2 down/up levels and no self-attention, limiting long-range spatial modeling.

Every production model in [Diffusion (Part 2)](01_05_Diffusion进阶.md) equals BasicDDIM plus one incremental change:

| Model | Incremental Change | Section |
| --- | --- | --- |
| **LDM / SD** | Replace pixel $x$ with VAE latent + text conditioning + CFG | Part 2 |
| **DiT** | Replace U-Net noise predictor with Transformer | Part 2 |
| **Flow Matching** | Switch target from $\epsilon$-prediction to velocity $v$-prediction, straightening trajectories | Part 2 |
