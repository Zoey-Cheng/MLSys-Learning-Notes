---
title: "05-Diffusion RL vs. LLM RL"
---

# 05-Diffusion RL vs. LLM RL

> **TL;DR**: Compared with LLMs, the GRPO pipeline stays intact—only the per-step output changes from "next token" to "one denoising step." Every other difference follows from this change: logprob switches to Gaussian log-density, KV cache disappears, and the dominant cross-pool transfer flips from weights to trajectories.

- **[Quick Ref — From-Scratch Code]**: Single-step skeleton (§4) | [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/15_diffusion_grpo.ipynb) | [Colab](https://colab.research.google.com/github/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/15_diffusion_grpo.ipynb)

## Overview

This note adapts GRPO to diffusion models (text-to-image and text-to-video) via **Flow-GRPO**, targeting SD3-era flow-matching models (§1.1). Organized around what stays the same vs. what changes relative to LLM RL:

- **§1 Structural Mapping**: diffusion recap and GRPO component mapping
- **§2 How GRPO Works**: rollout, advantage, logprob, loss, and train-infer mismatch
- **§3 Workload Profile**: memory, compute, and data transfer
- **§4 Skeleton**: runnable single-step code

> Reference frameworks: `miles` (LLM RL) and its sister repo `miles_diffusion` (diffusion RL); their differences stem mainly from workload shape.
>
> All numbers come from the SD3 script in `miles_diffusion` (`scripts/run_diffusion_grpo_sd3_hps_sglang.py`): SD3.5-Medium generating `512×512` images, 10 denoising steps, CFG 4.5, LoRA rank 32, fp16 forward passes for both training and inference, 2 colocated GPUs; 8 prompts × 16 images = 128 trajectories per step across 2 optimization windows; scored by HPS (an image-text reward scorer trained on human preferences).
>
> Code revisions: `miles_diffusion` commit `81c7a781` and `sglang` branch `sglang-miles-pin` commit `7b6993a3` (verified 2026-11-14).

## 1. Structural Mapping

### 1.1 Diffusion Recap

A brief refresher on the diffusion primitives used below; full derivations are in [Diffusion (Part 1)](../01_模型基础/01_04_Diffusion基础.md) and [Diffusion (Part 2)](../01_模型基础/01_05_Diffusion进阶.md).

**[DDPM and the Denoising Network]**

Unlike LLMs, which generate token by token, diffusion models use a fixed formula for forward noising and a learned network $f_\theta(x_t,\ t,\ c)$ for reverse denoising. The network takes a noisy image $x_t$, timestep $t$, and text conditioning $c$, and outputs a tensor with the same shape as $x_t$; swapping the backbone from U-Net to DiT leaves the framework unchanged.

Taking **DDPM** as the baseline:

- **Forward noising**: steps via $x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon_t$ (linearly increasing $\beta_t$, $\alpha_t = 1-\beta_t$), collapsing in one jump to $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$. Here $\epsilon \sim \mathcal N(0, I)$, and $\bar\alpha_t = \alpha_1 \cdots \alpha_t$ decays slowly at first, then rapidly toward 0.
- **Reverse denoising**: given only $x_t$, both $x_0$ and $\epsilon$ are unknown, so $f_\theta$ is trained to predict the noise $\epsilon$ rather than the next image.
- **Training vs. inference**: training samples a random $t$, jumps directly from $x_0$ to $x_t$, and runs 1 forward pass per sample under MSE loss. Inference starts from pure noise $x_T$, runs 1 forward pass per step to compute the posterior mean and add noise to sample $x_{t-1}$, and iterates ~1,000 steps to reach $x_0$.

**[DDIM and Flow Matching]**

DDIM swaps only the reverse sampling rule without retraining. SD3 adopts **flow matching**, replacing the noising path with constant-velocity linear interpolation $x_t = x_0 + t\,v$ (each +0.1 increment in $t \in [0, 1]$ covers 10% of the path, with velocity $v = \epsilon - x_0$):

<img src="../assets/15-diffusion-rl/fig-01.png" alt="Comparison of noising paths, step density, and sampling rules across DDPM, DDIM, and flow matching" width="860" />

| Framework | $x_t$ | Network target | Sampling method | Per-step randomness |
| --- | --- | --- | --- | --- |
| DDPM | $\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$ | Noise $\epsilon$ | Step-by-step, ~1,000 steps | Yes (SDE) |
| DDIM | Same as DDPM | Same as DDPM (no retraining) | Step-skipping, tens of steps | No (ODE) |
| Flow matching | $(1-t)\,x_0 + t\,\epsilon$ | Velocity $v$ | Euler: $x \leftarrow x - v\,\Delta t$ | No (ODE) |

- **Training vs. inference**: training samples $t \in [0, 1]$, constructs $x_t$, and uses $v = \epsilon - x_0$ as ground truth; inference follows a fixed $t$ schedule and steps back via $x \leftarrow x - \hat v\,\Delta t$. Because trajectories stay nearly straight, large steps incur little error.

**[Architecture: SD3-Era Models]**

Beyond the DiT backbone, SD3 adds three pieces:

- **VAE**: compresses images into latent space (`512×512` → `[16, 64, 64]`); $x_t$ refers to the latent from here on.
- **Conditioning**: ViT-style patchification splits the latent into image tokens, which concatenate with text tokens (prompt encoded once via 2 CLIP encoders + 1 T5 encoder) for joint DiT attention. The pooled text embedding stays outside the sequence and combines with $t$ to modulate every LayerNorm.
- **Classifier-Free Guidance (CFG)**: runs conditional and unconditional passes each step and amplifies their difference via $\tilde v = v(\varnothing) + w\,\big(v(c) - v(\varnothing)\big)$, doubling inference cost.

<img src="../assets/15-diffusion-rl/fig-02.png" alt="Patchified image tokens and text tokens concatenated into one sequence for DiT, while pooled text embedding and timestep t modulate LayerNorm" width="760" />

### 1.2 Training

Following [Note 01](04_01_RL训练基础.md) §3.0, here is how diffusion SFT and RL map back to LLMs.

**[SFT: Imitating Data]**

| | LLM | Diffusion |
| --- | --- | --- |
| Input | Corpus token sequence | Noisy latent $x_t$, timestep $t$, prompt $c$ |
| Output | Next-token distribution | Predicted velocity $\hat v$ ($\text{noise} - \text{clean image}$) |
| GT | One-hot next token | Actual velocity $\epsilon - x_0$ |
| Loss | Cross-Entropy (CE) | MSE |
| Supervised positions per sample | Every position | Single sampled timestep $t$ |

<img src="../assets/15-diffusion-rl/fig-03.png" alt="How SFT invokes the model: LLM vs. diffusion" width="860" />

Both losses measure distance between model output and ground truth:

$$\text{LLM (Cross Entropy):}\ \mathcal L = -\sum_i \log p_\theta(y_i \mid y_{<i},\ c)$$

$$\text{Diffusion (MSE):}\ \mathcal L = \big\| f_\theta(x_t,\ t,\ c) - (\epsilon - x_0) \big\|^2,\quad x_t = (1-t)\,x_0 + t\,\epsilon$$

- **On-the-fly GT**: from $x_0$, sample $\epsilon$ and $t$ to construct $x_t$ and $\epsilon - x_0$; predicting $\hat v$ is equivalent to estimating the clean image $\hat x_0 = x_t - t\,\hat v$.
- **Same limitation as LLM SFT**: no gradient penalizes artifacts like extra fingers, and objectives like aesthetics lack explicit ground truth.

**[RL: Learning from Scores]**

The pipeline matches LLM GRPO stage for stage; only the per-stage computation changes:

| Stage | Model | LLM | Diffusion |
| --- | --- | --- | --- |
| Rollout | Actor | Generate response token by token | Iteratively denoise from pure noise; record $(x_t, x_{t-1})$ per step |
| Scoring | RM (frozen) | Scalar score for the response | Scalar score for the image |
| KL | Ref (frozen) | Compare token distributions on the same prefix | Compare Gaussian distributions over $x_{t-1}$ given the same $x_t$ |
| Update | Actor (trainable) | 1 forward pass covers the full sequence | 1 forward pass per $(x_t, x_{t-1})$ pair, batched in parallel |

<img src="../assets/15-diffusion-rl/fig-04.png" alt="How RL invokes the model: LLM vs. diffusion" width="860" />

<img src="../assets/15-diffusion-rl/fig-05.png" alt="Left: group-normalized scores across a rollout group produce advantage A; right: logprob measures density height of the realized sample on the Gaussian, and A determines which way mu_theta moves" width="860" />

- **Panel ①**: sample 16 images for the same prompt from independent noise; group normalization yields $A$, shared across all 10 steps of each image.
- **Panel ②**: the model targets mean $\mu_\theta$ and adds fresh per-step noise to reach $x_{t-1}$; smaller deviation gives higher logprob.
- **Loss**: identical formula to LLM GRPO. Omitting scaling factors, substituting Gaussian transitions turns both terms into MSE: the first pulls $\mu_\theta$ toward the sampled step when $A>0$ and pushes it away when $A<0$, while the second regularizes toward ref:

$$A \cdot (x_{t-1}-\mu_\theta)^2 \;+\; \beta \cdot (\mu_\theta-\mu_{\text{ref}})^2$$

- **Update**: trains LoRA only; each step needs its own DiT forward and backward pass—10 passes per image vs. 1 pass per response in an LLM.

## 2. How GRPO Works

Following [Note 02](04_02_算法演化.md) §3.1, a GRPO step has four stages: rollout (§2.1) → reward and advantage (§2.2) → training forward and logprob (§2.3) → loss/update and train-infer correction (§2.4–§2.5).

**Key takeaway**: the loss equation stays unchanged symbol for symbol; only **logprob (§2.3)** is redefined, and the clip range, closed-form KL, and train-infer mismatch fix all follow from it.

### 2.1 Rollout: Trajectories and Pairs

Compared with LLM token generation, diffusion outputs a denoising chain where each step is one RL decision:

<img src="../assets/15-diffusion-rl/fig-06.png" alt="A group of trajectories for the same prompt: LLM vs. diffusion" width="720" />

- **State / action**: `(prompt, x_t)` → $x_{t-1}$ in diffusion vs. `(prompt, generated prefix)` → next token in LLMs.
- **Reward / fixed length**: one scalar score for the final image; step count is fixed at 10, avoiding the long-tail stragglers of Note 03 §3.3.
- **Pairs and experience buffer**: each step $(x_t, x_{t-1})$ is one **pair**—a single training sample analogous to one LLM token position. Rollout stores $(x_t, x_{t-1})$, logprob, and conditioning per step (analogous to LLM `experiences`).

### 2.2 Advantage: Group Normalization

Identical to LLM GRPO: sample a group per prompt and normalize rewards within the group (HPS replaces the RM; nothing else changes):

$$A_i = \frac{R_i - \bar R}{\sigma_R + \varepsilon}$$

Here $\bar R$ and $\sigma_R$ are the group mean and standard deviation, and $\varepsilon$ prevents division by zero.

| | LLM | Diffusion |
| --- | --- | --- |
| Group | $G$ responses for the same prompt | 16 images for the same prompt |
| $R_i$ | RM score for the full response | HPS score for the final image |
| Consumers of $A_i$ | Every token in the response | Every pair in the trajectory |

### 2.3 Logprob

**[LLM Recap]**

Rollout records the log-probability of each sampled token as `old_logp`; after weight updates, training recomputes `new_logp` and passes `ratio = exp(new_logp - old_logp)` into clipping (§2.4). Each update uses three logprobs:

| Logprob | Source |
| --- | --- |
| `old_logp` (denominator) | Saved during rollout, or recomputed in a training forward pass (§2.5) |
| `new_logp` (numerator) | Computed by the actor during the training forward pass |
| `ref` (for KL) | Computed by the ref model during the training forward pass |

**[Diffusion: Computing Logprob]**

Each denoising step splits into two sub-steps:
1. **Target mean**: DiT predicts $\hat v$ and steps to $\mu_\theta = x_t - \hat v\,\Delta t$ ($\Delta t = 0.1$ for 10 steps).
2. **Noise injection**: add elementwise Gaussian noise to obtain $x_{t-1} = \mu_\theta + \sigma_t \epsilon$ ($\epsilon \sim \mathcal{N}(0, I)$, with step-dependent $\sigma_t$).

This is a **Flow-GRPO** modification rather than native flow matching: deterministic ODE sampling has no transition logprob, so switching to an SDE injects per-step noise to produce a tractable density while preserving the same marginal image distribution as the ODE.

> **Quick Ref: ODE vs. SDE Sampling**
> - **ODE** (flow matching, DDIM; §1.1): $x \leftarrow x - \hat v\,\Delta t$, deterministic, identical image from the same $x_T$, **no logprob** (ratio stays trivially 1, preventing learning).
> - **SDE** (DDPM, Flow-GRPO): $x \leftarrow (x - \hat v\,\Delta t) + \sigma_t\epsilon$, different images from the same $x_T$, **has logprob**; LLMs always have softmax probabilities regardless of temperature.

1D example ($\mu = 0.50, \sigma = 0.10$): sampled values `0.50 / 0.60 / 0.80` give Gaussian densities `3.99 / 2.42 / 0.04` and logprobs `1.38 / 0.88 / −3.12`—the farther from $\mu$, the lower the logprob.

<img src="../assets/15-diffusion-rl/fig-07.png" alt="1D example: Gaussian density at three sampled values" width="620" />

An actual latent $x_{t-1}$ has 65,536 elements; we compute the Gaussian log-density elementwise and take the **mean** (keeping values on a per-element scale):

$$\log p(x_{t-1} \mid x_t) = \operatorname{mean}_i \left[ -\frac{(x_{t-1,i} - \mu_i)^2}{2\sigma_t^2} - \log \sigma_t - \tfrac{1}{2}\log 2\pi \right]$$

**[Mapped Back to LLMs]**

| | LLM | Diffusion |
| --- | --- | --- |
| Conditioning → output | Prefix tokens → vocab probability table | Noisy latent $x_t$ → target mean $\mu_\theta$ |
| Sampled action | Single token | Next latent $x_{t-1}$ (65,536 floats) |
| Logprob | Table lookup + log: $\log P(\text{token} \mid \text{prefix})$ | Elementwise Gaussian log-density, averaged: $\log p(x_{t-1} \mid x_t)$ |

<img src="../assets/15-diffusion-rl/fig-08.png" alt="How logprob of a single action is computed: LLM vs. diffusion" width="640" />

### 2.4 Loss

**[Identical Formula]**

The per-pair loss is identical to the per-token loss in LLM GRPO:

$$\mathcal{L} = -\min\big(\rho A,\ \mathrm{clip}(\rho,\,1-\epsilon,\,1+\epsilon)\,A\big) + \beta\,D_{\mathrm{KL}}$$

Here $\rho = \exp(\text{new\_logp} - \text{old\_logp})$ is the policy probability ratio, $A$ is the group-normalized advantage (§2.2), and $D_{\mathrm{KL}}$ is the actor-ref divergence. Substituting Gaussian transitions reduces both terms to MSE (pulling $\mu_\theta$ toward or away from the sampled step based on the sign of $A$, and regularizing toward ref). The formula stays untouched; only the clip range and KL estimator change:

<img src="../assets/15-diffusion-rl/fig-09.png" alt="The loss formula stays identical while clip range and KL estimation change from LLM settings to diffusion settings, with reasons on the right" width="940" />

### 2.5 Train-Infer Mismatch

The denominator of $\rho$ should ideally be the inference engine's sampling probability, but in practice three gaps separate rollout from the current training policy (Note 04, Train-Infer Consistency):

<img src="../assets/15-diffusion-rl/fig-10.png" alt="Four logprobs and three gaps: engine mismatch, rollout-to-step-start lag, and intra-step drift; recomputed rho covers only intra-step drift while bypass rho spans all three" width="860" />

> Numbers come from the MoE reference task in Note 04 (expert routing flips can inflate gap ① by ~2 orders of magnitude); dense models diverge much less, and diffusion has not been directly benchmarked here.

| Gap | Cause | Magnitude |
| --- | --- | --- |
| ① Engine mismatch | Norm ops run internally in fp32, but engines downcast to low precision at different points | Largest (KL ≈ 0.0136) |
| ② Rollout-to-step-start lag | Rollout runs a few batches ahead (0 in synchronous mode) | Comparable to ③ |
| ③ Intra-step drift | Multiple gradient updates on the same batch | KL ≈ 1e-5 per weight version |

Both stacks let you choose either recomputed `old_logp` or `rollout_logp` as the denominator; **the only difference is how gap ① is corrected**.

**[LLM: Multiplicative Correction]** — scale the loss by importance weight $w$

Exponentiating the single-token logprob difference yields the exact density ratio $w$ (denoting the training distribution as $p_\theta$ and the inference sampling distribution as $q$). Detached from gradients and applied outside the §2.4 clip loss (called *decoupled* in Note 04), $w$ reweights samples from $q$ back to $p_\theta$ to eliminate gap ①:

$$w = \exp(\text{old\_logp} - \text{rollout\_logp}) = \frac{p_\theta(a)}{q(a)},\qquad \mathbb{E}_{p_\theta}[f] = \mathbb{E}_{q}\big[w\,f\big]$$

$$\mathcal{L} = -\frac1B\sum_j w_j \min\big(\rho_j A_j,\ \mathrm{clip}(\rho_j)\,A_j\big)$$

**[Diffusion: Multiplicative Correction Breaks Down]**

Because diffusion logprob averages across $N=65{,}536$ elements (§2.3), exponentiating the difference yields the $N$-th root rather than the true transition density ratio:

$$\exp(\text{old\_logp} - \text{rollout\_logp}) = \Big(\prod_i \frac{p_i}{q_i}\Big)^{1/N} = \Big(\frac{p_\theta(x_{t-1})}{q(x_{t-1})}\Big)^{1/N}$$

- **Exact product collapses**: using the unaveraged exact density ratio $\prod_i p_i/q_i$, a `1e-4` per-element log-density discrepancy summed across 65,536 elements puts $w$ in $e^{\pm 6.5}$ (5 orders of magnitude); in a $w$-weighted batch average, a single sample with $w=700$ takes ~80% of the weight, collapsing the effective batch size to 1.
- **Why LLMs avoid this**: $w$ is computed per token (a 1D distribution); multiplying across an entire LLM response collapses the same way.

**[Diffusion: Additive Correction]** — debias the gradient directly

Keeping uniform sample weights, we subtract the mean score bias under the sampling distribution (for Gaussians, $\nabla_\theta \log p_\theta(x) \propto x - \mu_\theta$, the pull/push direction from §1.2):

$$\nabla_\theta \log p_\theta(x_{t-1}) \;\longrightarrow\; \nabla_\theta \log p_\theta(x_{t-1}) - \underbrace{\nabla_\theta \log p_\theta(\mu_q)}_{\text{mean score under sampling dist (}0\text{ on-policy)}}$$

<img src="../assets/15-diffusion-rl/fig-11.png" alt="Under on-policy sampling, score vectors cancel in expectation; under engine sampling, their mean points along mu_q - mu_theta" width="860" />

- **Subtracted term**: the amber vector $\mu_q - \mu_\theta$ (engine mismatch; 0 when on-policy); rollout returns $\mu_q$ and the training forward pass already computes $\mu_\theta$, so the difference plugs straight into the gradient.
- **Implementation and caveat**: `miles` uses `--loss-type score_centering` for LLMs, while on the diffusion side see fork [PR #298](https://github.com/radixark/miles_diffusion/pull/298); this centers the gradient without reweighting the sampling distribution, so it is not equivalent to multiplicative correction.

## 3. Workload Profile

Placement follows Note 03 (Train-Infer Coordination): colocated synchronous pools time-share GPUs, while disaggregated asynchronous pools run concurrently on separate GPU groups. Benchmarks: LLM uses Note 03's Qwen3-30B-A3B (16×B200); diffusion uses the SD3 setup from the Overview (2.5B DiT, ~8B total, 2 GPUs). Memory and compute figures are model-level totals, independent of GPU count:

| Dimension | LLM RL | Diffusion RL | Details |
| --- | --- | --- | --- |
| Peak memory | Update (heavy training state) | Rollout (resident text encoders) | §3.1 |
| Compute | Token-by-token, long-tail stragglers | Full-sequence recompute per step, fixed-length & uniform | §3.2 |
| Dominant transfer | Weight sync (61 GB) | Trajectories (~1 GB per batch) | §3.3 |

### 3.1 Memory

Static weights equal parameter count × dtype size in both stacks; differences lie in dynamic growth and training state size:

| Stage | LLM | Diffusion |
| --- | --- | --- |
| Rollout | Inference weights 61 GB + **KV cache ~100 GB (scales with concurrency × length)** | DiT 5 GB + **text encoders 11 GB** + VAE 0.2 GB + activations (scale with resolution); **no KV** |
| Scoring | RM (external service) | HPS ~2 GB |
| Training forward | Actor bf16 61 GB (reusing rollout logprobs discouraged) + ref 61 GB | Reuses 5 GB update base if recomputing (typically skipped by reusing rollout logprobs); ref runs inside update |
| Update | Actor training state 488 GB (bf16 61 + grads/optimizer 427) + activations | Frozen 5 GB base (doubles as ref) + tens of MB of LoRA weights + activations |

> Data-dependent memory: forward+backward = large (saved activations); autoregressive inference = large (KV cache); no-grad forward = negligible (freed layer by layer).

Under colocated execution, stages time-share GPUs and hit opposite memory peaks:

<img src="../assets/15-diffusion-rl/fig-12.png" alt="Per-stage memory footprint stacked by weights, gradients/optimizer states, and KV/activations: LLM peaks at update (488 GB), while diffusion peaks at rollout (16 GB)" width="860" />

**[Rollout: Dynamic Growth Shifts]**

- **LLM**: KV cache accumulates across decode steps.
- **Diffusion**: nothing accumulates across steps, leaving only ephemeral per-step activations (~100 MB peak, reaching GB scale only for video with tens of thousands of tokens). The 11 GB text encoders encode $c$ once upfront and stay resident.

**[Update: What Each Storage Bucket Scales With]**

Weights and optimizer states remain resident; gradients are freed after each step, and activations are freed after backward.

| Storage bucket | Scales with | LLM (full-param) | Diffusion (LoRA-only) |
| --- | --- | --- | --- |
| Actor weights | Full model | 61 GB | 5 GB base + tens of MB LoRA |
| Ref weights | Full model | Separate 61 GB copy | Reuses frozen base (0 extra) |
| Gradients, optimizer, fp32 master copy | **Trainable params** | 427 GB | ∝ LoRA (tens of MB) |
| Activations | **Full backbone** × tokens | Large | Same (does not shrink with LoRA) |

- **ZeRO-3**: shards 61 + 427 GB across 8 GPUs → 61 GB/GPU (Note 03); **ref = starting weights**: full-param LLM RL must keep a separate copy, whereas diffusion's frozen base is already the starting point.

**[Colocated Idle State]** (skip offloading if VRAM suffices to avoid transfer overhead)

| Active stage | Idle (LLM) | Idle (Diffusion) |
| --- | --- | --- |
| Rollout | Training state 488 GB + ref 61 GB | Training base 5 GB |
| Update | Inference weights 61 GB + KV ~100 GB | Full engine stack 16 GB (DiT + text encoders + VAE) |

> **Quick Ref: HPS (Human Preference Score)**
> Acts as the reward model (analogous to an LLM RM): a CLIP (ViT-H, 2 GB) backbone outputs the inner product of image and prompt embeddings as a scalar; fine-tuning on human preference data shifts the score from image-text alignment to human preference. Can be swapped for PickScore, VLM-as-a-judge, or rule-based OCR scores.

### 3.2 Compute

Unlike LLM inference, which splits into prefill and decode (see [Inference Fundamentals](../05_推理优化/05_01_推理基础.md), where decode computes 1 token per step via KV cache), diffusion has no decode phase:

<img src="../assets/15-diffusion-rl/fig-13.png" alt="What one forward pass computes: LLM decode vs. diffusion denoising" width="760" />

**[Rollout]**

| Per trajectory | LLM | Diffusion |
| --- | --- | --- |
| Forward passes | Equal to response length | 10 steps × 2 CFG branches = 20 passes |
| Tokens per pass | 1 | All 1,357 (recomputed) |
| Long tail / VAE decode | Long tail / none | Uniform / 1 decode at end (on engine) |

> **CFG ×2 (§1.1)**: every rollout, update, and ref forward pass runs both conditional and unconditional branches (backward differentiates through both to reproduce $\tilde v$ for logprob); the table below omits this ×2 factor.

- **Uniform latency**: fixed once step count and resolution are configured—no long-tail stragglers (Note 03 §3.3); for video, token count and HPS calls scale linearly with frame count.

**[Training]**

| Per trajectory | LLM | Diffusion |
| --- | --- | --- |
| Training forward: `old_logp` / `ref` | 1 pass each | None (uses rollout) / 1 per step inside update |
| Update forward + backward | 1 pass | 1 pass per step (10 total) |
| Scoring | 1 RM pass | 1 HPS pass |

- **Heavier training**: LLMs cover the full sequence in 1 forward pass, whereas diffusion needs 1 independent pass per step (10 per image). Batching steps cuts wall-clock time without reducing total FLOPs; disaggregation likewise leaves FLOPs unchanged, and async only hides idle wait time (see [Note 03](04_03_训推协同.md) §4).

### 3.3 Transfer

Two payloads cross the boundary: trajectories (inference → training) and weights (training → inference). Unlike Note 03 where weights dominate, diffusion flips the ratio:

<img src="../assets/15-diffusion-rl/fig-14.png" alt="Dominant cross-pool transfer flips: weight sync in LLM RL vs. trajectories in diffusion RL" width="760" />

- **Heavy trajectories**: every $(x_t, x_{t-1})$ pair must be sent back—8 MB per trajectory (11 latents + pos/neg conditioning), ~1 GB per 128-trajectory batch; for video, trajectory size scales with frame count and reaches GBs even for small batches.
- **Light weights**: only LoRA $A$ and $B$ matrices sync; even full DiT is just 5 GB.
- **Colocated vs. disaggregated**: changes only weight sync (same-GPU handoff vs. NCCL); trajectories always cross process boundaries.

## 4. Code: Skeleton of a Single Step

The §2 algorithm decomposes into three layers; runnable code is in [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code_en/15_diffusion_grpo.ipynb).

```
grpo_step                            Main loop: rollout → score → normalize → update
 ├── rollout                         Sampling (no grad); records old_logp
 └── update loop                     One forward pass per step (with grad) for new_logp
      └── cfg / sde_step / log_prob  Shared primitives
```

**[Primitives: One Denoising Step and Its Logprob]** | §2.3

```python
def cfg(dit, x, sigma, cond, null_cond, w=4.5):
    """CFG: run conditional and unconditional passes and scale their difference by w (2 forwards per call)."""
    v_pos, v_neg = dit(x, sigma, cond), dit(x, sigma, null_cond)
    return v_neg + w * (v_pos - v_neg)


def sde_step(v, x, sigma, sigma_next, noise_level=0.7):
    """One denoising step: compute target mean mu, then add noise to sample x_prev.

    Returns x_prev, mu (both shape (B,16,64,64)), and std (scalar).
    """
    dt  = sigma_next - sigma                                 # negative; clock moves toward 0
    std = noise_level * (sigma / (1 - sigma)).sqrt() * (-dt).sqrt()
    mu  = x + v * dt                                         # omits SDE drift correction term
    return mu + std * torch.randn_like(mu), mu, std


def log_prob(x_prev, mu, std):
    """Gaussian log-density averaged over non-batch dims -> (B,)."""
    ll = -((x_prev - mu) ** 2) / (2 * std ** 2) - torch.log(std)
    return ll.mean(dim=(1, 2, 3))                            # mean over 65,536 elements, not sum
```

This `mean` has two direct consequences: clip tightens to `1e-4` (§2.4), and multiplicative correction breaks down (§2.5).

**[① Rollout: Sample G Trajectories and Record Every Step]** | §2.1

```python
@torch.no_grad()
def rollout(dit, cond, null_cond, sigmas, G=16, n_steps=10):
    """Sample G trajectories for one prompt.

    Returns traj (length n_steps, each item (x_t, x_prev, old_logp)) and final latent (G,16,64,64).
    """
    x, traj = torch.randn(G, 16, 64, 64) * sigmas[0], []
    for i in range(n_steps):
        v = cfg(dit, x, sigmas[i], cond, null_cond)          # full pass over all 1,357 tokens
        x_prev, mu, std = sde_step(v, x, sigmas[i], sigmas[i + 1])
        traj.append((x, x_prev, log_prob(x_prev, mu, std)))  # record old_logp on the fly
        x = x_prev                                           # entire input changes; nothing to cache
    return traj, x
```

**[②③⑤ One Step: Score, Normalize, and Update]** | §2.2, §2.4

```python
def grpo_step(dit, opt, cond, null_cond, sigmas, eps=1e-4, beta=0.01):
    traj, x0 = rollout(dit, cond, null_cond, sigmas)
    R = hps(vae.decode(x0))                                  # ② score: one scalar per trajectory
    A = (R - R.mean()) / (R.std() + 1e-4)                    # ③ group-normalize; shared across 10 steps

    loss = 0
    for i, (x_t, x_prev, old_logp) in enumerate(traj):       # ⑤ one step = one training sample
        v = cfg(dit, x_t, sigmas[i], cond, null_cond)        # actor forward (with grad)
        _, mu, std = sde_step(v, x_t, sigmas[i], sigmas[i + 1])

        with torch.no_grad(), dit.disable_adapter():         # ref = base model with LoRA disabled
            v_ref = cfg(dit, x_t, sigmas[i], cond, null_cond)
            _, mu_ref, _ = sde_step(v_ref, x_t, sigmas[i], sigmas[i + 1])

        ratio = (log_prob(x_prev, mu, std) - old_logp).exp() # denominator from rollout, not recomputed
        surr  = torch.min(ratio * A, ratio.clamp(1 - eps, 1 + eps) * A)
        kl    = ((mu - mu_ref) ** 2).mean(dim=(1, 2, 3)) / (2 * std ** 2)   # closed-form
        loss  = loss + (-(surr - beta * kl)).mean()

    loss.backward(); opt.step(); opt.zero_grad()
```

## 5. Summary

**Structure (§1–§2)**: the GRPO skeleton stays intact; only the per-step output switches from "next token" to "one denoising step."

| Component | LLM RL | Diffusion RL |
| --- | --- | --- |
| Output per step | Next token | One denoising step (cleaner latent) |
| One training sample | Single token position | Single pair $(x_t, x_{t-1})$ |
| Logprob | Vocab lookup + log | Gaussian log-density averaged over 65,536 elements |
| Clip range | 0.2 | 1e-4 |
| KL computation | Sample-based estimator | Closed-form for equal-variance Gaussians |
| Engine mismatch fix | Multiply loss by importance weight | Multiplicative collapses; subtract gradient bias |
| Default ratio denominator | Recomputed during training | Reused from rollout buffer |
| Always has logprob? | Yes (softmax probabilities) | Only under SDE sampling |

**Scheduling Mapping (§2, §3)**: matching the step table in Note 03 (Train-Infer Coordination), every slot stays in place while its contents change:

| Stage | LLM GRPO (Note 03) | Diffusion (estimated from config) |
| --- | --- | --- |
| ① Rollout | Actor inference engine | Actor inference engine (`sgl-d`) |
| ② Reward | RM | HPS |
| ③ Advantage | CPU, broadcast to tokens | CPU, broadcast to pairs |
| ④ Update prep | Ref forward, recompute `old_logp` | None (reuses cached rollout logprobs; §2.5) |
| ⑤ Update | Training engine | Training engine (loads DiT only, includes ref) |
| Weight sync | Full weights | LoRA weights only |

<img src="../assets/15-diffusion-rl/fig-15.png" alt="The five stages of a single GRPO step adapted to diffusion" width="820" />

- **`sgl-d`**: shorthand for SGLang's diffusion inference stack (`srt` is the LLM stack in the same repo).

**Workload (§3)**:
- **Compute and latency**: each rollout forward shifts from 1 token to all 1,357 tokens; fixed step count eliminates long-tail stragglers.
- **Memory and transfer**: dynamic rollout memory shifts from KV cache to activations, moving peak memory from update to rollout; dominant cross-pool transfer flips from weight sync to trajectories.
