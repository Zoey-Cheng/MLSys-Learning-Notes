---
title: "05-Diffusion (下): 从 Latent Diffusion 到 DiT / FLUX"
---

# 05-Diffusion (下): 从 Latent Diffusion 到 DiT / FLUX

> **TL;DR**：补齐 diffusion 的噪声网络 backbone，串起两代文生图产品：**U-Net 时代**（LDM / SD1.x / SDXL = U-Net + latent + cross-attn + CFG）→ **Transformer 时代**（DiT → MMDiT，SD3 / FLUX 再把训练目标从 $\epsilon$ 换成 $v$）。

- **[Quick Ref — 手写 code]**：MiniSD (§2.5) + MiniFLUX (§4.2) ｜ [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/10_mini_sd_flux.ipynb) ｜ [colab](https://drive.google.com/file/d/1f3LFn-5BRBN_ED6DBPwcMd81wxUtSf-G/view?usp=sharing)
  - MiniSD = `BasicDDIM` + 三处框架 diff（U-Net 主干只调用不展开）；MiniFLUX = 换 $v$-prediction + 手写 DiT / MMDiT block
- **[面试重点]**：文本条件注入演化（cross-attn → 拼接）、DiT & MMDiT 结构、Flow Matching 直线路径
- **前置地基**：DDPM / DDIM（[01_04_Diffusion基础.md](01_04_Diffusion基础.md)）｜ Transformer / LLaMA（[01_01_Transformer.md](01_01_Transformer.md)）｜ ViT / LLaVA（[01_03_VLM.md](01_03_VLM.md)）

## 前言

Diffusion 的实现分两层。上篇 [01_04_Diffusion基础.md](01_04_Diffusion基础.md) 只做了框架层最小核 **BasicDDIM**，把噪声网络 $\epsilon_\theta$ 当黑盒；本篇两层同步演进，组合成两代产品：

- **U-Net 时代（SD1.x / SDXL）**：§1 U-Net backbone + §2 LDM 框架三增量（latent + cross-attn + CFG）
- **Transformer 时代（SD3 / FLUX）**：§3 DiT → MMDiT backbone + §4 Flow Matching 目标（$\epsilon \to v$）

主干怎么换，网络签名始终是三输入函数 $\epsilon_\theta(z_t, t, c)$：带噪图 $z_t$（U-Net 为空间 tensor，Transformer 经 conv 切 patch 为 token）、时间步标量 $t$、文本条件 $c$（§2.2 起引入）。

**符号约定**：$x$ 为像素图；$z = \text{VAE.encode}(x)$ 为 VAE latent（§2.1）；下标为时刻（$z_0$ 干净图，最大 $t$ 纯噪声）。

## 1. 基础 backbone: U-Net

SD1.x / SDXL 沿用医学图像分割架构 **U-Net**（Ronneberger et al., 2015）作为噪声预测网络 $\epsilon_\theta$。

> 只关注 FLUX / SD3 一系可跳过 §1.2–§1.3 的 U-Net 细节。

### 1.1 原始 U-Net

原始 U-Net 是纯 CNN 对称 Encoder–Decoder + 同层 skip connection（外形呈 U 形），**无 attention、无归一化层（BN/GN）、无任何条件注入**：

<img src="../assets/10-diffusion-2/fig-01.png" alt="image-20260705195021031" style="width: 621px; max-width: 100%;" />

- **每层两步**：两次 `Conv 3×3 + ReLU`（valid padding 每次空间 `-2`：`572→570→568`）；encoder 用 `Max Pool 2×2`（空间 `÷2`），decoder 用 `Up-Conv 2×2`（空间 `×2`）。
- **Skip connection（copy & crop）**：encoder 第 $i$ 层特征图中心裁剪后沿通道 concat 到 decoder 第 $i$ 层，让高分辨率细节绕过底部直达解码端、与底部全局语义融合。valid padding 下两端尺寸不同（`568×568` vs `392×392`），故需 crop；SD 改 same padding 后直接 concat。
- **通道规律**：encoder 逐级翻倍（`64→128→256→512→1024`），decoder 逐级减半，空间换语义深度。

<img src="../assets/10-diffusion-2/fig-02.png" alt="image-20260710155447599" style="width: 626px; max-width: 100%;" />

### 1.2 从原版到 SD 的改造

SD 保留 U 形 Encoder–Decoder + skip 骨架，只改造每层内部单元：将「两次普通卷积」升级为 **ResNet + Transformer + 双条件注入** 的 CNN/Transformer 混合体。

<img src="../assets/10-diffusion-2/fig-03.png" alt="image-20260705190818147" style="width: 920px; max-width: 100%;" />

### 1.3 SD U-Net 详细结构

网络保持三输入一输出签名，三路信号分流注入，使每层同时整合去噪幅度（$t$）与生成语义（$c$）：

<img src="../assets/10-diffusion-2/fig-04.png" alt="image-20260706153008434" style="width: 318px; max-width: 100%;" />

- **主数据流 $z_t$**：图像特征贯穿全网
- **时间 $t$**：注入每个 **ResNet Block**
- **文本 $c$**：注入每个 **Transformer Block**

<img src="../assets/10-diffusion-2/fig-05.png" alt="image-20260706235704241" style="width: 742px; max-width: 100%;" />

**[① ResNet Block：注入时间步 $t$]**

<img src="../assets/10-diffusion-2/fig-06.png" alt="sd_resnet_block_shared_vs_perblock" style="width: 713px; max-width: 100%;" />

标量 $t$（shape `[B]`）经四步注入第一次卷积的输出 `[C, H, W]`：

1. **Sinusoidal 位置编码**：标量 $t \to$ `[320]`
2. **全网共享 MLP**：`Linear → SiLU → Linear` $\to$ `[1280]`（维度借鉴主干 channel 数，非硬约束）
3. **逐 block 独立 Linear**：`[1280] → [C]`，对齐本层通道数
4. **Broadcast 相加**：reshape 成 `[C, 1, 1]` 加到 `[C, H, W]`

噪声程度是全局量，同通道内所有空间位置加同一标量。共享 PE + MLP 提取通用时间表示，各 block 独立投影按层适配去噪粒度（大 $t$ 出粗轮廓，小 $t$ 修细纹理）。

**[② Transformer Block（Spatial Transformer）：Self-Attention + Cross-Attention]**

面向 2D 特征图走「flatten → attention → 折回」三段式，思路同 §3.1 DiT patchify。先把 `[C, H, W]` flatten 为 `[H·W, C]`（如 `32×32 → 1024` tokens），attention 后再折回 `[C, H, W]` 接回 CNN。

<img src="../assets/10-diffusion-2/fig-07.png" alt="image-20260706235949658" style="width: 655px; max-width: 100%;" />

内部两层 attention 仅 **Q/K/V 来源**不同：

- **Self-Attention**：Q/K/V 全来自图像 token
- **Cross-Attention**：Q 来自图像 token，**K/V 来自 CLIP 文本条件 $c$**（`[77, 768]`）

<img src="../assets/10-diffusion-2/fig-08.png" alt="image-20260705191835739" style="width: 725px; max-width: 100%;" />

**[SD 1.5 各层配置]**

| 层级    | 空间分辨率 | 通道数 | Down Block         | Up Block           | 有 Transformer？            |
| ------- | ---------- | ------ | ------------------ | ------------------ | --------------------------- |
| Level 1 | 64×64      | 320    | ResNet×2 + Trans×2 | ResNet×3 + Trans×3 | ✓                           |
| Level 2 | 32×32      | 640    | ResNet×2 + Trans×2 | ResNet×3 + Trans×3 | ✓                           |
| Level 3 | 16×16      | 1280   | ResNet×2 + Trans×2 | ResNet×3 + Trans×3 | ✓                           |
| Level 4 | 8×8        | 1280   | ResNet×2           | ResNet×3           | ✗                           |
| Mid     | 8×8        | 1280   | —                  | —                  | ✓ (ResNet + Trans + ResNet) |

- **Up 比 Down 多 1 个 ResNet（3 vs 2）**：用于融合 skip concat 后翻倍的通道。
- **Level 4 无 Transformer**：最低分辨率 `8×8` 不接文本 cross-attention。

### 1.4 短板

2023 年起 U-Net 被标准 Transformer（DiT，§3.1）替换，原因有三：

- **CNN 先验在 latent 上收益小**：局部性与平移等变针对像素设计，而 latent 已是压缩特征。
- **结构不规则**：各层 ResNet/Transformer 数量与 cross-attn 分布全靠启发式，缺少 Transformer 式的统一 scaling law。
- **难扩展**：多分辨率金字塔放大成本高（SDXL ~2.6B 已达实用上限），不如 Transformer 直接堆 block。

## 2. Latent Diffusion / Stable Diffusion

> U-Net 时代代表产品线；Latent Diffusion（Rombach et al., 2021.12）开源版即 **Stable Diffusion**。

直接在 `512×512×3` 像素空间跑 $T$ 步 diffusion 算力过高。基于 [01_04](01_04_Diffusion基础.md) `BasicDDIM` + U-Net，产品化只需补齐三处增量：

| 缺什么   | 增量                 | 核心作用                           |
| -------- | -------------------- | ---------------------------------- |
| **算力** | §2.1 搬进 VAE latent | 维度降至 ~1/48，消费级显卡可跑     |
| **文本** | §2.2 文本条件        | CLIP 编码文本 → cross-attn 注入    |
| **服从度** | §2.3 CFG           | 条件/无条件差分外推，放大文本服从度 |

### 2.1 搬进 VAE latent 空间

复用上篇 §2.3 的 VAE，但**只用编解码器做像素 ↔ 低维特征压缩，生成交给 diffusion**：

<img src="../assets/10-diffusion-2/fig-09.png" alt="image-20260711114650024" style="width: 703px; max-width: 100%;" />

- **维度降至 ~1/48**：从 `512×512×3` 像素搬到 `64×64×4` latent，算力大降，直接让 SD 可在消费级显卡运行。
- **职责分离**：VAE 预训练后冻结，负责高频像素细节重建；diffusion 只在 latent 空间建模分布。
- **改进版 VAE**：loss 额外强化重建清晰度（保高频纹理）；encoder 为 `ResNet + 3× stride-2 Conv + bottleneck attention`。

> 同一「低维空间计算」思路：LDM 压缩空间维，LoRA 用低秩 `nn.Linear` 乘积 $A\cdot B$ 压缩权重更新维。

### 2.2 文本条件：cross-attention

**[两步接线]**

- **文本 → $c$**：prompt 过 **CLIP text encoder** 得 `[T, 768]` 向量序列。因 CLIP 经图文对比预训练（[01_03](01_03_VLM.md) §1.3），文本嵌入天然对齐视觉语义，diffusion 无需从头学图文映射（SD1.x 用 CLIP ViT-L/14，SD2.x 换 OpenCLIP，SDXL 拼双编码器）。
- **$c$ → 网络**：按 §1.3 ② 经 U-Net cross-attention 注入（Q 来自图像 latent，K/V 来自 $c$）。签名变为 $\epsilon_\theta(z_t, t, c)$，训练与采样循环不变。

**[为什么是 cross-attention]**

Cross-attention 即 2017 原版 Transformer 的 encoder–decoder 注意力（decoder-only LLM 无此层）。同是图文融合，VLM 主流与 SD 路径不同：

|          | VLM 主流（[01_03](01_03_VLM.md) LLaVA 范式 C） | SD (LDM)                              |
| -------- | ---------------------------------------------- | ------------------------------------- |
| 主干     | Decoder-only LLM（token 序列）                 | SD U-Net（2D spatial latent，图像即主干） |
| 图文交互 | Vision → MLP → **拼接进文本序列**做 self-attn  | U-Net 内插 **cross-attention 层**     |
| 选型原因 | 序列拼接信息无损、训练稳、数据省               | 空间 tensor 无自然拼接位，只能 cross-attn |

VLM 早期（Flamingo、Qwen-VL v1，见 [01_03_VLM.md](01_03_VLM.md) §1.4 范式 A）也曾尝试 cross-attn 但最终淘汰。**SD1.x / SDXL 沿用 cross-attn 仅受限于 U-Net 无法做序列拼接**；到 §3 主干换成 Transformer 后，序列拼接重新可行。

### 2.3 CFG（Classifier-Free Guidance）

单靠注入 $c$ 对 prompt 的服从度偏弱。CFG（Ho & Salimans, 2021）每步做有条件 $\epsilon(c)$ 与无条件 $\epsilon(\varnothing)$ 两次预测，取差分（文本修正方向）并放大 $w$ 倍外推：

$$
d = \epsilon_\theta(x_t,t,c) - \epsilon_\theta(x_t,t,\varnothing)
$$

$$
\tilde\epsilon = \epsilon_\theta(x_t,t,\varnothing) + w\cdot d
$$

$w=1$ 退回普通条件预测；$w>1$ 沿文本方向过量外推（SD 默认 `w ≈ 7.5`，过高会过饱和、降多样性）。

- **训练**：约 10% 概率把 $c$ 置空为 $\varnothing$，同一网络同时学会两种模式。
- **采样与代价**：每步跑两次前向，**推理开销 ×2**。
- **Negative prompt**：同一公式，将 $\varnothing$ 换成负面词 $c_{\text{neg}}$（如 `"blurry, low quality, extra fingers"`），$d$ 即指向「远离 $c_{\text{neg}}$、朝向 $c$」。

### 2.4 整体结构

整合 §1 U-Net 与 §2.1–§2.3 三增量即 SD1.x 全貌，**只有 U-Net 从零训练**：

<img src="../assets/10-diffusion-2/fig-10.png" alt="image-20260707150103221" style="width: 878px; max-width: 100%;" />

| 模块              | 参数量 | 职责                                     | 训练状态     |
| ----------------- | ------ | ---------------------------------------- | ------------ |
| CLIP Text Encoder | ≈123M  | 文本 → 语义向量 $c$（§2.2）              | 预训练冻结   |
| U-Net             | ≈860M  | latent 空间双条件（$t, c$）去噪（§1）    | **从零训练** |
| VAE               | ≈84M   | 像素 ↔ latent（§2.1）；推理仅用 decoder  | 预训练冻结   |

### 2.5 简化代码：MiniSD

相比上篇 §7 `BasicDDIM`：框架层叠 3 处 diff（§2.1–§2.3），噪声网络 $\epsilon_\theta$（SD U-Net）只调不展开。全篇代码约定 `# ←` 为相对基线的新增行：

```python
# ---- 训练 step (vs 上篇 §4.1) ----
def train_step_sd(x0_pixel, prompt, model, vae, text_enc):
    z0 = vae.encode(x0_pixel).detach()          # ← latent: 像素 → latent（VAE 冻结，§2.1）
    c  = text_enc(prompt)                       # ← 条件: 文本 → 条件向量（§2.2）

    B = z0.size(0)
    drop = (torch.rand(B) < 0.1).view(B, 1, 1)  # ← CFG: 条件 dropout 10%（§2.3）
    c    = torch.where(drop, null_c, c)         #        换成 null 条件

    t   = torch.randint(0, T, (B,))
    eps = torch.randn_like(z0)
    a   = abar[t].view(B, 1, 1, 1)
    zt  = a.sqrt() * z0 + (1 - a).sqrt() * eps  # 加噪公式和上篇 §4.1 一字不差，只是 x → z
    eps_pred = model(zt, t, c)                  # ← 条件: ε_θ 多接一个 c
    return F.mse_loss(eps_pred, eps)

# ---- 采样 step (vs 上篇 §5.2 DDIM，这里为简洁写 DDPM 版) ----
@torch.no_grad()
def sample_sd(model, vae, text_enc, prompt, shape, w=7.5):
    c = text_enc(prompt)                         # ← 条件: 文本 → 条件向量
    z = torch.randn(shape)                       # 同上篇，只是起点在 latent 空间
    for t in reversed(range(T)):
        t_batch = torch.full((shape[0],), t, dtype=torch.long)
        eps_c  = model(z, t_batch, c)            # ← 条件: 条件预测（多接 c）
        eps_un = model(z, t_batch, null_c)       # ← CFG: 无条件预测（多一次前向）
        eps    = eps_un + w * (eps_c - eps_un)   # ← CFG: 外推（§2.3 公式）
        # 之后 mean / 方差项和上篇 §4.2 完全一样
        mean = (z - (1 - alphas[t]) / (1 - abar[t]).sqrt() * eps) / alphas[t].sqrt()
        z = mean + (betas[t].sqrt() * torch.randn_like(z) if t > 0 else 0)
    return vae.decode(z)                          # ← latent: latent → 像素
```

相对 `BasicDDIM` 三处改动：

- **搬进 latent**：`(B, 3, 512, 512) → (B, 4, 64, 64)`，省算力、公式不变。
- **注入文本**：$\epsilon_\theta(z_t, t, c)$，U-Net 每块插 CLIP cross-attn（[01_03](01_03_VLM.md)）。
- **CFG**：训练 10% drop + 采样双前向外推，**推理开销 ×2** 换取服从度。

训练/采样循环与 `model` 内部解耦，§3 换 Transformer 仅需替换 `model`。

## 3. 进阶 backbone: Transformer 系列

针对 §1.4 的 U-Net 短板，2023 起 backbone 分两步迁至 Transformer：

- **§3.1 DiT**：U-Net → 标准 Transformer（conv patchify + adaLN-Zero）
- **§3.2 MMDiT**：文本 cross-attn → 序列拼接 + 联合 self-attn（与 VLM 主流合流）

### 3.1 DiT

DiT（Peebles & Xie, 2023）把 $\epsilon_\theta$ 整体换成标准 Transformer。生成工程栈由此与 LLM / ViT 对齐，可直接复用 [01_01_Transformer.md](01_01_Transformer.md) 与 [01_03_VLM.md](01_03_VLM.md)。

DiT 仍跑在 §2 latent 上，三输入签名 $\epsilon_\theta(z_t, t, c)$ 不变，仅**原论文针对 ImageNet 1000 类生成**（$c$ 为类别标签、无 text encoder；文生图见 §3.2）：

- **$z_t$**：VAE latent（如 `32×32×4`）经 conv patchify + 2D sin-cos PE 变 token（同 ViT；注意 VAE 只做压缩，不做 token 化也不带 PE）。
- **$t$ 与 $c$**：$t$ 沿用 §1.3 sinusoidal + MLP，$c$ 查类别 embedding 得单向量，两者相加合成条件向量走 adaLN-Zero。

<img src="../assets/10-diffusion-2/fig-11.png" alt="image-20260707161929279" style="width: 750px; max-width: 100%;" />

对照 LLaMA / ViT / DiT（均将输入转为 `[B, T, d]` 过 $N$ 层 Transformer block）：

| 阶段 | LLaMA（[01_01](01_01_Transformer.md)） | ViT（[01_03](01_03_VLM.md)） | DiT |
| --- | --- | --- | --- |
| **入口** | tokenizer → id 查 embedding | 像素图 conv patchify | **VAE latent** conv patchify + 2D sin-cos PE |
| **主干** | $N$ 层 causal block | $N$ 层双向 block | $N$ 层双向 block + **adaLN-Zero** |
| **出口** | LM head 逐位出 logits | 取 `[CLS]` 过分类头 | Final Layer 逐 patch 投回 latent（$\hat\epsilon$ / $\hat v$） |

<img src="../assets/10-diffusion-2/fig-12.png" alt="image-20260707162035606" style="width: 832px; max-width: 100%;" />

**[adaLN-Zero]**

U-Net 时代 $t$ 走 broadcast 加法、$c$ 走 cross-attn；DiT 将合成条件向量通过 **adaLN-Zero**（自适应 LayerNorm + 零初始化）注入每个 block：

1. 从条件向量 $c$ 回归 6 组调制参数（`shift / scale / gate` × 2）。
2. 无仿射 LayerNorm 输出经 `shift / scale` 做仿射调制。
3. Attention / FFN 输出乘 `gate` 后残差相加。

**Zero** 指将 adaLN 末层零初始化，训练起步 `gate = 0`（每层退化为恒等映射），稳定深网络优化。

<img src="../assets/10-diffusion-2/fig-13.png" alt="image-20260711133032048" style="width: 334px; max-width: 100%;" />

相对 ViT block 的逐行改动（`# ←` 标出）：

```python
def modulate(x, shift, scale):                       # ← 新增: adaLN 的仿射调制，LN 之后做
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class DiTBlock(nn.Module):
    def __init__(self, d, n_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)  # ← 去掉自带仿射，交给 adaLN
        self.attn  = SelfAttention(d, n_heads)        # 标准 MHA（见 01_01_Transformer.md）
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)  # ← 同上
        self.mlp   = MLP(d, int(d * mlp_ratio))       # 标准 FFN
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))  # ← 新增: 从 c 回归 6 组调制参数
        nn.init.zeros_(self.adaLN[-1].weight)         # ← 新增(Zero): 零初始化
        nn.init.zeros_(self.adaLN[-1].bias)           #   初始 gate=0 → block 退化成恒等

    def forward(self, x, c):                          # x: [B, T, d] 图像 token；← 多接条件 c: [B, d]
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN(c).chunk(6, dim=-1)  # ← 新增
        x = x + gate1.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift1, scale1))  # ← 加调制 + 门控
        x = x + gate2.unsqueeze(1) * self.mlp (modulate(self.norm2(x), shift2, scale2))  # ← 同上
        return x
```

### 3.2 MMDiT

如何把文本 prompt 接入 DiT 经历两代方案：

**[过渡期：PixArt-α（2023.10）]**

adaLN 只接单个全局向量，直接 pool 文本会丢细节。PixArt 拆两路：$t$ 走 adaLN，逐 token 文本在每层加回 §2.2 的 cross-attn。局限在于 cross-attn 下文本仅被图像**单向查询**，彼此不交互也看不到图像。

**[MMDiT（SD3 / FLUX, 2024）：两套独立权重，仅在 attention 处拼接]**

<img src="../assets/10-diffusion-2/fig-14.png" alt="image-20260711213851867" style="width: 801px; max-width: 100%;" />

- **入口**：文本过 CLIP / T5（仅用 T5 encoder），图像过 VAE + patchify，各成 token 序列。
- **Block 内**：两路各自走独立 adaLN（$t$ + pooled 文本）和 QKV 投影 → Q/K/V 沿序列维拼接，执行一次联合 `softmax(QKᵀ)V`（跨模态双向可见）→ 按位置切回，各过独立输出投影与 FFN。
- **分合准则**：有参组件按模态独立（adaLN / QKV / 输出投影 / FFN），仅**无参数**的 attention 合并信息流。

**[对照 VLM 主流：双流 vs 单流]**

思路类比 [01_03_VLM.md](01_03_VLM.md) §1.4 LLaVA 范式 C，差异在权重份数（对应 FLUX 代码的 `DoubleStreamBlock` / `SingleStreamBlock`）：

|              | VLM 主流（LLaVA 范式 C）           | MMDiT（SD3 / FLUX）                        |
| ------------ | ---------------------------------- | ------------------------------------------ |
| Transformer 数 | 1 套，图文共享权重（**单流**）     | 2 套独立，图文各一套权重（**双流**）       |
| 拼接位置     | 入口拼一次，全程一条序列           | 每块 attention 处拼接，算完切回两路        |
| 图像入口     | Vision encoder → MLP → 拼进 LLM 序列 | VAE + patchify → 进独立图像流            |

至此，图像生成与 VLM 收敛到同一序列拼接范式。

## 4. Flow Matching

> 积分路径由曲线换直线（导数恒定）。

SD3 / FLUX（2024）在 MMDiT 之外还将训练目标从 DDPM 噪声 $\epsilon$ 换成速度场 $v$（$\epsilon \to v$）。

### 4.1 直线路径

**[问题：DDPM 路径弯曲]**

上篇 [01_04](01_04_Diffusion基础.md) §3.1 前向公式 $z_t=\sqrt{\bar\alpha_t}\,z_0+\sqrt{1-\bar\alpha_t}\,\epsilon$ 的两个系数均非线性，$z_t$ 轨迹弯曲。采样方向随 $t$ 变化，大步易偏离曲线，只能小步多走。

<img src="../assets/10-diffusion-2/fig-15.png" alt="image-20260712014321028" style="width: 507px; max-width: 100%;" />

**[直线插值 + 速度目标 $v$]**

约定连续时间 $t\in[0,1]$（$t=0$ 干净 latent $z_0$，$t=1$ 纯噪声 $\epsilon$），用线性插值替代弯曲加噪：

$$
z_t = (1-t)\,z_0 + t\,\epsilon
$$

匀速直线运动的速度恒为「终点 − 起点」：

$$
v = \frac{dz_t}{dt} = \epsilon - z_0,\qquad L = \mathbb E\;\big\|\,v_\theta(z_t,t) - (\epsilon - z_0)\,\big\|^2
$$

训练仍是纯 MSE；$z_0 / \epsilon / v$ 由前向公式线性互换，属于参数化选择。

**[Euler ODE 采样]**

- **ODE**（常微分方程）：形如 $\frac{dz}{dt}=v(z,t)$。训好的 $v_\theta$ 给出每刻导数，**采样即解 ODE**。
- **Euler 法**：沿当前导数直走一小步（上篇 §5 DDIM 跳步也是在解 ODE）。从 $t=1$ 纯噪出发，每步更新 $z \leftarrow z - v_\theta(z,t)\,\Delta t$。

路径直故大步不偏：20 步质量接近 DDIM 50 步，也更易蒸馏到 1~4 步。

<img src="../assets/10-diffusion-2/fig-16.png" alt="image-20260712015300611" style="width: 570px; max-width: 100%;" />

- **Logit-normal 采样 $t$**（SD3）：标准高斯过 sigmoid 压进 $(0,1)$，使中间时刻采样更密。无论选 $\epsilon$ 还是 $v$，均等价于估计 $\mathbb E[z_0|z_t]$：$t\approx0$ 答案近在输入中，$t\approx1$ 退化为数据集均值，中间时刻图像与噪声幅度相当、最难推断，故集中训练预算。
- **命名**：直线插值原论文称 **Rectified Flow**（SD3 沿用），**flow matching** 是更一般框架，本篇统一称后者。

### 4.2 简化代码：MiniFLUX

相对 §2.5 `MiniSD`：框架换目标（$\epsilon \to v$）与 Euler ODE 采样；`model` 换手写双流 MMDiT（两套 §3.1 `DiTBlock` + 每层一次联合 attention，完整实现见 §7）。

```python
# ---- 训练 step (vs §2.5 MiniSD: 只换 t 采样 + target) ----
def train_step_fm(x0_pixel, prompt, model, vae, text_enc):
    z0 = vae.encode(x0_pixel).detach()
    c  = text_enc(prompt)
    B  = z0.size(0)
    drop = (torch.rand(B) < 0.1).view(B, 1, 1)
    c    = torch.where(drop, null_c, c)

    # ← FM: t 从 [0,1] 连续采（SD3 用 logit-normal，中间时刻更密）
    t   = torch.sigmoid(torch.randn(B))
    t_bc = t.view(B, 1, 1, 1)
    eps = torch.randn_like(z0)
    zt  = (1 - t_bc) * z0 + t_bc * eps           # ← FM: 直线插值代替 DDPM 加噪公式
    v_gt   = eps - z0                             # ← FM: target 从 ε 换成速度 v
    v_pred = model(zt, t, c)                      # ← 主干已换成 Transformer（§3），调用接口不变
    return F.mse_loss(v_pred, v_gt)

# ---- 采样 (vs §2.5 sample_sd / DDIM 反解: 换 Euler 解 ODE) ----
@torch.no_grad()
def sample_fm(model, vae, text_enc, prompt, shape, steps=20, w=7.5):
    c  = text_enc(prompt)
    z  = torch.randn(shape)                       # 从 t=1（纯噪）起
    dt = 1.0 / steps
    for i in range(steps):                        # ← FM: 20 步就够
        t       = 1.0 - i * dt
        t_batch = torch.full((shape[0],), t)
        v_c     = model(z, t_batch, c)
        v_un    = model(z, t_batch, null_c)
        v     = v_un + w * (v_c - v_un)           # CFG 公式和 §2.3 一字不差
        z     = z - v * dt                        # ← FM: Euler 一阶 ODE，dz/dt = v
    return vae.decode(z)
```

相对 `MiniSD` 四处改动：

- **训练 target $\epsilon \to v$**：纯 MSE 不变，$v = \epsilon - z_0$。
- **连续 $t$ + logit-normal**：中间时刻更密，两端稀疏。
- **Euler 解 ODE**：直线路径 $dz/dt = v$ 恒定，20 步≈DDIM 50 步，利于 1~4 步蒸馏。
- **手写 Transformer 主干**：`DiTBlock` 见 §3.1，完整双流 MMDiT + patchify/unpatchify 见 §7。

## 5. 代际对照

| 模型             | 上市    | Backbone                   | 训练目标              | 关键 diff                            |
| ---------------- | ------- | -------------------------- | --------------------- | ------------------------------------ |
| **SD 1.4 / 1.5** | 2022.08 | U-Net                      | $\epsilon$ (DDPM)     | LDM 开源版（~0.9B）                  |
| **SD 2.x**       | 2022.11 | U-Net                      | $\epsilon$            | 换开源 OpenCLIP，规模不变            |
| **SDXL**         | 2023.07 | U-Net 做大 + refiner       | $\epsilon$            | ~2.6B，U-Net 路线实用上限            |
| **SD3**          | 2024.03 | **MMDiT**（双流）          | **flow matching ($v$)** | 换 backbone + 换目标（0.8B~8B）      |
| **FLUX.1**       | 2024.08 | **MMDiT + 后段单流 block** | flow matching ($v$)   | SD3 路线规模化（~12B）               |

> **Refiner**（SDXL）：可选的第二个 U-Net，对 base 输出 latent 在低噪声区间做精修去噪。

- **框架不变**：五代共享 §2 骨架（MSE 回归 + 迭代采样 + latent + 文本条件 + CFG）。
- **Backbone 演化**：U-Net（§1）→ 放大 U-Net → 双流 MMDiT → MMDiT + 后段单流（§3）。
- **目标演化**：$\epsilon$（DDPM）→ $v$（flow matching，SD3 起，§4）。
- **命名**：SD 为 Stability AI 产品线（SD1→SD3）；FLUX 出自 Black Forest Labs（含 LDM 原作者），与 SD3 同代同路线。

## 6. 总结（两篇合起来）

- **框架最小核（上篇）**：VAE 一步生成糊 → DDPM 拆 $T$ 步去噪、DDIM 压缩路径，网络黑盒即 `BasicDDIM`。
- **框架增量（本篇 §2、§4）**：进 VAE latent 省算力 + 文本条件 + CFG 提服从度；SD3 / FLUX 再把目标 $\epsilon \to v$。
- **网络增量（本篇 §1、§3）**：U-Net → Transformer（DiT、MMDiT）。
- **产品对号（本篇 §5）**：SD1.x / SD2.x / SDXL = U-Net + $\epsilon$；SD3 / FLUX = MMDiT + $v$。

## 7. 代码实现

MNIST 端到端可跑：[10_mini_sd_flux.ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/10_mini_sd_flux.ipynb) ｜ [colab](https://drive.google.com/file/d/1f3LFn-5BRBN_ED6DBPwcMd81wxUtSf-G/view?usp=sharing)（T4 单卡 ≈ 7 分钟）：

- **MiniSD（§2）**：复用 `BasicDDIM` + tiny AE latent + 类别标签条件 + CFG；U-Net 只调用不展开。
- **MiniFLUX（§3 + §4）**：目标换 $v$ + 手写双流 MMDiT（patchify + adaLN-Zero + 联合 attention）。

**实验结果**：

- **MiniSD**（1.14M，训 2min）：DDIM 50 步、CFG `w=3`，约八成数字可辨。

<img src="../assets/10-diffusion-2/fig-17.png" style="zoom:50%;" />

- **MiniFLUX**（2.45M，训 3min）：Euler 20 步全部按标签对齐、字形清晰，减到 8 步质量几乎不降（复现直线路径少步优势）；整体出图好于 MiniSD，但两者参数量未对齐（2.45M vs 1.14M），跨模型对比仅作趋势参考。

<img src="../assets/10-diffusion-2/fig-18.png" style="zoom:50%;" />

<img src="../assets/10-diffusion-2/fig-19.png" style="zoom:60%;" />
