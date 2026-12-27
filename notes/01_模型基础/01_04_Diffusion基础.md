---
title: "04-Diffusion (上): 从 VAE 到 DDPM / DDIM"
---

# 04-Diffusion (上): 从 VAE 到 DDPM / DDIM

> **TL;DR**：数学速通 → VAE（单步映射高斯到图）→ DDPM（拆成 $T$ 步固定加噪 + 预测噪声 $\epsilon_\theta$）→ DDIM（训练不变，把 1000 步采样压到几十步）。

- **[Quick Ref — 手写 code]**：BasicDDIM（训练 + 推理 + toy U-Net / MNIST）｜ [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/07_basic_ddim.ipynb) ｜ [colab](https://drive.google.com/file/d/1R8kfN8Qv2SQFy7XefKuEW2lebmiElTbP/view?usp=sharing)
- **[面试重点]**：BasicDDIM 训练 / 推理 loop（§4 + §5.2）。

## 前言

相比 LLM / VLM（[01_01](01_01_Transformer.md)、[01_03](01_03_VLM.md)）的离散自回归生成，图像是连续高维信号、无天然先后顺序，因此走 **Diffusion** 路线：把「从噪声一步生成图」拆成多步去噪，网络每步只预测噪声。

实现分两层：本篇只做**框架层**（加噪设计、训练目标、采样器，最小核 **BasicDDIM**，类比 [01_02](01_02_MoE.md) BasicMoE）；**噪声网络 $\epsilon_\theta$**（U-Net / DiT / MMDiT）暂当黑盒，工业级文生图系统详见下篇 [01_05_Diffusion进阶.md](01_05_Diffusion进阶.md)。

- **§1 数学速通**：高斯分布、MLE、KL、ELBO、蒙特卡洛、重参数化、SNR（熟悉可跳）
- **§2 前身 VAE**：独立 encoder / decoder 单步生成，一步跳到复杂图过难、出图偏糊
- **§3–§4 DDPM**：前向改为无参固定加噪，反向学预测噪声 $\epsilon_\theta$，拆成 $T$ 步逐步去噪；代价是推理串行 $T$ 步
- **§5 DDIM**：训练不变，仅压缩采样路径，把 1000 步推理压到几十步

## 1. 数学速通

> 熟悉概率 / 似然 / KL / ELBO 可直接跳至 §2。

### 1.1 高斯分布（正态分布）

一维 $\mathcal N(\mu, \sigma^2)$ 由**均值** $\mu$ 和**方差** $\sigma^2$ 决定。多维标准高斯 $\mathcal N(0, I)$ 各维独立、均值 0、方差 1，概率密度只取决于到原点的欧氏距离 $|x|_2$（2D 为圆、3D 为球）。采样只需一行 `torch.randn`，这也是 §2 后反向去噪的起点。

<img src="../assets/07-diffusion/fig-01.png" alt="image-20260610143322135" style="width: 415px; max-width: 100%;" />

Diffusion 选用高斯有三个原因：

- **采样便宜**：单行 `torch.randn` 完成。
- **线性组合封闭**：多个高斯线性叠加仍是高斯。
- **两高斯 KL 有闭式**（closed-form：有限步初等运算直接写出，无需数值积分或采样估计），让 §1.4 ELBO 可算。

### 1.2 MLE 极大似然估计

给定样本 $\{x_i\}$，寻找模型参数 $\theta$ 最大化样本联合概率（取 $\log$ 把连乘变连加并稳数值，即**对数似然**）：

$$
\theta^* = \arg\max_\theta \prod_i p_\theta(x_i) \;\;=\;\; \arg\max_\theta \sum_i \log p_\theta(x_i)
$$

主流生成模型训练均沿此线：直接最大化数据似然，或最大化其下界（ELBO）；VAE / DDPM loss 都是具体化。

### 1.3 KL 散度

衡量两分布差异，$q = p$ 时为 0，否则 $\ge 0$（常见于知识蒸馏 $D_{\mathrm{KL}}(\text{老师} \,\|\, \text{学生})$）：

$$
D_{\mathrm{KL}}(q \,\|\, p) = \mathbb E_{x \sim q}\!\left[\log \tfrac{q(x)}{p(x)}\right]
$$

- **不对称**：$D_{\mathrm{KL}}(q \,\|\, p) \ne D_{\mathrm{KL}}(p \,\|\, q)$。
- **两高斯有闭式**：这是 ELBO / DDPM loss 可算的关键（呼应 §1.1）。

### 1.4 ELBO 变分下界 (!)

> 主要用于 §2.3 VAE loss，与后续 DDPM 简化 MSE 关系不大。

目标同 §1.2 MLE，最大化对数边际似然 $\log p_\theta(x)$——即对所有可能生成 $x$ 的 latent $z$ 按先验 $p(z)$ 加权求和：

$$
\log p_\theta(x) \;=\; \log \int p_\theta(x|z)\,p(z)\,dz
$$

<img src="../assets/07-diffusion/fig-02.png" alt="image-20260610144500492" style="zoom:60%;" />

该积分**无闭式**，没法直接算。一是因为 $z$ 达几十至几百维，数值积分维度爆炸；二是积分内嵌 decoder NN $\mu_\theta(z)$，写不出原函数。

退而求其次，引入辅助分布 $q_\phi(z|x)$（VAE encoder）构造可算下界 **ELBO**。抬高下界即可带动 $\log p(x)$ 上升：

<img src="../assets/07-diffusion/fig-03.png" alt="ELBO 与 log p(x) 的关系" style="zoom:50%;" />

$$
\begin{aligned}
\text{ELBO}(\theta, \phi;\, x)
&= \underbrace{\log p(x)}_{\text{目标}} \;\;-\; \underbrace{D_{\mathrm{KL}}\!\big(q_\phi(z|x) \,\|\, p(z|x)\big)}_{\text{上图里那块 gap = posterior-KL}} && \text{（几何形式，两项均不可算）} \\[4pt]
&= \underbrace{\mathbb E_{q_\phi(z|x)}[\log p_\theta(x|z)]}_{\text{重建项：decoder 要能还原}} - \underbrace{D_{\mathrm{KL}}\!\big(q_\phi(z|x) \,\|\, p(z)\big)}_{\text{KL 正则项 = prior-KL}} && \text{（loss 计算形式）}
\end{aligned}
$$

- **第一行（几何意义）**：$\text{ELBO} = \log p(x) - \text{gap}$（$\text{gap} \ge 0$），两项均不可算。
- **第二行（实际 loss）**：两项均可算。**重建项** $\approx -\text{MSE}(x, \hat x)$（$\le 0$，越大表示还原越准）；**prior-KL** $= D_{\mathrm{KL}}(q_\phi(z|x) \,\|\, \mathcal N(0,I))$ 为两高斯闭式，把 encoder 输出拉向标准高斯。

<details>
<summary>推导：Bayes 与 Jensen 两条等价路径</summary>

- **路径 1（Bayes → 第一行）**：从 $D_{\mathrm{KL}}(q_\phi(z|x) \| p(z|x))$ 出发，代入 $p(z|x) = p(x,z)/p(x)$ 展开移项得：

$$
\log p(x) \;=\; \underbrace{\text{ELBO}}_{\text{下界}} \;+\; \underbrace{D_{\mathrm{KL}}(q_\phi(z|x) \| p(z|x))}_{\text{posterior-KL gap}}
$$

- **路径 2（Jensen → 第二行）**：把积分改写为 $q$ 下期望，由 $\log$ 凹性套用 **Jensen 不等式**，拆开 $\log$ 即得「重建项 − prior-KL」：

$$
\log p(x) = \log \mathbb E_{q_\phi(z|x)}\!\left[\frac{p(x|z)\,p(z)}{q_\phi(z|x)}\right] \;\;\overset{\text{Jensen}}{\ge}\;\; \mathbb E_{q_\phi(z|x)}\!\left[\log \frac{p(x|z)\,p(z)}{q_\phi(z|x)}\right] \;=\; \text{ELBO}
$$

</details>

### 1.5 蒙特卡洛估计

实操无法对 $\mathbb E_{x \sim p}[f(x)]$ 采无穷样本，改用 **batch 均值近似**并靠多 step 累计逼近真实期望。如 §3.1 DDPM loss 中的 $\mathbb E_{t, x_0, \epsilon}[\dots]$：每步给 batch 里每个训练图 $x_0 \sim p_{\text{data}}$ 独立配一个均匀时间步 $t \sim \text{Uniform}\{1, \dots, T\}$ 与噪声 $\epsilon \sim \mathcal N(0, I)$，算 loss 后取均值。

### 1.6 重参数化 trick

直接从 $\mathcal N(\mu, \sigma^2)$ 采样不可微；改写为下式后，随机性剥离到无参 $\epsilon$，梯度可穿过确定函数 $\mu, \sigma$ 回传（VAE encoder 与 §3.1 加噪均依赖此技巧）：

$$
z = \mu + \sigma \cdot \epsilon, \qquad \epsilon \sim \mathcal N(0, I)
$$

### 1.7 SNR 信噪比

给定 $y = a\cdot\text{signal} + \sigma\cdot\text{noise}$（signal 单位方差，noise $\sim \mathcal N(0,I)$）：

$$
\text{SNR} = \frac{\text{信号方差}}{\text{噪声方差}} = \frac{a^2}{\sigma^2}
$$

$\text{SNR} \to \infty$ 为纯信号，$\text{SNR} \to 0$ 被噪声完全淹没。DDPM 前向 $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$ 对应 $\text{SNR} = \bar\alpha_t/(1-\bar\alpha_t)$，随 $t: 0 \to T$ 从 $\infty$ 单调降至 $\approx 0$，量化信号销毁进度。

## 2. 从 VAE 到 Diffusion

> 脉络参考 Stanley Chan *Tutorial on Diffusion Models for Imaging and Vision*（arXiv 2403.18103）：Diffusion 接在 VAE 这条 latent 生成谱系之后。

### 2.1 我们到底在学什么

生成模型拿到样本 $\{x_i\}$，目标是学到数据分布 $p(x)$ 并采样新图。主流做法不直接写出 $p(x)$，而是固定无参标准高斯 $p(z) = \mathcal N(0, I)$，只训**从 $z$ 到 $x$ 的映射**（VAE decoder 或 diffusion noise predictor）。采样简化为两步：$z \sim \mathcal N(0,I) \to \text{映射} \to x$。

$z$ 的维度远低于像素（玩具 VAE 几十维、SD VAE $\approx 16\text{k}$ 维 vs 几十万像素），即紧凑的 **latent（隐空间）**。

### 2.2 AE 起点

原始 **AE（AutoEncoder）**「压缩 → 还原」，用 MSE $\|x - \hat x\|^2$ 训练：

```
x ──Encoder──► z ──Decoder──► x̂
(图)         (低维向量)      (重建图)
```

AE 能学紧凑表征，但**不能生成**：latent 空间无形状约束，直接从 $\mathcal N(0,I)$ 采 $z$ 解码无意义。VAE 要解决的就是让 latent 空间规整对齐 $\mathcal N(0,I)$。

### 2.3 VAE = AE + 改造

VAE 在 AE 上加三处改造，使随机采样的 $z \sim \mathcal N(0,I)$ 能直接解码成图：

<img src="../assets/07-diffusion/fig-04.png" alt="image-20260614205142061" style="width: 621px; max-width: 100%;" />

- **Encoder 输出分布**：预测 $(\mu(x), \sigma(x))$ 定义 $\mathcal N(\mu, \sigma^2)$，由 KL 项拉向 $\mathcal N(0, I)$。
- **重参数化**：用 $z = \mu + \sigma\epsilon$（§1.6）让梯度穿过采样回传。
- **Loss = $-\text{ELBO}$**（§1.4）：展开为 $\text{MSE}(x,\hat x) + D_{\mathrm{KL}}(q_\phi(z|x)\,\|\,\mathcal N(0,I))$，重建项靠蒙特卡洛、KL 有闭式。KL 迫使全体训练样本的 latent 铺满标准高斯球，推理采样才能落进 decoder 见过的区域。

| | AE | **VAE** |
|---|---|---|
| encoder 输出 | 单点 $z$ | 分布 $\mathcal N(\mu, \sigma^2)$ |
| 过 decoder 前 | 直接传 $z$ | 重参数化 $z = \mu + \sigma\epsilon$ |
| loss | 重建 MSE | **−ELBO** = 重建 MSE + KL |
| 能从 $\mathcal N(0,I)$ 生成 | **不能** | **能** |

**[训练与推理]**

<img src="../assets/07-diffusion/fig-03.png" alt="ELBO 与 log p(x) 的关系" style="zoom:50%;" />

- **训练**：联合优化两组参数最大化 ELBO。$\theta$（VAE decoder / DDPM noise predictor）同时抬高 $\log p$ 与 ELBO，让 $\hat x$ 贴近真实图；$\phi$（encoder）只作用于下方的 ELBO 曲线，用于缩小 ELBO 与 $\log p$ 的 gap。
- **推理**：丢弃 encoder，直接从 $\mathcal N(0,I)$ 采一个具体向量 $z$，经 decoder 输出图像 tensor $\hat x$（推理不算 ELBO / KL）。文生图时再拼入文本编码 $c$（CLIP / T5），cross-attn / adaLN 注入见下篇：

```
text ── Text Encoder──► c ─┐
                           ├──► Decoder(z, c) ──► x̂
z ~ N(0, I) ───────────────┘
```

**VAE 的弱点在「一步」**：decoder 需一步从 $\mathcal N(0,I)$ 映射到复杂图像，过难导致出图偏糊。§2.4 Diffusion 把这一步拆成 $T$ 步。

> 该 VAE 在下篇 Latent Diffusion 会**原样复用**（只借其 encoder / decoder 做图像压缩，生成交给 diffusion）。

### 2.4 从 VAE 到 Diffusion

Diffusion 把 VAE 的「一步大跳」拆成 **$T$ 个小步去噪**，每步是简单条件高斯，更易学习：

| | 左端（图侧） | 右端（噪声侧） | 前向参数 | 后向参数 |
| --- | --- | --- | --- | --- |
| VAE | 训练图 $x$ | latent $z$（低维） | 有（encoder 学映射） | 有（decoder 学映射） |
| Diffusion | 训练图 $x_0$ | 纯噪声 $x_T \approx \mathcal N(0,I)$（与图同维） | **无**（固定加噪） | 有（noise predictor 学） |

两条核心差异：
- **维度**：VAE 的 $z$ 为低维 latent，Diffusion 的 $x_T$ 与原图同维。
- **到达 $\mathcal N(0,I)$ 的方式**：VAE 靠带参 encoder 主动摆放位置；Diffusion 靠固定 schedule 反复加噪把 SNR（§1.7）压到 $\sim 4\times 10^{-5}$，擦除原图信息使所有输入退化为 $\mathcal N(0,I)$。**前向零参数，信息全在反向权重里**。

<img src="../assets/07-diffusion/fig-05.png" alt="image-20260614235634170" style="zoom:40%;" />

- **前向 encoder（无参）**：整条 $T$ 步链可合并写为 $x_T = \sqrt{\bar\alpha_T}\,x_0 + \sqrt{1-\bar\alpha_T}\,\epsilon$（$\epsilon \sim \mathcal N(0,I)$）。默认 $T=1000$ 下 $\sqrt{\bar\alpha_T} \approx 0.007$，故 $x_T \approx \mathcal N(0,I)$。
- **反向 decoder（需训练）**：学「给定 $x_t$ 退回 $x_{t-1}$」；推理从纯噪 $x_T$ 走 $T$ 步得新图。

> **Note**：图中正反向共用 $x_t$ 仅表示同一**噪声等级**；训练由真图前向加噪，采样由模型反向去噪，存在近似与累计误差。

Diffusion 可视作**特殊层级 VAE**：$T$ 层同维 latent，前向固定，仅学反向去噪。

## 3. DDPM

DDPM（Ho et al., 2020）定型了 §2.4 的 $T$ 步框架：前向固定无参，反向训噪声预测网络 $\epsilon_\theta(x_t, t)$。

先约定记号：总步数 $T$ 是固定超参（约定 1000），噪声调度 $\beta_1 < \dots < \beta_T$ 线性取 `1e-4 → 0.02`，令 $\alpha_t = 1-\beta_t$，$\bar\alpha_t = \prod_{s=1}^t \alpha_s$。当前步 $t \in \{1,\dots,T\}$ 是变量，送入网络标识噪声等级（$x_0$ 纯图，$x_T$ 纯噪）。

<img src="../assets/07-diffusion/fig-06.png" alt="980dff8b5c76000baa03509d2f918b75" style="width: 767px; max-width: 100%;" />

| 加噪步数 | 公式 |
| --- | --- |
| 1 步（$x_{t-1} \to x_t$） | $x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon_t,\;\;\epsilon_t \sim \mathcal N(0,I)$ |
| $t$ 步合一（$x_0 \to x_t$） | $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\;\;\epsilon \sim \mathcal N(0,I)$ |

凭高斯**加性封闭**（§1.1），$t$ 步独立噪声合为一个等效 $\epsilon \sim \mathcal N(0,I)$，因此可跳过中间步直接由 $x_0$ 算任意 $x_t$（$\bar\alpha_t: 1 \to \approx 0$）。这一闭式同时服务训练（正向造样本）与推理（反解去噪）。

### 3.1 训练与推理公式

**[训练：回归噪声 $\epsilon_\theta$]**

<img src="../assets/07-diffusion/fig-07.png" alt="4b7e0504b683259da712cc0534a2f182" style="zoom:50%;" />

> 注：此处与下方推理示意图沿用 Stanley Chan 教程的等价 $x_0$-prediction 写法 $\hat{x}_\theta(x_t)$，而 DDPM 在实际公式中采用与之等价的噪声预测参数化 $\epsilon_\theta(x_t, t)$。

- **输入**：加噪图 $x_t$ + 均匀抽样的时间步 $t \in \{1,\dots,T\}$（每张 $x_0$ 独立抽 $t$ 与 $\epsilon$，按闭式一步算出 $x_t$）。
- **GT**：加噪时采的随机 $\epsilon$（自监督，`torch.randn` 生成）。
- **Loss**：朴素 MSE，无对抗也无 KL；batch 平均即 §1.5 蒙特卡洛估计：

$$
L = \mathbb E_{t,\,x_0,\,\epsilon}\Big[\big\|\,\epsilon - \epsilon_\theta(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\;t)\,\big\|^2\Big]
$$

**[推理：同一网络反向去噪]**

<img src="../assets/07-diffusion/fig-08.png" alt="796682ef686b4ad814cc6d63cc4b93fa" style="zoom:50%;" />

从 $x_T \sim \mathcal N(0, I)$ 起步，每步用 $\epsilon_\theta(x_t, t)$ 预测当前噪声，反解一步并补回随机项 $\sigma_t z$（最后一步 $t=1$ 不加 $z$，输出 $x_0$）：

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\Big) + \sigma_t z,\qquad z\sim\mathcal N(0,I),\;\; \sigma_t=\sqrt{\beta_t}
$$

> 注：串行 $T$ 步源于反向公式的 Markov 假设（$x_{t-1}$ 只依赖 $x_t$），并非训练约束。训练仅要求 $\epsilon_\theta$ 在任意 $t$ 预测 $\epsilon$，故 §5 DDIM 可直接增大步长。

### 3.2 早期主要限制：采样慢

DDPM 生成质量已可用，但推理需串行调用网络 $T=1000$ 次，采样开销大。最直接的解法是 **DDIM（§5）**：不改训练，只换采样器。

## 4. 手写最基本的 DDPM

预计算噪声调度（全程不变）：

```python
T = 1000
betas  = torch.linspace(1e-4, 0.02, T)      # 线性 β 调度（约定，可换 cosine）
alphas = 1.0 - betas
abar   = torch.cumprod(alphas, dim=0)        # ᾱ_t = Π α_s ，从 ≈1 单调降到 ≈0
```

### 4.1 训练 loop

对应 §3.1 闭式加噪 + MSE，核心三步：抽 $t$、加噪、回归噪声。

```python
def train_step(x0, model):                   # x0: 一个 batch 的干净图 [B, C, H, W]
    B = x0.size(0)
    t   = torch.randint(0, T, (B,))           # 每个样本独立随机一个时间步
    eps = torch.randn_like(x0)                # 要预测的目标噪声（ground truth）

    # ① 前向：一步到位加噪，不迭代（abar[t] 取出来后 reshape 成 [B,1,1,1] 广播）
    a = abar[t].view(B, 1, 1, 1)
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps

    # ② 网络预测噪声 → MSE
    eps_pred = model(xt, t)
    return F.mse_loss(eps_pred, eps)          # 整个训练目标就是这个
```

相比 VAE，这里无 KL 项与方差项，纯回归使训练极稳、易于扩展。

### 4.2 推理 loop

对应 §3.1 反向公式，从纯噪起步串行去噪 $T$ 步：

```python
@torch.no_grad()
def sample(model, shape):                     # shape: [B, C, H, W]
    x = torch.randn(shape)                     # 从 x_T ~ N(0, I) 起步
    for t in reversed(range(T)):               # T 步串行 —— §3.2 讨论的采样开销
        t_batch = torch.full((shape[0],), t, dtype=torch.long)
        eps  = model(x, t_batch)
        mean = (x - (1 - alphas[t]) / (1 - abar[t]).sqrt() * eps) / alphas[t].sqrt()
        if t > 0:
            x = mean + betas[t].sqrt() * torch.randn_like(x)   # 补回随机项
        else:
            x = mean                           # 最后一步不加噪，输出干净图
    return x
```

### 4.3 网络：noise predictor

`model` 即黑盒 $\epsilon_\theta(x_t, t)$，做同分辨率图到图映射，接口仅两条约束：

- **输入输出同形**：预测逐像素噪声。
- **注入时间步 $t$**：$t$ 经正弦位置编码（同 [01_01_Transformer.md](01_01_Transformer.md) PE）注入网络各层，告知当前噪声等级。

网络与扩散框架**解耦**：历史上标配 **U-Net**（下采样—上采样 + skip 连接），2023 年起转向 **DiT**（Transformer），均详见下篇。

这套 **BasicDDPM**（预测 $\epsilon$ + 迭代采样 + 任意 noise predictor）是后续模型的公共最小核，增量对照见 §7。

## 5. DDIM：几十步出图

DDIM（Song et al., 2020.10）针对 §3.2 采样开销，**不改训练，只换 §4.2 采样公式**。

### 5.1 采样路径压缩

<img src="../assets/07-diffusion/fig-09.png" alt="176240f9b108d5f699efd391493af730" style="width: 748px; max-width: 100%;" />

**[Markov 假设松绑]**

DDPM 反向受一阶 Markov 约束，只能单步走完 $T=1000$。但训练 loss 只约束前向边缘分布 $q(x_t|x_0)$（闭式已允许从 $x_0$ 直接跳到任意 $t$），并未要求反向 Markov。因此反向同理可由 $(\hat x_0, \hat\epsilon)$ 直接合成任意更早时刻 $x_{t'}$，沿稀疏子序列（如 $\{1000, 980, \dots, 20, 0\}$）几十步出图，**已训好的 $\epsilon_\theta$ 无需重训**。

**[DDIM 反向公式]**

相对 §4.2 改两处：在 $\{1,\dots,T\}$ 取稀疏子序列（典型 50 步），并把随机扰动 $\sigma_t z$ 置 0 或调小。单步反向拆成两小步：

- **由 §3.1 加噪闭式反解 $\hat x_0$**：

$$
\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}}
$$

- **代入同一闭式合成 $x_{t'}$（任意 $t' < t$）**：

$$
x_{t'} = \sqrt{\bar\alpha_{t'}}\,\hat x_0 + \sqrt{1-\bar\alpha_{t'}-\sigma^2}\,\epsilon_\theta(x_t,t) + \sigma\,z, \qquad z \sim \mathcal N(0, I)
$$

超参 $\eta$ 控制随机性 $\sigma$：
- **$\sigma = 0$（$\eta = 0$，狭义 DDIM）**：确定性反向，等价于 probability-flow ODE 离散化（ODE 视角见下篇 §4.1）；$x_T \leftrightarrow x_0$ 可逆，支持噪声空间插值与编辑。
- **$\sigma > 0$（$0 < \eta \le 1$）**：介于确定性与 DDPM 之间，$\eta = 1$ 退回 DDPM。

### 5.2 简化代码

相对 §4.2 仅改采样逻辑（`# ≠§4.2` 标注差异行）：

```python
@torch.no_grad()
def ddim_sample(model, shape, steps=50, eta=0.0):        # ≠§4.2: steps 远小于 T
    seq = torch.linspace(T - 1, 0, steps).long()         # ≠§4.2: 在 1000 步里取一个子序列
    x = torch.randn(shape)
    for i in range(len(seq)):
        t  = seq[i].item()
        tp = seq[i + 1] if i + 1 < len(seq) else -1       # 下一个（更早的）时刻
        t_batch = torch.full((shape[0],), t, dtype=torch.long)
        eps     = model(x, t_batch)
        x0_pred = (x - (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()   # ≠§4.2: 先估计 x_0
        a_prev  = abar[tp] if tp >= 0 else torch.tensor(1.0)
        # ≠§4.2: 直接跳到 t' ; eta=0 时 sigma=0 → 确定性；eta=1 退回 DDPM
        sigma  = eta * ((1 - a_prev) / (1 - abar[t]) * (1 - abar[t] / a_prev)).sqrt()
        dir_xt = (1 - a_prev - sigma**2).clamp(min=0).sqrt() * eps
        noise  = sigma * torch.randn_like(x) if eta > 0 and tp >= 0 else 0
        x = a_prev.sqrt() * x0_pred + dir_xt + noise
    return x
```

实测 DDIM 20–50 步质量即逼近 DDPM 1000 步；目前默认使用 DDIM 或 DPM-Solver 等高阶 ODE 求解器，压到个位数步需靠蒸馏 / Flow Matching（下篇）。

### 5.3 时间线回顾

| 时间 | 工作 | 核心贡献 | 备注 |
| --- | --- | --- | --- |
| 2013–14 | VAE (Kingma & Welling) | latent 生成模型 + ELBO | diffusion 前身 |
| 2015 | Sohl-Dickstein et al. | 扩散概率模型雏形（非平衡热力学启发） | 玩具规模 |
| 2019 | Song & Ermon (SMLD) | score matching + Langevin 采样 | 连续视角源头 |
| 2020.06 | **DDPM** | 定型「预测 $\epsilon$ + 简化 MSE」，首次达到可用质量 | 像素空间，1000 步 |
| 2020.10 | **DDIM** | 非马尔可夫采样：确定性 + 跳步 | 训练不变，几十步出图 |
| 2020–21 | Song et al. (Score SDE) | 用 SDE 统一 DDPM 与 score matching | probability-flow ODE |

> 后续系统化演进（CFG → Latent Diffusion / SD → DiT → SD3 / FLUX）接下篇 [01_05_Diffusion进阶.md](01_05_Diffusion进阶.md)。

## 6. 小结（上篇）

- **VAE（§2）**：单步 Encoder + Decoder；一步从 $\mathcal N(0,I)$ 映射到复杂图过难，出图偏糊。
- **DDPM（§3–§4）**：把单步拆成 $T$ 步——前向无参固定加噪（闭式一步造 $x_t$），反向训 $\epsilon_\theta$ 用 MSE 回归噪声，推理串行 $T$ 步去噪。
- **DDIM（§5）**：利用前向边缘分布与加性封闭松绑 Markov，不改权重把采样压到几十步。
- **接下篇 [01_05_Diffusion进阶.md](01_05_Diffusion进阶.md)**：本篇把 $\epsilon_\theta$ 当黑盒；下篇展开网络架构与工业系统（Latent Diffusion / SD + CFG → DiT → Flow Matching / SD3·FLUX）。

## 7. 代码实现

配套实现沿用 §4 三段骨架（训练 + 采样 + noise predictor），采样改用 §5.1 的压缩路径，`eta` 与 `steps` 两个参数同时覆盖 DDIM 和 DDPM。为端到端跑通 demo，网络和数据用占位组合：toy U-Net（`28×28 → 14×14 → 7×7` + skip + sinusoidal time embedding）配 MNIST。

完整代码：[07_basic_ddim.ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/07_basic_ddim.ipynb) ｜ [colab](https://drive.google.com/file/d/1R8kfN8Qv2SQFy7XefKuEW2lebmiElTbP/view?usp=sharing)。

单卡 T4 约 4 分钟训完（0.87M 参数，10 epoch，loss 从 ~0.09 收敛到 ~0.03）。下图为 DDPM 采样（`eta=1, steps=1000`）：

<img src="../assets/07-diffusion/fig-10.png" alt="DDPM toy MNIST 采样" style="width: 465px; max-width: 100%;" />

约 6 成数字可辨认、其余偏糊，源于三处 toy 规模妥协：

- **网络过小**：0.87M 参数，远低于生产 MNIST diffusion 的 5–50M 量级。
- **训练偏短**：10 epoch 距收敛较远（通常需 50+ epoch）。
- **U-Net 简化**：仅 2 级 down/up 且无 self-attention，难建模长程关系。

后续工业模型 = BasicDDIM + 一处增量，均在下篇 [01_05_Diffusion进阶.md](01_05_Diffusion进阶.md)：

| 模型 | 增量 | 章节 |
| --- | --- | --- |
| **LDM / SD** | $x$ 从像素换成 VAE latent + 文本条件 + CFG | 下篇 |
| **DiT** | noise predictor 从 U-Net 换成 Transformer | 下篇 |
| **Flow Matching** | 训练目标从预测 $\epsilon$ 换成预测速度 $v$，路径拉直 | 下篇 |
