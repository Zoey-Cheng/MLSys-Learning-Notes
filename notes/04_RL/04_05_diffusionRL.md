---
title: "05-Diffusion RL - 对比 LLM RL"
---

# 05-Diffusion RL: 对比 LLM RL

> **TL;DR**：相比 LLM，GRPO 流程不变，仅每步输出从"下一个 token"换成"去噪一步"。其余差异均由此派生：logprob 改算高斯密度、无 KV cache、池间传输大头从权重变为轨迹。

- **[Quick Ref — 手写 code]**：单 step 骨架（§4）｜ [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/15_diffusion_grpo.ipynb) ｜ [Colab](https://drive.google.com/file/d/1sPemXovEHHu0XGlfFuFEYPVyuRBo6QN8/view?usp=sharing)

## 前言

本篇将 GRPO 迁到 diffusion（文生图、文生视频），算法为 **Flow-GRPO**（面向 SD3 一代 flow matching 模型，§1.1）。按"相比 LLM 哪不变、哪改了"展开：

- **§1 结构映射**：diffusion 回顾与 GRPO 部件对应
- **§2 GRPO 怎么做**：rollout / advantage / logprob / loss / 训推不一致
- **§3 负载**：显存 / 计算量 / 传输
- **§4 骨架**：单 step 可运行代码

> 参照框架：`miles`（LLM RL）与同门另起仓库的 `miles_diffusion`（diffusion RL），差异主要来自负载形态。
>
> 全文数字取自 `miles_diffusion` 的 SD3 脚本（`scripts/run_diffusion_grpo_sd3_hps_sglang.py`）：SD3.5-Medium 出 `512×512` 图、去噪 10 步、CFG 4.5、LoRA rank 32、训推前向均 fp16、2 卡共池；每步 8 prompt × 16 张 = 128 条轨迹，分 2 个优化窗口；打分用 HPS（人类偏好图文打分模型）。
>
> 代码版本：`miles_diffusion` commit `81c7a781`、`sglang` `sglang-miles-pin` 分支 commit `7b6993a3`（核对于 2026-11-14）。

## 1. 结构映射

### 1.1 Diffusion 回顾

后文用到的 diffusion 基础速览；完整推导见 [Diffusion 基础篇](../01_模型基础/01_04_Diffusion基础.md) 与 [进阶篇](../01_模型基础/01_05_Diffusion进阶.md)。

**[DDPM 与去噪网络]**

相比 LLM 逐 token 生成，diffusion 加噪用固定公式，去噪靠网络 $f_\theta(x_t,\ t,\ c)$。网络输入带噪图 $x_t$、步号 $t$ 和文本条件 $c$，输出与 $x_t$ 同 shape；主干从 U-Net 换成 DiT，框架不变。

以 **DDPM** 为基线：

- **加噪**：逐步 $x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon_t$（$\beta_t$ 等距递增，$\alpha_t = 1-\beta_t$），可一步合并为 $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$（$\epsilon \sim \mathcal N(0, I)$，$\bar\alpha_t = \alpha_1 \cdots \alpha_t$ 先慢后快趋近 0）。
- **去噪**：仅知 $x_t$ 时 $x_0$ 与 $\epsilon$ 均未知，故训 $f_\theta$ 预测噪声 $\epsilon$（非下一步图）。
- **训练 vs 推理**：训练随机采 $t$，由 $x_0$ 一步算 $x_t$ 后前向 1 次算 MSE；推理从纯噪声 $x_T$ 出发，每步前向 1 次算均值并加噪得 $x_{t-1}$，走上千步得 $x_0$。

**[DDIM 与 flow matching]**

DDIM 仅换采样公式，无需重训。SD3 采用 **flow matching**，将加噪改为匀速直线 $x_t = x_0 + t\,v$（$t \in [0, 1]$ 每涨 0.1 走 10%，速度 $v = \epsilon - x_0$）：

<img src="../assets/15-diffusion-rl/fig-01.png" alt="DDPM、DDIM、flow matching 的加噪路径、步点密度与采样差别" width="860" />

| 框架 | $x_t$ | 网络预测 | 采样方式 | 每步随机项 |
| --- | --- | --- | --- | --- |
| DDPM | $\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$ | 噪声 $\epsilon$ | 逐步，上千步 | 有（SDE） |
| DDIM | 同 DDPM | 同 DDPM（不重训） | 跳步，几十步 | 无（ODE） |
| flow matching | $(1-t)\,x_0 + t\,\epsilon$ | 速度 $v$ | Euler：$x \leftarrow x - v\,\Delta t$ | 无（ODE） |

- **训练 vs 推理**：训练随机采 $t \in [0, 1]$，算 $x_t$ 并以 $v = \epsilon - x_0$ 为 GT；推理按步数排好 $t$，每步以 $x \leftarrow x - \hat v\,\Delta t$ 回退。轨迹接近直线，大步长偏移小。

**[模型：SD3 这一代]**

除主干 DiT 外，SD3 含三部分：

- **VAE**：将图压成 latent（`512×512` → `[16, 64, 64]`），后文 $x_t$ 均指 latent。
- **条件注入**：latent 像 ViT 切 patch 成图像 token，与文本 token（prompt 过 2 个 CLIP + 1 个 T5，只算一次）拼成单序列进 DiT 做联合 attention；整句向量（pooled）不进序列，与 $t$ 合并调每层 LayerNorm。
- **CFG（Classifier-Free Guidance）**：每步带、不带 prompt 各跑一次，放大条件差值 $\tilde v = v(\varnothing) + w\,\big(v(c) - v(\varnothing)\big)$，推理成本 ×2。

<img src="../assets/15-diffusion-rl/fig-02.png" alt="图像切 patch 后和文本 token 拼成一条序列进 DiT，整句向量和步号 t 合并后调 LayerNorm" width="760" />

### 1.2 训练

对照 [01 篇](04_01_RL训练基础.md) §3.0，将 diffusion 的 SFT 与 RL 映射回 LLM。

**[SFT：模仿数据]**

| | LLM | diffusion |
| --- | --- | --- |
| 输入 | 语料 token 序列 | 带噪图 $x_t$、步号 $t$、prompt $c$ |
| 输出 | 下一个 token 分布 | 预测速度 $\hat v$（噪声 − 原图） |
| GT | 下一个 token one-hot | 实际速度 $\epsilon - x_0$ |
| loss | CE | MSE |
| 单样本监督位置 | 每个位置 | 抽到的单个 $t$ |

<img src="../assets/15-diffusion-rl/fig-03.png" alt="SFT 怎么调用模型：LLM 与 diffusion" width="860" />

两边 loss 均为预测与 GT 的距离：

$$\text{LLM (Cross Entropy)：}\ \mathcal L = -\sum_i \log p_\theta(y_i \mid y_{<i},\ c)$$

$$\text{diffusion (MSE)：}\ \mathcal L = \big\| f_\theta(x_t,\ t,\ c) - (\epsilon - x_0) \big\|^2,\quad x_t = (1-t)\,x_0 + t\,\epsilon$$

- **现场制备 GT**：取 $x_0$，采 $\epsilon, t$ 得 $x_t$ 与 $\epsilon - x_0$；预测 $\hat v$ 等价于反推原图 $\hat x_0 = x_t - t\,\hat v$。
- **同 LLM 的局限**：画多手指等坏样本缺乏惩罚梯度，审美类目标也写不出 GT。

**[RL：从打分里学]**

流程同 LLM GRPO，仅各阶段计算替换：

| 阶段 | 模型 | LLM | diffusion |
| --- | --- | --- | --- |
| rollout | actor | 逐 token 生成 response | 从纯噪声逐步去噪，记每步 $(x_t, x_{t-1})$ |
| 打分 | RM（冻结） | 给 response 打标量分 | 给图打标量分 |
| KL | ref（冻结） | 同前缀比 token 分布 | 同 $x_t$ 比 $x_{t-1}$ 高斯分布 |
| update | actor（训练） | 1 次前向覆盖全序列 | 每对 $(x_t, x_{t-1})$ 1 次前向，拼 batch 并行 |

<img src="../assets/15-diffusion-rl/fig-04.png" alt="RL 怎么调用模型：LLM 与 diffusion" width="860" />

<img src="../assets/15-diffusion-rl/fig-05.png" alt="左：一组 rollout 打分后组内归一化得到 A；右：logprob 看实际走到的点在高斯上的高度，A 决定 μ_θ 往哪移" width="860" />

- **图 ①**：同 prompt 出 16 张图（噪声不同），组内归一得 $A$，单图 10 步共用。
- **图 ②**：模型瞄准 $\mu_\theta$，加每步新噪声落到 $x_{t-1}$；偏离越小，logprob 越大。
- **loss**：公式同 LLM，代入高斯后两项均为 MSE（略系数），前项以采样步为目标（$A>0$ 拉近、$A<0$ 推远），后项拉回 ref：

$$A \cdot (x_{t-1}-\mu_\theta)^2 \;+\; \beta \cdot (\mu_\theta-\mu_{\text{ref}})^2$$

- **update**：只训 LoRA；每步一次 DiT 前反向，单图 10 次（LLM 单条 response 1 次）。

## 2. GRPO 怎么做

对照 [02 篇](04_02_算法演化.md) §3.1，GRPO 单步分四段：rollout（§2.1）→ reward/advantage（§2.2）→ 训练前向与 logprob（§2.3）→ loss/update 与训推修正（§2.4–§2.5）。

**核心结论**：loss 公式一字不改，唯一重定义的是 **logprob（§2.3）**；clip 范围、KL 闭式与训推失配修法均为其后果。

### 2.1 rollout：轨迹与 pair

相比 LLM 逐 token 生成，diffusion 产出去噪链，每步即一次 RL 决策：

<img src="../assets/15-diffusion-rl/fig-06.png" alt="同一 prompt 的一组轨迹：LLM 与 diffusion" width="720" />

- **state / action**：diffusion 为 `(prompt, x_t)` → $x_{t-1}$；LLM 为 `(prompt, 已生成前缀)` → 下一个 token。
- **reward / 定长**：仅末端出图打一个标量分；步数定死为 10，无 03 篇 §3.3 的长尾。
- **pair 与缓存**：每步 $(x_t, x_{t-1})$ 称一个 **pair**，作单训练样本（对应 LLM 单 token 位置）；rollout 缓存每步 $(x_t, x_{t-1})$、logprob 与条件（对应 LLM `experiences`）。

### 2.2 advantage：组内归一

同 LLM，同 prompt 采一组并组内标准化（HPS 对应 RM，此环不变）：

$$A_i = \frac{R_i - \bar R}{\sigma_R + \varepsilon}$$

$\bar R$、$\sigma_R$ 为组内均值和标准差，$\varepsilon$ 防除零。

| | LLM | diffusion |
| --- | --- | --- |
| 一组 | 同 prompt 的 $G$ 条回答 | 同 prompt 的 16 张图 |
| $R_i$ | RM 给整条回答的分 | HPS 给整张图的分 |
| $A_i$ 使用者 | 回答内每个 token | 轨迹内每个 pair |

### 2.3 logprob

**[LLM 回忆]**

rollout 记下实采 token 的对数概率作 `old_logp`；update 多次更新权重后重算 `new_logp`，`ratio = exp(new_logp - old_logp)` 送入 clip（§2.4）。单次 update 用三份 logprob：

| logprob | 来源 |
| --- | --- |
| `old_logp`（分母） | rollout 当场记，或训练前向重算（差异见 §2.5） |
| `new_logp`（分子） | 训练前向，actor 计算 |
| `ref`（KL 用） | 训练前向，ref 计算 |

**[diffusion：logprob 怎么算]**

一步去噪分两步：
1. **瞄准**：DiT 预测 $\hat v$，走一步到均值 $\mu_\theta = x_t - \hat v\,\Delta t$（10 步则 $\Delta t = 0.1$）。
2. **加噪**：叠加逐元素高斯噪声得 $x_{t-1} = \mu_\theta + \sigma_t \epsilon$（$\epsilon \sim \mathcal{N}(0, I)$，$\sigma_t$ 随步数变）。

这是 **Flow-GRPO** 的改造（非 flow matching 原生）：原版确定性 ODE 无 logprob，改走 SDE 每步加噪才有可算密度，且出图边际分布与 ODE 一致。

> **速查：ODE vs SDE 采样**
> - **ODE**（flow matching、DDIM，§1.1）：$x \leftarrow x - \hat v\,\Delta t$，确定性，同 $x_T$ 出同图，**无 logprob**（ratio 恒为 1 无法学习）。
> - **SDE**（DDPM、Flow-GRPO）：$x \leftarrow (x - \hat v\,\Delta t) + \sigma_t\epsilon$，同 $x_T$ 出不同图，**有 logprob**；LLM 无论 temperature 多低都有 softmax 概率，无此问题。

一维示例（$\mu = 0.50, \sigma = 0.10$）：落点 `0.50 / 0.60 / 0.80` 对应钟形曲线高度 `3.99 / 2.42 / 0.04`，logprob 为 `1.38 / 0.88 / −3.12`（离 $\mu$ 越远越小）。

<img src="../assets/15-diffusion-rl/fig-07.png" alt="一维例子：钟形曲线上三个落点的高度" width="620" />

真实 $x_{t-1}$ 含 65536 元素，逐元素算高斯对数密度再取 **mean**（拉回单元素量级）：

$$\log p(x_{t-1} \mid x_t) = \operatorname{mean}_i \left[ -\frac{(x_{t-1,i} - \mu_i)^2}{2\sigma_t^2} - \log \sigma_t - \tfrac{1}{2}\log 2\pi \right]$$

**[对回 LLM]**

| | LLM | diffusion |
| --- | --- | --- |
| 条件 → 输出 | 前缀 token → 词表概率表 | 带噪 latent $x_t$ → 瞄准均值 $\mu_\theta$ |
| 采出 action | 单个 token | 下一步 latent $x_{t-1}$（65536 实数） |
| logprob | 查表取对数：$\log P(\text{token} \mid \text{前文})$ | 逐元素代高斯公式取 mean：$\log p(x_{t-1} \mid x_t)$ |

<img src="../assets/15-diffusion-rl/fig-08.png" alt="一个 action 的 logprob 怎么得到：LLM 与 diffusion" width="640" />

### 2.4 loss

**[公式照搬]**

单 pair loss 与 LLM 单 token 完全一致：

$$\mathcal{L} = -\min\big(\rho A,\ \mathrm{clip}(\rho,\,1-\epsilon,\,1+\epsilon)\,A\big) + \beta\,D_{\mathrm{KL}}$$

其中 $\rho = \exp(\text{new\_logp} - \text{old\_logp})$ 为新旧策略概率比，$A$ 为 §2.2 组内优势，$D_{\mathrm{KL}}$ 为 actor 与 ref 的散度。代入高斯后两项化为 MSE（按 $A$ 符号拉近/推远采样步，并拉回 ref）；公式不动，仅 clip 范围与 KL 算式变化：

<img src="../assets/15-diffusion-rl/fig-09.png" alt="loss 公式一字不改，clip 和 KL 两处数值从 LLM 的做法换成 diffusion 的做法，右侧给出原因" width="940" />

### 2.5 训推不一致

$\rho$ 分母本应是推理引擎采样概率，实际隔着三段差（见 04 训推一致性篇）：

<img src="../assets/15-diffusion-rl/fig-10.png" alt="四个 logprob 和三段差：引擎差、采样到步首、步内；重算的 ρ 只盖步内，bypass 的 ρ 三段全包" width="860" />

> 数值出自 04 篇 MoE 任务（路由切 expert 可将 ① 放大两量级）；dense 小得多，diffusion 侧未实测。

| 差 | 来源 | 量级 |
| --- | --- | --- |
| ① 引擎差 | norm 算子内部 fp32，两边回转低精度位置不同 | 最大（KL ≈ 0.0136） |
| ② 采样到步首 | rollout 领先几批（同步为 0） | 同 ③ |
| ③ 步内 | 同批多次 update | 隔 1 版 KL ≈ 1e-5 |

分母取重算 `old_logp` 或 `rollout_logp` 两边均可选；**唯一差别在 ① 的修法**。

**[LLM：乘法修正]** —— loss 外乘重要性权重 $w$

单 token logprob 相减取 $\exp$ 即精确密度比 $w$（记训练分布为 $p_\theta$、推理采样分布为 $q$）。$w$ 不回传梯度，乘在 §2.4 clip loss 外（04 篇称 decoupled），把采自 $q$ 的样本重加权回 $p_\theta$ 以消除 ①：

$$w = \exp(\text{old\_logp} - \text{rollout\_logp}) = \frac{p_\theta(a)}{q(a)},\qquad \mathbb{E}_{p_\theta}[f] = \mathbb{E}_{q}\big[w\,f\big]$$

$$\mathcal{L} = -\frac1B\sum_j w_j \min\big(\rho_j A_j,\ \mathrm{clip}(\rho_j)\,A_j\big)$$

**[diffusion：乘法这条路断了]**

因 logprob 对 $N=65536$ 元素取了 mean（§2.3），相减取 $\exp$ 得到的是 $N$ 次方根而非整步密度比：

$$\exp(\text{old\_logp} - \text{rollout\_logp}) = \Big(\prod_i \frac{p_i}{q_i}\Big)^{1/N} = \Big(\frac{p_\theta(x_{t-1})}{q(x_{t-1})}\Big)^{1/N}$$

- **精确连乘崩溃**：若改用不取 mean 的精确密度比 $\prod_i p_i/q_i$，每元素 `1e-4` 的对数误差沿 65536 维累加后，$w$ 落在 $e^{\pm 6.5}$（跨 5 个量级）；batch 按 $w$ 加权平均时，单条 $w=700$ 占八成权重，有效 batch size 塌到 1。
- **LLM 为何无事**：$w$ 按单 token（一维）算；整条 response 连乘同样崩溃。

**[diffusion：加法修正]** —— 直接修正梯度

不动样本权重，从 score 梯度中扣除采样分布下的均值偏移（高斯下 $\nabla_\theta \log p_\theta(x) \propto x - \mu_\theta$，即 §1.2 拉近/推远方向）：

$$\nabla_\theta \log p_\theta(x_{t-1}) \;\longrightarrow\; \nabla_\theta \log p_\theta(x_{t-1}) - \underbrace{\nabla_\theta \log p_\theta(\mu_q)}_{\text{采样分布均值方向，on-policy 为 }0}$$

<img src="../assets/15-diffusion-rl/fig-11.png" alt="自己采样时 score 的箭头互相抵消，engine 采样时平均指向 μq − μθ" width="860" />

- **扣除项**：图中琥珀箭头 $\mu_q - \mu_\theta$（引擎差，on-policy 为 0）；rollout 回传 $\mu_q$，训练前向已有 $\mu_\theta$，算梯度时直接代入。
- **实现与局限**：`miles` LLM 侧用 `--loss-type score_centering`，diffusion 侧见 fork [PR #298](https://github.com/radixark/miles_diffusion/pull/298)；仅去梯度偏置、未变换采样分布，不等价乘法修正。

## 3. 负载

放置沿用 03 训推协同篇：共池（同步）轮流占卡，分池（异步）各占一组并行。LLM 基准取 03 篇 Qwen3-30B-A3B（16×B200），diffusion 取前言 SD3 demo（DiT 2.5B、全套约 8B、2 卡）。显存与计算均按模型总量计，与卡数无关：

| 维度 | LLM RL | diffusion RL | 详见 |
| --- | --- | --- | --- |
| 显存峰值 | update（训练态最重） | rollout（text encoder 常驻） | §3.1 |
| 计算 | 逐 token，有长尾 | 每步整段重算，定长规整 | §3.2 |
| 传输大头 | 权重同步 61 GB | 轨迹，每批约 1 GB | §3.3 |

### 3.1 显存

静态权重均为 参数量 × dtype，差异在动态增长项与训练态体量：

| 阶段 | LLM | diffusion |
| --- | --- | --- |
| rollout | 推理权重 61 GB + **KV cache 约 100 GB（随并发 × 长度涨）** | DiT 5 GB + **text encoder 11 GB** + VAE 0.2 GB + 激活（随分辨率涨），**无 KV** |
| 打分 | RM（外部服务） | HPS 约 2 GB |
| 训练前向 | actor bf16 61 GB（不推荐直接复用推理 `rollout_logp`）+ ref 61 GB | 重算复用 update 底座 5 GB（多默认用推理结果）；ref 随 update 跑 |
| update | actor 训练态 488 GB（bf16 61 + 梯度/优化器 427）+ 激活 | 冻结底座 5 GB（兼任 ref）+ LoRA 几十 MB + 激活 |

> 数据相关显存：前反向 = 大（激活）；自回归推理 = 大（KV cache）；无梯度前向 = 可忽略（逐层即释）。

共池下各阶段轮流占卡，两边峰值对调：

<img src="../assets/15-diffusion-rl/fig-12.png" alt="各阶段用到的显存，按权重 / 梯度与优化器状态 / KV 与激活堆叠：LLM 峰值在 update 488 GB，diffusion 在 rollout 16 GB" width="860" />

**[rollout 侧：动态增长项换了]**

- **LLM**：KV cache 随 decode 步数累加。
- **diffusion**：无跨步累加，仅单步临时激活（峰值约百 MB，视频数万 token 才到 GB）；text encoder（11 GB）开头算一次 $c$ 后常驻。

**[update 侧：四类存储随谁缩放]**

权重与优化器状态常驻；梯度单步用完即释放，激活仅从前向保留至反向结束。

| 存储项 | 正比于 | LLM 全参 | diffusion 只训 LoRA |
| --- | --- | --- | --- |
| actor 权重 | 模型总量 | 61 GB | 底座 5 GB + LoRA 几十 MB |
| ref 权重 | 模型总量 | 另存 61 GB | 复用冻结底座（不另占） |
| 梯度、优化器、高精度副本 | **被训参数** | 427 GB | ∝ LoRA（几十 MB） |
| 激活 | **全参主干** × token 数 | 大 | 同左（不随 LoRA 缩） |

- **ZeRO-3**：61 + 427 GB 摊 8 卡 → 每卡 61 GB（03 篇）；**ref = 起点权重**：LLM 全参须另存一份，diffusion 冻结底座即起点。

**[共池闲置项]**（放得下就不 offload，省搬运）

| 在跑 | 闲置（LLM） | 闲置（diffusion） |
| --- | --- | --- |
| rollout | 训练态 488 GB + ref 61 GB | 训练底座 5 GB |
| update | 推理权重 61 GB + KV 约 100 GB | engine 全套 16 GB（DiT + text encoder + VAE） |

> **速查：HPS（Human Preference Score）**
> 角色 = LLM RM，主干为 CLIP（ViT-H，2 GB），对图与 prompt 向量求内积输出标量；经人类偏好微调后由"图文贴合"转为"人类偏好"。可换 PickScore、VLM 裁判或 OCR 规则分。

### 3.2 计算量

相比 LLM 分 prefill 与 decode（见 [推理基础篇](../05_推理优化/05_01_推理基础.md)，decode 靠 KV cache 每步算 1 token），diffusion 无 decode：

<img src="../assets/15-diffusion-rl/fig-13.png" alt="一次前向算什么：LLM decode 与 diffusion 去噪" width="760" />

**[rollout 侧]**

| 单条轨迹 | LLM | diffusion |
| --- | --- | --- |
| 前向次数 | 等于回答长度 | 10 步 × CFG 2 支 = 20 次 |
| 单次 token 数 | 1 | 全部 1357（重算） |
| 长尾 / VAE 解码 | 有长尾 / 无解码 | 无长尾 / 末端解码 1 次（在 engine） |

> **CFG ×2（同 §1.1）**：rollout / update / ref 每次前向均含带与不带 prompt 两支（反向亦穿两支以复现 $\tilde v$ 算 logprob）；下表略去 ×2。

- **耗时规整**：步数与分辨率定死后耗时固定，无 03 篇 §3.3 长尾；视频按帧数线性放大 token 数与 HPS 打分次数。

**[训练侧]**

| 单条轨迹 | LLM | diffusion |
| --- | --- | --- |
| 训练前向：`old_logp` / `ref` | 各 1 次 | 无（用 rollout）/ 每步 1 次随 update |
| update 前反向 | 1 次 | 每步 1 次（共 10 次） |
| 打分 | RM 1 次 | HPS 1 次 |

- **训练更重**：LLM 1 次前向覆盖全句；diffusion 每步独立前向（单图 10 次），拼 batch 仅省墙钟时间、不减总算力；分池不改算力，异步仅隐藏等待（详见 [03 篇](04_03_训推协同.md) §4）。

### 3.3 传输

跨边界搬两类数据：轨迹（推理 → 训练）与权重（训练 → 推理）。相比 03 篇权重占大头，diffusion 正好相反：

<img src="../assets/15-diffusion-rl/fig-14.png" alt="传输的主要来源对调：LLM 在权重同步，diffusion 在轨迹" width="760" />

- **轨迹重**：每对 $(x_t, x_{t-1})$ 须回传，单条 8 MB（11 latent + 正负条件），128 条约 1 GB；视频随帧数涨，小批即达 GB。
- **权重轻**：仅传 LoRA A、B；全量 DiT 也仅 5 GB。
- **共池 vs 分池**：仅权重同步变化（同卡交接 vs NCCL），轨迹均须跨进程搬运。

## 4. 代码：一个 step 的骨架

§2 算法拆三层，可运行版见 [ipynb](https://github.com/Zoey-Cheng/MLSys-Learning-Notes/blob/main/code/15_diffusion_grpo.ipynb)。

```
grpo_step                            主体：rollout → 打分 → 归一 → update
 ├── rollout                         采样，无梯度，记 old_logp
 └── update 循环                      每步一次前向，带梯度，算 new_logp
      └── cfg / sde_step / log_prob  两边共用
```

**[基础：一步去噪和它的 logprob]** ｜ §2.3

```python
def cfg(dit, x, sigma, cond, null_cond, w=4.5):
    """CFG：带、不带 prompt 各跑一次，差值放大 w 倍。每次调用 = 两次前向"""
    v_pos, v_neg = dit(x, sigma, cond), dit(x, sigma, null_cond)
    return v_neg + w * (v_pos - v_neg)


def sde_step(v, x, sigma, sigma_next, noise_level=0.7):
    """一步去噪：先算瞄准点 μ，再加一份噪声落到 x_prev

    返回 x_prev、mu（都是 (B,16,64,64)）、std（标量）
    """
    dt  = sigma_next - sigma                                 # 负数，时钟往 0 走
    std = noise_level * (sigma / (1 - sigma)).sqrt() * (-dt).sqrt()
    mu  = x + v * dt                                         # 略去 SDE 的漂移修正项
    return mu + std * torch.randn_like(mu), mu, std


def log_prob(x_prev, mu, std):
    """高斯对数密度，对非 batch 维取 mean → (B,)"""
    ll = -((x_prev - mu) ** 2) / (2 * std ** 2) - torch.log(std)
    return ll.mean(dim=(1, 2, 3))                            # 65536 个元素取平均，不是求和
```

此处的 `mean` 直接导致：clip 收紧到 `1e-4`（§2.4），乘法修正失效（§2.5）。

**[① rollout：一次采 G 条，每步都记下来]** ｜ §2.1

```python
@torch.no_grad()
def rollout(dit, cond, null_cond, sigmas, G=16, n_steps=10):
    """同一 prompt 采 G 条轨迹

    返回 traj（长度 n_steps，每项 (x_t, x_prev, old_logp)）和最终 latent (G,16,64,64)
    """
    x, traj = torch.randn(G, 16, 64, 64) * sigmas[0], []
    for i in range(n_steps):
        v = cfg(dit, x, sigmas[i], cond, null_cond)          # 整段 1357 个 token 全算
        x_prev, mu, std = sde_step(v, x, sigmas[i], sigmas[i + 1])
        traj.append((x, x_prev, log_prob(x_prev, mu, std)))  # old_logp 当场记下
        x = x_prev                                           # 下一步输入全变，没什么可复用
    return traj, x
```

**[②③⑤ 一个 step：打分、归一、update]** ｜ §2.2、§2.4

```python
def grpo_step(dit, opt, cond, null_cond, sigmas, eps=1e-4, beta=0.01):
    traj, x0 = rollout(dit, cond, null_cond, sigmas)
    R = hps(vae.decode(x0))                                  # ② 打分，一条轨迹一个分
    A = (R - R.mean()) / (R.std() + 1e-4)                    # ③ 组内归一，10 步共用

    loss = 0
    for i, (x_t, x_prev, old_logp) in enumerate(traj):       # ⑤ 一步 = 一条训练样本
        v = cfg(dit, x_t, sigmas[i], cond, null_cond)        # actor，带梯度
        _, mu, std = sde_step(v, x_t, sigmas[i], sigmas[i + 1])

        with torch.no_grad(), dit.disable_adapter():         # ref = 关掉 LoRA 的自己
            v_ref = cfg(dit, x_t, sigmas[i], cond, null_cond)
            _, mu_ref, _ = sde_step(v_ref, x_t, sigmas[i], sigmas[i + 1])

        ratio = (log_prob(x_prev, mu, std) - old_logp).exp() # 分母来自 rollout，没有重算
        surr  = torch.min(ratio * A, ratio.clamp(1 - eps, 1 + eps) * A)
        kl    = ((mu - mu_ref) ** 2).mean(dim=(1, 2, 3)) / (2 * std ** 2)   # 闭式
        loss  = loss + (-(surr - beta * kl)).mean()

    loss.backward(); opt.step(); opt.zero_grad()
```

## 5. 小结

**结构（§1–§2）**：GRPO 骨架不变，仅每步输出从"下一 token"换为"去噪一步"。

| 部件 | LLM RL | diffusion RL |
| --- | --- | --- |
| 每步产出 | 下一个 token | 去噪一步（更干净的 latent） |
| 单条训练样本 | 单 token 位置 | 单步 pair $(x_t, x_{t-1})$ |
| logprob | 查词表取对数 | 高斯对数密度，65536 元素取平均 |
| clip 范围 | 0.2 | 1e-4 |
| KL 算式 | 采样估计 | 同方差高斯闭式直算 |
| 引擎差修法 | loss 乘重要性权重 | 乘法崩溃，改为梯度减偏置 |
| ratio 分母默认 | 训练侧重算 | 复用 rollout 缓存 |
| logprob 存在性 | 恒有（softmax 概率） | 仅 SDE 采样存在 |

**调度映射（§2、§3）**：对照 03 训推协同篇的 step 表，槽位不变、内容替换：

| 阶段 | LLM GRPO（03 训推协同篇） | diffusion（按配置估） |
| --- | --- | --- |
| ① rollout | actor 推理态 | actor 推理态（`sgl-d`） |
| ② reward | RM | HPS |
| ③ advantage | CPU，摊到 token | CPU，摊到 pair |
| ④ update 准备 | ref 前向、重算 `old_logp` | 无（直接复用 rollout 缓存，见 §2.5） |
| ⑤ update | 训练引擎 | 训练引擎（仅加载 DiT，含 ref） |
| 权重同步 | 全量 | 仅传 LoRA |

<img src="../assets/15-diffusion-rl/fig-15.png" alt="GRPO 一个 step 的五个阶段，换到 diffusion 上" width="820" />

- **`sgl-d`**：SGLang 内 diffusion 推理栈简写（同仓 LLM 栈为 `srt`）。

**负载（§3）**：
- **计算与延迟**：rollout 单次前向从 1 token 变为整段 1357 token；步数定死，无长尾。
- **显存与传输**：rollout 动态项由 KV cache 换为激活，峰值从 update 移至 rollout；池间传输大头由权重同步换为轨迹。
