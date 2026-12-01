> **芳林新叶催陈叶，流水前波让后波。**
> 
> —— 刘禹锡《乐天见示伤微之敦诗晦叔三君子皆有深分因成是诗以寄》


# 一. 概述

Mamba 是一种基于选择性状态空间模型（Selective State Space Model, SSM）的序列建模架构，目标是在保持线性复杂度的同时，获得可与 Transformer 竞争的建模能力。

自 2017 年《Attention Is All You Need》发表以来，Transformer 成为语言、图像、音频等模态基础模型的主流架构，其核心是自注意力（self-attention）模块。注意力机制的瓶颈在于：对长度为 $L$ 的序列，计算量与内存占用均随 $L$ 平方增长（$O(L^2)$），长序列训练与大规模推理的成本因此居高不下。

围绕这一瓶颈，研究者提出了多种次二次方（subquadratic）架构，包括线性注意力、门控卷积与循环模型，以及结构化状态空间模型（SSM）。它们理论上都能以线性复杂度处理长序列，但在语言这类依赖内容感知推理的任务上，长期不及注意力机制。

Mamba 将这一差距归因于时不变模型缺乏基于内容的推理能力，并给出三项相互配套的设计：

1. 选择机制（selection mechanism）：令 SSM 的核心参数 $\Delta, B, C$ 成为输入的函数，使模型能依据当前 token 决定写入或保留哪些信息；
2. 硬件感知算法（hardware-aware algorithm）：选择性破坏了 SSM 原有的卷积形式，Mamba 转而在循环模式下实现 GPU 友好的并行扫描，沿用 FlashAttention 的核融合与重算思路；
3. 简化的端到端架构：不使用注意力，也不使用独立的 MLP 块，仅由统一的 Mamba 块堆叠而成。

Mamba 的推理吞吐约为同尺寸 Transformer 的 5 倍，计算量随序列长度线性增长，并在语言、音频、基因组等任务上取得当时最优的结果。此后这一谱系持续演进：

| 版本 | 论文 | 核心思想 |
|------|------|----------|
| Mamba-1 | Gu & Dao, 2023, [arXiv:2312.00752](https://arxiv.org/abs/2312.00752) | 选择性 SSM + 硬件感知扫描 |
| Mamba-2 | Dao & Gu, 2024, [arXiv:2405.21060](https://arxiv.org/abs/2405.21060) | 状态空间对偶性（SSD），SSM 与注意力统一于半可分矩阵 |
| Mamba-3 | Lahoti et al., 2026, [arXiv:2603.15569](https://arxiv.org/abs/2603.15569) | 推理优先设计：梯形离散化、复数状态、MIMO |

下文依次回顾 Transformer 与 RNN 的取舍、介绍 SSM 基础，再讨论 Mamba 的三代演进，最后回到标题提出的问题。各章内容如下。
- 第二章（Transformer 与 RNN）：由注意力公式 $QK^\top$ 出发，比较 Transformer 并行但平方复杂、RNN 线性但串行的取舍，并给出各层类型的复杂度对照表。
- 第三章（SSM）：从连续时间动力系统 $\dot{x}=Ax+Bu$ 讲起，依次介绍离散化、卷积与递推两种计算形式，以及 S4 如何通过 HiPPO 初始化与结构化参数化使 SSM 实用化。
- 第四章（Mamba-1）：先给出整体块结构，再讨论选择机制、硬件感知扫描与 S6 伪代码，最后列出实测结果与官方模型代码。
- 第五章（Mamba-2）：介绍状态空间对偶性（SSD），说明 SSM 与注意力如何统一于半可分矩阵，并给出 SSD 层的最小实现与效率数据。
- 第六章（Mamba-3）：讨论推理优先的三项改进，即梯形离散化、复数状态与 MIMO，并用 Pareto 前沿与长度外推实验加以验证。
- 第七章（结语）：综合三代演进，回答 Mamba 能否挑战 Transformer。

# 二. Transformer 和 RNN

Mamba 试图弥合 Transformer 与 RNN 这两种经典范式的差距，因此有必要先回顾两者各自的优势与短板。

## 2.1 Transformer：并行但平方复杂

Transformer 的核心是缩放点积注意力（Scaled Dot-Product Attention）：

$$\text{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V$$

其中查询 $Q$、键 $K$、值 $V$ 均来自输入的线性投影，$d_k$ 为键的维度。注意力矩阵 $QK^{\top}$ 显式计算了序列中任意两个位置之间的相似度，由此带来两方面后果。

一方面，任意两个 token 之间的路径长度恒为 $O(1)$，梯度传播直接，长程依赖建模能力强，且整个序列可以完全并行计算。另一方面，$QK^{\top}$ 是 $L \times L$ 的矩阵，计算与存储均为 $O(L^2)$；推理时的 KV cache 随序列长度线性增长，进一步加重内存压力。

![0.png](/assets/images/mamba/0.png)
图 1：Transformer 的编码器—解码器架构。编码器将输入序列映射为连续表示，解码器在生成每个 token 时通过交叉注意力读取该表示。两侧均由注意力、前馈网络与残差归一化构成的同质块堆叠而成，这一设计范式后来被 Mamba 继承并简化。解码器自注意力的代价在于，每个新 token 都需与全部历史 token 计算相似度。来源：Vaswani et al., 2017, arXiv:1706.03762，图 1。

![1.png](/assets/images/mamba/1.png)
图 2：缩放点积注意力。计算流依次为 $QK^{\top}$、除以 $\sqrt{d_k}$、可选掩码、softmax 与乘 $V$。其中 $L \times L$ 的注意力矩阵显式保存了每对位置的关系，既是表达力的来源，也是 $O(L^2)$ 计算与内存占用的根源。推理时的 KV cache 为避免重算该矩阵而缓存 $K,V$，代价是内存随序列长度线性增长。来源：Vaswani et al., 2017, arXiv:1706.03762，图 2（左）。

![2.png](/assets/images/mamba/2.png)
图 3：多头注意力。$Q,K,V$ 分别投影到 $h$ 个子空间并行执行缩放点积注意力，拼接后再经线性投影 $W^O$ 输出。不同头可捕捉不同类型的关系，相当于以多个低维注意力覆盖高维注意力；头数提升表达力，但不改变 $O(L^2)$ 的主复杂度。来源：Vaswani et al., 2017, arXiv:1706.03762，图 2（右）。

## 2.2 RNN：线性但串行

循环神经网络（RNN）采取相反的方式，通过一个固定大小的隐状态 $h_t$ 在时间上递推：

$$h_t = f\left(W_h h_{t-1} + W_x x_t + b\right), \quad y_t = g(W_y h_t)$$

![3.png](/assets/images/mamba/3.png)
图 4：循环神经网络沿时间步展开。输入 A、B、C 依次进入同一循环单元，隐状态逐步传递；解码端由 \<EOS\> 启动，再逐步生成 W、X、Y、Z。每一步都依赖上一步的隐状态，训练时无法沿时间维并行。来源：Sutskever et al., 2014, arXiv:1409.3215，图 1。

![4.png](/assets/images/mamba/4.png)
图 5：LSTM 记忆单元的结构。方框内 $g$ 与 $h$ 为输入、输出门，自环的权重固定为 $1.0$，构成常数误差轮转（constant error carousel），使误差信号能在长时间步上近乎不衰减地传播；门控单元 $in_j$、$out_j$ 决定何时写入与读出记忆。这张图解释了 RNN 如何通过结构化设计缓解梯度消失，但递推本身仍保持串行。来源：Hochreiter & Schmidhuber, 1997, Neural Computation 9(8), 图 1。

每个时间步只处理当前 token 与上一时刻的隐状态，计算量为 $O(L)$，内存占用为 $O(1)$。代价是计算严格串行，训练时无法沿时间维并行展开；固定维度的隐状态还构成信息瓶颈，长程信息随递推逐渐稀释，并伴随梯度消失或爆炸问题。


下面的代码用 PyTorch 实现一个最小循环单元，对应本节开头的递推式 $h_t = f(W_h h_{t-1} + W_x x_t + b)$。前向循环必须逐时间步进行，无法像注意力那样一次并行展开，这正是 RNN 训练缓慢的根源。

```python
import torch
import torch.nn as nn

class SimpleRNNCell(nn.Module):
    """单步循环单元: h_t = tanh(W_h h_{t-1} + W_x x_t + b)"""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.W_xh = nn.Linear(input_size, hidden_size)
        self.W_hh = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x_t, h_prev):
        return torch.tanh(self.W_xh(x_t) + self.W_hh(h_prev))

class SimpleRNN(nn.Module):
    """沿时间步串行递推的 RNN"""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.cell = SimpleRNNCell(input_size, hidden_size)

    def forward(self, x):
        # x: (L, B, input_size)
        h = x.new_zeros(x.size(1), self.cell.W_hh.out_features)
        outputs = []
        for t in range(x.size(0)):        # 逐时间步，无法并行
            h = self.cell(x[t], h)
            outputs.append(h)
        return torch.stack(outputs)       # (L, B, hidden_size)
```

`for t in range(L)` 这一循环无法用矩阵运算替代：第 $t$ 步必须等待第 $t-1$ 步的隐状态。相比之下，第 3 章的 SSM 可借助卷积或并行扫描在训练时同时处理全部时间步。

下表列出几种层类型的复杂度（$n$ 为序列长度，$d$ 为表示维度）：

| 层类型 | 每层复杂度 | 序列操作数 | 最大路径长度 |
|--------|-----------|-----------|-------------|
| 自注意力 | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ |
| 循环（RNN） | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ |
| 卷积 | $O(k \cdot n \cdot d^2)$ | $O(1)$ | $O(\log_k n)$ |
| SSM / Mamba | $O(n \cdot d)$ | $O(1)$（并行扫描） | $O(n)$ |

> 来源：Vaswani et al., 2017，表 1（前两行）；SSM/Mamba 行为本文补充。

可见，Transformer 以 $O(L^2)$ 的代价换取并行性与长程建模能力，RNN 则以串行计算换取 $O(L)$ 复杂度与 $O(1)$ 内存。若能兼得 RNN 的线性复杂度、常量内存与 Transformer 的并行训练能力，上述取舍便不再必要。状态空间模型及其后的 Mamba 正是沿这一方向展开的工作。

# 三. SSM

状态空间模型（State Space Model, SSM）源自控制理论，用于描述线性时不变（Linear Time-Invariant, LTI）动力系统。Mamba 即建立在这一谱系之上，其直接前身是 S4。

## 3.1 连续形式：一个线性动力系统

SSM 把输入信号 $x(t)$ 映射到输出 $y(t)$，中间经由一个隐状态 $h(t)$：

$$
\begin{aligned}
h'(t) &= \mathbf{A}\, h(t) + \mathbf{B}\, x(t), \\
y(t) &= \mathbf{C}\, h(t) + \mathbf{D}\, x(t).
\end{aligned}
$$

![5.png](/assets/images/mamba/5.png)
图 6：HiPPO 框架。给定输入函数 $f$，在任意时刻 $t$ 都存在一个对历史的最优多项式投影 $g^{(t)}$，其系数沿连续时间的 ODE 演化；离散化后得到递推 $c_{k+1}=A_k c_k+B_k f_k$。这一递推正是状态空间模型的离散形式，说明 SSM 的长程记忆能力有明确的数学依据。来源：Gu et al., 2020, arXiv:2008.07669，图 1。

![6.png](/assets/images/mamba/6.png)
图 7：HiPPO 状态空间模型的递推结构。隐状态 $h_{t-1}$ 经转移算子 $\tau$ 更新为 $h_t$，由观测函数 $f_t$ 读出；与此同时，历史系数 $c_{t-1}$ 经 $A_t$、$B_t$ 与 HiPPO 算子更新为 $c_t$。这一结构展示了 SSM 如何把长历史压缩进固定维度的状态，是理解后续离散化与卷积形式的基础。来源：Gu et al., 2020, arXiv:2008.07669，图 2。

其中 $\mathbf{A} \in \mathbb{R}^{N \times N}$ 是状态转移矩阵，$\mathbf{B} \in \mathbb{R}^{N \times 1}$ 与 $\mathbf{C} \in \mathbb{R}^{1 \times N}$ 分别是输入、输出投影矩阵，$\mathbf{D}$ 是直连项，通常可以省略。直观地说，$\mathbf{B}$ 决定输入如何写入状态，$\mathbf{A}$ 决定状态如何演化，$\mathbf{C}$ 决定状态如何读出为输出。

## 3.2 离散化：从连续到递推

真实数据（如文本 token）是离散的，需要先将连续系统离散化。常用的零阶保持（Zero-Order Hold, ZOH）与双线性（bilinear）方法，都通过一个可学习的步长 $\Delta$ 把连续参数转化为离散参数 $\bar{\mathbf{A}}, \bar{\mathbf{B}}$：

$$\bar{\mathbf{A}} = e^{\Delta \mathbf{A}}, \qquad \bar{\mathbf{B}} = (\Delta \mathbf{A})^{-1}\left(e^{\Delta \mathbf{A}} - I\right) \cdot \Delta \mathbf{B},$$

离散化后的递推形式为：

$$h_t = \bar{\mathbf{A}}\, h_{t-1} + \bar{\mathbf{B}}\, x_t, \qquad y_t = \mathbf{C}\, h_t.$$

![7.gif](/assets/images/mamba/7.gif)
图 8：SSM 的离散化过程。连续信号 $x(t)$ 经步长 $\Delta$ 采样为离散序列 $x_t$，并以零阶保持将相邻采样点之间的信号视为常值。此处的 $\Delta$ 仍是固定的时间分辨率，Mamba 的改动是令其随输入变化（见图 15）。离散化后的 $\bar{\mathbf{A}}$ 具有记忆衰减的含义，其取值越接近 1，历史信息保留越久。来源：Grootendorst, 2024，《A Visual Guide to Mamba and State Space Models》（动态示意图）。

这一递推表明 SSM 与 RNN 同属一类计算模式：维护一个隐状态并逐时间步更新。区别在于，SSM 的状态转移由 $\bar{\mathbf{A}}$ 给出，具有明确的数学结构。

## 3.3 卷积形式：并行训练的基础

对线性时不变系统，递推可以展开为卷积。令卷积核为

$$\bar{\mathbf{K}} = \left(\mathbf{C}\bar{\mathbf{B}},\ \mathbf{C}\bar{\mathbf{A}}\bar{\mathbf{B}},\ \ldots,\ \mathbf{C}\bar{\mathbf{A}}^{L-1}\bar{\mathbf{B}}\right),$$

则整段输出可直接写为 $y = x \circledast \bar{\mathbf{K}}$。

![8.gif](/assets/images/mamba/8.gif)
图 9：SSM 的卷积视角。由于 $\bar{\mathbf{A}},\bar{\mathbf{B}},\bar{\mathbf{C}}$ 对所有时刻相同，第 $t$ 步输出可写成过去 $t$ 个输入与卷积核 $\bar{\mathbf{K}}$ 的加权和，整段序列因而可用 FFT 一次性并行计算。这是 S4 训练效率的来源，同时也意味着模型无法按内容选择记忆。来源：Grootendorst, 2024（动态示意图）。

由此得到 SSM 的三种等价形式：

| 视角 | 形式 | 复杂度 | 用途 |
|------|------|--------|------|
| 连续 | $h'(t) = \mathbf{A}h + \mathbf{B}x$ | — | 理论建模 |
| 递推 | $h_t = \bar{\mathbf{A}}h_{t-1} + \bar{\mathbf{B}}x_t$ | $O(L)$ 推理 | 自回归生成 |
| 卷积 | $y = \bar{\mathbf{K}} \circledast x$ | $O(L \log L)$ 训练 | 并行训练 |

训练时采用卷积形式以并行计算，推理时切换为递推形式以获得线性复杂度与常量内存。SSM 正是借此缓解 Transformer 与 RNN 之间的矛盾。

## 3.4 S4：使 SSM 实用化的关键改进

朴素 SSM 在长序列上难以训练：$\bar{\mathbf{A}}$ 的高次幂引起数值不稳定，直接实现的计算复杂度也过高。S4（Structured State Spaces, Gu et al., 2021, [arXiv:2111.00396](https://arxiv.org/abs/2111.00396)）通过两项设计解决了这些问题：

1. HiPPO 初始化：用 Legendre/Laguerre 多项式投影等特定结构初始化 $\mathbf{A}$，使状态能够保留较长的历史信息；
2. 结构化参数化与高效算法：将 $\mathbf{A}$ 对角化或规范化为易于计算的形式，配合 FFT 等算法降低计算复杂度。


![9.png](/assets/images/mamba/9.png)
图 10：S4 论文对结构化状态空间模型的总览。左栏为连续形式 $\dot{x}=Ax+Bu,\ y=Cx+Du$；中栏说明 HiPPO 理论如何用特定基函数将长历史压缩进状态，蓝色曲线为输入信号，红色虚线为其记忆近似；右栏给出 S4 的离散表示，递推形式 $x=\bar{A}x+\bar{B}u$ 与卷积形式 $y=\bar{K}*u$ 相互对偶。三栏分别对应长程记忆的理论基础与高效计算两个方面。来源：Gu et al., 2021, arXiv:2111.00396，图 1。

![10.png](/assets/images/mamba/10.png)
图 11：S4 论文的初始化消融实验。图中比较非结构化 SSM 在 CIFAR-10 上的验证准确率，蓝色、绿色与红色曲线分别对应 HiPPO、对角与随机初始化，虚线与实线分别对应冻结与训练 $\mathbf{A}$。仅改变 $\mathbf{A}$ 的初始化，准确率即出现明显差距，HiPPO 初始化在整个训练过程中保持领先。来源：Gu et al., 2021, arXiv:2111.00396，图 9。

S4 在 Long Range Arena（LRA）等长序列基准上以线性复杂度追平甚至超过 Transformer，带动了结构化 SSM 的研究。但 S4 及其后续工作（S5、H3、SaShiMi 等）都是线性时不变的：$\mathbf{A}, \mathbf{B}, \mathbf{C}, \Delta$ 对所有 token 均为固定常数，记忆规则不随输入内容改变。Mamba 的选择机制正是针对这一限制提出的。


## 3.5 模型代码实现

上一节从矩阵分解的角度说明了 S4 的高效算法。下面给出一份可运行的精简实现，取自官方仓库 `state-spaces/s4` 的 `models/s4/s4d.py`（对角参数化版本 S4D）。代码保留了状态空间模型的离散参数、卷积核生成与 FFT 卷积三个环节，分别对应 3.1 节的离散形式、3.3 节的卷积视角与 3.4 节的结构化参数化。

```python
import math
import torch
import torch.nn as nn
from einops import repeat

class S4DKernel(nn.Module):
    """由对角 SSM 参数生成卷积核 K"""

    def __init__(self, d_model, N=64, dt_min=0.001, dt_max=0.1):
        super().__init__()
        H = d_model
        # 步长 Δ 在对数区间内随机初始化，对应离散化参数
        self.log_dt = nn.Parameter(
            torch.rand(H) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        )
        # C 为复数输出投影，实部虚部打包存储
        C = torch.randn(H, N // 2, dtype=torch.cfloat)
        self.C = nn.Parameter(torch.view_as_real(C))
        # A = -exp(log_A_real) + i * A_imag，负实部保证状态稳定
        self.log_A_real = nn.Parameter(torch.log(0.5 * torch.ones(H, N // 2)))
        self.A_imag = nn.Parameter(
            math.pi * repeat(torch.arange(N // 2), 'n -> h n', h=H)
        )

    def forward(self, L):
        dt = torch.exp(self.log_dt)                     # (H,)   离散步长
        C = torch.view_as_complex(self.C)               # (H,N)  输出投影
        A = -torch.exp(self.log_A_real) + 1j * self.A_imag
        # 对角离散：Abar = exp(A·Δ)，K_l = C·Abar^l·(exp(A·Δ)-1)/A
        dtA = A * dt.unsqueeze(-1)                      # (H,N)
        K = dtA.unsqueeze(-1) * torch.arange(L, device=A.device)
        C = C * (torch.exp(dtA) - 1.) / A
        K = 2 * torch.einsum('hn, hnl -> hl', C, torch.exp(K)).real
        return K                                        # (H,L)  卷积核

class S4D(nn.Module):
    """S4 层：卷积核 + FFT 卷积 + 逐点门控"""

    def __init__(self, d_model, d_state=64):
        super().__init__()
        self.h, self.n = d_model, d_state
        self.D = nn.Parameter(torch.randn(self.h))      # 直连项
        self.kernel = S4DKernel(self.h, N=self.n)
        self.activation = nn.GELU()
        self.output_linear = nn.Sequential(
            nn.Conv1d(self.h, 2 * self.h, kernel_size=1),
            nn.GLU(dim=-2),
        )

    def forward(self, u):
        """u: (B, H, L) -> (B, H, L)"""
        L = u.size(-1)
        k = self.kernel(L)                              # (H,L)
        # 卷积视角：通过 FFT 将 O(L^2) 的循环卷积降为 O(L log L)
        k_f = torch.fft.rfft(k, n=2 * L)
        u_f = torch.fft.rfft(u, n=2 * L)
        y = torch.fft.irfft(u_f * k_f, n=2 * L)[..., :L]
        y = y + u * self.D.unsqueeze(-1)                # 加上直连项 D
        y = self.output_linear(self.activation(y))
        return y
```

代码中的 `log_dt`、`log_A_real`、`A_imag` 与 `C` 是全部可学习参数。`forward` 中的 FFT 卷积对应 3.3 节的卷积形式，也是 S4 能在长序列上保持高效的关键；3.4 节的 HiPPO 初始化则体现在参数初值的选取上。与第 4 章的 Mamba 相比，这里所有参数都与输入无关，因而仍是线性时不变系统，无法进行选择性记忆。

# 四. Mamba-1

## 4.1 整体架构

Mamba 在块结构上做了简化。论文将 Mamba 块视为 H3 块（当时多数 SSM 架构的基础）与门控 MLP 块的统一：

![11.png](/assets/images/mamba/11.png)
图 12：H3、门控 MLP 与 Mamba 块的对比。绿色为线性投影，蓝色为序列变换，橙色为非线性与门控。Mamba 将 H3 的第一个乘法门控替换为激活函数，并与门控 MLP 的 $\sigma$ 门控合并，得到单一同质块。图中卷积位于 SSM 之前：1D 因果卷积先提供局部上下文，使 $\Delta_t$ 的投影能够感知邻近 token，再由 SSM 承担长程选择性记忆。来源：Gu & Dao, 2023, arXiv:2312.00752，图 3。

Mamba 架构既不包含注意力，也不包含独立的 MLP 块，而是由同构的 Mamba 块重复堆叠，再配上 GPT 式的序列主干与语言模型头。数据通路依次为输入线性投影、1D 因果卷积、选择式 SSM、门控与输出投影。以下各节分别讨论选择机制的必要性（4.2）、参数化方式（4.3）与高效扫描算法（4.4），章末给出模型代码。

## 4.2 时不变系统无法进行选择性记忆

Mamba 论文指出，时不变模型无法进行基于内容的推理。这一缺陷在两类合成任务上表现得尤为清楚：

- 选择性复制（Selective Copying）：要求模型从输入中挑出被标记的 token 并复制。标记位置随机、间距不定，时不变系统无法根据内容决定记住什么、忽略什么；
- 归纳头（Induction Heads）：在序列中遇到"…A…B"之后预测下一个 token 为 A。这一能力要求模型依据内容在上下文中检索并关联，同样需要时变参数。

![12.gif](/assets/images/mamba/12.gif)
图 13：时不变 SSM 在选择性复制任务上的失败。由于 $\mathbf{A},\mathbf{B},\mathbf{C}$ 对所有 token 相同，模型对全部输入施加同一套记忆规则，无法区分应当记住或忽略的内容，关键标记因而被噪声淹没。选择性机制的效果可对照图 16。来源：Grootendorst, 2024（动态示意图）。

![13.png](/assets/images/mamba/13.png)
图 14：选择性复制任务。左侧标准复制任务中 token 等间距出现，卷积或线性递推凭固定模式即可解决；右上选择性复制任务中目标 token 被随机噪声包围且间距不定，固定规则失效。论文据此指出，只有输入依赖（input-dependent）的时变模型才能胜任此类任务。来源：Gu & Dao, 2023, arXiv:2312.00752，图 2。

## 4.3 选择机制：让参数成为输入的函数

Mamba 的做法是把 SSM 的参数写成输入的函数，使线性时不变系统变为选择性系统：

$$
\begin{aligned}
B_t &= s_B(x_t), \\
C_t &= s_C(x_t), \\
\Delta_t &= \tau_\Delta\!\left(\text{Parameter} + s_\Delta(x_t)\right),
\end{aligned}
$$

其中 $s_B, s_C, s_\Delta$ 通常为线性投影，$\tau_\Delta$ 常取 softplus。步长 $\Delta_t$ 在选择机制中作用最大：它决定当前 token 更倾向于写入新输入，还是保留已有状态。$B_t$ 与 $C_t$ 分别控制信息的写入与读出。三者共同作用，使模型能依据当前 token 的内容决定写入哪些信息、遗忘哪些信息。

图 15 对比了时不变的 S4 与选择性的 S6。

![14.png](/assets/images/mamba/14.png)
图 15：选择性状态空间模型。中间红色标注的 $B_t, C_t, \Delta_t$ 改为由输入 $x_t$ 投影得到，构成选择机制。其中 $\Delta_t$ 决定状态更新步长，取值越大越倾向于重写记忆，越小越倾向于保留历史。右下角金字塔表示硬件层级：状态维度 $N$ 远大于输入维度，若写入 HBM 将显著拖慢计算，Mamba 改为在 SRAM 中即时重算。来源：Gu & Dao, 2023, arXiv:2312.00752，图 1。

![15.gif](/assets/images/mamba/15.gif)
图 16：选择性 SSM 的动态效果。参数随输入变化后，只有部分 token 被写入状态，其余被跳过。与图 13 的均匀处理相比，状态成为经过筛选的摘要，而非全量历史的平均。这一性质也解释了 Mamba 为何能从 256 的训练长度外推至百万长度（图 20）。来源：Grootendorst, 2024（动态示意图）。

## 4.4 硬件感知算法

选择机制的代价是 $\bar{\mathbf{A}}, \bar{\mathbf{B}}, \bar{\mathbf{C}}$ 不再时不变，卷积形式随之失效，模型只能采用递推计算。而朴素递推是串行的，在 GPU 上效率很低。

Mamba 为此设计了硬件感知算法，思路与 FlashAttention 一致，即避免在 GPU 的高带宽内存（HBM）中生成大尺寸的中间状态。具体做法有三点：

1. 并行扫描（parallel scan）：线性递推 $h_t = \bar{\mathbf{A}}_t h_{t-1} + \bar{\mathbf{B}}_t x_t$ 虽逐步依赖，仍可借助并行前缀和（scan）算法并行化；
2. 核融合（kernel fusion）：将离散化、递推与输出投影等步骤融合进单个 CUDA kernel；
3. 在 SRAM 中重算：离散化后的 $\bar{\mathbf{A}}, \bar{\mathbf{B}}$ 维度远大于输入（状态扩展因子 $N$ 通常取 16），与其在 HBM 中反复读写，不如在片上 SRAM 中按需重算。

![16.gif](/assets/images/mamba/16.gif)
图 17：Mamba 的硬件感知设计。输入与输出需要经过较慢的 HBM，扩展后的状态则在片上 SRAM 内计算并立即使用。核融合将离散化、扫描与输出投影合并为单个 CUDA kernel，避免中间结果写回显存。该思路与 FlashAttention 不生成完整注意力矩阵的做法一致，是 S6 在失去卷积形式后仍能高效训练的原因。来源：Grootendorst, 2024（动态示意图）。

论文 Algorithm 2 给出了这一过程，即 S6 选择性扫描：

```text
Algorithm 2: SSM + Selection (S6)
Input : x : (B, L, D)
Output: y : (B, L, D)

1:  A : (D, N)  ← Parameter              ▷ 结构化 N×N 矩阵
2:  B : (B, L, N) ← s_B(x)
3:  C : (B, L, N) ← s_C(x)
4:  Δ : (B, L, D) ← τ_Δ(Parameter + s_Δ(x))
5:  Ā, B̄ : (B, L, D, N) ← discretize(Δ, A, B)
6:  y ← SSM(Ā, B̄, C)(x)                  ▷ 时变：仅递推（扫描）
7:  return y
```

## 4.5 实验结果

Mamba 在效率、扩展性与多模态任务上均进行了评估。

效率方面，Mamba 作为循环模型，推理吞吐约为同尺寸 Transformer 的 5 倍，其扫描实现比标准实现快约 40 倍（图 18）。

![17.png](/assets/images/mamba/17.png)
图 18：效率基准。左图为训练时间随序列长度的变化，Mamba 的扫描实现在长序列上显著快于标准 PyTorch 扫描与卷积，并在 128k、256k 处仍可运行，而基线已内存溢出。右图为推理吞吐，Transformer 因 KV cache 增长而随长度下降，Mamba 只维护固定状态，吞吐基本恒定。来源：Gu & Dao, 2023, arXiv:2312.00752，图 12。

扩展性方面，在 125M 至 1.3B 规模上，Mamba 的扩展曲线优于其他无注意力模型，并首次追平增强版 Transformer 基线（Transformer++），且序列越长优势越明显（图 19）。

![18.png](/assets/images/mamba/18.png)
图 19：Pile 上的规模定律。横轴为模型参数量，纵轴为验证集困惑度。Mamba 曲线在各尺寸上均低于其他无注意力模型，并在较大尺寸上逼近乃至超过 Transformer++。右图显示序列越长，Mamba 相对基线的优势越明显，说明选择机制的收益随上下文长度增加而放大。来源：Gu & Dao, 2023, arXiv:2312.00752，图 6。

合成任务方面，Mamba 在归纳头任务上从训练长度 256 外推至 100 万，仍保持较高准确率（图 20）。

![19.png](/assets/images/mamba/19.png)
图 20：归纳头任务。模型在长度 $2^8=256$ 上训练，在最长 $2^{20}$ 的序列上测试。Mamba 在各测试长度上保持接近 100% 的准确率，其他模型则准确率下降或直接内存溢出（图中 × 标记）。这表明基于内容的选择性记忆带来了实际的长度泛化能力。来源：Gu & Dao, 2023, arXiv:2312.00752，图 5。

多模态方面，3B 规模的语言模型优于同尺寸 Transformer 并追平两倍尺寸模型，音频自回归建模优于 SaShiMi，基因组 DNA 分类亦取得当时最优结果。

这些结果表明，线性时间模型首次在主流建模任务上与 Transformer 具备可比性，而非仅在长序列基准上取得优势。

## 4.6 模型代码实现

以下代码取自官方实现（[state-spaces/mamba](https://github.com/state-spaces/mamba) 中的 `mamba_simple.py`），省略了推理缓存、融合内核快速分支与部分初始化细节。实际训练时，`selective_scan_fn` 调用 Triton/CUDA 内核完成硬件感知扫描。

```python
class Mamba(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank="auto"):
        super().__init__()
        self.d_inner = expand * d_model                    # 扩展维度
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)   # 一次产出 x 与门控 z
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                groups=self.d_inner, padding=d_conv - 1) # 深度可分离因果卷积
        self.act = nn.SiLU()
        # 选择机制：Δ、B、C 全部由输入投影得到
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        A = repeat(torch.arange(1, d_state + 1), "n -> d n", d=self.d_inner)
        self.A_log = nn.Parameter(torch.log(A.float()))    # A = -exp(A_log)
        self.D = nn.Parameter(torch.ones(self.d_inner))    # 残差直连
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, hidden_states):
        # hidden_states: (B, L, D) -> (B, L, D)
        B, L, _ = hidden_states.shape
        x, z = self.in_proj(hidden_states).chunk(2, dim=-1)

        # ① 短卷积注入局部上下文
        x = self.act(self.conv1d(x.transpose(1, 2))[..., :L].transpose(1, 2))

        # ② 选择机制：Δ_t、B_t、C_t 随输入变化（Mamba-1 的核心）
        x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = rearrange(self.dt_proj.weight @ dt.t(), "d (b l) -> b d l", l=L)
        B = rearrange(B, "(b l) n -> b n l", l=L).contiguous()
        C = rearrange(C, "(b l) n -> b n l", l=L).contiguous()

        # ③ 硬件感知扫描：核融合 + SRAM 内重算状态，状态不物化到 HBM
        A = -torch.exp(self.A_log.float())
        y = selective_scan_fn(x, dt, A, B, C, self.D.float(),
                              z=z, delta_bias=self.dt_proj.bias.float(),
                              delta_softplus=True)
        return self.out_proj(rearrange(y, "b d l -> b l d"))
```

输入投影、因果卷积、选择性 SSM、门控与输出投影与 4.1 节的架构图一一对应，其中 `x_proj` 与 `dt_proj` 负责生成图 15 中以红色标出的 $\Delta_t, B_t, C_t$。

# 五. Mamba-2

Mamba-1 的贡献主要来自算法与系统层面的设计，Mamba-2 则补充了理论解释：SSM 与注意力机制可以纳入同一矩阵框架，并据此构造计算效率更高的层。

## 5.1 整体架构

Mamba-2 在 Mamba-1 的基础上进一步简化块结构：去掉顺序的线性投影，在块开头一次性生成 SSM 参数 $A,B,C$；引入 NormFormer 式的额外归一化以提高训练稳定性；并采用多头结构，其中 $B,C$ 投影仅共享单个头。

![20.png](/assets/images/mamba/20.png)
图 21：Mamba-2 块。与图 12 的 Mamba-1 块相比，$A,B,C$ 在块开头一次性生成，不再由 SSM 输入的投影逐点产生；$B,C$ 投影共享单头，$A$ 则每头独立。新增的归一化层提高了大模型训练的稳定性，这些改动也使块更易于张量并行，并有利于 SSD 的矩阵乘实现。来源：Dao & Gu, 2024, arXiv:2405.21060，图 6。

以下先讨论 SSM 与注意力的对偶性（5.2），再介绍 SSD 层（5.3）与效率评估（5.4），章末给出模型代码。

## 5.2 状态空间对偶性

Mamba-2 的出发点如下：把 SSM 看作序列变换时，它等价于矩阵乘法 $y = \mathbf{M} x$，其中变换矩阵 $\mathbf{M}$ 是半可分矩阵（semiseparable matrix），即各子矩阵均为低秩的秩结构矩阵。注意力机制 $\mathrm{softmax}(QK^{\top})V$ 同样是矩阵变换，只是其权重由 $Q, K$ 动态构造。

![21.png](/assets/images/mamba/21.png)
图 22：结构化状态空间对偶性（SSD）的总览。论文以结构化矩阵为桥梁连接 SSM 与注意力：SSM 对应半可分矩阵，注意力对应结构化掩码注意力（SMA），二者交集即为 SSD。三条红边分别对应论文第 3、4、5 节，两个蓝色箭头指向高效算法（第 6 节）与 Mamba-2（第 7 节）。来源：Dao & Gu, 2024, arXiv:2405.21060，图 1。

这一框架称为状态空间对偶性（State Space Duality, SSD），其要点有二：

- SSM 的递推形式与矩阵的块分解形式可以相互转换；
- 注意力可视为 SSD 在标量结构化情形下的特例，换言之，SSD 是带衰减的线性注意力的结构化推广。

![22.png](/assets/images/mamba/22.png)
图 23：作为半可分矩阵的状态空间模型。左图为序列变换 $y=\mathbf{M}x$ 的矩阵 $\mathbf{M}$，右图用彩色下三角分块表示其半可分结构：任意子矩阵的秩都被较小的常数界定。这一低秩结构是 SSM 能以 $O(L\cdot N)$ 而非 $O(L^2)$ 计算的数学原因。来源：Dao & Gu, 2024, arXiv:2405.21060，图 2。

![23.png](/assets/images/mamba/23.png)
图 24：结构化掩码注意力（SMA）。对任意结构化矩阵 $L$，SMA 将注意力矩阵写为 $QK^{\top}$ 与 $L$ 的逐元素乘积。两种收缩顺序在数学上等价：先计算 $QK^{\top}$ 得到二次复杂度形式，先利用 $L$ 的结构展开则得到线性形式。线性注意力与 SSM 因而可视为同一族算子的不同实例。来源：Dao & Gu, 2024, arXiv:2405.21060，图 3。

![24.png](/assets/images/mamba/24.png)
图 25：SSM 与 SMA 的对偶关系。左右两栏以对应符号写出两者的线性形式与二次形式，中间韦恩图表示其交集为 SSD。同一模型既可写成递推也可写成矩阵乘，因此可按硬件需求选择形式：训练采用分块矩阵乘，推理采用递推。来源：Dao & Gu, 2024, arXiv:2405.21060，图 4。

## 5.3 SSD 层：更快的选择式 SSM

基于这一理论，Mamba-2 将选择式 SSM 改写为 SSD 层，主要改动是标量化与块分解。状态方程退化为逐通道的标量递推

$$h_t = a_t\, h_{t-1} + b_t\, x_t, \qquad y_t = c_t^{\top} h_t,$$

并通过分块矩阵乘法在硬件上高效实现，块内采用对角块计算，块间采用低秩分解。论文 Listing 1 给出的最小实现仅约 20 行核心代码：

```python
# 最小 SSD 实现（Mamba-2 论文 Listing 1，经简化）
def segsum(x):
    """稳定的分段和（segment sum）计算"""
    T = x.size(-1)
    x = repeat(x, "... d -> ... d e", e=T)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), diagonal=0)
    return x_segsum.masked_fill(~mask, -torch.inf)

def ssd_minimal_discrete(X, A, B, C, block_len, initial_states=None):
    # 1. 块内（对角块）输出
    L = torch.exp(segsum(A))
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, L, X)
    # 2. 块内状态（低秩分解的右项）
    decay_states = torch.exp((A_cumsum[..., -1:] - A_cumsum))
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)
    # 3. 块间 SSM 递推（低秩分解的中间项）
    states = torch.cat([initial_states, states], dim=1)
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    # 4. 状态 -> 输出（低秩分解的左项）
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, state_decay_out)
    return rearrange(Y_diag + Y_off, "b c l h p -> b (c l) h p"), final_state
```

![25.png](/assets/images/mamba/25.png)
图 26：SSD 算法。序列被划分为若干块，每块对应矩阵的一个对角块与一个离对角块。对角块通过矩阵乘并行计算，对应代码中的 Y_diag；离对角块依靠状态传递，对应 Y_off 与 states。GPU 更适合大块矩阵乘而非细粒度逐元素递推，这解释了 SSD 相对 Mamba-1 扫描的加速。来源：Dao & Gu, 2024, arXiv:2405.21060，图 5。

## 5.4 结果

SSD 核心层比 Mamba 的融合扫描快 2 至 8 倍，在 2k 及以上的序列长度上快于 FlashAttention-2，语言建模性能则与 Transformer 相当。

![26.png](/assets/images/mamba/26.png)
图 27：SSD 效率基准。左图在不同状态扩展因子 $N$ 下比较 SSD、Mamba 扫描、卷积与 FlashAttention-2：$N=64$ 时 SSD 比 Mamba 融合扫描快 2 至 8 倍，并在序列长度不短于 2k 后超过 FlashAttention-2。右图显示随 $N$ 增大，Mamba 扫描耗时近似线性上升而 SSD 基本不变，因为状态维度被并入矩阵乘的维度。来源：Dao & Gu, 2024, arXiv:2405.21060，图 10。

除速度外，Mamba-2 首次在数学上将 SSM 与注意力纳入同一框架，为讨论线性模型能否替代注意力提供了理论依据，也直接启发了此后将 SSD 与注意力混合的架构。

## 5.5 模型代码实现

以下代码取自官方实现 `mamba2.py`。5.3 节的最小 SSD 伪代码展示分块矩阵乘的数学结构，此处则是工程实现：`mamba_split_conv1d_scan_combined` 将卷积、SSD 扫描、门控归一化与输出投影合并为单个内核。

```python
class Mamba2(nn.Module):
    def __init__(self, d_model, d_state=128, d_conv=4, expand=2, headdim=64, ngroups=1):
        super().__init__()
        self.d_inner = expand * d_model
        self.headdim, self.ngroups = headdim, ngroups
        self.nheads = self.d_inner // headdim                # 标量化：A、D 每头一个

        # 一次投影产出 [z, x, B, C, dt]
        d_in = 2 * self.d_inner + 2 * ngroups * d_state + self.nheads
        self.in_proj = nn.Linear(d_model, d_in, bias=False)
        conv_dim = self.d_inner + 2 * ngroups * d_state
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, d_conv,
                                groups=conv_dim, padding=d_conv - 1)
        self.dt_bias = nn.Parameter(torch.randn(self.nheads))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.nheads).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = RMSNormGated(self.d_inner, group_size=self.d_inner // ngroups)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u):
        # u: (B, L, D) -> (B, L, D)
        zxbcdt = self.in_proj(u)
        A = -torch.exp(self.A_log.float())

        # 融合路径：卷积 + SSD 分块扫描 + 门控 + 输出投影，单个 kernel
        return mamba_split_conv1d_scan_combined(
            zxbcdt, self.conv1d.weight.squeeze(1), self.conv1d.bias,
            self.dt_bias, A, D=self.D, chunk_size=self.chunk_size,
            activation="silu", rmsnorm_weight=self.norm.weight,
            outproj_weight=self.out_proj.weight, headdim=self.headdim,
            ngroups=self.ngroups, dt_softplus=True)

        # 参考路径（对应论文 Listing 1）：先拆参数，再走分块 SSD
        z, xBC, dt = torch.split(zxbcdt,
            [self.d_inner, self.d_inner + 2 * self.ngroups * self.d_state, self.nheads], dim=-1)
        xBC = F.silu(self.conv1d(xBC.transpose(1, 2)).transpose(1, 2)[:, :-(self.d_conv - 1)])
        x, B, C = torch.split(xBC, [self.d_inner, self.ngroups * self.d_state,
                                    self.ngroups * self.d_state], dim=-1)
        y = mamba_chunk_scan_combined(
            rearrange(x, "b l (h p) -> b l h p", p=self.headdim), dt, A,
            rearrange(B, "b l (g n) -> b l g n", g=self.ngroups),
            rearrange(C, "b l (g n) -> b l g n", g=self.ngroups),
            chunk_size=self.chunk_size, D=self.D, dt_bias=self.dt_bias, dt_softplus=True)
        return self.out_proj(self.norm(rearrange(y, "b l h p -> b l (h p)"), z))
```

# 六. Mamba-3

## 6.1 整体架构

Mamba-3 的设计重点由训练效率转向推理效率（inference-first）。随着推理时计算（test-time compute）成为影响模型性能的重要因素，解码阶段的效率与模型质量同等重要。论文指出，许多线性模型虽在理论上具有线性复杂度，实际硬件效率却不高，在状态追踪等任务上也不及 Transformer。Mamba-3 的三项改进均针对这些问题。

Mamba-3 的块在 Mamba-2 之上叠加了多项改动：数据依赖的 RoPE、指数梯形离散化、BC 偏置与 QK 归一化，以及可选的 MIMO 投影。

![27.png](/assets/images/mamba/27.png)
图 28：Mamba-2 与 Mamba-3 块的对比。Mamba-3 在 SSM 之前加入数据依赖的 RoPE（图中带 $\Theta$ 的模块），在两端加入可选的 MIMO 投影（黄色），并增加 QK 归一化与可学习偏置，离散化则改为指数梯形法。这些模块大多可在推理时并入权重或以较低开销计算，因此解码延迟基本不变。来源：Lahoti et al., 2026, arXiv:2603.15569，图 2。

以下各节依次讨论梯形离散化（6.2）、复数状态与 RoPE（6.3）、MIMO（6.4），随后给出实验结果与模型代码。

## 6.2 梯形离散化

Mamba-2 的离散化等价于指数欧拉（exponential-Euler）方法，只利用区间起点的信息更新状态；Mamba-3 改用指数梯形（exponential-trapezoidal）规则，同时利用起点与终点的信息：

$$\text{Euler: 端点保持} \quad \longleftrightarrow \quad \text{Trapezoidal: 端点取平均}$$

由此得到的递推形式是 Mamba-2 递推的严格超集，且可写成卷积形式。配合作用于 $B,C$ 的偏置项，实验表明它甚至可以替代语言建模中普遍使用的短因果卷积。

![28.png](/assets/images/mamba/28.png)
图 29：指数梯形规则诱导的结构化掩码（左）与欧拉、梯形积分对比（右）。右图中欧拉法只取左端点，呈台阶状，梯形法取两端点平均，呈斜线。左图显示由此得到的结构化掩码为衰减掩码与双带卷积掩码的乘积；双带结构使递推能够同时利用当前与前一个位置，从而在不引入额外短卷积的情况下获得局部上下文。来源：Lahoti et al., 2026, arXiv:2603.15569，图 1。

## 6.3 复数状态与旋转位置编码

Mamba-3 将底层 SSM 推广为复值结构，得到表达能力更强的状态更新规则。这一复数更新在数学上等价于数据依赖的旋转位置编码（RoPE），因而仍可高效计算，同时改善了多数线性模型在状态追踪能力上的不足，而状态追踪恰是 Transformer 相对线性模型的传统优势。

## 6.4 MIMO：提高解码阶段的硬件利用率

传统 SSM 为单输入单输出（SISO），每个状态通道独立处理一个输入。Mamba-3 引入多输入多输出（MIMO）形式，通过秩 $R$ 的投影让多个输入与输出共享状态。由于解码等内存受限阶段的算术强度随 $R$ 线性提升，这一改动可在不增加解码延迟的前提下提高硬件利用率。

![29.png](/assets/images/mamba/29.png)
图 30：状态规模与预训练困惑度的 Pareto 前沿。横轴为相对总状态大小（对数刻度），纵轴为预训练困惑度，越靠左下越优。绿色的 Mamba-3 MIMO 曲线位于橙色 Mamba-3 之下，说明在相同状态大小、即相同解码成本下，MIMO 可获得更低的困惑度；蓝色 Mamba-2 与红色 Gated DeltaNet 在同等状态下均落后于两者。来源：Lahoti et al., 2026, arXiv:2603.15569，附录图 6。

## 6.5 实验结果

- 在 1.5B 规模，Mamba-3 的平均下游准确率比次优模型 Gated DeltaNet 高 0.6 个百分点，MIMO 变体再提高 1.2 个百分点，合计领先 1.8 个百分点；
- 在状态规模实验中，Mamba-3 仅使用 Mamba-2 一半的状态大小即可达到相当的困惑度；
- 在长序列上，Mamba-3 的端到端延迟约为 Transformer 的七分之一。

![30.png](/assets/images/mamba/30.png)
图 31：状态规模与预训练困惑度的 Pareto 前沿（Mamba 系列对比）。Mamba-3 曲线整体位于 Mamba-2 与 GDN 之下，达到同样困惑度所需状态约为其一半；MIMO 变体在相同状态大小下进一步降低困惑度，将前沿继续向左下推进。来源：Lahoti et al., 2026, arXiv:2603.15569，图 3。

![31.png](/assets/images/mamba/31.png)
图 32：长度外推。预训练 1.5B 模型在不同上下文长度上的困惑度。Mamba-3 在训练长度之外仍保持平稳，Mamba-2 则在较长上下文处明显上升。该结果表明复数状态与数据依赖 RoPE 改善了线性模型的长度泛化能力。来源：Lahoti et al., 2026, arXiv:2603.15569，图 4。

## 6.6 模型代码实现

以下代码取自官方实现 `mamba3.py`（[state-spaces/mamba](https://github.com/state-spaces/mamba)）。三项改进集中在同一条计算通路上：单次投影同时生成梯形权重 `Trap` 与旋转角 `angles`，融合内核据此完成复数旋转与梯形扫描，`mimo_rank` 与 `is_mimo` 则控制可选的 MIMO 分支。

```python
class Mamba3(nn.Module):
    def __init__(self, d_model, d_state=128, expand=2, headdim=64,
                 ngroups=1, rope_fraction=0.5, is_mimo=False, mimo_rank=4):
        super().__init__()
        self.d_inner = expand * d_model
        self.headdim, self.nheads = headdim, self.d_inner // headdim
        self.is_mimo, self.mimo_rank = is_mimo, mimo_rank
        self.rotary_dim_divisor = int(2 / rope_fraction)        # 复数 RoPE 的角度数
        self.num_rope_angles = int(d_state * rope_fraction) // 2

        # 一次投影：[z, x, B, C, dd_dt, dd_A, Trap, angles]
        # 相比 Mamba-2 新增梯形权重 Trap 与数据依赖旋转角 angles
        d_in = (2 * self.d_inner + 2 * d_state * ngroups * self.mimo_rank
                + 3 * self.nheads + self.num_rope_angles)
        self.in_proj = nn.Linear(d_model, d_in, bias=False)
        self.dt_bias = nn.Parameter(torch.randn(self.nheads))    # Δ = softplus(dd_dt + bias)
        self.B_bias = nn.Parameter(1 + torch.zeros(self.nheads, 1, d_state))
        self.C_bias = nn.Parameter(1 + torch.zeros(self.nheads, 1, d_state))
        self.B_norm = RMSNormGated(d_state)
        self.C_norm = RMSNormGated(d_state)
        self.D = nn.Parameter(torch.ones(self.nheads))          # 残差直连
        if is_mimo:                                             # 可选 MIMO 投影
            self.mimo_x = nn.Parameter(torch.ones(self.nheads, mimo_rank, headdim) / mimo_rank)
            self.mimo_z = nn.Parameter(torch.ones(self.nheads, mimo_rank, headdim))
            self.mimo_o = nn.Parameter(torch.ones(self.nheads, mimo_rank, headdim) / mimo_rank)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u):
        # u: (B, L, D) -> (B, L, D)
        z, x, B, C, dd_dt, dd_A, trap, angles = torch.split(self.in_proj(u), [
            self.d_inner, self.d_inner,
            self.d_state * self.ngroups * self.mimo_rank,
            self.d_state * self.ngroups * self.mimo_rank,
            self.nheads, self.nheads, self.nheads, self.num_rope_angles], dim=-1)
        z = rearrange(z, "b l (h p) -> b l h p", p=self.headdim)
        x = rearrange(x, "b l (h p) -> b l h p", p=self.headdim)
        B = rearrange(B, "b l (r g n) -> b l r g n", r=self.mimo_rank, g=self.ngroups)
        C = rearrange(C, "b l (r g n) -> b l r g n", r=self.mimo_rank, g=self.ngroups)
        trap = rearrange(trap, "b l h -> b h l")

        # 指数梯形离散化：A 取负、Δ 经 softplus；Trap 为两端点的混合权重
        A = -heavy_tail_activation(dd_A.float()).clamp(max=-1e-4)
        DT = F.softplus(dd_dt + self.dt_bias)
        ADT = rearrange(A * DT, "b l n -> b n l")
        DT = rearrange(DT, "b l n -> b n l")
        angles = angles.unsqueeze(-2).expand(-1, -1, self.nheads, -1).float()
        B, C = self.B_norm(B), self.C_norm(C)

        # 融合内核：内部完成复数旋转 + 梯形扫描（is_mimo=True 时走 MIMO 分支）
        y = mamba3_siso_combined(
            Q=C.squeeze(2), K=B.squeeze(2), V=x, ADT=ADT, DT=DT,
            Trap=trap, Q_bias=self.C_bias.squeeze(1), K_bias=self.B_bias.squeeze(1),
            Angles=angles, D=self.D, Z=z, chunk_size=self.chunk_size)
        return self.out_proj(rearrange(y, "b l h p -> b l (h p)"))
```

# 七. 结语：Mamba 会是 Transformer 的挑战者吗？

回到标题的问题。综合三代演进，可以从效率、理论与能力三个角度分别作答。

- 效率方面，Mamba 具有线性复杂度与常量内存，推理吞吐可达 Transformer 的 5 至 7 倍，在长序列与大规模推理场景下具备明显优势；
- 理论方面，Mamba-2 揭示的 SSM 与注意力对偶性表明，二者属于同一结构化矩阵谱系，因此更可能走向混合而非相互取代；
- 能力方面，Mamba-3 改善了状态追踪与长度外推等线性模型的传统弱项，并在 1.5B 规模上追平乃至超过较强的基线模型。

不过，要撼动 Transformer 的主导地位，Mamba 仍需解决训练生态问题，包括内核实现、并行策略与混合精度稳定性，并接受更大规模的验证。工业界的近期实践已经给出答案：架构融合是大势所趋。

早期的探索以状态空间层与注意力的交替堆叠为主。AI21 的 Jamba、Zyphra 的 Zamba 将 SSM 层插入 Transformer 主干，MiniMax-01 则混合使用线性注意力与 softmax 注意力。近两年的旗舰模型走得更远，把线性组件推向了核心位置。阿里的 Qwen3-Next（2025 年 9 月）采用 Gated DeltaNet 与门控注意力按 3:1 混合的架构，80B 总参数仅激活 3B，在 32K 以上上下文的推理吞吐达到同代密集模型的十倍以上。月之暗面的 Kimi K3（2026 年 7 月）则以 Kimi Delta Attention（KDA）为注意力的基础，配合注意力残差扩展到 2.8 万亿参数。KDA 与 Qwen 所用的 Gated DeltaNet 同属门控 Delta 规则家族，而 DeltaNet 本身正是第 5 章所述 SSM 与注意力对偶性在结构化矩阵谱系上的延伸。从 Mamba 的选择机制到这些工业模型，线性复杂度与可召回性之间的取舍逐步被拆解为可组合的模块。

就此而言，Mamba 对 Transformer 的挑战并未以整体替代的方式实现，而是通过对偶性所揭示的共同结构，渗透进主流架构的设计之中。

# 参考文献

1. [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) — Gu, A. & Dao, T., 2023, arXiv:2312.00752.
2. [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060) — Dao, T. & Gu, A., 2024, ICML 2024, arXiv:2405.21060.
3. [Mamba-3: Improved Sequence Modeling using State Space Principles](https://arxiv.org/abs/2603.15569) — Lahoti, A., Li, K. Y., Chen, B., Wang, C., Bick, A., Kolter, J. Z., Dao, T. & Gu, A., 2026, arXiv:2603.15569.
4. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani, A. et al., 2017, NeurIPS 2017, arXiv:1706.03762.
5. [Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396) — Gu, A., Goel, K. & Ré, C., 2021, ICLR 2022, arXiv:2111.00396.
6. [A Visual Guide to Mamba and State Space Models](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state) — Grootendorst, M., 2024.
