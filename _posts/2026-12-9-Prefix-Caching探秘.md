# Prefix Caching 探秘

> 君子生非异也，善假于物也。
>
> ——荀子《劝学》

## 1 概述

大语言模型（Large Language Model, LLM）的推理分为 Prefill 与 Decode 两个阶段。Prefill 对输入序列做一次性前向计算并输出首个 Token（令牌）；随后该 Token 参与自回归（Autoregressive）生成，逐个产生后续 Token。在 Decode 过程中，注意力（Attention）计算需要此前所有 Token 的键（Key）与值（Value）参与。为减少重复计算，工程上引入 KV Cache，以显存空间换取计算时间。这两个基础概念分别见第 2.1 节与第 2.2 节。回到 Prefill：既然整个 Prefill 只需最后一个 Token 的输出以及中间产生的 KV Cache，那么多个请求中相同的输入部分就没有必要重复计算——直接复用此前保留的 KV Cache 即可。这就是前缀缓存（Prefix Caching）。本文先讨论其原理与适用边界，再依次剖析它在 SGLang 与 vLLM 中的实现。

全文按“原理—实现—专题—对比”的顺序组织，建议依章节顺序阅读：

- **第 2 章　推理基础：Prefill、Decode 与 KV Cache**：2.1 节说明 Prefill 与 Decode 两阶段在计算形态、并行度与主要瓶颈上的差异，指出 Prefix Caching 的优化目标是首 Token 延迟；2.2 节给出单 Token KV 显存的量级算例，解释“复用”而非“重算”的工程价值；2.3 节从 KV Cache 出发，把“同一请求内部不重复计算”推广为“跨请求复用公共前缀”，引出 Prefix Caching。
- **第 3 章　Prefix Caching 原理**：从自注意力的形式化表述出发，证明前缀 KV 的等价性，介绍分块哈希、前缀树索引、命中与逐出策略，并讨论正确性与性能边界。第 4～6 章的实现讨论以这些概念为基础。
- **第 4 章　SGLang**：介绍结构化语言模型程序如何天然产生大量可复用前缀，以及 RadixAttention 如何以基数树（Radix Tree）组织 KV Cache，并实现缓存感知调度 [1][3]；4.6 节进一步讨论混合模型中线性层状态的前缀缓存。
- **第 5 章　vLLM**：回顾 PagedAttention 的分页式显存管理，进而说明 Automatic Prefix Caching 如何在块级哈希之上实现内容寻址的缓存复用，并在 5.5 节介绍混合 KV 缓存管理 [2][4][7]。
- **第 6 章　ReplaySSM**：从混合模型中 SSM 层的解码瓶颈出发，说明缓存输入而非状态的机制：把递推展开为检查点与近期输入缓冲区，多数步不写回状态，仅在缓冲区积满时折叠进检查点；继而归纳三项收益——状态流量减半、投机解码回滚简化为指针移动、以分离精度截断舍入误差的传播 [5]。
- **第 7 章　与 SGLang 的对比及工程权衡**：从索引结构、索引粒度等维度比较 RadixAttention 与 APC，说明两者的工程权衡与协同演进，并给出选型依据 [1][2][4][7]。
最后列出文中引用的论文与资料，供读者进一步查证。

## 2 推理基础：Prefill、Decode 与 KV Cache

### 2.1 推理的两个阶段：Prefill 与 Decode

理解 Prefix Caching 的起点，是理解自回归生成为何被拆成两个性质截然不同的阶段。设模型参数为 $\theta$，输入提示（Prompt）为 $x_{1:n}$，生成序列为 $y_{1:T}$。第一个输出 Token 由

$$
y_1 \sim p_\theta(\cdot \mid x_{1:n}) \tag{1}
$$

给出，而后续 Token 满足

$$
y_{t+1} \sim p_\theta(\cdot \mid x_{1:n},\, y_{1:t}). \tag{2}
$$

**Prefill（预填充）阶段**一次性处理全部 $n$ 个输入 Token。由于因果掩码（Causal Mask）允许所有位置并行计算，这一阶段的计算是矩阵与矩阵之间的乘法，并行度高、算力利用率高，通常属于**计算受限（Compute-bound）**。它输出第一个 Token，同时产生后续生成所需的全部 KV。

**Decode（解码）阶段**每次只处理一个新 Token。此时矩阵乘法退化为矩阵与向量的乘法，并行度显著降低，主要瓶颈从算力转移到显存带宽——因为每一步都要把此前所有 Token 的 KV 从显存读到计算单元，属于**访存受限（Memory-bound）**。表 2-1 概括了两者的差异。

**表 2-1　Prefill 与 Decode 阶段的对比**

| 维度 | Prefill | Decode |
|---|---|---|
| 处理 Token 数 | 全部 $n$ 个输入 | 每步 1 个 |
| 计算形态 | 矩阵—矩阵乘 | 矩阵—向量乘 |
| 并行度 | 高 | 低 |
| 主要瓶颈 | 算力 | 显存带宽 |
| 输出 | 首 Token + 全部 KV | 每步 1 个 Token + 增量 KV |
| 与 Prefix Caching 的关系 | **直接优化对象** | 间接受益于 KV 布局 |

在交互式服务中，首 Token 延迟（Time To First Token, TTFT）主要由 Prefill 决定，而每 Token 输出时间（Time Per Output Token, TPOT）主要由 Decode 决定。Prefix Caching 的优化目标正是前者：它不改变单步解码的计算量，却能让大量重复 Prompt 的 Prefill 几乎“消失”。如第 3 章所示，其收益与前缀长度占整个 Prompt 的比例直接相关。

### 2.2 KV Cache：以空间换时间

若不保存中间量，生成第 $t$ 个 Token 时需要重新计算此前所有位置的 K 与 V，注意力部分的总计算量将随序列长度呈平方级增长。KV Cache 的做法是把每层、每个位置已经算出的 $k_i^{(\ell)}$ 与 $v_i^{(\ell)}$ 保存在显存中，解码时只计算新 Token 的 Query，再与缓存中的 K、V 做注意力。这样单步注意力的计算量从 $O(t^2 d)$ 降为 $O(td)$，代价是显存占用随序列长度线性增长。

单个 Token 的 KV 显存占用约为

$$
M_{\text{token}} = 2 \times L \times H_{\text{kv}} \times d_h \times b \tag{3}
$$

其中 $L$ 为层数，$H_{\text{kv}}$ 为 KV 头数，$d_h$ 为每个头的维度，$b$ 为数值精度对应的字节数（如 FP16 为 2）。由式（3），以一组常见配置（$L=32$、$H_{\text{kv}}=32$、$d_h=128$、FP16）为例，$M_{\text{token}} = 512\ \text{KiB}$，一个 4096 Token 的序列仅 KV Cache 就需约 2 GiB 显存。这个量级使 KV Cache 成为大模型服务中仅次于模型权重的显存消费者，也使“复用”而非“重算”具有很高的工程价值。vLLM 官方文档中 KV 缓存块池的组织方式见图 2-1（详见第 5 章）。

![0.png](/assets/images/prefix/0.png)

**图 2-1　vLLM 官方文档中的 KV 缓存块池总览（来源：vLLM 官方文档 Automatic Prefix Caching）**

图展示 vLLM 块池的四种组成：上方是块池（Block Pool）的双向链表，每块标出 ID、哈希与 Prev/Next 指针，哈希为 None 的块尚未承载内容；左侧空闲块队列用 Head、Tail 指向队首和队尾。下方两个字典给出索引关系，Cache Blocks 按哈希键找到已缓存的块 ID，Request Blocks 按请求 ID 找到该请求占用的块 ID。沿这两个字典向下追到块池链表，可以看出内容寻址与按请求分配如何共用同一池物理块。

### 2.3 从 KV Cache 到 Prefix Caching：一次观察的推广

KV Cache 解决的是“同一个请求内部不重复计算”；Prefix Caching 则把这一思想推广到“不同请求之间不重复计算”。在因果语言中，位置 $i$ 的 K 与 V 只依赖于位置 $1$ 到 $i$ 的输入，与 $i$ 之后的任何 Token 无关，这使得跨请求的前缀共享成为可能。形式化地，若记第 $\ell$ 层位置 $i$ 的键为 $k_i^{(\ell)}$，则它是前缀 $x_{1:i}$ 的函数，而与后缀 $x_{i+1:n}$ 无关。

若两个请求共享相同的前 $m$ 个 Token，且在相同模型、相同位置编号、相同数值精度下计算，则它们在位置 $1$ 到 $m$ 的所有层的 KV 张量逐元素相同。于是第二个请求完全可以跳过这段前缀的前向计算，直接从缓存中读取其 KV。KV 缓存共享的四种典型模式见图 2-2。

![1.png](/assets/images/prefix/1.png)

**图 2-2　KV 缓存共享的四种典型模式（来源：SGLang 论文 [1] 图 9）**

图分四个子图展示少样本示例（few-shot learning）、自一致性多路径（self-consistency）、多轮对话（multi-turn chat）与思维树（tree-of-thought）四类负载。每个子图画出若干提示块与输出块，着色重叠处在后续请求中被直接复用：少样本场景共享固定示例，自一致性共享同一提问前缀，多轮对话共享历史轮次，思维树共享分叉前的路径。颜色相同的块即为共享的 KV 段，四个子图之间的差异体现不同负载产生复用机会的方式。

这一思想在工程上引出一系列非平凡问题：如何快速判断两个请求的最长公共前缀？以什么粒度切分与索引 Token 序列？缓存满了该逐出谁？如何保证跨模型、跨适配器的缓存不被错误共享？SGLang 与 vLLM 给出了两套各有侧重的答案，将在第 4 章与第 5 章分别展开。

## 3 Prefix Caching 原理

### 3.1 自回归生成中的注意力与 KV Cache

设模型共 $L$ 层，隐状态维度为 $d$，第 $\ell$ 层在第 $i$ 个位置的隐状态记为 $h_i^{(\ell)} \in \mathbb{R}^d$。该层的键与值为

$$
K_i^{(\ell)} = h_i^{(\ell-1)} W_K^{(\ell)}, \qquad
V_i^{(\ell)} = h_i^{(\ell-1)} W_V^{(\ell)} \tag{4}
$$

其中 $W_K^{(\ell)}, W_V^{(\ell)} \in \mathbb{R}^{d \times d}$ 为该层的投影参数（为突出本质，此处省略多头与分组查询的细节，结论不依赖该简化）。因果自注意力的输出为

$$
\mathrm{Attn}_i^{(\ell)} = \mathrm{softmax}\!\left(\frac{q_i^{(\ell)} \left(K_{1:i}^{(\ell)}\right)^\top}{\sqrt{d}}\right) V_{1:i}^{(\ell)}. \tag{5}
$$

注意上标 $1:i$——位置 $i$ 只能看到不大于 $i$ 的键与值。由于 $h_i^{(\ell)}$ 的计算只用到 $h_{1:i}^{(\ell-1)}$，它只依赖输入的前 $i$ 个 Token，这构成了 Prefix Caching 的数学根据。

在 Decode 的第 $t$ 步，我们只计算新 Token 的 $q_t^{(\ell)}$，并读取此前缓存的 $\{(K_i^{(\ell)}, V_i^{(\ell)})\}_{i=1}^{t-1}$。定义 KV Cache 为

$$
\mathcal{C} = \Big\{\big(K_i^{(\ell)}, V_i^{(\ell)}\big) \;\Big|\; i = 1,\dots,t-1,\; \ell = 1,\dots,L \Big\}. \tag{6}
$$

每步结束后，把新 Token 的 $\big(K_t^{(\ell)}, V_t^{(\ell)}\big)$ 追加进 $\mathcal{C}$。若不加缓存，第 $t$ 步需重算 $1$ 到 $t$ 的全部 K、V，注意力计算量为 $O(t^2 d)$；有了缓存则为 $O(td)$。这一“以空间换时间”的交换，是所有后续优化的基础。

### 3.2 前缀等价性：Prefix Caching 的形式化基础

共享同一段前缀的两个请求，只要计算条件相同，它们在这段前缀上的 KV 便完全相同，这一性质称为前缀 KV 不变性。设两个输入序列 $s = p \circ u$ 与 $s' = p \circ v$ 共享长度为 $m$ 的公共前缀 $p = x_{1:m}$。若二者使用同一模型（相同权重与实现）、相同位置编号 $1,\dots,m$ 和相同数值精度计算，则对所有层 $\ell = 1,\dots,L$ 与所有位置 $i \le m$，有

$$
K_i^{(\ell)}(s) = K_i^{(\ell)}(s'), \qquad V_i^{(\ell)}(s) = V_i^{(\ell)}(s'). \tag{7}
$$

等式在浮点舍入误差可忽略的意义下成立；批大小与内核实现的变化可能引入微小数值差异，见第 3.6 节。

等式成立的原因是：记 $h_i^{(0)}$ 为词元 $x_i$ 的输入嵌入与位置表示之和，它只由 $x_i$ 与位置 $i$ 决定；由于 $s$ 与 $s'$ 的前 $m$ 个词元及位置编号相同，故 $h_i^{(0)}(s) = h_i^{(0)}(s')$ 对 $i \le m$ 成立。现对层号 $\ell = 1,\dots,L$ 归纳：设 $h_j^{(\ell-1)}(s) = h_j^{(\ell-1)}(s')$ 对所有 $j \le m$ 成立。计算 $h_i^{(\ell)}$（$i \le m$）时，因果掩码只允许其依赖 $h_{1:i}^{(\ell-1)}$，这些位置都在归纳假设范围内；各层参数（含注意力投影与位置变换）为两序列共有，故 $h_i^{(\ell)}(s) = h_i^{(\ell)}(s')$。再由式（4）及 $q_i^{(\ell)} = h_i^{(\ell-1)} W_Q^{(\ell)}$，得 $K_i^{(\ell)}(s) = K_i^{(\ell)}(s')$、$V_i^{(\ell)}(s) = V_i^{(\ell)}(s')$。归纳完成。

第二个请求无需重算前 $m$ 个 Token 的前向传播，只需读取缓存的 KV。另需说明一个细节：**仍需对前缀的最后一个 Token 做一次轻量前向**。因为预测第 $m+1$ 个位置需要顶层隐状态 $h_m^{(L)}$，它依赖第 $m$ 个 Token 在各层的表示；虽然这些层的 K、V 已缓存，但 $h_m^{(L)}$ 本身通常不作为 KV 的一部分保存。实现上通常把该边界 Token 纳入“未命中后缀”，使其在计算后缀第一个位置时顺带产生。工程量上这只是常数开销，不影响渐近结论。

部分命中情形的一个实例见图 3-1。

![2.png](/assets/images/prefix/2.png)

**图 3-1　前缀部分命中时的缓存状态（来源：vLLM 官方文档 [4]）**

图以某一时刻的快照呈现前缀部分命中后的缓存状态：Request 0 的块表中，ID 0 至 3 的哈希 A-D、A-H、A-L、A-P 都能在 Cache Blocks 字典中找到对应块，末块 ID 4 的哈希为 None，需经 Prefill 产生 KV。画面同时给出块池的双向链表与 num_free_blocks，空闲段由 FreeBlockQueueHead、FreeBlockQueueTail 标出。num_free_blocks 记录当前尚可分配的块数，读者可据此判断末块 Prefill 还需要占用多少空闲块。

### 3.3 分块与内容寻址哈希：从 Token 序列到缓存键

若以单个 Token 为缓存单位，索引结构的元数据开销将随序列长度线性膨胀，且与显存分配粒度不匹配。工程实践普遍采用**分块（Chunking）**：把 Token 序列切成固定大小的块（Block），每块含 $B$ 个 Token（常见取值为 16 或 32，具体值依框架与版本而异），以块为单位分配显存与建立索引。

为了让“相同内容得到相同键”，采用 chaining 形式的内容寻址哈希：

$$
h_0 = h_{\text{root}}, \qquad
h_j = \mathcal{H}\!\left(h_{j-1},\; x_{(j-1)B+1 : jB}\right). \tag{8}
$$

式（8）是一条类似默克尔树（Merkle Tree）的哈希链：只有当父哈希与块内 Token 完全一致时，子哈希才一致。于是“最长公共前缀”问题转化为“哈希链的最长公共前缀”问题，可以在块粒度上高效完成。这条哈希链的示意见图 3-2。式（8）省略了命名空间参数，完整形式见第 5.3 节的式（9）。

![3.png](/assets/images/prefix/3.png)

**图 3-2　分块哈希链示意图**

序列被切为若干块，每块的哈希由其父哈希与该块 Token 共同决定，形成自根向叶的链式结构。两个请求若在若干前驱块上一致，则这些块的哈希逐块相同，缓存系统据此判定前缀命中；图中用相同颜色标注哈希相同的块。

工程上有三个细节需要注意：

1. **只有完整的块才会被缓存**。尾部不足 $B$ 个 Token 的残块通常保持在“计算中”状态，不进入索引，直到被填满。这牺牲了少量尾部复用机会，换来索引与分配的一致性。
2. **命名空间隔离**。哈希键必须包含足以区分计算上下文的额外信息，例如模型版本、LoRA 适配器标识、多模态输入哈希等。否则不同上下文下的相同 Token 序列可能被错误共享，导致结果错误。不同框架对此的实现细节差异较大，参见第 4、5 章。
3. **哈希碰撞**。生产系统或采用密码学哈希，或在命中时二次比对 Token，以避免碰撞导致的错误复用。这两种手段在开销与安全性之间取舍。

### 3.4 缓存索引结构：从前缀树到基数树

有了块级哈希，仍需一种能在 $O(s)$ 时间内完成“最长前缀匹配”的数据结构。最直观的是**前缀树（Trie）**：从根出发，每条边代表一个 Token，路径代表前缀。但标准 Trie 的节点数与 Token 数成正比，且大量单子节点链浪费空间。

**基数树（Radix Tree，又称压缩前缀树）** 对此作了压缩：把连续的单子节点链合并为一条标注 Token 序列的边。于是每个节点代表一个“前缀段”，其入边上的 Token 序列对应的 KV 存储在该节点上。基数树的一个例子见图 3-3：三个请求的提示词分别为 “You are a helpful assistant. Translate:”、“You are a helpful assistant. Summarize:” 与 “Hi, how are you?”，基数树共享第一段公共前缀，并在分叉处产生两条子边。

![4.png](/assets/images/prefix/4.png)

**图 3-3　基数树组织 KV Cache 示意图**

根节点表示空前缀；第一条边标注公共前缀 “You are a helpful assistant.”，其节点持有相应 KV；该节点向下分出 “Translate:” 与 “Summarize:” 两条边。另一条 “Hi, how are you?” 路径独立成支。灰色节点表示最近被访问、引用计数大于零的活跃缓存。

基数树上的两个基本操作如下。

- **匹配（MatchPrefix）**：从根开始，按输入 Token 序列逐边消耗。若某边只匹配其 Token 序列的一部分，则在该处截断并返回已匹配的 Token 数 $m$。时间复杂度与消耗的 Token 数成正比，即 $O(s)$。
- **插入（Insert）**：对未命中的后缀，先执行 Prefill 得到其 KV，再从匹配终点开始扩展树。若新序列在某个节点处与既有边部分分歧，则需**分裂（Split）**该边：在原分歧点插入新节点，把原边拆成两段，再挂接新分支。插入的最坏时间同样为 $O(s)$。

前缀树与基数树的选择并非唯一：vLLM 采用的是哈希链加块池的内容寻址方案（见第 5 章），SGLang 采用显式的基数树（见第 4 章）。二者在概念上等价——都实现最长公共前缀的复用——但在调度集成、元数据位置与逐出粒度上各有取舍。

### 3.5 命中、逐出与引用计数

缓存系统必须回答三个运行期问题：如何判定命中、缓存满时逐出谁，以及正在使用的块能否被逐出。

设请求 Prompt 长度为 $s$，最长匹配前缀长度为 $m$（$0 \le m \le s$）。若 $m=0$ 为完全未命中，需完整 Prefill；若 $m=s$ 为完全命中，只需对边界 Token 做一次前向即可得到首 Token；若 $0<m<s$ 为部分命中，只需对长度为 $s-m$ 的后缀做 Prefill。表 3-1 汇总了三种情形。

**表 3-1　前缀命中情形与计算代价**

| 情形 | 匹配长度 $m$ | Prefill 工作量 | 说明 |
|---|---|---|---|
| 完全未命中 | $0$ | 全部 $s$ 个 Token | 退化为普通 Prefill |
| 部分命中 | $0 < m < s$ | 后缀 $s-m$ 个 Token | 最常见情形 |
| 完全命中 | $s$ | 仅边界 Token | 首 Token 延迟近似为 Decode 单步 |

显存预算固定，命中率与新颖性之间存在张力。主流策略是**最近最少使用（Least Recently Used, LRU）**：维护每个块/节点的最后访问时间，逐出最久未用者。部分系统也考虑使用频率（LFU）或二者的组合，但 LRU 因其简单与对局部性良好的适配而最为常见。

逐出也不能触及正在被请求使用的块。每个缓存条目维护一个**引用计数（Reference Count）**：当某请求读取或准备写入某块时递增，请求结束释放时递减。只有引用计数为零的条目才进入逐出候选集。这一机制把“共享块何时可以回收”的问题化约为“生命周期管理”问题，是两款框架的共同设计。

### 3.6 正确性条件与工程边界

Prefix Caching 的收益诱人，但正确性依赖若干容易被忽视的前提。

- **位置编码必须一致。** 前缀 KV 不变性以位置编号相同为前提。以旋转位置编码（RoPE）为例，$k_i$ 与 $q_i$ 均按绝对位置 $i$ 旋转；同一段词元出现在不同偏移处时，其 K、V 并不相同。因此采用绝对或旋转位置编码的常规实现只匹配从位置 0 开始的公共前缀，而不复用出现在中间的子串。若要在不同偏移处复用同一段 KV，需使缓存与绝对位置解耦——例如改用与位置无关的表示，或对缓存的 K、V 施加相应的位置变换；此事非普通前缀缓存机制所能覆盖，本文不展开。
- **输入表示必须逐 Token 一致。** 对话模板（Chat Template）、系统提示、特殊 Token、BOS/EOS 的细微差异都会破坏前缀匹配。实践中应把模板渲染结果作为缓存键的一部分，而不是原始用户输入。
- **计算上下文必须命名空间化。** 模型权重版本、量化方式、LoRA 适配器、多模态输入都会改变 KV 的含义。哈希键必须包含这些标识，否则可能返回错误结果。
- **隐私与隔离。** 在多租户场景下，跨用户的缓存共享可能通过命中时间差泄露信息。高安全要求的服务应在租户维度隔离命名空间，即使牺牲部分命中率。
- **数值不确定性。** 不同批大小或内核实现可能带来微小数值差异。这类差异通常可接受，但在严格复现实验中应予以记录。

### 3.7 收益、代价与适用边界

设 Prompt 长度为 $n$，命中前缀长度为 $m$，记 $\alpha = m/n$ 为命中比例。第 2.3 节已经指出，命中后的请求跳过前 $m$ 个 Token 的前向传播，只对长度为 $n-m$ 的后缀做增量 Prefill。因此被省掉的是这 $m$ 个 Token 的整段前向，而不只是某一类算子：它们不再产生 K/V，也不再作为 Query 参与注意力。Prefill 的计算由两部分组成：

- 与序列长度**线性**相关的部分（Q/K/V 与输出投影、MLP 等），计算量正比于参与前向的 Token 数，由 $n$ 降为 $n-m$，可节省比例约为 $\alpha$；
- 与序列长度**平方**相关的部分（注意力分数与加权和），计算量正比于注意力对数——此处“注意力对”指 Query 位置与其可见键位置的每一次配对。因果掩码下全部注意力对为 $n(n+1)/2$；命中后，位置 $1$ 到 $m$ 的 Token 不再充当 Query，只有后缀作为 Query，仍需计算的注意力对约为 $(n^2-m^2)/2$。省掉的正是 Query 与键均落在前缀内的那约 $m^2/2$ 对，比例约为 $\alpha^2$。

这里有一个易混之处需要辨明：后缀 Token 的 Query 仍须对全部 $n$ 个位置计算注意力，其中“后缀 Query 对缓存前缀键”的交叉注意力约 $m(n-m)$ 对无法省去——缓存的 K/V 在此被读取而非重算。所谓平方项省 $\alpha^2$，指前缀内部的注意力不再计算，并非全部注意力都消失。边界情形与表 3-1 一致：$m=0$ 时两部分都不省，$m=n$ 时前缀内部全部省去，只剩边界 Token 的常数开销（见第 3.2 节）。

两部分按各自 FLOPs 加权后，Prefill 计算量的下降幅度介于 $\alpha^2$ 与 $\alpha$ 之间：线性部分占主导时接近 $\alpha$，平方部分占主导时接近 $\alpha^2$，具体取决于模型形状（每层注意力与 MLP 的 FLOPs 配比）与序列长度。在 TTFT 主要由 Prefill 决定的前提下，TTFT 的改善大致落在此区间，但缓存查询、调度与队列等待等开销会使端到端收益略低。在命中比例相近时，长 Prompt 的绝对收益更大；由于平方项随 $\alpha$ 增大，前缀占比越高，继续增加命中长度带来的边际收益也越大。

上述区间可以画成曲线，图 3-4 即为其示意：横轴为命中率 $\alpha=m/n$，纵轴为 TTFT 下降比例。TTFT 主要由 Prefill 决定，故其下降比例落在前述计算收益区间之内；图中用一条代表性曲线显示典型情形下的下降，浅蓝色阴影带标示理论区间，即介于 $\alpha^2$ 与 $\alpha$ 之间。

![5.png](/assets/images/prefix/5.png)

**图 3-4　不同命中率下的 TTFT 下降比例**

深红色单曲线表示典型情形下的 TTFT 下降，取介于 $\alpha^2$ 与 $\alpha$ 之间的代表性曲线 $y=(\alpha+\alpha^2)/2$；浅蓝色阴影带标示理论区间，介于 $\alpha^2$ 与 $\alpha$ 之间；虚线以 $\alpha=0.5$ 为例，标出 TTFT 约下降 37.5%。本图根据本节分析绘制，为原创示意图，非取自论文或官方文档。

代价同样存在：哈希计算与索引维护带来 CPU 开销；缓存条目占用显存，压缩了可用于并发请求的 KV 预算；缓存命中需要把请求调度到持有对应 KV 的工作节点，可能限制调度自由度；频繁逐出会使命中率骤降。因此，当请求前缀高度同质（如固定系统提示、少样本示例、多轮对话、结构化程序）时，Prefix Caching 收益最大；当 Prompt 短小且彼此无关时，其收益可能无法覆盖元数据开销。

收益与代价的分析为后续的实现讨论提供了基础。前文建立的因果结构、前缀 KV 不变性、分块哈希、基数树索引，以及命中判定、逐出与命名空间等正确性条件，也将在第 4 章与第 5 章中继续发挥作用。SGLang 与 vLLM 的差异更多是工程抽象的选择——前者以基数树为核心组织缓存，后者以分页块与内容寻址哈希为核心；二者复用的，都是跨请求的公共前缀 KV。第 4 章与第 5 章将依次展开这两条实现路径。

## 4 SGLang

### 4.1 结构化语言模型程序与复用机会

SGLang（Structured Generation Language）是一套面向**结构化语言模型程序**（Structured Language Model Programs）的编程与运行框架 [1][3]。所谓结构化程序，指一次“任务”并非简单的单轮问答，而是包含多步生成、控制流（条件、循环）、外部工具调用与约束解码（Constrained Decoding）的复合流程。例如：先让模型分析问题，再调用检索工具，最后按指定 JSON 格式输出结果。

与单轮问答相比，这类程序产生更丰富的复用机会：

- 程序通常使用固定的系统提示与少样本示例，跨请求高度一致；
- 多轮对话中，历史轮次构成逐轮增长的公共前缀；
- 自一致性（Self-Consistency）、思维树（Tree of Thoughts）等技术会从同一段推理前缀分出多个分支；
- 约束解码限制了分支因子，使不同执行路径更易共享前缀。

SGLang 的设计出发点是把程序与运行时一并考虑，使共享前缀得以被主动制造和识别，从而在调度层面提高缓存命中率 [1]。这与“在通用服务框架之上被动加速”的思路形成对照。

### 4.2 RadixAttention：以基数树组织 KV Cache

SGLang 提出的 **RadixAttention** 把 KV Cache 组织成一棵基数树，使前缀复用成为运行时显式管理的对象 [1]。与第 3.4 节的描述一致，树的每条边标注一段 Token 序列，每个节点持有对应前缀段的 KV 张量，并附带两个关键元数据：**引用计数**（是否正被使用）与**最后访问时间**（用于 LRU）。SGLang 论文中 RadixAttention 的操作实例见图 4-1。

![6.png](/assets/images/prefix/6.png)

**图 4-1　RadixAttention 的操作序列与 LRU 逐出（来源：SGLang 论文 [1] 图 3）**

图按（1）至（9）的时间顺序展开，逐步展示基数树随请求到达而匹配、扩展与分裂的过程：新请求沿已有路径下行，遇到部分分歧时把边拆开并挂上新的分支。当显存不足以容纳新节点时，图中以橙色虚线框并在旁标注 evicted 标出逐出操作，被逐去的节点从树上摘除。九个步骤合起来，正是算法 4-1 所述匹配、扩展、逐出三步在一连串请求上的具体展开。

RadixAttention 的运行时流程可概括为三步：

1. **匹配（MatchPrefix）**：请求到达时，用其 Prompt 的 Token 序列在树中执行最长前缀匹配，得到已缓存的 Token 数 $m$。
2. **扩展（Extend）**：对未被命中的后缀执行 Prefill，并把新产生的 KV 作为新节点或边插入树中；若插入点与既有边部分分歧，则执行边分裂（见第 3.4 节）。
3. **逐出（Evict）**：当显存不足时，从引用计数为零的节点中按 LRU 顺序逐出叶子节点，释放其 KV 占用的块。

算法 4-1 以伪代码形式给出这一过程的主干。

**算法 4-1　RadixAttention 的匹配—扩展—逐出流程**

```
输入：请求 r 的 Token 序列 tokens；基数树 T；显存预算 M_budget
输出：首 Token 及更新后的 T

1  m, node ← T.MatchPrefix(tokens)             // 最长前缀匹配，node 为匹配终点
2  if m < len(tokens) then
3      suffix ← tokens[m : ]                   // 未命中后缀
4      kv_new ← Prefill(suffix, KV_of_path(node))  // 增量 Prefill，读取命中路径上的 KV
5      T.Insert(node, suffix, kv_new)          // 插入或分裂边
6      logits ← LogitsOfLastToken(kv_new)
7  else
8      logits ← ForwardBoundaryToken(node)     // 完全命中：仅重算边界 Token 得到 logits
9  end if
10 LockPath(node)                              // 沿父链递增引用计数，标记在用
11 while MemoryUsed(T) > M_budget do
12     v ← T.LeastRecentlyUsedLeaf()            // 仅考虑叶节点
13     if v.ref_count > 0 then break            // 活跃路径受引用计数保护
14     T.Evict(v)                               // 逐出后按需折叠或合并父节点
15 end while
16 return Sample(logits)
```

上述伪代码仅表达主干逻辑；真实实现还需处理连续批处理（Continuous Batching）中多请求交织、GPU/CPU 数据传输同步、块级内存池等细节 [1]。这些细节不改变算法骨架，却决定了实际吞吐。

### 4.3 数据结构细节与操作复杂度

节点是 RadixAttention 的基本单元，其典型字段包括：入边上的 Token 序列段 `tokens`、指向 KV 块的引用 `kv_blocks`、子节点集合 `children`、访问时间与引用计数，以及用于快速判断前缀关系的辅助信息。表 4-1 列出主要字段及其作用。

**表 4-1　RadixAttention 节点的典型字段**

| 字段 | 作用 |
|---|---|
| `tokens` | 入边标注的 Token 序列段，用于匹配与分裂 |
| `kv_blocks` | 指向该段 KV 张量的块引用 |
| `children` | 子节点集合，构成树的分叉 |
| `ref_count` | 正在使用该节点的请求数；大于零时不可逐出 |
| `last_access` | 最后访问时间戳，供 LRU 排序 |

匹配与插入的时间复杂度均为 $O(s)$，其中 $s$ 为 Token 数；空间复杂度与缓存的 Token 总数成正比。基数树相对于标准 Trie 的优势在于压缩了单子节点链：在长系统提示的场景下，原本需要 $O(n)$ 个节点的前缀，压缩后只需一个节点，显著降低了元数据开销。RadixAttention 由此适合长公共前缀场景。

### 4.4 缓存感知调度

仅仅“有缓存”并不足以保证高命中率：若调度器随意把请求分配到工作节点，命中的 KV 可能位于别的节点上，复用便无从谈起。SGLang 引入了**缓存感知调度**（Cache-aware Scheduling）：在决定下一批执行哪些请求时，把“该请求在本地缓存中的匹配长度”作为优先级信号，优先调度匹配更长的请求 [1]。

其直觉是把已有的缓存视作一项资产：命中越长的请求，单位 Prefill 计算能服务的 Token 越多，因此先执行它们可以更快摊薄缓存构建成本；同时，这些请求在执行中又会扩展共享前缀，使后续请求更易命中。这一调度过程的示意见图 4-2。

![7.png](/assets/images/prefix/7.png)

**图 4-2　SGLang 缓存感知调度示意图**

等待队列中的请求各自标注其前缀匹配长度；调度器优先取出匹配最长的请求组成当前批次。图中用箭头表示请求从队列进入批次，并用深浅不同的色块表示各请求的命中比例。

缓存感知调度带来一类工程权衡：优先考虑缓存命中可能牺牲其他目标（如公平性、首 Token 延迟的尾部表现），因此实际策略往往是在命中收益与调度目标之间加权折中。相关细节依版本而异。

### 4.5 工程权衡与适用场景

RadixAttention 的优势在于：显式的树结构让“哪些前缀被共享”一目了然，便于实现精细的逐出与调度；对结构化程序产生的树状分支路径有天然表达力。其代价在于：树元数据需要维护，边分裂与节点合并带来实现复杂度；匹配需要遍历树结构，存在指针追逐（Pointer Chasing）开销；在缓存命中率低的负载下，这些开销可能难以摊销。

因此，SGLang 更适用于前缀高度结构化、分支路径多、请求间共享程度高的场景——例如多轮对话服务、Agent 工作流、需要约束解码的结构化输出以及同一提示词的批量变体生成。对于前缀彼此无关的单轮短请求，其优势相对有限。

### 4.6 混合注意力与线性注意力的前缀缓存

前面各节默认每层都是全注意力（Full Attention）。混合模型（Hybrid Model）打破了这一前提：全注意力层与 Mamba 等线性注意力层（Linear Attention）按固定间隔交错排列，后者以状态空间模型（State Space Model, SSM）的递推为核心。表 4-2 概括两类层的差异。二者的互补性构成了混合架构的动机：SSM 以常数内存承担长序列的主干计算，全注意力层则以少量配置补足精确召回；纯线性结构的状态容量有限、召回偏弱，因而需要全注意力层周期性介入 [6]。

**表 4-2　全注意力层与线性注意力（SSM）层的对比**

| 维度 | 全注意力（Full Attention） | 线性注意力 / SSM |
|---|---|---|
| 计算复杂度 | $O(N^2)$ | $O(N)$ |
| 状态内存 | $O(N)$，随序列增长 | $O(1)$，固定大小 |
| 缓存复用粒度 | 逐 Token、逐块的 KV | 整段序列的状态快照 |
| 回滚能力 | KV 只读，天然可回滚 | 就地更新，难以回滚至前缀 |
| 召回能力 | 强，直读历史 KV | 弱，受状态容量限制 |

**内存池的组织。** SGLang 把显存划为 Mamba 池与 KV 缓存池两个固定大小的区域，避免任一方无界增长触发显存溢出（Out Of Memory, OOM），并通过 `--mamba-full-memory-ratio` 调整比例。`HybridReqToTokenPool` 将 Mamba 状态按请求级绑定，`HybridLinearKVPool` 则把逻辑层 ID 映射到 KV 池中的实际层索引——线性层不分配 KV，只读写 Mamba 池中的状态。为应对负载在两类池之间的偏斜，SGLang 借助 CUDA 虚拟内存管理构建弹性内存池，实现可调整大小的张量：预先保留虚拟地址空间，按需映射或取消映射物理页；集中控制模块在池耗尽时选出利用率最低者将其缩小，并授权另一池扩展 [6]。请求级绑定还意味着 Mamba 状态随请求生命周期存活，前缀命中后的状态复制必须发生在插入路径上，而不能沿用全注意力层那种只读引用的语义。

上述两类池的分工，以及请求级、令牌级两种映射的关系见图 4-3。

![8.png](/assets/images/prefix/8.png)

**图 4-3　混合模型的内存池布局与请求级、令牌级映射关系（来源：SGLang 团队官方博客 [6]）**

图分左右两个面板：左侧给出布局，Mamba 池与 KV 缓存池各占一片固定区域，分别由 Mamba Block 与 KV Cache Block 组成；右侧给出关系，Request 分向两个池对象——HybridReqToTokenPool 内含 Mamba 池与 ReqToTokenPool，标为 Request Level，HybridLinearKVPool 内含 KV 缓存池，标为 Token Level。两相对照可以看出，Mamba 状态按请求绑定，KV 按令牌定位，两类资源因此分开管理。

这一伸缩过程见图 4-4：集中控制模块把 Mamba 池的块 3、4 经 `cuMemUnmap` 与 `cuMemRelease` 释放回 CUDA 显存，同时为 KV 缓存池的块 10 至 13 经 `cuMemCreate` 与 `cuMemMap` 完成扩展。

![9.png](/assets/images/prefix/9.png)

**图 4-4　借助 CUDA 虚拟内存的弹性内存池伸缩（来源：SGLang 团队官方博客 [6]）**

图中块 3、4 经 cuMemUnmap 与 cuMemRelease 从 Mamba 池释放，块 10 至 13 经 cuMemCreate 与 cuMemMap 为 KV 缓存池创建；箭头分别指向 CUDA 显存，标出取消映射与重新映射。释放侧取消虚拟映射并交还物理页，扩展侧建立新映射并占用这些页，显存容量便在两类池之间重新分配。被释放与被创建的块号在图中分别标出，体现的是伸缩按块粒度进行，改动的是页的归属而非张量的逻辑结构。

**前缀缓存的难题。** 在全注意力层，缓存一个前缀等于保存一组只读 KV；在 SSM 层，状态 $S$ 是递推的累积结果。三点使其难以套用第 3 章的前缀等价性：状态就地更新后无法回滚到较早前缀；单个状态比单 Token 的 KV 大几个数量级；多数 SSM 前向核是“要么全部复用、要么全部重算”的粗粒度 [6]。

**MambaRadixCache。** SGLang 的应对是把基数树扩展为混合缓存 [6]。匹配（match）返回 Mamba 状态非 `None` 且键为输入前缀的最佳节点，并从树中复制该状态——复制而非直接引用，是因为后续请求会就地改写它。插入（insert）在分块 Prefill 或 Decode 完成后同时插入 KV 与 Mamba 状态，新状态由请求 fork 出检查点。逐出（evict）维护两条独立的 LRU 链：KV 必须从叶子向根依次逐出以维持前缀结构完整，Mamba 状态则可从任意节点逐出。这一设计无需修改线性注意力核便能让混合模型受益于前缀缓存。

MambaRadixCache 的结构见图 4-5：基数树节点同时标注 Mamba 状态索引与 KV 缓存索引，匹配与插入沿箭头完成状态复制与分叉；下方两条独立的 LRU 链分别管理 Mamba 状态与 KV 块，使二者的逐出次序互不牵制。

![10.png](/assets/images/prefix/10.png)

**图 4-5　MambaRadixCache 的基数树与双 LRU 链（来源：SGLang 团队官方博客 [6]）**

图的上半部分是一棵基数树，节点上同时标出指向 Mamba 状态的索引与 KV 块的索引，匹配与插入沿箭头完成状态复制与分叉。下半部分是两条彼此独立的 LRU 链：Mamba LRU 管状态的逐出次序，KV Cache LRU 管 KV 块的逐出次序。两者分开，是因为 KV 必须自叶向根依次逐出以维持前缀结构完整，而 Mamba 状态可从任意节点逐出，不受这一约束。

投机解码（Speculative Decoding）进一步暴露状态的副作用：被拒绝的草稿 Token 无法回滚，Eagle-Tree 式的掩码与 SSM 不兼容。SGLang 为每个草稿 Token 分配独立的 Mamba 缓存槽存放专属状态，接受序列后把最后一个被接受的槽提升为主状态；Top-K 大于 1 时预计算父索引，按 $S_{\text{new}} = S_{\text{parent}} + v_{\text{new}} k_{\text{new}}^\top$ 逐槽更新。在 Prefill–Decode 解耦（PD Disaggregation）中，传输协议除分页 KV 外还需并行传输 Mamba 的卷积与时序状态；Mamba 状态须原子传输（KV 可增量流式），由 `dst_state_indices` 标识目标槽 [6]。

另有一条不搬运状态的思路——ReplaySSM：它缓存 SSM 的输入而非状态，同时缓解回滚、显存流量与量化误差三个问题。因该方案已集成进 vLLM，第 6 章将专门讨论 [5]。

结构化程序提供稳定的共享前缀，RadixAttention 以基数树承载这些前缀，缓存感知调度把命中长度作为优先级信号，MambaRadixCache 则在不可回滚的线性层状态上延续同一前缀语义。以树作为一等抽象的好处是共享关系直观可见，代价是需维护元数据并处理边分裂与状态副作用。vLLM 从分页显存与内容寻址哈希切入，同样实现跨请求的前缀复用；两条实现路径及其工程权衡将在第 5 章与第 7 章依次展开。

## 5 vLLM

### 5.1 PagedAttention 与分块 KV Cache

vLLM 的显存管理建立在 **PagedAttention** 之上 [2]。传统实现为每个请求预留一段连续的 KV 显存，长度按最大生成长度估计，导致两类浪费：**内部碎片**（实际生成长度远小于预留长度）与**外部碎片**（不同长度的连续块之间留下无法利用的空隙）。PagedAttention 借鉴操作系统的虚拟内存分页机制：把 KV Cache 切成固定大小的块（Block），每个块容纳固定数量的 Token；请求维护一张**块表（Block Table）**，把逻辑块号映射到物理块号。物理块可以分散在显存各处，无需连续。块表映射见图 5-1。

![11.png](/assets/images/prefix/11.png)

**图 5-1　vLLM 的块表翻译：逻辑 KV 块到物理 KV 块的映射（来源：PagedAttention 论文 [2] 图 6）**

图中 Prompt “Four score and seven years ago our” 连同首个输出 “fathers” 被切成连续编号的逻辑块：Block 0 装 “Four score and seven”，Block 1 装 “years ago our fathers”，块内 Token 数固定。中间的块表逐行给出映射，如逻辑块 0→物理块 7、1→1、2→3；右侧 GPU DRAM 中的物理块据此分散在各处，“years ago our fathers” 与 “brought” 被高亮标出。逻辑编号连续而物理位置离散，二者靠块表衔接，这正是操作系统分页机制在显存管理中的对应。

分页使显存按实际使用的块逐步分配，几乎消除碎片；同时共享变得容易——不同请求的逻辑块可以指向同一物理块，只要它们对应相同的 Token 段。后者正是 Automatic Prefix Caching 的立足点。

### 5.2 Automatic Prefix Caching：在分页之上做内容寻址

vLLM 的 **Automatic Prefix Caching（APC，自动前缀缓存）** 把 PagedAttention 的块机制与第 3.3 节的内容寻址哈希结合起来：为每个**完整块**计算哈希，把哈希作为该块内容（Token 段 + 父哈希 + 命名空间信息）的标识；维护一个缓存块池，记录哈希到物理块的映射 [2][4]。

当一个新请求到达时：

1. 按块粒度计算其 Prompt 的哈希链；
2. 在缓存块池中查找匹配的哈希，得到最长命中前缀对应的物理块；
3. 递增这些块的引用计数，使其在被使用期间不被逐出；
4. 仅对未命中后缀执行 Prefill，并为新块分配物理块、登记其哈希；
5. 请求结束后递减引用计数，引用计数归零的块回到缓存池，参与 LRU 逐出。

这一流程见图 5-2。

![12.png](/assets/images/prefix/12.png)

**图 5-2　Automatic Prefix Caching 的块命中与分配实例（来源：vLLM 官方文档 [4]）**

图中 Request 0（提示串 A 至 O）与 Request 1（提示串 A 至 J 后接 k）各自列出块哈希：前两块同为 A-D、A-H，指向共享的缓存块；Request 1 的第三块 A-J-kl 是新块，末块哈希为 None。Cache Blocks 字典把哈希映射到块 ID，块池由双向链表串接，FreeBlockQueueHead 与 FreeBlockQueueTail 标出空闲队列两端。num_free_blocks 记为 3，新块分配后相应减少，可读出命中前缀越多、额外显存开销越小的关系。

APC 的启用方式与默认状态随 vLLM 版本演进（早期版本需显式启用，V1 架构中常规模型通常默认启用，混合架构另论），具体开关随版本而异。

### 5.3 块哈希与命名空间

APC 的哈希采用链式形式，与第 3.3 节的式（8）一致，只是补入了命名空间参数 $\kappa$：

$$
h_j = \mathcal{H}\!\left(h_{j-1},\; \mathbf{x}_{(j-1)B+1 : jB},\; \kappa\right). \tag{9}
$$

其中 $\mathbf{x}_{(j-1)B+1:jB}$ 为第 $j$ 块的 $B$ 个 Token，$\kappa$ 表示命名空间相关的额外键（如模型标识、适配器标识、多模态输入的哈希等）。把 $\kappa$ 纳入哈希是为了避免不同计算上下文下的相同 Token 段被错误共享——这是第 3.6 节所述正确性条件在 vLLM 中的具体落实。具体包含哪些额外键、如何编码，随版本与部署配置而异。

与 SGLang 相同，只有填满的块才进入哈希索引；尾部残块保持在计算中状态。哈希碰撞的处理同样依赖密码学哈希或命中时二次校验。二者的差异更多体现在“索引放在哪里”：SGLang 用显式基数树表达前缀关系，vLLM 用哈希表把内容直接映射到物理块，前者结构更直观，后者查找路径更短。

### 5.4 共享、引用计数与逐出

在 APC 中，物理块是共享的基本单位。多个请求的逻辑块可以指向同一物理块，此时该块的引用计数大于一。关键约束是：**共享块只读**。当某个请求需要在共享块之后继续生成时，不会修改该块，而是分配新的物理块来容纳新 Token；若并行采样的分支需要改写共享块中的 Token，则通过分配新块实现写时复制（Copy-on-Write）语义。这样，共享与一致性得以兼顾。

逐出策略同样是 LRU 加引用计数保护：当空闲块不足时，从引用计数为零的缓存块中逐出最久未用者，回收其物理块。表 5-1 汇总了块的主要状态及其可否逐出。

**表 5-1　vLLM 缓存块的状态与逐出资格**

| 状态 | 引用计数 | 可否逐出 | 说明 |
|---|---|---|---|
| 空闲（Free） | 0 | 无需逐出 | 可直接分配 |
| 缓存未被引用（Cached） | 0 | 可 | LRU 候选 |
| 正在使用（In-use） | $>0$ | 不可 | 被一个或多个请求共享 |

APC 与并行采样、束搜索（Beam Search）等技术的交互体现在：当多个候选序列共享同一段 Prompt 时，其前缀块天然共享，引用计数大于一；这既提高了缓存收益，也要求逐出逻辑严格遵循引用计数约束。

### 5.5 混合 KV 缓存管理

第 5.1～5.4 节假定各层同质。混合模型使这一前提失效：常见组合有滑窗注意力与全注意力（gpt-oss、Gemma 2/3、Ministral）、Mamba 与全注意力（Bamba、Minimax）、局部 chunked 注意力与全注意力（Llama 4）[7]。由此产生两项差异化诉求：按层类型分配 slot——全注意力为所有 Token 预留，滑窗只为最近 `window_size` 个 Token 预留；按层类型区分命中规则——全注意力要求所有 Token 都在缓存中，滑窗只要求最后 `window_size` 个 Token 在缓存中。

**单一池与 KV 缓存组。** vLLM 的 Hybrid KV Cache Manager 仍用单一内存池，统一 `page_size = num_layers × block_size × kv_hidden_size`。注意力类型相同的层归入同一 **KV 缓存组（KV Cache Group）**：组内共享 `block_ids`，组间 `page_size` 相同。分组策略分两类：比例有规律时按最小公倍数式分组（Gemma-2 为 1 滑窗:1 全注意力，Llama 4 为 3 局部:1 全注意力）；比例无规律时按最小层数分组（Gemma-3-27b 的 52 滑窗 + 10 全注意力按每组 10 层划分，末组 padding）。当各层 `kv_hidden_size` 不同（Mamba），先增大注意力层的 `block_size` 直至 `block_size × kv_hidden_size_att ≥ state_size_mamba`，再对 Mamba 状态 padding，然后套用上述分组；该做法可能使 `block_size` 超过 400，仍在改进 [7]。

块池以字典 `tuple(block_hash, group_id) -> block` 索引，同一 Token 在不同组中独立缓存与逐出；新请求取各组命中前缀的**交集**。表 5-2 对比三类层的命中规则。

**表 5-2　混合缓存中三类层的命中规则对比**

| 层类型 | Slot 预留 | 命中条件 | 扫描方式 |
|---|---|---|---|
| 全注意力 | 所有 Token | 所有 Token 均在缓存中 | 从左到右，早停 |
| 滑动窗口 | 最近 `window_size` 个 Token | 仅最后 `window_size` 个 Token 在缓存中 | 从右到左，早停 |
| Mamba（full+X） | 全注意力层为所有 Token 预留 | Mamba 状态在块边界缓存，随全注意力组取交集 | 先取 full 最长命中，再在其长度内与 Mamba 状态命中取交集 |

“full+X”算法先取全注意力组的最长命中，再在该长度内从右向左寻找滑窗命中；滑窗只需最后 `window_size − 1` 个 Token 命中即可早停。共享块与引用计数的机制与第 5.4 节一致，两个请求共享物理块的实例见图 5-3。

![13.png](/assets/images/prefix/13.png)

**图 5-3　两个请求共享物理 KV 块（来源：PagedAttention 论文 [2] 图 7）**

图中 Request A 的提示为 “Four score and seven years ago our fathers brought...”，Request B 的提示为 “It was the best of times...”，二者各持一张逻辑块表，并把各自的 KV 存入同一个物理块池。两种颜色区分请求归属：A 的 “years ago our fathers”、“brought” 分别落在物理块 1、3，B 的 “It was the best”、“of times” 分别落在物理块 5、2。沿各自的块表向下追踪可以看到，两个请求同时在池中占用物理块，各自逻辑连续的块在物理上并不相邻。

逐出时所有组共享单一 `FreeKVCacheBlockQueue`，队列分三级：未缓存块在前，中间为降优先级层（FIFO），正常 LRU 块在尾。Mamba 模型沿用 full+X 算法，状态在块边界缓存；默认开启被取代状态降优先级（superseded-state deprioritization）：更深的状态 tip 缓存后，直接前驱（$t-1$）留在正常 LRU 作一轮回滚兜底，$t-2$ 及更早的状态移入中间降优先级层。请求结束后块被释放，这一实例见图 5-4。

![14.png](/assets/images/prefix/14.png)

**图 5-4　请求结束后的块释放（来源：vLLM 官方文档 [4]）**

图中 Request 1 占用块 2、3、4、8，请求结束后这四块被标记为 Free block 2、3、4、8。它们随后重新链入 FreeBlockQueue 的双向链表，回到可供分配的空闲块集合。释放的前提是这些块的引用计数已归零；若仍被其他请求共享，则只递减计数而不回收，这正是共享块生命周期管理的落点。

这一能力由三层组件实现：`KVCacheManager` 面向调度器，`KVCacheCoordinator` 提供 NoPrefixCache / Unitary / Hybrid 三种策略，`SingleTypeKVCacheManager` 每组一个实例（含 FullAttentionManager、SlidingWindowManager）。该特性仍在演进，接口可能调整 [7]。第 4.6 节的 MambaRadixCache 以复制并检查点化状态适配基数树，此处则以分组与统一页大小容纳异质层，二者是同一问题在不同一等抽象下的解法。

PagedAttention 的分页分配、APC 的块级内容寻址、混合模型下按层分组的缓存管理，都服务于同一目标：让跨请求的前缀 KV 得以复用。vLLM 与第 4 章的 SGLang 都以第 3 章的前缀复用思想为基础，前者以哈希表与定长哈希块组织缓存，后者以基数树与可变长前缀段组织缓存，二者在底层都采用分页式分配。以输入代状态是另一条思路，第 6 章将专门讨论。至于具体的 API 形态与随版本演进的开关，需以目标版本的官方文档为准，第 7 章将从工程权衡的角度作进一步比较。

## 6 ReplaySSM：缓存 SSM 输入而非状态

### 6.1 混合模型中的 SSM 解码瓶颈

混合模型的瓶颈常落在 SSM 层。Nemotron 3、Qwen3.5～3.8、Kimi-K3、GLM-5.3-Flash 的 SSM 层采用 Mamba-2、Gated DeltaNet 或 Kimi Delta Attention，上下文可达 100K 以上。SSM 状态大小固定，但每步都要读写整个状态，算术强度低、受 HBM 带宽制约；层数又多（Nemotron-3-Super 中 SSM:注意力 = 40:8），单层 FP32 状态约 4 MiB/序列，相当于 8K Token 的 FP8 KV 缓存 [5]。传统递推为

$$
S_t = \alpha_t\, S_{t-1} + v_t\, k_t^\top, \qquad o_t = S_t\, q_t. \tag{10}
$$

每步加载状态、做衰减与秩一更新、算输出、再写回，其代价有三：状态内存流量大；投机解码回滚昂贵（vLLM 为每个草稿 Token 保存快照，每步一读多写，快照数限制并发）；状态量化误差在递推中累积——KV 缓存没有这种循环，故能容忍更低精度，例如 Qwen3.5-122B 以 FP8 KV 配 FP32 SSM 状态。

状态访存、解码回滚与数值精度这三个侧面彼此关联，全章总览见图 6-1。

![15.png](/assets/images/prefix/15.png)

**图 6-1　ReplaySSM 概览：状态 I/O、投机解码回滚与低精度状态（来源：ReplaySSM 论文 [5] 图 1）**

图的上半部分左右对照两条解码路径：左侧 Conventional decoding 从 $S_{t-1}$ 载入状态，叠加 $(\alpha_t, v_t, k_t^\top)$ 得到 $S_t$，再由 $q_t$ 读出 $o_t$，并标出 Store 的位置；右侧 ReplaySSM 以检查点 $S_{\text{ckpt}}$ 加上缓存的近期输入，仅把当前 $(v_t, k_t)$ 追加进缓冲区，虚线框中的 $S_t$ 只供输出计算，Store 只在缓冲区填满时发生。两栏顶部的公式分别对应式（10）与式（11）。下半部分按三栏展开：左栏以 decode context length 为横轴、ms/decode step 为纵轴画出堆叠面积图，SSM 一段标出 37%，其下 “Full-state writes per L steps” 对照写 $L$ 次与写 1 次；中栏对比投机解码，Conventional 为被拒草稿保存快照，ReplaySSM 则把草稿输入 $d_1$ 至 $d_5$ 放入缓冲区，回滚只移动指针；右栏对比低精度状态，Conventional 让低精度状态经 $Q$ 反馈回递推，ReplaySSM 用高精度检查点承载递推、低精度副本供非 flush 输出，Flush 时以 $Q_{\text{HP}}/Q_{\text{LP}}$ 同步。

### 6.2 从递推展开到检查点与输入缓冲区

ReplaySSM 把窗口 $h$ 个 Token 的递推展开：

$$
S_t = \gamma_h\, S_{\text{ckpt}} + \sum_{j=1}^{h} \gamma_{j+1:h}\, v_j\, k_j^\top, \tag{11}
$$

其中 $S_{\text{ckpt}}$ 为窗口前的检查点（checkpoint）状态，$\gamma_{i:j}=\prod_{s=i}^{j}\alpha_s$ 为累积衰减（约定 $i>j$ 时为空积，其值为 1，对应 $j=h$ 时最后一步的更新）。状态于是表示为“检查点 + 近期 SSM 输入的小缓冲区”（Mamba-2 记录 $(\alpha_j, v_j, k_j)$）。多数非 flush 步只把当前输入追加到缓冲区，据检查点与缓冲区求输出，不写回状态；仅当缓冲区积满 $L$ 条时进入 flush 步，把缓冲输入折叠进检查点，向 HBM 写一次，再清空缓冲区。输出与传统递推只差浮点舍入。

### 6.3 收益与工程实践

ReplaySSM 带来三项收益。状态流量减半：长度为 $L$ 的窗口内传统方案读写状态各 $L$ 次，ReplaySSM 每步仍读检查点（输出所需），却只在 flush 时写一次；batch=1 无加速，batch=256 时四个模型的内核快 1.46～1.80 倍、解码步快 1.20～1.47 倍。回滚简化：验证前把 $T$ 个草稿 Token 的输入全部追加到缓冲区，接受前缀只需推进缓冲区指针，超出记录被忽略或覆盖，无需状态快照。更彻底地，纯输出评估利用 $o=(v k^\top)q = v\,(k^\top q)$ 绕过状态构造；对 $T$ 个草稿，

$$
O = S_{\text{ckpt}}\, Q\, D + V\,\big(W \odot (K^\top Q)\big), \tag{12}
$$

其中 $D$ 为累积衰减、$W$ 为因果掩码衰减矩阵，$K^\top Q$ 由所有值头共享，可用 Tensor Core 加速；batch=512、$T=4$、$L=16$ 时预测吞吐约为 vLLM 投机解码的 1.85～2.10 倍。分离精度抑制误差：高精度检查点供递推更新，低精度副本供非 flush 输出读取，且低精度副本永不读回递推，舍入误差不传播；Qwen3.5-4B 在 128K 处的 KL 从 0.136 降到 0.0038，GPQA-Diamond 上共享 NVFP4 掉 3～31 个百分点，分离精度后四个模型中三个回到 FP32 约 2 个百分点以内。

工程上，ReplaySSM 已集成 TensorRT-LLM、vLLM、SGLang 与 FlashInfer，并在 GLM-5.3-Flash、Kimi-K3 上生产运行；$L=16$ 是四个模型的最佳窗口 [5]。

## 7 vLLM 与 SGLang 的对比及工程权衡

本章比较 vLLM 的 Automatic Prefix Caching 与 SGLang 的 RadixAttention，表 7-1 从若干维度归纳二者的差异。

**表 7-1　SGLang RadixAttention 与 vLLM APC 的对比**

| 维度 | SGLang RadixAttention | vLLM Automatic Prefix Caching |
|---|---|---|
| 索引结构 | 显式基数树 | 哈希链 + 块池 |
| 索引粒度 | 可变长度前缀段 | 固定大小块 |
| 共享发现 | 树上的最长前缀匹配 | 内容哈希查表 |
| KV 存储 | 分页式 KV 池（与运行请求共享） | PagedAttention 分页块池 |
| 调度集成 | 缓存感知调度较显式 | 与块分配器协同 |
| 强项场景 | 结构化程序、树状分支路径 | 通用高吞吐服务、显存效率 |
| 主要代价 | 树元数据与分裂开销 | 哈希元数据与查找开销 |

注：SGLang 论文中的 KV 张量以每页一个 Token 的分页布局存放，后续实现支持更大的块；表 7-1 按“分页式 KV 池”概括，具体页/块大小以目标版本为准。

这一对比体现的是设计取向的差异，而非能力有无的差别。两款框架都在持续演进，彼此借鉴：SGLang 同样采用分页式 KV 分配，vLLM 也在调度层引入缓存感知能力。差异更多体现在“以哪种结构作为一等抽象”——SGLang 以树为核心，vLLM 以块与哈希为核心。

两者的借鉴有工程上的动因。长序列与动态批处理要求显存按需分配，分页式布局因此成为 SGLang 的必然选择 [1][3]；而缓存命中的收益取决于调度能否把请求送到持有对应 KV 的节点，vLLM 于是在块级缓存之上引入缓存感知的调度信号 [4]。两条路径各自补上对方的强项后，表 7-1 中“KV 存储”一行所列的分页式布局已成为共有的底座，差异更多留在索引的抽象层次上。

表 7-1 的诸维度中，索引结构与索引粒度决定了其余几项的形态。索引结构回答“前缀关系存放在何处”：SGLang 把前缀显式编码为基数树的节点与边，匹配路径即缓存路径，调度器可直接读取节点的匹配长度作为优先级信号 [1]；vLLM 把内容到物理块的映射交给哈希表，缓存状态由块分配器统一维护，调度集成因此表现为与块分配的协同 [2][4]。索引粒度则决定逐出的最小单位：可变长前缀段的逐出以节点为单位，节点覆盖的 Token 数随共享情况变化；定长块的逐出以块为单位，粒度固定，更便于与显存页对齐。两项差异决定了各自的适用场景：前者适合表达树状分支，后者在显存利用上更规整。

在混合架构上，两章的讨论指向同一个问题：异质层无法共用一套统一的缓存表示。第 4.6 节的 MambaRadixCache 把 Mamba 状态挂到基数树节点，以复制与检查点化状态适配树的语义 [6]；第 5.5 节的 Hybrid KV Cache Manager 则在统一页大小下按注意力类型分组，以 KV 缓存组区分命中规则 [7]。前者扩展了树的节点内容，后者调整了块的分组方式；抽象不同，要解决的都是让不可回滚的状态或不同命中规则的层也能复用公共前缀。

对工程选型而言，可遵循以下经验：

- 若负载是**前缀高度同质**的结构化程序、多轮对话或 Agent 工作流，SGLang 的树结构能更自然地表达分支共享，并配合缓存感知调度获得高命中率；
- 若负载是**通用高吞吐服务**，且显存碎片与并发调度是主要瓶颈，vLLM 的 PagedAttention 与 APC 提供更直接的解法；
- 无论选择何者，都应把**稳定且可复用的前缀**（系统提示、少样本示例、固定模板）放在序列前部，因为在采用绝对或旋转位置编码的常规实现中，只有从位置 0 开始的公共前缀才能直接复用（见第 3.6 节）。

落到工程决策，可依次核对三点：负载的前缀是否稳定且从首位开始重合，以判断缓存能否带来足够命中；请求是否呈树状分支，以决定显式基数树是否值得其元数据开销；显存预算与并发规模是否使固定粒度的块分配更具优势。三项核对给出的是定性判断，最终仍需以目标负载的压测结果校准。

## 参考文献

1. Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Jeff Huang, Chuyue Sun, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng. **SGLang: Efficient Execution of Structured Language Model Programs**. In: Advances in Neural Information Processing Systems, Vol. 37, pp. 62557–62583, 2024.（亦见 arXiv:2312.07104。）
2. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. **Efficient Memory Management for Large Language Model Serving with PagedAttention**. In: Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP '23), pp. 611–626, 2023. DOI: 10.1145/3600006.3613165.（亦见 arXiv:2309.06180。）
3. SGLang 官方代码仓库与文档：LMSYS, sgl-project/sglang. <https://github.com/sgl-project/sglang>；官方文档 <https://docs.sglang.io/>. 访问日期：2026-12-06。
4. vLLM 官方文档：Automatic Prefix Caching. <https://docs.vllm.ai/en/latest/design/prefix_caching/>. 页面发布于 2026-06-23，访问日期：2026-12-06。
5. Ze-Wei Liou, Harris Nover, Amey Naik, Andrii Skliar, Igor Shovkun, Ido Shahaf, Tri Dao. ReplaySSM: Cache SSM Inputs, Not State. arXiv:2610.13778, 2026.（代码：<https://github.com/Johnny-Liou/ReplaySSM>。）
6. SGLang 团队. 混合模型邂逅 SGLang：不只是全注意力. PyTorch 博客, 2025-12-03. <https://pytorch.ac.cn/blog/hybrid-models-meet-sglang-more-than-full-attention/>. 访问日期：2026-12-06。
7. vLLM 官方文档：Hybrid KV Cache Manager. <https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/>. 页面发布于 2026-11-26，访问日期：2026-12-06。（基于 commit 458e74，仍在演进。）
