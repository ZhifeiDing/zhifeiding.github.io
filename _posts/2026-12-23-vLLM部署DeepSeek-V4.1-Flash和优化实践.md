# vLLM 部署 DeepSeek V4.1 Flash 和优化实践

> **欲穷千里目，更上一层楼。**
>
> ——王之涣《登鹳雀楼》

# 1 概述

DeepSeek-V4.1-Flash 是 DeepSeek 发布的面向长程 agentic 服务的高效 MoE 模型，架构上采用 Causal-Encoder-Decoder（CED）非对称结构，解码每 token 仅激活 16B 参数而 prefill 仅 8B，全局 KV cache 压至每 token 890 字节。vLLM 团队与 Inferact 在模型发布后三周内完成 day-0 优化，低并发下加速 1.9 倍、150 TPS 约束下吞吐提升 5.3 倍；随后把同一栈扩展到 GB300 NVL72 机柜（P/D 分离 + Wide-EP），每 GPU 达 954K tokens/s；最终迁至 Vera Rubin NVL72，每 GPU 1.7M tokens/s、每用户 387 tokens/s，相对 GB300 提升 58 倍。本文译自并整理自 vLLM 官方博客系列三篇文章，按时间递进重新组织。

本文后续章节安排如下：第 2 章介绍 DeepSeek V4.1 Flash 的 CED 架构、KV cache 结构、MoE/DSpark/Engram 规格，以及 GB200/GB300/Vera Rubin 三大硬件平台特性；第 3 章覆盖 day-0 优化——SWA 有界重放、CUDA graphs 与内核融合；第 4 章汇报 GB300 NVL72 上的 P/D 分离与 Wide-EP 规模扩展，包括与 DeepInfer 的对比、prefill DEP2 策略、trace 背后三项优化、EPLB 专家均衡、CPU 开销四修与低延迟专用解码路径；第 5 章详述 Vera Rubin NVL72 上的 Rubin 化优化，涵盖 DEP prefill/decode kernel 组、TP8 专用低延迟路径与 Dynamo 机架级内存池；第 6 章提炼三篇博客的经验教训与后续方向。文末附参考文献。

# 2 DeepSeek V4.1 Flash 模型与硬件基础

## 2.1 CED 架构与模型规格

DeepSeek V4.1 Flash 采用 Causal-Encoder-Decoder（CED）非对称结构：20 层因果编码器处理输入提示，绝大多数 prompt token 不进解码器；解码器只为生成 token 维护全局 KV。这种非对称设计让 prefill 与 decode 的计算量不对称——prefill 每 token 激活约 8B 参数，decode 每 token 激活约 16B——从而在长上下文 agentic 场景下显著降低 prefill 成本。模型极其省显存：CSA2（Compressed Sparse Attention 2）、FP4 KV cache、层间 KV cache 共享，把全局 KV 压到每 token 890 字节。

语言骨干规格见表 1。

表 1｜DeepSeek V4.1 Flash 语言骨干架构规格

| 项目 | 规格 |
|---|---|
| 激活参数（prefill / decode） | 约 8B / 约 16B |
| Transformer 层数 | 40 层 = 20 层因果编码器（layer 0–19）+ 20 层解码器（layer 20–39） |
| 隐藏层维度 | 5,120 |
| 注意力头数 | 64 个 Q 头 / 1 个 KV 头（MQA 共享 KV 潜变量） |
| head_dim / RoPE | 512（末 64 维做 RoPE） |
| MLA 低秩投影 | q_lora_rank 1,280；o_lora_rank 1,024；o_groups 8 |
| 滑动窗口（SWA） | 128 |
| 全局 KV 层 | 仅 layer 2/8/14/20，其余层经 CSA2 的 Reindex/Reuse 复用 |
| 全局 KV 每 token | 890 字节（FP4 存储） |
| MoE 路由专家 | 384 个，每 token 激活 6 个 |
| 共享专家 | 1 个 |
| 专家中间维度 | moe_intermediate_size 2,304 |
| 路由机制 | sqrtsoftplus 打分、noaux_tc 路由、routed_scaling_factor 1.5 |
| 上下文长度 | 原生训练长度，YaRN 外推至长上下文 |

这一非对称结构的收益在长 prompt 下尤为明显：编码器处理 prompt 时，每个 token 只需跑 20 层编码器（约 8B 参数）；解码器生成时，每 token 跑 20 层解码器（约 16B 参数），但其中 layer 20 产出全局 KV 后，21–39 层可复用该 KV，在长 prompt 下跳过近一半模型计算。这一设计为后续 SWA bounded replay 优化埋下伏笔。

## 2.2 SWA KV 与全局 KV

DeepSeek-V4.1-Flash 保留两种 KV cache：

- **全局 KV**：压缩、跨层共享、FP4 存储，约 890 字节/token。仅 layer 2/8/14/20 写 KV，其余层经 CSA2 的 Reindex/Reuse 复用。
- **SWA KV**：FP8 未压缩，40 层各覆盖最后 128 个位置（滑动窗口注意力）。

SWA KV 带来两项开销。其一，前缀缓存必须在每个可能的命中边界存储它，存储开销是全局 KV 的 10 倍以上。其二，prefill 对每个 prompt token 都跑 21–39 层，而解码只读最后 128 个位置——prefill 阶段大量计算花在解码器层上，但这些层在 decode 阶段几乎不工作。

朴素方案是重算 SWA KV 而非缓存，但精确重算昂贵：每层 128 token 窗口依赖更下层更早的位置，跨 L 层重建意味着回放约 L×128 个 token。SWA bounded replay 以效率换精确性：只重跑最后 128 个 token，并在回放起点裁剪 SWA 窗口，结果不逐位精确，但 DeepSeek 报告质量损失可忽略。

## 2.3 MoE、DSpark 与 Engram

MoE 方面，384 个路由专家、每 token 激活 6 个，另有 1 个共享专家。路由机制为 sqrtsoftplus 打分、noaux_tc 路由、routed_scaling_factor 1.5。专家中间维度 moe_intermediate_size 为 2,304。

DSpark 投机解码用 block-diffusion backbone 基于主模型中间状态并行生成多个推测 token，低秩马尔可夫头提供块内依赖，置信度头预测接受概率。draft 模型含 3 个 transformer block，每 block 128 个路由专家、激活 3 个。

Engram 是 V4.1 的条件记忆层：从两张大 FP8 表中按哈希 token n-gram 查行，每步只读几行。表放置与查找延迟比计算更重要——这决定了 Engram 的优化方向是异步预取与分片，而非计算融合。

## 2.4 硬件平台：GB200、GB300 NVL72 与 Vera Rubin NVL72

三篇博客分别以 GB200、GB300 NVL72、Vera Rubin NVL72 为平台，构成递进关系。

GB200 是 day-0 优化的基准平台，单节点 8 GPU。GB300 NVL72 是 72 GPU 机柜，NVLink 域内 72 GPU 共享互联，提供 P/D 分离 + Wide-EP 的规模扩展空间。Vera Rubin NVL72 是新一代平台，每 GPU 两个内存域、SM107 更宽的 MMA 指令、72 GPU 共享一个 NVLink 域，为 Rubin 化优化打开新空间。

表 2 列出三大平台的关键特性。

表 2｜三大硬件平台关键特性

| 特性 | GB200 | GB300 NVL72 | Vera Rubin NVL72 |
|---|---|---|---|
| GPU 数 | 8/节点 | 72/机柜 | 72/机柜 |
| 内存域 | 单一 | 单一 | 每 GPU 两个内存域 |
| MMA 指令 | SM100 | SM100 | SM107（更宽 block-scaled MMA） |
| NVLink 域 | 节点内 | 72 GPU 共享 | 72 GPU 共享，TP8 可跨两个计算 tray |
| KV cache 容量 | HBM | HBM | HBM + 机架级共享内存池 |
| Engram 表 | host 内存 | host 内存（每 prefill 实例一份） | HBM 跨 GPU 分片 |

# 3 Day-0 优化：SWA 有界重放与内核融合

DeepSeek-V4.1-Flash 发布后三周内，Inferact 与 vLLM 社区完成 day-0 优化。优化来自三条主线：实现带 CUDA graphs 的 SWA bounded replay，TTFT 降低约 30%；集成 DeepSeek 新发布的内核（MegaAttn、Mega-mHC、MegaGate、DeepSelect）；激进融合与并行化剩余内核，包括 mHC side streams，把 all-reduce 与前后算子融合为单 kernel。

## 3.1 SWA 有界重放

SWA bounded replay 在两处应用：encoder 侧与 decoder 侧。

**Encoder 侧**：缓存全局 KV、跳过 SWA KV。前缀命中长度 H 时，重跑 [H−128, H) 重建 SWA KV，窗口在 s=H−128 裁剪。这意味着每次前缀命中只需重算最后 128 个 token 的 SWA KV，而非重算整个 prompt。

![0.gif](/assets/images/vllm-dsv41-f/0.gif)

*图 1｜精确重建逐层多回放一个窗口（L × W token），有界重放只重跑最后一个窗口并在回放起点 s = H − W 裁剪。交互图展示五个步骤：前缀命中 → 依赖 → 精确重建 → 有界重放 → 裁剪（来源：vLLM Blog 2026-10-07 交互图）。*

**Decoder 侧**：CED 架构中 layer 20 计算解码器全局 KV，21–39 层复用它。vLLM 对每个 token 只跑 layer 20 产出全局 KV，21–39 层只对该请求最后 128 个 token 运行。长 prompt 下跳过近一半模型——这是 decoder 侧收益的主要来源。

![1.gif](/assets/images/vllm-dsv41-f/1.gif)

*图 2｜解码器侧只对最后 128 个 token 运行 layer 21–39，layer 20 为每个 token 写全局 KV。交互图逐步展示层裁剪过程（来源：vLLM Blog 2026-10-07 交互图）。*

## 3.2 CUDA Graphs

裁剪后 21–39 层 GPU 工作太少，eager 运行时 kernel 启动开销主导、GPU 空闲。其输入形状与 0–20 层不同，无法并入一张图。vLLM 的可中断 PIECEWISE graph 天然在模型中间断开：0–20 层在全 batch 上捕获，21–39 层在裁剪后的 batch 上单独捕获。开关为 `--[no-]swa-bounded-replay`，默认开启。

精度方面，GSM8K、GPQA 等基准上未观察到有意义的精度差异（差距约 1.5 个标准误内）。

性能方面，encoder 侧以每次前缀命中重算一个 128-token 窗口的 prefill 为代价换取缓存空间，加速主要来自 decoder 侧。NVIDIA GB200 上单请求 prefill TTFT 三设置对比（replay off；replay on 无 decoder CUDA graphs；replay on 带 decoder CUDA graphs）。带 CUDA graphs 的 decoder replay 使 prefill 计算时间减少 30–40%。CUDA graphs 对短 prompt 最重要（kernel 启动是瓶颈；1K DEP2 下无 graphs 时 replay 反而慢最多 +12%）；长 prompt 下 GPU 工作足以隐藏启动开销，eager replay 已捕获大部分收益。

![2.gif](/assets/images/vllm-dsv41-f/2.gif)

*图 3｜单请求 prefill TTFT 随 prompt 长度的变化，对比 replay off、replay on 无 decoder CUDA graphs、replay on 带 decoder CUDA graphs 三种设置。交互图可切换 eager decoder 与 decoder CUDA graph 视图（来源：vLLM Blog 2026-10-07 交互图）。*

## 3.3 内核融合与并行化

DeepSeek 随模型发布三个仓库的新内核，vLLM 集成多个，跟踪 issue #57448。单层前向的 kernel 融合全景见图 4。

![3.gif](/assets/images/vllm-dsv41-f/3.gif)

*图 4｜DeepSeek V4.1 单层前向传播：金框标注 kernel 融合位置及对应 vLLM PR。交互图可逐步切换低延迟与高吞吐两条路径，并展开完整层视图（来源：vLLM Blog 2026-10-07 交互图）。*

**Mega-mHC（PR #56962）**：把 mHC 链融合为单 kernel（post step、delayed-pre step、RMSNorm），替代 DeepGEMM 实现已超越的 TileLang 融合路径；GB200 上比 TileLang 版快 1.14–1.51×。

**MegaGate（PR #56266）**：把 MoE 路由（gate GEMM、专家打分、bias、top-k 选择）融合为单 kernel；此前是一 GEMM 加独立 top-k kernel，多一次启动与一次内存往返；中等 batch 下 kernel 加速 1.18–1.31×。

**mHC multistream overlap（PR #57603）**：V4.1 中 mHC 系数平移一个 sublayer，下一接缝的系数 GEMM 只读已存在的残差流；小 batch 下在 side CUDA stream 上并行计算下一 mHC block 系数，与注意力和 FFN 并行；TP4 低延迟场景延迟降低约 4%。

**Sparse MQA logits（PR #56254）**：V4.1 后续 indexer 层从固定 16K 候选位置中选 top-k；此前实现算全上下文打分再 mask 非候选块；DeepGEMM 稀疏 kernel 只给候选打分，成本不再随上下文增长。GB300 上每层 8K token 快 1.2×、512K 快 14–23×；4×GB300 端到端解码提升 3–6%，prefill 在 512K 快 1.43×、1M 快 2×。

**MegaAttn with NVFP4 compressed KV（PR #56935）**：FlashMLA 的 MegaAttn kernel 单次启动完成 query RoPE、稀疏注意力、输出 inverse RoPE、FP8 cast，直接写入输出投影读取的 buffer；还读新的 NVFP4 压缩 KV 格式，比此前 FP8 KV cache 小 45%；激进融合消除操作间 HBM 写，kernel 效率提升 1.45×。

**Low-latency fused WO-A kernel（PR #58634）**：Blackwell 小 decode batch 下，把 inverse RoPE、FP8 量化、WO-A batch GEMM、MXFP8 重量化融合为单 CuTe-DSL kernel，pre-WO-B 链从三 kernel 变一；中间激活留在片上，数据搬运与计算流水线；融合 WO-A 路径加速最高约 2.1×，低并发下 token 间延迟降低约 6–7%。

**Engram**：V4.1 的 Engram 层从两张大 FP8 表中按哈希 token n-gram 查行；每步只读几行，表放置与查找延迟比计算更重要。异步预取 CPU offload 的 Engram 查找，与解码计算重叠（PR #56512）；Engram 头用统一 TP/DP 方案分片，同置 DP 副本共享同一 host 表，避免冗余拷贝与 DP 通信（PR #57651）；大 host 表支持透明大页 THP，prefill 查找 kernel 最高快 10×（PR #56926），并优化大页不足场景（PR #59327）。

## 3.4 Agentic 性能结果

用 SemiAnalysis AgentX 基准（代表 agentic 服务负载）评估。低延迟结果比 day-0 提升 1.9×，高吞吐提升 5.3×。

![4.png](/assets/images/vllm-dsv41-f/4.png)

*图 5｜SemiAnalysis AgentX 上 vLLM 从模型 day-0 发布到 10 月 2 日的吞吐提升，低并发约 1.9×、150 TPS 约束下约 5.3×（来源：vLLM Blog 2026-10-07）。*

低延迟服务用 TP4 + FlashInfer attention；小 batch 解码主要受内存带宽限制，四 GPU 分片权重合适。试过 MegaAttn 但其优势在高吞吐场景更明显，TP4 下收益小，FlashInfer 反而更快。

高吞吐切换到 DEP2（DP attention + 专家跨 GPU 分片）。V4.1 用跨头共享 KV 潜变量，TP 会跨 GPU 复制 KV cache；DP 避免复制——每 GPU 只存自己服务请求的 KV，会话亲和性保持跨轮次前缀缓存局部性。MegaAttn 用 NVFP4 进一步压缩每请求 KV footprint，比 FP8 近减半，提高每 GPU 并发。

V4.1 极省显存，基准全程不需要 KV cache offload；预期 P/D 分离下高并发时 offload 才开始起作用。

TTFT–吞吐权衡：约 100K 吞吐下 TTFT 降近 70%，来自三项优化叠加（SWA bounded replay 让模型上半部只处理最后 128 token、prefill 计算约减半；CUDA graphs 让小裁剪 replay 快；kernel 改进加速模型计算）。

![5.png](/assets/images/vllm-dsv41-f/5.png)

*图 6｜优化后的 TTFT–吞吐权衡曲线：约 100K 吞吐下 TTFT 下降近 70%（来源：vLLM Blog 2026-10-07）。*

# 4 规模扩展：GB300 NVL72 上的 P/D 分离与 Wide-EP

在一台 NVIDIA GB300 NVL72 机柜上，vLLM 以 P/D 分离 + Wide-EP 在 SemiAnalysis AgentX 上服务 DeepSeek-V4.1-Flash，P90 196 tokens/s/user 下每 GPU 954K tokens/s，比首篇博客单节点结果高 7.9×，按 DeepSeek 非高峰价 $38.96/GPU-hour。专用解码路径单用户达 826 tokens/s。

![6.png](/assets/images/vllm-dsv41-f/6.png)

*图 7｜vLLM 在 GB300 NVL72 上以 P/D 分离 + Wide-EP 服务 DeepSeek-V4.1-Flash（来源：vLLM Blog 2026-10-23）。*

![7.gif](/assets/images/vllm-dsv41-f/7.gif)

*图 8｜SemiAnalysis AgentX 上 GB300 NVL72 的吞吐：P/D 分离 + Wide-EP 比单节点结果再提 7.9×，吞吐计入缓存输入、未缓存输入与输出 token。交互图可在「全部 token」与「仅输出 token」两种口径间切换（来源：vLLM Blog 2026-10-23 交互图）。*

六条经验贯穿本章：通用引擎可以匹敌专用引擎；优化前先理解模型；prefill 用小 DEP 实例最好；Wide-EP 解码随 EPLB 良好扩展；NVL72 规模下 CPU 开销变得关键；专用解码路径解锁低延迟。

## 4.1 与 DeepInfer 对比

DeepInfer 是 DeepSeek 为 V4.1-Flash 发布的自家推理引擎（离线引擎，公布 prefill 与 decode 曲线），是最相关参照。

Decode：DeepSeek decode 配置（131K 上下文、nextn=3）下，GB200 上 vLLM 在 batch 8–256 吞吐与 DeepInfer 公开结果相差 6% 以内。

![8.png](/assets/images/vllm-dsv41-f/8.png)

*图 9｜131K 上下文、nextn=3 下每 GPU 解码输出吞吐随 batch 变化：GB200 上 vLLM 与 DeepInfer 公开结果在 batch 8–256 内相差 6% 以内（来源：vLLM Blog 2026-10-23）。*

Prefill：DeepInfer 公开曲线用 EP4DP4、32 个冗余专家、140-token bounded replay（硬件未注明，数值从图表读取）；我们的运行用 GB300 上 DEP2、无冗余专家、128-token replay、自有 prompt。配置不同，不把两曲线差距读作引擎对引擎的加速；图示 vLLM DEP2 prefill 贴合 DeepSeek 自家引擎在其公布范围的表现。

![9.png](/assets/images/vllm-dsv41-f/9.png)

*图 10｜Prefill 吞吐随新 token 数变化：GB300 上 vLLM DEP2 与 DeepInfer 公开曲线在其公布范围内基本贴合（来源：vLLM Blog 2026-10-23）。*

两引擎接近因为同源：DeepInfer 最初基于 vLLM 构建，vLLM 持续集成 DeepSeek 库内核（MegaAttn、MegaMoE、Mega-mHC）并围绕它们优化栈。DeepInfer 针对单模型离线模式；同一 vLLM 构建还能在线以 P/D 分离 + Wide-EP 服务整台 NVL72 机柜。

## 4.2 先测模型：量化模型的高效架构

优化工作的第一步是弄清战场。先量化模型的高效架构设计：

- 全局 KV 仅 890 字节/token（跨层共享 + FP4 压缩）。
- 轻量注意力：layer 2/8/14 用 2× 压缩做全上下文索引；bounded replay 下 layer 20 为所有 token 写 KV 但只在最后 128 个上跑索引与注意力，21–39 层只处理这些 token。
- 长上下文下解码仍受 MoE 限制：DEP4、128K 上下文、每 rank 64 请求，MoE 占目标步 62%，注意力与 indexer 合计仅 13%。

DEP32、每 rank 16 请求、每请求 6 token（一 token 加五个 DSpark draft token）、相同上下文长度、GB300 上目标模型前向时间见表 3。

表 3｜DEP32 目标模型前向时间随上下文长度变化（GB300，每 rank 16 请求 × 6 token）

| 上下文长度 | 前向时间 (ms) | 相对 128K |
|---|---|---|
| 64K | 8.86 | −0.8% |
| 128K | 8.93 | — |
| 256K | 9.03 | +1.1% |
| 512K | 9.25 | +3.6% |
| 855K | 9.53 | +6.7% |

128K→855K（6.7× 上下文）只增加 0.6 ms（+6.7%）。这些特征塑造优化策略：

- **prefill 应跑小 DEP**：B300/GB300 上 DEP2 实例即可容纳权重与多并发会话 KV，显著简化 DP/EP 负载均衡。
- **KV 容量很少限制 batch**：KV 舒适放入 HBM，可把每操作推向计算或带宽极限，扫测一致低噪、无抢占无 KV 压力。
- **Wide-EP 对解码有效**：MegaMoE 解码受权重读取限制，Wide-EP 直接削减主导 MoE 成本。
- **解码 DP 负载均衡可简化为按请求数 least-load**：步时对上下文长度不敏感。
- **合成负载对解码仍有代表性**。

测量方法：vllm bench forward（PR #61339）经真实 execute_model 路径测精确 prefill/decode batch 的模型前向时间（跨 DP/EP rank，只测 GPU 时间）；DecodeBenchConnector 测引擎级端到端解码性能；两者差值暴露意外开销。

Prefill DP 不平衡用 mirror vs lag 重放隔离（mirror：所有 rank 同时收请求；lag：rank r 晚 r×5 s 收同样请求，rank 不同步但总工作量相同；两者差即 DP 不平衡成本）。Decode EP 不平衡用真实 vs 均匀路由对比（每 MoE 层定义平衡性 = 平均 rank 负载/最大 rank 负载，按步与 EPLB 窗口；均匀路由参考在 DEP32、72 请求/GPU 下目标 top-6 路由约 0.96、draft top-3 约 0.94 的平衡性）。

## 4.3 Prefill：DEP2 最优

AgentX prefill-only 并发 256 下，DEP4 只有 DEP2 每 GPU 吞吐的 83%（53.3K vs 64.4K tokens/s）。mirror/lag 重放（前缀缓存关）指向 DP 不平衡：rank 不同步时 DEP4 损失 13.6% 吞吐。DEP2 成为简单默认。

表 4｜Prefill 吞吐每实例（tokens/s）：mirror（均衡）/ lag（不平衡）/ 损失

| 配置 | mirror（均衡） | lag（不平衡） | 损失 |
|---|---|---|---|
| DEP2 | 138.7K | 130.5K | 5.9% |
| DEP4 | 267.6K | 231.1K | 13.6% |

## 4.4 Trace 背后三项优化

首篇已覆盖 broad prefill 优化，更干净的 trace 帮我们识别随上下文增长的长尾瓶颈。两片 GB300 上，8K token prefill 无先前上下文 87.9 ms、带 512K 缓存上下文 189.4 ms。

**Extend SWA bounded replay to layer 20（PR #59894）**：此前 layer 20 仍对所有新 token 做索引计算；现在为所有新 token 写 KV，但其余计算只在 128-token replay batch 上。32K 新 token prefill 吞吐 +19.9%（4K +10.1% 到 64K +23.1%）。

**共享 Engram host 表用 2 MB 页（PR #62359）**：Engram 从跨 DP rank 共享的 host 表随机读；此前 /dev/shm 映射用 64 KB GPU 页导致频繁 GPU TLB miss；改用 host-NUMA cuMem 分配启用 2 MB GPU 页，32K 新 token 再 +2.8%。

**prefill indexer 用 DeepSelect top-k（PR #62240）**：prefill indexer 现在用 DeepSelect 给候选块排序，与解码路径一致；收益随排序 key 数增长，32K 新 token 再 +15.6%、64K +15.2%。

三项合计：在 128K 缓存前缀之上，4K–64K 新 token 的 new-token prefill 吞吐提升 35.6–43.9%；32K 合计 +42.5%；64K 从 71.2K 提升到 102.5K tokens/s/GPU（+43.9%）。

![10.gif](/assets/images/vllm-dsv41-f/10.gif)

*图 11｜DEP2 上 128K 缓存命中后的每 GPU 新 token prefill 吞吐：依次叠加 layer 20 replay、Engram 2 MB 页与 DeepSelect top-k。交互图逐步展示三项优化的贡献（来源：vLLM Blog 2026-10-23 交互图）。*

## 4.5 Decode：Wide-EP 扩展与 EPLB

Wide-EP + EPLB 是既有实践（DeepSeek 推理系统总览、vLLM large-scale serving 帖）。新发现：DEP4→DEP32、每 GPU 64 请求、128K 上下文（EPLB 开），目标 MegaMoE 时间从 13.4 降到 6.0 ms（每 rank 专家更少），其余工作稳定在约 10 ms，每 GPU 吞吐增益随 DEP 宽度增加但边际递减；DEP32 时 draft 的通信开销开始抵消更宽并行的收益。

![11.png](/assets/images/vllm-dsv41-f/11.png)

*图 12｜DEP4→DEP32 的每 rank 解码步时分解：只有 MoE 层随并行宽度收窄，模型其余部分基本不变（来源：vLLM Blog 2026-10-23）。*

EPLB：每 3,000 步重排专家，基于前 1,000 步负载。目标平衡性从 0.35 提到 0.94、draft 从 0.21 提到 0.89，分别恢复均匀路由差距的约 97% 与 93%。

![12.gif](/assets/images/vllm-dsv41-f/12.gif)

*图 13｜宽 EP 下的 EPLB：目标模型平衡性、步时分解与吞吐三视图。交互图可在「平衡性」「步时分解」「吞吐」间切换，对比 EPLB 关闭、仅目标模型开启、目标与 draft 均开启三种配置（来源：vLLM Blog 2026-10-23 交互图）。*

两处改动使其可行：

- **#62009** 引入基于 NVLink 的 symm_mem 后端，1 秒内无停解码重排全部 DEP32，把 EPLB 的副本映射与负载记录融合进 MegaMoE kernel（每步省约 0.2 ms），并从解码循环移除 host 同步。
- **#61395** 支持异构目标/draft 模型的 EPLB（DSpark draft 128 个路由专家 top-3，目标 384 个 top-6，EPLB 分别跟踪两模型的专家放置与负载并重排两者）。

## 4.6 大规模快速解码中的 CPU 开销

Wide-EP 解码每层同步所有 rank，一个慢 rank 阻塞整个实例。小规模下 async scheduling 很好地隐藏 CPU 开销，但 rank 更多时更难：GPU 步更短留给 CPU 的余量更少，且更易有 rank 掉队。

实测：未优化 DEP32 比 DEP16 慢（17.57 vs 13.84 ms/步），尽管其 GPU 执行快 1.1 ms。四项 CPU 修复按效果排序见表 5。

表 5｜CPU 开销四项修复（按效果排序，各行配置不同）

| 修复 | PR | 效果 |
|---|---|---|
| KV read 在解码 worker 线程上同步 posted → NIXL push with UCX scatter-gather；packed KV rows 作一个 NIXL region 发送 | #61121 | 141K → 440K tokens/s/GPU；P90 约 40 → 159 tokens/s/user（GB300、8P1D、并发 3,072） |
| Gloo all-reduce 延迟随 rank 数线性增长 → 递归倍增 CPU all-reduce（基于 #60267） | #61767 | DP 同步 10.8 → 1.5 ms/步；步 16.10 → 13.15 ms（DEP32 解码） |
| 准入突发：一步最多准入 140 请求 → opt-in 每步最多 4 个新 KV 加载 | #61725 | 460K → 516K tokens/s/GPU；P90 109 → 153 tokens/s/user（GB300、7P1D、并发 4,800，另两项 CPU 修复） |
| 准入工作随 prompt 长度增长 → prompt 作一个 int32 buffer；跳过 sliding-window block tables 的 null blocks；chunked prompt copy kernel | #59908、#62702、#61724、#62698 | 855K prompt 的 CPU 准入 38.8 → 6.0 ms（引擎微基准） |

## 4.7 低延迟专用解码路径

扩展 V4.1-Flash 低延迟 kernel 支持（PR #61868、#61869，延续 2026-10-16 Kimi K3 megakernel 帖）。真实 AgentX 会话上，专用解码路径在四片 B300 GPU 上单用户达 826 P90 tokens/s，比标准解码路径（575）高 44%。

![13.png](/assets/images/vllm-dsv41-f/13.png)

*图 14｜四片 B300 GPU、TP4、并发 1/8/16 下，切换至专用解码路径前后的 AgentX 交互性对比（来源：vLLM Blog 2026-10-23）。*

# 5 平台迁移：Vera Rubin NVL72 上的 Rubin 化优化

在一台 NVIDIA Vera Rubin NVL72 机柜上，vLLM 服务 DeepSeek-V4.1-Flash，每 GPU 1.7M tokens/s、每用户 387 tokens/s，是 GB300 NVL72 的 58×；峰值吞吐 2.52M，单用户 1,810 tokens/s。收益来自利用 Rubin 新特性：针对其分离内存与 FP4 tensor core 调优的 kernel、低延迟专用解码 kernel、经 NVLink 共享的机架级 KV cache 与 Engram 表。

![14.png](/assets/images/vllm-dsv41-f/14.png)

*图 15｜vLLM 在 Vera Rubin NVL72 上服务 DeepSeek-V4.1-Flash（来源：vLLM Blog 2026-11-12）。*

![15.gif](/assets/images/vllm-dsv41-f/15.gif)

*图 16｜Vera Rubin NVL72 与 GB300 NVL72 的 AgentX 吞吐对比。交互图可在「每 GPU」与「每兆瓦（全功率）」两种口径间切换（来源：vLLM Blog 2026-11-12 交互图）。*

这是系列第三篇：首篇覆盖 day-0 bring-up 与 kernel 融合；第二篇把模型扩到 GB300 NVL72 机柜（P/D 分离 + Wide-EP）；本篇把同一栈迁到 Vera Rubin NVL72。

## 5.1 从 DeepSeek-V4.1-Flash 看 Rubin

Rubin 打开新的优化空间。三个关键特性塑造工作：

**每 GPU 两个内存域**：SM 读自己域远快于交错内存，更慢的是另一域。对 bandwidth-bound 数据（MoE 权重、LM 头、MegaMoE combine buffer、mHC 残差流）至关重要。

**SM107 增加更宽的 block-scaled MMA 指令**：新 K64 混合精度（FP8×FP4）MMA 每条指令做两倍工作，用于 MegaMoE 与低延迟路由 GEMM：MegaMoE 在每 rank 8K+ token 吞吐多 8–11%，低 batch 路由 GEMM 快 12%。indexer 中新 K128 FP4 MMA 配六 token query tile，使解码 MQA-logits kernel 快 15–22%。

**72 GPU 共享一个 NVLink 域**：TP8 可跨两个计算 tray 几乎不增加 all-reduce 成本；prefill 实例可高效读彼此 HBM，大表不必复制到每个实例。

## 5.2 DEP Prefill Kernel 组（约每步少 28%）

保留 GB300 三种引擎形态：DEP2 prefill、Wide-EP 解码 DEP16/DEP32、最低延迟 TP 解码路径；保留 DeepSeek kernel 集 MegaMoE/MegaAttn/Mega-mHC/MegaGate/DeepSelect 并为 SM107 重做大部分。

32K token/rank 的 prefill 步由专家 GEMM 主导，其余大部分是把残差与注意力工作集流过 HBM。本轮围绕 GEMM 的 kernel 与 Rubin 双内存域展开（图 17）。

![16.gif](/assets/images/vllm-dsv41-f/16.gif)

*图 17｜prefill 三项 kernel 改动：Mega-mHC 的 die-local 残差、MegaAttn 的流水线、MegaGate 的竞争者过滤，以及三者叠加后的 32K-token DEP2 prefill 步。交互图逐步展示各改动（来源：vLLM Blog 2026-11-12 交互图）。*

**MegaMoE：按最忙 rank 定 tile**。vLLM eager prefill 不 pad DP batch，86% 的真实 DEP2 prefill 步里空闲 rank 按自己微小 token 数定 MegaMoE tile，而其专家服务忙 rank 的 token。tile 现在取本地与 DP 平均 token 数的较大者；40 步重放下 MegaMoE 时间降 55%，空闲 rank 旁单请求 TTFT 从 8K 到 32K 降 13–39%。

**Mega-mHC：残差流进 die-local 内存**。prefill 规模下 Mega-mHC 受 HBM 限制，每 token 流过约 100 KB 四路由残差。残差现在放在跨两个内存域条带的池中，Mega-mHC 每域一个任务计数器，各 SM 先排干自己域再帮另一域。大 grid 曾受指令缓存限制，现在循环单份 Post body 而非四份。Mega-mHC 从 354 降到 317 µs/调用（32K token）；5K+ token 的 DEP2 步快 0.6–1.3%。

**Query 上投影用 SM107 K64 block-scaled MMA**：MegaAttn 的 [tokens×1,280]×[1,280×32,768] query GEMM 从 cuDNN SM100 kernel 换到 FlashInfer CuTe DSL GEMM（SM107 K64 MMA）：4K–32K 行快 13–18%，16K–32K 的 DEP2 步减 1.1–1.7%。

**MegaAttn：保持 tensor core 喂饱**。16K–32K token/rank 下稀疏注意力受 issue 与 load 延迟限制。空闲 warp 现在发 SVs 使 QK 不再排在后面；KV producer 在等 slot 前加载下一块 top-k 索引；cluster-launch-control warp 把下一 job 的索引行预取进 L2；下一 job 的 query 在当前 job 最后一个 QK 前加载。每个 TMEM lane group 现在完全算自己的 keys，softmax 不再经共享内存交换部分和。kernel 在 16K–32K token 快 15%、4K 快 23%，DEP2 步快 0.9–2.1%。

**Mega-mHC：带票任务环**。长 prompt 下固定任务步长让 RMSNorm worker 落后 Post 太多，其对 Post 输出的重读 miss L2。大 grid 现在从原子票号计数器取任务（32K −18%）。Norm 任务也提前发出所有 load，下一任务系数早到，两个 Post warpgroup 共享一份代码以省指令缓存：4K–32K 每调用再快 13–22%。

**MegaGate：每 token 读一次，只给竞争者打分**。长 prompt 下，一对 CTA 从一个共享内存 stage（M=256 与 M=128 UMMAs）算一个 token 块的全部 384 专家，而非每 128 专家组重读 token。路由器只对还能进 top 6 的专家算精确 sqrt-softplus：第六大 score 的界与函数斜率给每个专家一个阈值，约 7/384 通过。kernel 从 4K token 起快 3–13%（32K 时 77 → 68 µs）。

三者合计把 32K-token DEP2 prefill 步缩短 28%。

## 5.3 DEP Decode Kernel 组（约每步少 25%）

解码受 MoE 限制（与 GB300 相同）。对比已有 die-local 权重、Wide-EP dispatch 改动与 MQA logits 改动的首个 Rubin 构建，这些优化把 DEP32 解码步的目标前向（每 rank 20 请求×6 token、DSpark k=5，在单 4-GPU 节点上仿真）缩短约 25%（图 18）。

![17.gif](/assets/images/vllm-dsv41-f/17.gif)

*图 18｜Wide-EP 解码四项改动：die-local 专家权重、每 token 一次 NVLink 往返的 dispatch、等数据的 combine、SM107 cluster 上的 split-K 投影。交互图逐步展示各改动（来源：vLLM Blog 2026-11-12 交互图）。*

**Die-local MegaMoE 权重**：解码 MoE 受权重读取限制，SM 流自己内存域远快于交错内存。vLLM 按输出列跨域切专家权重，MegaMoE 只给各域 SM 本地 tile。DEP2 解码前向在 batch 32 快 10.1%、168 快 5.5%。

**Wide-EP dispatch：每 token 一次 NVLink 往返**。DEP8 解码下 NVLink 仅达峰值 39%。每个拉取的 token 现在在任何本地 store 前发出全部远程 load，付一次往返而非两三次；warp 用一次 fence 与一次选出的 release 发布 pull，专家计数以 non-returning red atomics 出去，第一 SM 的 392 次远程更新不再串行化。MegaMoE 在 DEP8 快 17%（192 → 160 µs）。

**MegaMoE：等数据的 combine 而非 barrier**。combine buffer 每次启动以无输出能取的 sentinel 填满，CTA 一完成自己的 GEMM 任务即合并，只重读仍持 sentinel 的 16 字节组再恢复它；跨 rank 尾部 barrier 在一次启动末发出、在下次启动初等待。本地专家少时，所有第一 GEMM 任务在任何第二 GEMM 任务前被认领，保持权重流。decode 规模下 MegaMoE 快 3.5–10.8%。

**SM107 cluster 上的 split-K GEMM**：每 rank 几十行时，注意力输入输出投影启动的 CTA 太少无法全带宽流权重。split-K GEMM 把 K 铺到 SM107 cluster 并经分布式共享内存归约部分和，或经寄存器过 L2（CTA 对等切片超 28 KB）。GEMM 快 10–38%，解码前向在 ≤16 请求/rank 快 3.1%、17–24 快 1.9%。

**MQA logits：六 token tile 与 SM107 K=128 MMA**。DSpark 验证每请求送 5–6 个 query 行给 indexer。kernel 现在把它们打包成两个 warpgroup 上的一个 192 宽 tile（而非三个上的两个 4-token tile），每 128 维 head 作一条 SM107 K=128 MMA 而非两条 K=64，以立即偏移存储免去每 split 64 位地址运算：5–6 token/请求快 15–22%。

**Split Mega-mHC：关键路径上只放下一层需要的部分**。下一层需要 Mega-mHC 的 Post、路由坍缩与 RMSNorm，不需要它的 mixes。小 kernel 只做这三件，mixes 在 side stream 于下一边界汇入。它以合并 16 字节块搬运每路由、每 CTA 最多三 token，636 token 恰好一波铺满 212 SM。解码前向在 20–30 请求/rank 快 2.0–4.8%；合并重写使 kernel 再快 30–58%（18–192 token）。

**MegaAttn decode：更深流水线**。解码注意力每 CTA 一或两 token，是 index 加载、KV 收集与解包、逐块 QK/softmax/SV 的延迟链。现在三块 index 加载与四批 gather 在飞，每个 SM 一个 job 时空闲 query warpgroup 解包 KV，kernel 在自身依赖等待后立即触发依赖者，与输出投影 prologue 重叠。kernel 在 6–424 行快 7–10%。

## 5.4 最低延迟 TP 专用解码路径

最低延迟跑专用解码路径。从 GB300 帖移植、为 Rubin 大改，铺到两个 tray 上 TP8。真实 AgentX 会话、并发 1、固定 DSpark 接受 3.51 token/步，从 1,117 提到 1,844 tokens/s/user（P50）。除首个专家 GEMM 外，一步是接近延迟地板的小 kernel 链。

![18.gif](/assets/images/vllm-dsv41-f/18.gif)

*图 19｜TP8 专用解码路径单步：引擎铺在两个计算 tray 上，逐层 kernel 链及其边界融合。交互图逐步展示各 kernel 与融合边界（来源：vLLM Blog 2026-11-12 交互图）。*

**TP8 跨两 tray 走 NVL72**：每 rank 持每个专家 288 列切片与 8 个注意力头。跨 tray all-reduce 只比 tray 内多 0.3 µs，TP8 几乎白拿地把每 GPU 权重读取减半。路由 GEMM 与稀疏 MLA 的原生 TP8 形状使一步快 35%。

**SM107 上的 packed-FP4 weight stages**：首个专家 GEMM 受每 SM 在飞权重字节限制。UMMA 描述符只寻址 256 KB 共享内存，SM100 一字节 FP4 布局放 7 stage；SM107 K64 MMA 读 packed FP4，同样空间放 11 stage（图 20），每步省 57 µs。

![19.png](/assets/images/vllm-dsv41-f/19.png)

*图 20｜SM100 与 SM107 的 packed-FP4 weight stage 对比：UMMA 描述符寻址 256 KB 共享内存，SM100 一字节 FP4 布局放 7 stage，SM107 K64 MMA 读 packed FP4 放 11 stage（来源：vLLM Blog 2026-11-12）。*

**Die-local LM 头**：LM 头读跨两内存域切开的权重副本；每 SM 只流自己一半，接近域本地天花板。

**all-reduce 与 mHC 一次过**：两个 all-reduce 从各自 GEMM epilogue 直接以 NVLink 组播 store 发布进 Lamport mailbox；接收 kernel 求和 rank、应用 mHC Post、坍缩四路由、算 RMSNorm；在 MoE 边界还先跑路由 GEMM 再等 grid（约 −30 µs/步）。下一层 mHC pre-norm 在 side stream 上 64 路切分（5.8 → 3.7 µs），路由 GEMM 给 Rubin 212 个 SM 中 16 个腾出（−4 到 −10 µs）。

**稀疏 MLA**：TP8 下每 rank 跑 8 头稀疏 MLA kernel。上一 kernel 运行时，除本步新行外收集每行 KV，每个 PV 块一完成 MMA 即把部分和发给 owner（−16 到 −21 µs）。Query RoPE 与 KV-cache 插入融合进注意力周围 kernel，注意力也提前启动 prologue（再 −36 µs）。

**路由 GEMM 内的共享专家**：共享专家此前是 80% 层的 MoE 子层尾。低于 16 行时现在跑在路由 GEMM 内，每步省 220 µs。

**提前启动下一 kernel**：all-reduce finalizer 在 grid 等待后立即启动依赖者（−16 µs），indexer 的 MQA logits 在 grid 同步前加载 KV（−24 µs）。

**Engram all-gather 在层 stream 上**：TP8 下 NCCL all-gather 给 Engram 关键路径加 22 µs。融合 entry kernel 与层自身 stream 上的 Lamport all-gather 每步省约 40 µs。

## 5.5 Dynamo Workload-Aware Routing 与机架级共享内存池

Rubin 算得快，机架维持远高于 GB300 的并发，所有 agentic 会话的活跃前缀超出任何 per-rank 缓存。GB300 上我们把前缀放 per-rank CPU 层并把会话钉在 rank 上；Rubin 并发下该层太小，钉住让部分 rank 空闲而其他排队。机架级内存池化由此提上日程：KV 在 DRAM 与空闲 HBM、经 RDMA 加载；Engram 表在 HBM、经 NVL72 NVLink 读。极高并发下前缀命中率仍保持 96.5–97%，接近理论命中率。会话不与 rank 绑定后，仅 workload-aware routing 即可保持 rank 平衡。

**Mooncake pool**：一台 Mooncake store 覆盖每 prefill 与 decode tray 的 DRAM，替代 per-rank CPU 层，任何 rank 可经 RDMA 加载任何前缀，移动的请求代价是一次 KV 加载而非重算。优化 prefill 调度器等池方式：查找在进程外异步进行，已在本地 HBM 命中的请求跳过查找但仍刷新租约，KV 查找一返回即开始加载而非等到下一步。因待查 lookup 欠填的 prefill 步从步时的 6–14% 降到 0.5% 以下，等 KV 加载的从 13.5% 降到 1%。

![20.png](/assets/images/vllm-dsv41-f/20.png)

*图 21｜每个 prefill rank 经机架 DRAM 与空闲 HBM 的 Mooncake 池（RDMA）加载 KV，并经 NVLink 从 peer HBM 读 Engram 表，使 Dynamo 路由可把请求送到负载最轻的 rank（来源：vLLM Blog 2026-11-12）。*

**HBM pool**：V4.1-Flash 小、每 token KV 小，服务请求只用 prefill 与 decode GPU HBM 的一部分。Mooncake 持前缀后其余闲置。每个 prefill rank 现在只留够一个最大长度请求的 KV，把其余 KV 预算给 Mooncake 作 HBM segment（自动定容），把池从 DRAM 延到每 prefill GPU 的空闲 HBM；这些 segment 走同一 RDMA 路径读。HBM pool 仍实验性。

**Engram pool**：两种角色现在都把 Engram 的两张 94.4 GiB 哈希 n-gram 表放 HBM。解码早已跨 DP rank 切分（vllm#54371），但每个 DEP2 prefill 实例此前在 host 内存各存一份（每 tray 约 378 GiB）。NVL72 上 prefill 引擎组成一个 peer group 把表切开（18 GPU 各 10.5 GiB），其余经 NVL72 NVLink 从 peer HBM 读而非 RDMA（vllm#66552，图 22）。查找比 host 内存更快，省出的 host 内存多容纳约 1,500 个会话的活跃前缀。

![21.png](/assets/images/vllm-dsv41-f/21.png)

*图 22｜Engram 表在 NVL72 上的 HBM 分片：两张 94.4 GiB 哈希 n-gram 表由 prefill 引擎 peer group 切开，18 GPU 各持 10.5 GiB，其余经 NVL72 NVLink 从 peer HBM 读（来源：vLLM Blog 2026-11-12）。*

**Workload-aware routing**：前缀全在共享池后，会话不再需要留在一个 rank 上，消除会话亲和造成的 DP 不平衡。Dynamo 把每个请求放到（worker, DP rank）中 uncached work 最少者，纯配置改动。三个 DEP2 实例、并发 4,800：池加路由多服务 68% 请求，TTFT P50 从 29.8 s 降到 4.2 s，命中率从 91.8% 提到 96.1%。12×DEP2 仿真中，另一 rank 排队时 rank 空闲时间从 10.3% 降到 1.3%，TTFT P90 从 0.98 s 降到 0.38 s。

![22.png](/assets/images/vllm-dsv41-f/22.png)

*图 23｜三个 DEP2 实例、并发 4,800 下，共享 Mooncake KV 池配合 workload-aware 路由的请求数、TTFT P50 与命中率对比（来源：vLLM Blog 2026-11-12）。*

# 6 经验总结与后续方向

三篇博客按时间递进覆盖 day-0、机柜级扩展与新一代平台迁移，以下提炼六条经验。

**通用引擎可以匹敌专用引擎**。vLLM 在 batch 8–256 内与 DeepInfer 解码吞吐相差 6% 以内，prefill 贴合 DeepInfer 公开曲线。两引擎接近因为同源——DeepInfer 最初基于 vLLM 构建，vLLM 持续集成 DeepSeek 库内核并围绕它们优化栈。通用引擎的优势在于同一构建能在线以 P/D 分离 + Wide-EP 服务整台 NVL72 机柜，而专用引擎针对单模型离线模式。

**优化前先理解模型**。量化模型的高效架构设计——全局 KV 仅 890 字节/token、轻量注意力、长上下文下解码受 MoE 限制——直接塑造优化策略：prefill 用小 DEP、KV 容量不限制 batch、Wide-EP 削减主导 MoE 成本、解码 DP 负载均衡简化为按请求数 least-load。

**Prefill 用小 DEP 实例最好**。DEP2 每 GPU 吞吐是 DEP4 的 1.2 倍（64.4K vs 53.3K tokens/s），mirror/lag 重放证明 DEP4 的 DP 不平衡损失 13.6% 吞吐。DEP2 成为简单默认。

**Wide-EP 解码随 EPLB 良好扩展**。DEP4→DEP32 目标 MegaMoE 时间从 13.4 降到 6.0 ms，EPLB 把目标平衡性从 0.35 提到 0.94、draft 从 0.21 提到 0.89，分别恢复均匀路由差距的约 97% 与 93%。symm_mem 后端使 1 秒内无停解码重排全部 DEP32，异构 EPLB 支持目标与 draft 模型分别跟踪。

**NVL72 规模下 CPU 开销变得关键**。未优化 DEP32 比 DEP16 慢（17.57 vs 13.84 ms/步），尽管 GPU 执行快 1.1 ms。四项 CPU 修复——NIXL push with UCX scatter-gather、递归倍增 CPU all-reduce、准入突发限制、chunked prompt copy——把 DEP32 步从 16.10 ms 降到 13.15 ms，每 GPU 吞吐从 141K 提到 516K tokens/s。

**专用解码路径解锁低延迟**。GB300 上四片 B300 GPU 单用户达 826 P90 tokens/s，比标准路径高 44%；Vera Rubin 上 TP8 跨两 tray 从 1,117 提到 1,844 tokens/s/user（P50），单用户峰值 1,810 tokens/s。

后续方向上，Vera Rubin 的 HBM pool 仍实验性，需要进一步验证生产可用性。机架级内存池化——Mooncake KV 池从 DRAM 延到空闲 HBM、Engram 表跨 GPU HBM 分片——在极高并发下保持 96.5–97% 前缀命中率，后续可探索更大规模并发下的池化策略与调度器协同。Rubin 的分离内存与 SM107 更宽 MMA 指令为 kernel 优化打开新空间，后续可探索更多 die-local 数据布局与 packed-FP4 权重 stage 的应用。

# 参考文献

1. vLLM Team. DeepSeek-V4.1-Flash on vLLM: 5x Agentic Throughput Since Day 0. vLLM Blog, 2026-10-07. https://vllm.ai/blog/2026-10-07-deepseek-v41-flash
2. vLLM Team. Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer and Scales to GB300 NVL72. vLLM Blog, 2026-10-23. https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep
3. vLLM Team. DeepSeek-V4.1-Flash on Vera Rubin NVL72: 58x Throughput vs. GB300 NVL72 at 387 tokens/s. vLLM Blog, 2026-11-12. https://vllm.ai/blog/2026-11-12-deepseek-v41-flash-vera-rubin
4. DeepSeek-AI. DeepSeek-V4.1-Flash 技术报告. 2026. https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
5. DeepSeek-AI. DeepInfer: DeepSeek 自家推理引擎. 2026. https://github.com/deepseek-ai/DeepInfer
6. SemiAnalysis. AgentX: Agentic Serving Benchmark. 2026. https://semianalysis.com
