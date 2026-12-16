# vLLM 在 Atlas 950 上部署 DeepSeek V4.1 Flash

> **长风破浪会有时，直挂云帆济沧海。** 
> 
> ——李白《行路难·其一》

# 1 概述

vLLM-Ascend 在 Atlas 950 上部署了 DeepSeek V4.1 Flash，评估了不同部署方案的性能，也分析了 Wide EP 的收益。本文译自 vLLM 的技术文章并重新组织。

本文后续章节安排如下：第 2 章介绍 Atlas 950 的机柜规格与 UnifiedBus 拓扑，第 3 章给出 DeepSeek V4.1 Flash 的 CED 结构与语言骨干规格，第 4 章说明 DEP64 配置、部署侧关键设定与 Wide EP 扩展收益，第 5 章覆盖框架层优化与 MegaMoE W4A4 优化，第 6 章汇报 DEP64 六档 batch 的解码性能（含 DeepInfer 对比）。文末附参考文献。

# 2 Atlas 950

Atlas 950 SuperPoD 是华为面向大规模推理的整机柜系统，由 Ascend 950DT NPU、Kunpeng 950 主机处理器与 UnifiedBus 互联构成。单机柜配置 64 个 Ascend 950DT NPU 与 16 个主机 CPU，本文测量均在该配置上完成。公布的机柜规格见表 1。

表 1｜Atlas 950 SuperPoD 64-NPU 机柜规格

| 项目 | 规格 |
|---|---|
| Ascend 950DT NPU | 64 个/机柜 |
| 主机 CPU | 16 个（Kunpeng 950） |
| HBM 容量 | 每 NPU 96 GB（机柜合计 64 × 96 GB） |
| 峰值 HBM 带宽 | 每 NPU 4.0 TB/s |
| 理论峰值 FP16 / BF16 算力 | 31.1 PFLOPS/机柜 |
| 理论峰值 MXFP8 / HiF8 算力 | 58.8 PFLOPS/机柜 |
| 理论峰值 MXFP4 算力 | 114.1 PFLOPS/机柜 |

华为以机柜口径公布算力峰值，FP16/BF16 的 31.1 PFLOPS 折算到单 NPU 约为 486 TFLOPS。

第三代达芬奇 AI Core 把 Cube 核（矩阵乘法）与 Vector 核（激活、缩放、量化等操作）配对，通过直接数据交换与片上共享存储，减少两类核心之间中间结果的搬运。Cube 核原生支持 MXFP8 与 MXFP4。本文的 MegaMoE 路径里，Cube 核承担两个专家矩阵乘法，Vector 核执行融合的 SwiGLU、路由权重与重量化 epilogue，打包的 MXFP4 数据直接喂给第二个矩阵乘法。

每个 Ascend 950DT NPU 通过 I/O die 暴露 15 条 112 GB/s 链路用于高速 NPU 间互联，单 NPU 双向 UnifiedBus 带宽最高 1.68 TB/s。机柜内部，每刀片上的 8 个 NPU 由直连全互联链路连接，任意 NPU 可直达 7 个同刀片邻居；8 个刀片之间通过 Clos 交换互连（图 1）。

![0.png](/assets/images/vllm-dsv41/0.png)

*图 1｜Atlas 950 SuperPoD 机柜架构与 UnifiedBus 拓扑：刀片内 8 个 NPU 全互联，刀片间 Clos 交换。*

# 3 DeepSeek V4.1 Flash

DeepSeek V4.1 Flash 是 DeepSeek 开源的原生多模态 MoE 模型，采用 Causal-Encoder-Decoder（CED）非对称结构。20 层因果编码器处理输入提示，绝大多数 prompt token 不进解码器；解码器只为生成 token 维护全局 KV。整体架构见图 2。

![1.png](/assets/images/vllm-dsv41/1.png)

*图 2｜DeepSeek V4.1 Flash 整体架构（CED 非对称结构，40 层 = 20 层编码器 + 20 层解码器；引自 DeepSeek 官方发布材料）。*

语言骨干规格见表 2。

表 2｜DeepSeek V4.1 Flash 语言骨干架构规格

| 项目 | 规格 |
|---|---|
| 骨干参数量 | 552B（含 embed/head） |
| Engram 条件记忆参数 | 196.6B（第 1、14 层两张 n-gram 查找表） |
| DSpark drafter 参数 | 约 14.2B（3 个 block，每 block 128 个路由专家） |
| 视觉编码器参数 | 约 0.5B |
| 激活参数（prefill / decode） | 约 8B / 约 16B |
| Transformer 层数 | 40 层 = 20 层因果编码器（layer 0–19）+ 20 层解码器（layer 20–39） |
| 隐藏层维度 | 5,120 |
| 注意力头数 | 64 个 Q 头 / 1 个 KV 头（MQA 共享 KV 潜变量） |
| head_dim / RoPE | 512（末 64 维做 RoPE） |
| MLA 低秩投影 | q_lora_rank 1,280；o_lora_rank 1,024；o_groups 8 |
| 滑动窗口（SWA） | 128 |
| 全局 KV 层 | 仅 layer 2/8/14/20，其余层经 CSA2 的 Reindex/Reuse 复用 |
| 全局 KV 每 token | 890 字节（FP4 存储） |
| 词表大小 | 129,280 |
| 上下文长度 | 65,536 原生训练长度，YaRN（factor 16）外推至 1,048,576（1M） |
| 最大输出长度 | 384K tokens |
| MoE 路由专家 | 384 个，每 token 激活 6 个 |
| 共享专家 | 1 个 |
| 专家中间维度 | moe_intermediate_size 2,304 |
| 路由机制 | sqrtsoftplus 打分、noaux_tc 路由、routed_scaling_factor 1.5 |

# 4 部署方案

## 4.1 DEP64 配置

解码基准使用 vLLM-Ascend，在机柜内 64 个 NPU（8 个刀片 × 每刀片 8 个 NPU，分布于 8 个节点）上以 DEP64 运行。DEP64 指 DP64 + EP64 + TP1；DEP8 至 DEP32 依此类推（DPx + EPx + TP1）。

工作负载取 128K/1K：逻辑输入长度 131,072 tokens（Mock K，模拟键值缓存），每请求输出 1,024 tokens。Batch 每 NPU 8 / 16 / 32 / 64 / 128 / 256 共六档，全部在稳态下评估（64 个 rank 均运行在目标 batch 大小、无排队请求）。输出吞吐按每 NPU 生成 token/s 计（即 tok/s/NPU，下同），每用户速度由每 NPU 吞吐除以每 NPU batch 大小推得。所有配置统一使用强制均衡路由、每 NPU 一个冗余目标专家与 DSpark 投机解码。

部署侧的关键设定：

- **MoE 结构**：384 个路由专家，每个 rank 持有一个专家副本。
- **专家放置**：配合强制均衡路由与每 NPU 一个冗余目标专家，384 个专家在 64 个 rank 上均摊为每 NPU 6 个目标专家加 1 个冗余专家，即 7 个物理专家/NPU。
- **DSpark 投机解码**：drafter 含 3 个 transformer block（每 block 128 个路由专家、激活 3 个），block size 5（一次产出 5 个 draft 位置），Markov 头建模 draft 间依赖，confidence 头预测接受率；vLLM 基准中以 3 个 draft token、合成接受长度 3.25 运行。
- **量化路径**：路由专家走 W4A4，MegaMHC 将归一化激活量化为打包的 MXFP4（E2M1）激活与 scale；共享专家在源 rank 本地运行，使用 MXFP8 激活与独立 scale，保留 A8W8 共享专家路径。

## 4.2 Wide EP 扩展分析

更宽的 EP（专家并行，配置定义见 4.1 节）会同时改变专家放置与通信模式。DEP64 下每 rank 托管 7 个物理专家，路由激活分发到持有被选专家的 rank，专家矩阵乘法结束后由 Combine 将输出送回原始 rank。机柜内 fabric 为这类流量同时提供直连与交换路径。DEP64 的实测数字，是 Dispatch/Combine 通信开销与每 rank 专家数减少带来的计算节省相互抵消后的结果。

在 128K 输入、每 NPU 32 个并发请求的 Wide EP 基准上，vLLM-Ascend 的输出吞吐从 DEP8 的 3,409.63 tok/s/NPU 提升至 DEP64 的 6,604.65 tok/s/NPU（+93.7%），平均解码步时从 30.13 ms 降至 15.80 ms。各配置实测见表 3（“总并发请求”为机柜口径，每 NPU 均为 32），步时的分阶段分解见图 3。

表 3｜Wide EP 扩展实测（128K 输入，每 NPU 32 并发请求）

| 解码配置 | 总并发请求 | 每 NPU 目标专家数（含 1 个冗余） | Engram 放置 | 输出 tok/s/NPU | 平均步时 (ms) | 目标 MegaMoE (ms/步) |
|---|---|---|---|---|---|---|
| DEP8 | 256 | 49 | CPU offload | 3,409.63 | 30.13 | 18.16 |
| DEP16 | 512 | 25 | HBM | 4,738.41 | 21.46 | 10.45 |
| DEP32 | 1,024 | 13 | HBM | 5,988.60 | 17.32 | 6.69 |
| DEP64 | 2,048 | 7 | HBM | 6,604.65 | 15.80 | 5.06 |

![2.png](/assets/images/vllm-dsv41/2.png)

*图 3｜平均解码步时按阶段分解（每 NPU 32 并发请求、128K 输入）：目标 MegaMoE 时间随 EP 扩展大幅缩短，柱顶标注每 NPU 输出吞吐；

每 NPU 一个冗余专家的条件下，每 NPU 目标专家数从 DEP8 的 49、DEP16 的 25、DEP32 的 13 一路降到 DEP64 的 7，目标 MegaMoE 时间随之从 18.16 ms/步降到 5.06 ms/步。

DEP8 的 Engram 走 CPU offload，DEP16 至 DEP64 的 Engram 驻留 HBM。在 HBM 配置之间，DEP64 的每 NPU 吞吐比 DEP16 高 39.4%，平均步时缩短 5.66 ms，其中 MegaMoE 时间下降 5.39 ms，占步时总缩减的约 95%。目标模型其余部分稳定在每步约 8 ms（DEP16 为 8.17 ms，DEP64 为 8.22 ms），剩下约 2.5–2.8 ms 是调度、KV cache 访问等非目标模型开销 [推算：21.46 − (10.45 + 8.17) 与 15.80 − (5.06 + 8.22)]。

从 DEP32 到 DEP64，总并发在每 NPU batch 不变的前提下翻倍（1,024 → 2,048 请求），每 NPU 输出吞吐上升 10.29%，平均步时从 17.32 ms 降到 15.80 ms，增幅小于 DEP16 到 DEP32 的 26.4%。到 DEP64 时，目标 MegaMoE 占 5.06 ms，目标模型其余部分占 8.22 ms，合计 13.28 ms，约占整步 15.80 ms 的 84%，留给 MoE 进一步优化的空间已经不大。

相同输入规模下，DEP64 的 MegaMoE W4A4 kernel 相对 W4A8 基线在 batch 128 时加速 1.065×，batch 1,024 时加速 1.276×（详见 5.2.5 节）。

# 5 算子优化

## 5.1 框架层优化

### 5.1.1 降低注意力元数据开销

元数据按 batch 一次性算好请求边界与逻辑窗口位置，在各 KV cache group 间共享。对兼容的 cache group，用两个批级 kernel（slot mapping 与 sliding-window indices）替代一串小 kernel 启动；不同图形状重放之间，复用预分配 buffer 的视图。这些优化减少了 host 端停顿：8 请求/DP rank 时中位解码步延迟降低 20%，高吞吐服务下每步节省超过 400 µs。

indexer 元数据准备放在 decode graph 内的独立 stream 上，batch 输入就绪即启动，与主 stream 上较早的模型层并行；graph 在前向传播后期 indexer 需要结果时同步两条 stream（图 4）。

![3.png](/assets/images/vllm-dsv41/3.png)

*图 4｜兼容的 KV cache group 共享元数据并使用两个批级 kernel；indexer 元数据准备与较早的模型层并行，indexer 消费结果前由 graph 建立依赖。*

### 5.1.2 绑定 CPU 线程以支撑宽 EP 解码

步时缩短后，host 要在更短的窗口内准备并提交下一批；宽 EP 下某 rank 提交过晚，其余 rank 会在下一次专家交换处空等。做法是把每个 rank 的 EngineCore 与 worker 绑到其 NPU 所在 NUMA 节点的专用 CPU pool：同 pool 内限制 CPU 迁移，降低 kernel 提交抖动；同一服务器上每个 rank 独占 pool，减少 rank 间 CPU 争用。

rank 内部再把调度与 kernel 启动和运行时维护分开：典型小 batch 配置下，EngineCore 与 worker 共享 5 个逻辑 CPU（请求调度、batch 准备、kernel 启动），worker 的 ACL、release 与 runtime recycle 线程则各自运行在该 pool 之外的专用逻辑 CPU 上（图 5）。

![4.png](/assets/images/vllm-dsv41/4.png)

*图 5｜每个 rank 独占一个 CPU pool；展开视图展示小 batch 布局——EngineCore 与 worker 共享 5 个逻辑 CPU，3 个专用逻辑 CPU 用于运行时维护。*

### 5.1.3 注意力输出投影的细粒度 TP

纯 DP 解码会在每个 rank 上复制注意力输出投影。vLLM-Ascend 可在 DP rank 子组内分片该投影，同时每个 rank 仍拥有自己请求的所有权。对两阶段 DSA（DeepSeek 稀疏注意力）投影，`wo_a` 沿注意力输出组切分，`wo_b` 沿匹配的输入通道切分，从而减少每 NPU 存储与读取的投影权重。

All-to-All 把每个激活组发送到持有其权重分片的 rank；每个 rank 对子组内来自所有 rank 的 token 应用本地 `wo_a`/`wo_b` 分片；Reduce-Scatter 归约各部分和，把每个 token 的完整投影送回其原始 rank。DSA 路径使用按 decode graph 定容的固定容量交换 buffer（图 6）。

![5.png](/assets/images/vllm-dsv41/5.png)

*图 6｜DSA 输出投影的细粒度 TP：各 rank 投影其负责的注意力输出组，再经 All-to-All 与 Reduce-Scatter 收回自己 token 的完整投影。*

### 5.1.4 LM 头的细粒度 TP

LM 头把最终隐藏状态映射为词表 logits。vLLM-Ascend 可沿词表维度在 DP 子组内分片 LM 头权重，每个 rank 只存储与读取自己的词表分片。runner 把隐藏状态行填充到固定容量并在组内 All-Gather；本地 GEMM 将汇聚后的行与一个词表分片打分；All-to-All 把 logit 分片送回各请求的 owner，由其重组完整词表 logits 并采样。

分片由 `finegrained_tp_config.lmhead_tensor_parallel_size` 配置。LM 头 TP 支持 eager 与 graph 执行，覆盖独立 MoE serving 与 disaggregated decode，也可与标准 TP 组合，此时最终的 TP All-Gather 为每个 owner 的行补全词表（图 7）。

![6.png](/assets/images/vllm-dsv41/6.png)

*图 7｜LM 头的细粒度 TP：隐藏状态 All-Gather、词表分片 GEMM、logits 回传（本例标准 TP 为 1，各 rank 对自己的请求收回完整词表 logits）。*

## 5.2 MegaMoE W4A4 优化

Wide EP 扫描里，MegaMoE 一直是主要优化对象：即便在 DEP64，32 请求/NPU 下它仍占去 5.06 ms（平均步时 15.80 ms）。优化沿路由路径展开，涉及 MegaMHC 到 Dispatch 的交接、两次专家矩阵乘法之间的激活处理，以及专家输出回传 token owner 等环节。

### 5.2.1 MegaMHC 到路由专家的直接交接

MegaMHC 把归一化激活量化为两个输出。对路由专家，它把打包的 MXFP4（E2M1）激活与 scale 直接写入 MegaMoE 通信 buffer；Dispatch 从源 rank 拉取该表示，gate/up 分组矩阵乘法（GMM1）在 Cube 核（AIC）上以 FP4 × FP4 运行，使用打包的 W4 权重及其 scale。共享专家在源 rank 本地运行，使用 MXFP8 激活与独立 scale，保留 A8W8 路径。

### 5.2.2 GMM1 与 GMM2 之间的融合

路由 epilogue 在 Vector 核（AIV）上执行 SwiGLU、乘以路由权重，并把结果重量化回 MXFP4；down 投影（GMM2）直接消费打包的 FP4 值与 E8M0 scale，使两次路由矩阵乘法都使用 FP4 × FP4。Combine 把路由输出送回 token 的原始 rank，与本地共享专家输出相加（图 8）。

![7.png](/assets/images/vllm-dsv41/7.png)

*图 8｜MegaMoE 路由与共享专家融合数据通路：MegaMHC 为路由分支写 MXFP4、为本地共享分支写 MXFP8；路由 epilogue 在 Combine 回传前为 GMM2 打包输入。*

### 5.2.3 URMA 远程写回

MegaMoE Combine 借助 URMA（Unified Remote Memory Access）做远程写回。专家 rank 从全局内存读取每个已完成的 GMM2 输出 tile，直接写入 token owner 的接收 buffer，绕过发送方的 Unified Buffer staging 拷贝。每个 tile 就绪即提交，写入可与后续 tile 的计算重叠；算子负责完成检查与 buffer 复用。

### 5.2.4 Data-as-Flag 完成检测

接收 rank 用保留的 BF16 sentinel 初始化每个接收 slot，到达的 URMA payload 覆写该值。Vector 核遍历 payload 时同步检查就绪状态，累加就绪的专家输出；某 token 的全部被选专家返回后即提交其路由结果，再加本地共享专家输出。快速路径用双缓冲接收 slot 跟踪最多 16 个候选 token，使等待路由的 token 可以让位给其他已完成 token（图 9）。

![8.png](/assets/images/vllm-dsv41/8.png)

*图 9｜MegaMoE Combine 流程：完成的专家 tile 经 URMA 直接写入 token owner 的目标 slot，BF16 sentinel 被覆写即表示到达，Data-as-Flag 随 token 就绪逐 token 归约专家输出。*

### 5.2.5 相同输入规模下的 DEP64 kernel 测量

DEP64 kernel 基准以 W4A8 路径为基线，在相同的每 rank batch 大小下对比 W4A4 路径，MegaMoE 加速比从 batch 128 的 1.065× 提升至 batch 1,024 的 1.276×（图 10）。

![9.png](/assets/images/vllm-dsv41/9.png)

*图 10｜MegaMoE W4A4 kernel 相对 W4A8 基线的加速比（虚线为基线 1.000×）：加速比随每 rank batch 增大而上升，batch 128 时 1.065×，batch 1,024 时 1.276×。*

# 6 性能

在 Atlas 950 SuperPoD 的 DEP64 配置下，128K/1K 工作负载的实测解码工作点见图 11 与表 4（每行对应每 NPU 的一个 batch 大小）。

![10.png](/assets/images/vllm-dsv41/10.png)

*图 11｜DEP64 解码工作点（128K/1K，W4A4 路径）：vLLM-Ascend 实测点与 DeepInfer 官方参考点对比，横轴为每 NPU 输出吞吐，纵轴为每用户速度，各点标注 batch 大小。*

表 4｜DEP64 解码性能（128K/1K，W4A4 路径）

| 每 NPU batch | vLLM-Ascend W4A4 tok/s/user | vLLM-Ascend W4A4 输出 tok/s/NPU | DeepInfer tok/s/user | DeepInfer 输出 tok/s/NPU |
|---|---|---|---|---|
| 8 | 319.88 | 2,559.02 | 332 | 2,660 |
| 16 | 276.31 | 4,420.92 | 295 | 4,730 |
| 32 | 206.40 | 6,604.65 | 213 | 6,810 |
| 64 | 132.96 | 8,509.57 | 131 | 8,390 |
| 128 | 77.84 | 9,964.15 | 71 | 9,130 |
| 256 | 43.21 | 11,062.70 | 38 | 9,940 |

DeepInfer 的数值是从官方 decode 图表读取的近似坐标，精度有限。在大 batch（64/128/256）下，vLLM-Ascend 的每用户速度与每 NPU 吞吐都高于 DeepInfer 参考值；小 batch（8/16/32）下两者接近，DeepInfer 略高。

# 参考文献

1. Ascend Team on vLLM. Serving DeepSeek-V4.1-Flash on Atlas 950 SuperPoD with vLLM Ascend. vLLM Blog, 2026-12-14. https://vllm.ai/blog/2026-12-14-atlas-950-superpod-deepseek-v41-flash
2. DeepSeek-AI. DeepSeek-V4.1-Flash 技术报告. 2026. https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
3. DeepSeek-AI. DeepSeek-V4.1-Flash 模型卡与 config.json. 2026. https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
4. DeepSeek-AI. DeepInfer decode Pareto chart (Ascend). https://github.com/deepseek-ai/DeepInfer/blob/main/doc/images/decode_pareto_ascend.png
