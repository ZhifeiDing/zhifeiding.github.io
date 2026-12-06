
> 删繁就简三秋树，领异标新二月花。
>
> —— 清 · 郑板桥《赠君谋父子》

# 1. 概述

DeepSeek 针对华为昇腾 950 在算子与推理系统上做了大量优化。本文依据其开源的算子库与推理系统，分析这些优化的实现方法，并讨论它们向非 NVIDIA 芯片迁移时的可复用部分。

DeepSeek 的优化策略有一条清晰的主线：先在 TileLang 这一高级 DSL 上沉淀芯片无关的算子逻辑，再针对 NVIDIA 与昇腾各自的硬件特性做后端落地。其开源组件在两套平台上一一对应，构成可迁移、可复用的软件栈：

| 组件 | 职责 | NVIDIA 平台 | 昇腾平台 |
|------|------|-------------|----------|
| TileLang | 高级算子 DSL 编译器 | CUDA / SM90 / SM100 | Ascend C 后端 |
| DeepGEMM | 矩阵乘计算库 | DeepGEMM（H800 1550 TFLOPS） | DeepGEMM-Ascend（达 99.8% 硬件极限） |
| DeepEP | 专家并行通信库 | NVLink + RDMA | DeepEP-Ascend（HCOMM/UBMEM/URMA） |
| TileKernels | 常规向量/访存算子 | CUDA 后端 | Ascend 后端（自动路由） |
| FlashMLA | 稀疏注意力算子 | SM100/SM103 | Ascend 950 |
| DeepSelect | TopK 选择算子 | CUDA | Ascend |
| DeepInfer | 生产级推理框架（框架层） | SM100 GPU | Ascend 950 NPU |

前六个组件提供底层能力，DeepInfer 则把它们组织成一套生产级推理框架，支撑 DeepSeek V4.1 在昇腾上的大规模线上服务。在昇腾 950DT-PC16 UBL128 机型上，平均 98K tokens 输入长度下，P50 首字时延 277 ms、单流输出速度 138 tokens/s，每卡每小时收入 118 元。

贯穿全文的主线是"算法结构与硬件后端的解耦"：同一份 tile 级算子逻辑，编译到 CUDA 是 NVIDIA kernel，编译到 Ascend C 是昇腾 kernel，而非为昇腾另写一套代码。下面逐组件分析两端的实现与差异。

---

# 2. TileLang

TileLang 是整套算子优化体系的编译底座，其余组件大多构建在它之上。本章先介绍其论文的编程模型，再分析 NVIDIA 与昇腾上的代码实现。

## 2.1 论文核心思想与编程模型

TileLang 出自北京大学与微软研究院 2025 年的论文《TileLang: A Composable Tiled Programming Model for AI Systems》（arXiv:2504.17577）。论文从现代 AI kernel 的共同数据流模式出发：把数据分块（tile）从 DRAM 搬进 SRAM，在片上完成计算，再写回 DRAM。模式本身清晰，难的是高性能实现，因为性能取决于四个相互纠缠的调度维度（scheduling space）：

1. **线程绑定（Thread Binding）**：块 / warp / 线程之间如何分配数据与计算，决定负载均衡与数据局部性；
2. **内存布局（Memory Layout）**：数据在物理内存中的排布，决定访存是否合并、是否触发 bank conflict；
3. **指令张量化（Intrinsic Tensorization）**：Tensor Core / Matrix Core / 异步拷贝等专用指令的使用；
4. **软件流水（Pipeline）**：多级流水隐藏访存延迟的调度。

TileLang 的做法是把这四个调度维度从数据流（dataflow）中解耦，封装为一组注解（annotation）与原语（primitive）：用户只描述 kernel 的数据流，线程绑定、布局推理、张量化、流水等调度交给编译器完成，即"用户写数据流，编译器做调度"。

编程模型上有两个关键设计。其一，**tile 是一等公民**（first-class object）：tile 代表被某个并行单元（thread block / warp / 核）拥有和操作的数据块，语言围绕 tile 的声明、搬运与计算展开。其二，**内存分配原语是显式的**：TileLang 不把内存层级交给编译器黑盒处理，而是让用户用分配原语把 tile 放到指定的硬件存储：

| 原语 | 语义 | NVIDIA 上对应 | 昇腾上对应 |
|------|------|---------------|-----------|
| `T.alloc_shared` | 片上共享存储 | shared memory | UB（统一缓冲） |
| `T.alloc_fragment` | 寄存器片段（累加器） | register file | 向量核寄存器片段 |
| `T.alloc_l1` / `T.alloc_l0c` | 昇腾专用层级 | — | L1 缓冲 / L0C（立方体核累加输出） |

图 2-1 展示了这一"多级内存 + tile 编程"模型（左为 global / shared / register 三级 tiling，右为对应的 TileLang 代码）：

![0.png](/assets/images/ds/0.png)

*图 2-1　TileLang 多级 tiling 的 GEMM 示意：（a）数据在 global / shared / register 三级存储间的分块与搬运；（b）对应的 TileLang 程序结构，其中 `T.alloc_shared` / `T.alloc_fragment` 声明存储层级，`T.Pipelined` 注解开启软件流水。图片来源：TileLang 论文 Fig. 3。*

编译流程上，TileLang 提供三个由浅入深的编程接口，可在同一 kernel 内混用：Beginner（硬件无关）、Developer（硬件感知 + Tile Library）、Expert（硬件感知 + Thread Primitives）。程序按 `Tile Program → Tile Library → Thread Primitives → IRModule → 目标代码生成（CUDA/HIP/Ascend C/LLVM…）→ 硬件可执行文件` 的流水线逐级 lowering。

图 2-2 是这条流水线的五阶段视图（Parser → IR Builder → Optimization → Codegen，最终生成 LLVM IR / CUDA / HIP 等后端代码）：

![1.png](/assets/images/ds/1.png)

*图 2-2　TileLang 编译流水线：TileLang 程序先经 Python AST 解析为 Parser，再由 IR Builder 生成 TileLang AST，经优化后进入 Codegen，最终产出 LLVM IR / CUDA / HIP 等多种后端代码。编号 ①–⑤ 对应五个阶段。图片来源：TileLang 论文 Fig. 2。*

图 2-3 用同一个 GEMM 示例展示 lowering 的三个阶段：高层程序、中间 IR、生成的 CUDA 代码：

![2.png](/assets/images/ds/2.png)

*图 2-3　同一个 GEMM 示例的逐级 lowering：（a）高层 TileLang 程序（tile 声明、线程绑定、`T.Pipelined` 流水）；（b）中间 Tensor IR；（c）生成的 CUDA 代码（含 TMA 拷贝与 `wgmma` 调用）。三者对照呈现了"用户写数据流、编译器做调度"的落地过程。图片来源：TileLang 论文 Fig. 1。*

由此，同一份 tile 级数据流描述可以 lowering 到不同的硬件后端，这也是 TileLang 作为 DeepSeek 双平台编译底座的原因。

## 2.2 NVIDIA 后端

NVIDIA 侧使用 `tilelang.language` 标准方言，目标为 CUDA/SM90/SM100。以仓库 `examples/gemm` 中的 GEMM 为例：

```python
import tilelang
import tilelang.language as T

def matmul(M, N, K, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        # 线程网格：覆盖 M×N 的 block 划分
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)   # → shared memory
            B_shared = T.alloc_shared((block_K, block_N), dtype)   # → shared memory
            C_local  = T.alloc_fragment((block_M, block_N), accum_dtype)  # → register file

            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):   # 3 级软件流水
                T.copy(A[by * block_M, k * block_K], A_shared)  # global → shared
                T.copy(B[k * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)             # → tensor core (wgmma)

            T.copy(C_local, C[by * block_M, bx * block_N])      # register → global
    return main
```

其中三点对应论文的调度解耦：

- `T.alloc_shared` 映射到 shared memory，`T.alloc_fragment` 映射到 register file，两级片上存储由用户显式掌控；
- `T.Pipelined(..., num_stages=3)` 自动生成 3 级软件流水，`T.copy` 在 Hopper 上可落到 TMA（Tensor Memory Accelerator）异步搬运；
- `T.gemm` 在 SM90 上映射到 `wgmma.mma_async`，在 SM100 上映射到 `tcgen05` tensor core 指令。

TileLang 还暴露了布局与缓存注解，供需要进一步调优的场景使用（节选自 `examples/gemm` 的 advanced/MMA 示例）：

```python
# 自定义 shared memory 的 swizzle 布局，避免 bank conflict
T.annotate_layout({
    A_shared: make_swizzle_layout(A_shared),
    B_shared: make_swizzle_layout(B_shared),
})
# 提升 L2 Cache 局部性（rasterization/panel）
T.use_swizzle(panel_size=10)
```

NVIDIA 后端因此把 layout、swizzle、L2 局部性这类调度决策都交给编译器注解处理，用户代码只保留数据流。

## 2.3 昇腾后端

昇腾侧的关键变化只有一个 import：`import tilelang.ascend.language as T`，切换到 Ascend 专用方言，其余 tile 语义保持一致。下面节选仓库 `examples/ascend/example_gemm.py` 的 GEMM kernel：

```python
import tilelang.ascend.language as T

def gemm(M_DIM=8192, K_DIM=8192, N_DIM=8192, dtype="bfloat16", out_dtype="float32"):
    NUM_BLOCKS = 32
    TILE_M = TILE_N = 256
    TILE_K = 128
    @T.prim_func
    def main(X: T.Tensor((M_DIM, K_DIM), dtype),
             W: T.Tensor((N_DIM, K_DIM), dtype),
             C: T.Tensor((M_DIM, N_DIM), out_dtype)):
        with T.Kernel(NUM_BLOCKS) as bx:               # 固定 32 个 AI 核
            res  = T.alloc_l0c((TILE_M, TILE_N), "float32")   # L0C：立方体核累加输出
            x_l1 = T.alloc_l1((TILE_M, TILE_K), dtype)        # L1 片上缓冲
            w_l1 = T.alloc_l1((TILE_N, TILE_K), dtype)
            temp = T.alloc_shared((TILE_M // 2, TILE_N), out_dtype)  # UB 统一缓冲

            for tile_idx in T.Persistent([OUT_TILES], NUM_BLOCKS, bx):  # 持久化调度
                m_tile, n_tile = aswt_swizzle(tile_idx)     # fractal 布局的 swizzle 映射
                for kt in T.Pipelined(K_TILES, num_stages=2):
                    T.copy(X[m_tile*TILE_M : (m_tile+1)*TILE_M, kt*TILE_K : (kt+1)*TILE_K], x_l1)
                    T.copy(W[n_tile*TILE_N : (n_tile+1)*TILE_N, kt*TILE_K : (kt+1)*TILE_K], w_l1)
                    T.gemm(x_l1, w_l1, res,
                           transpose_B=True,
                           clear_accum=kt == 0,
                           unit_flag_ctrl=T.Select(kt == K_TILES - 1, UF_3, UF_2))  # 尾块标记
                if MIXED:                                  # 混合核尾章：AIV + AIC 协作
                    T.dual_copy(res, temp, unit_flag_ctrl=UF_3)
                    T.dual_copy(temp, C[m_tile*TILE_M : (m_tile+1)*TILE_M, n_tile*TILE_N : (n_tile+1)*TILE_N])
                else:
                    T.copy(res, C[m_tile*TILE_M, n_tile*TILE_N], unit_flag_ctrl=UF_3)
    return main
```

与 NVIDIA 版相比，昇腾代码的 tile 语义（`T.copy` / `T.gemm` / `T.Pipelined`）一致，差异集中在硬件特有的原语上：

- 内存层级：`T.alloc_l1`（L1 缓冲）与 `T.alloc_l0c`（L0C，立方体核的累加输出缓冲）是昇腾特有的多级片上存储，`T.alloc_shared` 对应 UB（统一缓冲）。这是与 NVIDIA "global/shared/register" 三级结构最主要的差异；
- `T.Persistent` 持久化调度：固定 32 个 AI 核反复处理 tile，避免重复的核调度开销。昇腾核数量少而单核算力强，持久化是常规做法；
- `aswt_swizzle` 处理 fractal 布局：昇腾矩阵乘要求分形（fractal）数据布局，需要 swizzle 宏把逻辑 tile 映射到物理地址；
- `unit_flag_ctrl` 尾块标记：标记 K 维最后一个分块，触发累加的 flush 与尾章处理；
- `T.dual_copy` 混合核尾章：让 AIV（向量核）与 AIC（立方体核）协作完成结果搬出与 cast，使立方体核不必参与非矩阵计算。

对于向量类算子，昇腾侧还提供了 SIMT/SIMD 编程原语。下面节选 `examples/ascend/example_rmsnorm.py`，展示昇腾向量核上的归约与 SIMT 编程：

```python
import tilelang.ascend.language as T

with T.Kernel(N_CORES) as core_id:
    w_ub = T.alloc_shared((d,), dtype)            # 权重常驻 UB
    x_ub = T.alloc_shared(rows * d, "float32")
    for t in T.Pipelined(iterations, num_stages=2):
        T.copy(X[base : base + rows * d], x_ub)
        with T.SimtVF(threads=threads):            # SIMT 向量核函数（AIV）
            x_frag = T.alloc_fragment((rows, TILE), "float32")
            for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                x_frag[r, i] = T.if_then_else(i < d, x_ub[r * d + i], T.float32(0))
            # 归约：x^2 求和
            sum_sq = T.alloc_reducer((rows,), "float32", op="sum")
            T.reducer_init(sum_sq)
            for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                if i < d:
                    T.reducer_update(sum_sq[r], x_frag[r, i] * x_frag[r, i])
            sum_result = T.alloc_fragment((rows,), "float32")
            T.finalize_reducer(sum_sq, sum_result)
            for r in T.Parallel(rows):
                sum_result[r] = T.rsqrt(sum_result[r] / d + eps)
            # ... 乘权重、写回
```

这里 `T.SimtVF` 标识一段运行在昇腾向量核（AIV）上的 SIMT 代码块，`T.alloc_reducer` / `T.reducer_init` / `T.reducer_update` / `T.finalize_reducer` 是显式的归约原语。与 NVIDIA 端用 warp shuffle 做归约的底层机制不同，TileLang 把两者统一成了相同的 tile 级归约语义。

## 2.4 对比

| 维度 | NVIDIA | 昇腾 |
|------|--------|------|
| 方言 | `tilelang.language` | `tilelang.ascend.language` |
| tile 语义 | `T.copy` / `T.gemm` / `T.Pipelined` | 完全一致 |
| 内存层级原语 | `alloc_shared`(shared) / `alloc_fragment`(register) | `alloc_l1`(L1) / `alloc_l0c`(L0C) / `alloc_shared`(UB) |
| 矩阵核映射 | `wgmma` / `tcgen05` tensor core | MAD / 立方体核（AIC） |
| 向量编程 | warp-level 原语 | `T.SimtVF`（AIV） |
| 调度 | block 网格 + 软件流水 | `T.Persistent` 持久化 + fractal swizzle |
| 尾章 | CUDA epilogue | `T.dual_copy` 混合核（AIV+AIC） |
| 特有标记 | swizzle / L2 panel | `unit_flag_ctrl` 尾块标记 |

两端共享同一套上层数据流（`copy`→`gemm`→`pipelined`），差异收敛到内存层级原语的选择与调度注解两处。移植一个 TileLang kernel 因此主要是替换这两处而非重写算法，这是后续各组件双平台复用的前提。

---

# 3. DeepGEMM

DeepGEMM 是 GEMM 计算库，覆盖 LLM 训练与推理中占比最大的计算内核，包括 FP8/FP4/BF16 GEMM、MoE 融合的 MegaMoE、闪电索引器的 MQA 打分、HyperConnection 等。其目标是用轻量的代码做到与专家手调库持平的性能；所有 kernel 通过 DeepJIT 在运行时编译，安装时无需 CUDA 编译。

## 3.1 NVIDIA 后端

NVIDIA 版面向 SM90（Hopper）与 SM100（Blackwell）。Hopper 的 FP8 GEMM（节选自 `deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh`）建立在 warp specialization、TMA 与 wgmma 之上：

```cpp
// 线程被拆成两类：TMA 搬运线程 + 数学(wgmma)线程
__global__ __launch_bounds__(kNumTMAThreads + kNumMathThreads, 1)
void sm90_fp8_gemm_1d1d_impl(...) {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);

    if (warp_idx >= kNumMathThreads / 32) {
        // ── TMA warp-group：专职做异步搬运 ──
        cutlass::arch::warpgroup_reg_dealloc();   // 释放寄存器给搬运用
        while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
            // 空 barrier 等待消费者；TMA 异步加载 A/B 及其 scale
            empty_barriers[stage_idx]->wait(phase ^ 1);
            tma::copy(&tensor_map_sfa, &full_barrier, smem_sfa[stage_idx], ...);
            tma::copy(&tensor_map_sfb, &full_barrier, smem_sfb[stage_idx], ...);
            tma::copy(tensor_map_a_ptr, &full_barrier, smem_a[stage_idx], ...);
            tma::copy(tensor_map_b_ptr, &full_barrier, smem_b[stage_idx], ...);
            full_barrier.arrive_and_expect_tx(...);   // 用期望字节数做到达
        }
    } else {
        // ── math warp-group：专职做 wgmma ──
        cutlass::arch::warpgroup_reg_alloc();     // 拿回寄存器给累加器
        float accum[WGMMA::kNumAccum], final_accum[WGMMA::kNumAccum] = {0};
        while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
            full_barriers[stage_idx]->wait(phase);   // 等 TMA 数据就绪
            auto scale_a_0 = ptx::ld_shared(smem_sfa[stage_idx] + r_0);
            // 提交整段 wgmma 指令
            ptx::warpgroup_arrive();
            for (k = 0; k < BLOCK_K / WGMMA::K; ++k)
                WGMMA::wgmma(desc_a, desc_b, accum, k);
            ptx::warpgroup_commit_batch();
            ptx::warpgroup_wait<0>();
            empty_barrier_arrive(stage_idx);        // 通知搬运线程 buffer 已空
            // 用 scale 因子在寄存器里做 FP8 反量化提升
            final_accum[i*4+0] += scale_a_0 * scale_b_0 * accum[i*4+0];
            ...
        }
        // 写回 shared，再 TMA store 到 global
        cute::SM90_TMA_REDUCE_ADD_2D::copy(&tensor_map_cd, smem_d_0, ...);
    }
}
```

代码体现了四项优化：

1. warp specialization（线程专业化）：线程被拆成 TMA warp-group（专做搬运）与 math warp-group（专做 wgmma）两类，搬运线程 `warpgroup_reg_dealloc()` 释放寄存器、数学线程 `warpgroup_reg_alloc()` 多拿寄存器，使寄存器与硬件单元按职责分配；
2. TMA 异步搬运：`tma::copy` 基于 tensor map 描述符做 global↔shared 搬运，支持 TMA multicast（一次搬运服务多个 CTA）与 ClusterTransactionBarrier 集群事务屏障；
3. full/empty 双缓冲 barrier 流水：`full_barriers`（数据就绪）与 `empty_barriers`（buffer 已空）成对使用，构成生产者-消费者的多级软件流水（`kNumStages` 级）；
4. 寄存器内 FP8 反量化：scale 因子（`scale_a`/`scale_b`）在寄存器中对 wgmma 累加结果做提升，省去额外访存。

配合 `cudaGridDependencySynchronize()`（Programmatic Dependent Launch，PDL）消除 kernel 间的启动气泡，DeepGEMM 在 H800 上达到 1550 TFLOPS。

## 3.2 昇腾后端

DeepGEMM-Ascend 是 DeepGEMM 的昇腾移植，API 完全兼容。其 FP8 GEMM 内核（节选自 `deep_gemm/include/deep_gemm/fp8_gemm.hpp`）采用混合核、多级片上内存与 MAD 原语的组合：

```cpp
// 混合核：1 个 AIC(立方体核) + 2 个 AIV(向量核) 协同
template <Major kMajorA, ..., uint32_t BLOCK_M, ..., uint32_t kNumL1Stages, ...>
__global__ __mix__(1, kDirectStore ? 0 : 2) void fp8_gemm_impl(
    gm_ptr gm_a, gm_ptr gm_b,
    __gm__ int16_t* gmem_sfa, __gm__ int16_t* gmem_sfb,   // scale：int16 打包，MN-major
    gm_ptr gm_d, ...) {
    asc_init();
    // 昇腾多级片上内存：L1 + L0A/L0B/L0C
    constexpr l1_ptr  l1a(BLOCK_M, BLOCK_K, 0);                 // L1 缓冲
    constexpr l1_ptr  l1b(BLOCK_N, BLOCK_K, l1a.offset(kNumL1Stages));
    constexpr l0a_ptr l0a(MAD_M, MAD_K);                        // L0A：A 的矩阵核缓冲
    constexpr l0b_ptr l0b(MAD_N, MAD_K);                        // L0B：B 的矩阵核缓冲
    constexpr l0c_ptr l0c(MAD_M, MAD_N);                        // L0C：累加输出缓冲

    if ASCEND_IS_AIC {            // ── AIC 立方体核：搬运 + MAD ──
        while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
            // GM → L1（nd2nz：转成 NZ fractal 分形布局）
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, event);
            copy_gm_to_l1(l1a[l1a_stage_idx], a.index(0, k_idx), actual_m, actual_k, ...);
            copy_gm_to_l1(l1b[l1b_stage_idx], b.index(0, k_idx), actual_n, actual_k, ...);
            // L1 → L0，然后 MAD 矩阵乘加
            copy_l1_to_l0a(l0a_tile, l1a[l1a_stage_idx], ...);
            copy_l1_to_l0b(l0b_tile, l1b[l1b_stage_idx], ...);
            mad(l0c_tile, l0a_tile, l0b_tile, mad_m, mad_n, eff_mad_k,
                is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                is_first);          // unit_flag：标记 K 维尾块，控制 flush
            ...
            epilogue.aic_store(l0c_tile, epi_stage_idx, mad_m, mad_n);  // 交给 AIV 做尾章
        }
    } else {                       // ── AIV 向量核：尾章 epilogue ──
        epilogue.aiv_initialize();
        while (scheduler.get_next_block(m_block_idx, n_block_idx))
            epilogue.aiv_drain(d, m_idx, n_idx, actual_m, actual_n, ...); // bias/cast/写回
    }
}
```

对应的四类优化在昇腾上由不同机制实现：

1. 混合核 `__mix__(1, 2)` 替代 warp specialization：1 个 AIC 立方体核与 2 个 AIV 向量核协同，AIC 负责搬运与 MAD，AIV 负责尾章（bias 加法、输出 cast），立方体核不参与非矩阵计算；
2. 四级片上内存替代三级：GM（全局）→ L1 → L0A/L0B → L0C，`l1_ptr`/`l0a_ptr`/`l0b_ptr`/`l0c_ptr` 分别对应不同物理缓冲；`copy_gm_to_l1` 的 nd2nz 在搬运时完成 fractal 布局转换，屏蔽对齐与地址计算；
3. `asc_sync_wait/notify` 加管道（PIPE_MTE1/MTE2/M）同步：实现多级流水（`kNumL1Stages`/`kNumL0Stages`），对应 NVIDIA 的 full/empty barrier；
4. MAD 原语与 `unit_flag`：`mad(l0c, l0a, l0b, ...)` 是昇腾的矩阵乘加原语，`asc_unit_flag_mode::ENABLE_UPDATE/ENABLE_KEEP` 标记 K 维尾块以控制累加 flush，对应 wgmma 的 accumulate 控制。

另一个差异是 scale factor 格式：昇腾上每对 UE8M0 缩放因子沿 K 维打包成一个 `int16` 并按 MN-major 存储（`gmem_sfa` 为 `int16_t*`），而 NVIDIA 的 SM90 用 FP32、SM100 用 4 个 UE8M0 打包成 `int32`。

## 3.3 对比

Dense GEMM 实测性能（Ascend 950DT，CANN 9.20）：

| 类型 | M | N | K | 计算 TFLOPS | 硬件极限 TFLOPS | 利用率 |
|------|---|---|---|-------------|-----------------|--------|
| FP4×FP4 | 4096 | 7168 | 16384 | 1701 | 1730 | 98.3% |
| FP8×FP4 | 4096 | 7168 | 16384 | 861 | 865 | 99.5% |
| FP8×FP8 | 4096 | 7168 | 16384 | 861 | 865 | 99.5% |
| BF16×BF16 | 4096 | 7168 | 16384 | 431 | 432 | 99.8% |

两端的设计取舍对照如下：

| 维度 | NVIDIA（DeepGEMM） | 昇腾（DeepGEMM-Ascend） |
|------|--------------------|--------------------------|
| 线程/核分工 | warp specialization（TMA warp + math warp） | 混合核 `__mix__`（AIC + AIV） |
| 内存层级 | GMEM / SMEM / register（三级） | GM / L1 / L0A+L0B / L0C（四级） |
| 数据搬运 | TMA（tensor map + multicast） | `copy_gm_to_l1`（nd2nz fractal 转换） |
| 矩阵指令 | `wgmma`（tensor core） | `mad`（MAD 原语） |
| 流水同步 | full/empty barrier 双缓冲 | `asc_sync_wait/notify` + PIPE 管道 |
| 尾章 | CUDA epilogue | AIV 向量核 epilogue |
| scale 格式 | FP32（SM90）/ int32 打包 UE8M0（SM100） | int16 打包 UE8M0，MN-major |
| JIT | DeepJIT + NVCC | DeepJIT + Bisheng（昇腾编译器） |
| 性能 | H800 1550 TFLOPS | 99.8% 硬件极限 |

两端代码结构同构：都是"搬运—计算—尾章"的流水线，只是底层原语不同（TMA 对 nd2nz、warp specialization 对混合核、wgmma 对 mad、barrier 对 asc_sync）。昇腾的 fractal 布局与对齐约束是移植 GEMM 的主要障碍，DeepGEMM-Ascend 用 `l1_ptr`/`l0c_ptr`/`copy_gm_to_l1` 这层轻量抽象将其屏蔽，使上层 kernel 逻辑与 NVIDIA 版几乎一致。

---

# 4. DeepEP

DeepEP 是面向 MoE 专家并行（Expert Parallelism, EP）的通信库，负责 token 在专家之间的分发（dispatch）与合并（combine），其性能直接决定 MoE 训练与推理的通信开销。设计目标是低延迟与通信-计算重叠。下面比较两端的 dispatch 启动逻辑（均节选自 `csrc/kernels/ep/dispatch.hpp`）。

## 4.1 NVIDIA 后端

NVIDIA 版的 dispatch 启动逻辑围绕 SM 数量控制、双域（NVLink/RDMA）通信与 warp 分工展开：

```cpp
#include <nccl.h>          // NCCL 设备端通信
#include <nccl_device.h>

static void launch_dispatch(..., const int& num_sms, const int& num_channels_per_sm,
                            const int& num_smem_bytes,
                            const bool& is_scaleup_nvlink,   // scaleup 走 NVLink
                            const bool& cached_mode, const bool& do_cpu_sync, ...) {
    // 1. warp 分工：notify warp + dispatch/scaleout/forward warp
    const int num_notify_warps = cached_mode ? 0 : kNumNotifyWarps;   // 4 个 notify warp
    int num_dispatch_warps = 0, num_scaleout_warps = 0, num_forward_warps = 0;
    if (num_scaleout_ranks == 1) {
        // 单域：纯 NVLink（scaleup），用 shared memory 塞满 dispatch warp
        num_dispatch_warps = std::min((num_smem_bytes - num_notify_smem_bytes)
                                      / token_layout.get_num_bytes<true>(), 32 - num_notify_warps);
    } else {
        // 混合域（hybrid）：scaleout（RDMA）+ scaleup（NVLink）分开 warp
        num_scaleout_warps = num_channels_per_sm;
        num_forward_warps  = num_channels_per_sm;
    }
    // 2. JIT 编译（按模板参数实例化）
    const auto kernel = jit->compile("dispatch", ...);
    // 3. 启动：grid 大小 = num_sms（SM 数量控制），cluster 用于 TMA multicast
    const auto options = deep_jit::cuda::LaunchOptions {
        .grid_dim   = dim3(num_sms, 1, 1),
        .block_dim  = dim3(num_threads, 1, 1),
        .cluster_dim = dim3(2 - (num_sms % 2), 1, 1),   // TMA multicast 集群
        .cooperative = true,
    };
}
```

启动逻辑中有三项设计：

1. SM 数量控制（`num_sms`）：`grid_dim = num_sms` 精确控制参与通信的 SM 数，`get_theoretical_num_sms()` 用解析式估算最优值，无需 auto-tuning；NVLink-only 路径甚至可用 copy engine（`num_sms=0`），完全不占用 SM；
2. 双域通信与 warp 分工：`is_scaleup_nvlink` 区分节点内 NVLink（scaleup）与节点间 RDMA（scaleout），混合域下由独立的 `scaleout_warps`/`forward_warps` 分别处理两段通信，`num_notify_warps` 专职做专家计数通知；
3. `do_cpu_sync` 与 `cached_mode`：训练/预填充设 `do_cpu_sync=true` 获取精确尺寸，解码则用 GPU 端接收计数（`do_cpu_sync=false`）加 `cached_mode` 复用布局，避免 CPU 同步，这是低延迟解码的关键。

配合 `dispatch_copy_epilogue`（deferred epilogue，通信先返回、`.wait()` 时才做尾章），通信与专家 GEMM 得以细粒度重叠。

## 4.2 昇腾后端

DeepEP-Ascend 的 dispatch 启动逻辑在 API 语义上与 NVIDIA 对齐，但资源单位从"SM + shared memory"换成"向量核 + UB"：

```cpp
static void launch_dispatch(..., const int& num_ub_bytes, const int& num_vec_cores,
                            const int64_t& num_timeout_cycles, const bool& do_barrier, ...) {
    EP_HOST_ASSERT(16 <= num_vec_cores);       // 至少 16 个向量核
    EP_HOST_ASSERT(num_ub_bytes > 0);          // UB 统一缓冲
    // JIT 编译（DeepJIT，模板参数实例化 Ascend C kernel）
    const auto kernel = jit->compile("dispatch", std::format(R"(
        static void __instantiate_kernel() {{
            auto ptr = reinterpret_cast<void*>(&dispatch_impl<\{\}, \{\}, ...>);
        }})", num_ranks, num_experts, num_topk, ...));
    // 启动：num_blocks = num_vec_cores，num_ubuf_bytes = num_ub_bytes
    jit->launch(kernel,
        {.num_blocks = num_vec_cores, .num_ubuf_bytes = num_ub_bytes},
        x, sf, topk_idx, topk_weights, ...);
}
```

昇腾版的资源单位对应如下：

| 资源单位 | NVIDIA | 昇腾 |
|----------|--------|------|
| 计算单元 | `num_sms`（grid_dim） | `num_vec_cores`（num_blocks） |
| 片上存储 | `num_smem_bytes`（shared memory） | `num_ub_bytes`（UB 统一缓冲） |
| 通信栈 | NCCL + NVLink/RDMA | HCOMM + UBMEM + URMA |
| 混合域 | `scaleout_warps`/`forward_warps` | `do_barrier` + 混合 barrier |

底层通信方面，DeepEP-Ascend 的 Ascend C kernel 使用华为自研通信栈（对应 NVIDIA 侧角色见下表），与华为 asc-comm 团队合作完成，支持 FP8 dispatch、deferred epilogue、PP/CP/DP Bucket 集合通信、Engram 远端内存访问。

## 4.3 对比

| 维度 | NVIDIA（DeepEP） | 昇腾（DeepEP-Ascend） |
|------|------------------|------------------------|
| 计算单元控制 | `num_sms`（SM 数） | `num_vec_cores`（向量核数） |
| 片上存储 | `num_smem_bytes`（shared memory） | `num_ub_bytes`（UB） |
| 节点内通信 | NVLink | 昇腾自研互联 + HCOMM（对标 NCCL） |
| 节点间通信 | RDMA（InfiniBand/RoCE） | URMA / HCCL |
| 片上共享抽象 | — | UBMEM（统一 buffer 内存） |
| 零 SM 路径 | copy engine（`num_sms=0`） | 对应昇腾 DMA/搬运引擎 |
| 编程模型 | CUDA kernel + DeepJIT | Ascend C kernel + DeepJIT |
| API | `EPBuffer`（dispatch/combine） | 与 NVIDIA 版对齐 |
| 附加原语 | PP/CP/DP、冗余专家交换 | PP/CP/DP Bucket、Engram |

通信库最依赖硬件拓扑，因此 DeepEP 把跨平台差异限制在资源单位与传输原语上：上层 API 与语义（dispatch/combine、FP8、deferred epilogue、`do_cpu_sync`）保持一致，仅替换 `num_sms`/shared memory 与 `num_vec_cores`/UB、NVLink/RDMA 与 HCOMM/UBMEM/URMA。DeepInfer 由此无需改动即可切换通信后端。

---

# 5. TileKernels

TileKernels 是用 TileLang 实现的常规算子库，覆盖不属于大矩阵乘、但频繁出现且容易成为瓶颈的向量计算与访存算子（MoE Routing、量化、Engram、mHC、RoPE、Rand 等）。它最直接地体现了"写一次、多后端"：每个算子由三个文件构成。

```
rope_kernel.py      # 共享入口：算法逻辑 + 运行时后端选择（芯片无关）
rope_cuda.py        # NVIDIA 后端（CUDA 方言）
rope_asc.py         # 昇腾后端（Ascend 方言）
```

下面以 RoPE（旋转位置编码）为例分析双后端架构。

## 5.1 共享入口：一次编写，运行时选择后端

`rope_kernel.py` 的 `apply_rotary` 是所有用户调用的统一入口，它在运行时根据平台选择后端：

```python
def apply_rotary(query, cos_sin_cache, key=None, positions=None, interleaved=False, ...):
    # ... 参数校验（rot_dim 支持 64/128 等）...
    for x, nheads in launch_specs:
        if is_ascend():                                   # 运行时判断平台
            from tile_kernels.transform.rope_asc import get_rope_kernel_asc
            kernel = get_rope_kernel_asc(T.dtype(x.dtype), ..., nheads, rot_dim, ...)
        else:
            kernel = get_rope_kernel_cuda(T.dtype(x.dtype), ..., nheads, rot_dim, ...)
        kernel(x, cos_sin_cache, positions, seqlen_offset)   # 两后端共用同一调用接口
```

算法逻辑（旋转、interleaved/conjugate、半拆分）只写一次，`is_ascend()` 决定编译到哪个后端。这是 TileKernels 的基本设计：共享算法，分后端封装。

## 5.2 NVIDIA 后端：线程级并行与寄存器

`rope_cuda.py` 使用标准 CUDA 方言，采用线程级并行、寄存器 fragment 与向量化 FMA：

```python
import tilelang.language as T

@tilelang.jit(out_idx=None, target='cuda')     # 目标明确是 CUDA
def get_rope_kernel_cuda(dtype, ..., use_pdl=False):
    vec = 4
    threads_per_head = half_dim // vec
    @T.prim_func
    def _rope_kernel(x, cos_sin_cache, positions, seqlen_offsets):
        with T.Kernel(T.ceildiv(seqlen, tokens_per_cta), batch, threads=threads) as (token_block, batch_id):
            x_local      = T.alloc_local((heads_per_thread, vec * 2), dtype)  # 寄存器 fragment
            cos_sin_local = T.alloc_local((vec * 2,), T.float32)
            for i in T.vectorized(vec):         # 向量化访存（合并）
                cos_sin_local[i] = cos_sin_cache[position, vec_offset * vec + i]
            ...
            # 核心旋转：用 IEEE FMA 融合乘加
            first_local[i, j]  = T.cast(T.ieee_fmaf(first, cosine, second * sine), dtype)
            second_local[i, j] = T.cast(T.ieee_fmaf(first, -sine, second * cosine), dtype)
```

其中，`T.alloc_local` 把中间数据放进寄存器，`T.vectorized` 做向量化访存，`T.ieee_fmaf` 生成 FMA（融合乘加）指令，`use_pdl` 可选启用 PDL 以消除 kernel 间启动气泡。

## 5.3 昇腾后端：SIMD 向量核与 UB

`rope_asc.py` 切换到 Ascend 方言，采用 SIMD 向量核编程与 UB 统一缓冲，编程范式与 NVIDIA 版明显不同：

```python
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S      # 昇腾 SIMD 指令集

SIMD_LANES = 64                                      # 昇腾向量核 64 通道

@tilelang.jit
def get_rope_kernel_asc(dtype, ..., num_vec_cores):
    @T.macro
    def rotate(first, second, cosine, sine, neg_sine):   # SIMD 向量运算
        out_first, out_second = S.alloc_var(T.float32), S.alloc_var(T.float32)
        out_first = S.vmul(second, sine)                 # 向量乘
        S.vmula(out_first, first, cosine)                # 向量乘加
        out_second = S.vmul(second, cosine)
        S.vmula(out_second, first, neg_sine)
        return out_first, out_second
    @T.prim_func
    def _rope_kernel(x, cos_sin_cache, positions, seqlen_offsets):
        with T.Kernel(num_vec_cores) as core:
            x_ub = T.alloc_shared((block_tokens, nheads, rotary_dim), dtype)  # UB 统一缓冲
            for batch_id, token_block in T.Persistent([batch, ...], num_vec_cores, core, ...):
                T.copy(x[batch_id, token_start, 0, 0], x_ub[:rows, :, :], l2_cache_ctrl='NOTALLOC_KEEP')
                with T.SimdVF():                         # SIMD 向量核（AIV）代码块
                    cos_sin_values = S.vld(cos_sin_ub[row, 0])   # SIMD 加载
                    cosine, sine = S.vintlv(cos_sin_values, cos_sin_values)  # SIMD 交错
                    sine, neg_sine = (sine, S.vneg(sine)) if conjugate else (S.vneg(sine), sine)
                    first, second = rotate(first, second, cosine, sine, neg_sine)
```

其中，`T.alloc_shared` 把数据放进 UB，`T.Persistent` 持久化调度固定 `num_vec_cores` 个向量核，`T.SimdVF` 配合 `S.vmul/vmula/vld/vintlv/vneg` 直接操作 64 通道 SIMD 向量，`l2_cache_ctrl='NOTALLOC_KEEP'` 控制缓存策略。

## 5.4 对比

| 维度 | NVIDIA（rope_cuda.py） | 昇腾（rope_asc.py） |
|------|------------------------|----------------------|
| 方言 | `tilelang.language`（`target='cuda'`） | `tilelang.ascend.language` + `simd as S` |
| 并行模型 | 线程级（`threads`、`heads_per_thread`） | SIMD 向量核（`num_vec_cores`、`SIMD_LANES=64`） |
| 片上数据 | `T.alloc_local`（寄存器） | `T.alloc_shared`（UB 统一缓冲） |
| 计算指令 | `T.ieee_fmaf`（FMA） | `S.vmul`/`S.vmula`（SIMD 向量乘加） |
| 数据搬运 | `T.vectorized`（合并访存） | `T.copy` + `l2_cache_ctrl`（缓存控制） |
| 调度 | `T.Kernel(threads=...)` | `T.Persistent`（持久化） |
| 算法逻辑 | 完全一致（旋转/interleaved/conjugate） | 完全一致 |
| API | `apply_rotary`（同一入口） | `apply_rotary`（同一入口） |

RoPE 的算法逻辑（旋转、半拆分、interleaved/conjugate 配对）在两个后端完全一致，差异落在并行模型（线程对 SIMD 向量核）与片上资源（寄存器对 UB）两处，而这两处正是 TileLang 抽象层屏蔽的部分。

---

# 6. FlashMLA

FlashMLA 是 DeepSeek 的注意力算子库，服务于 DeepSeek-V4.1 的 MLA（Multi-head Latent Attention）与稀疏注意力（DSA），主要优化手段是 kernel 融合、token 级稀疏注意力与量化 KV Cache。下面先分析量化 KV 格式，再比较两端实现。

## 6.1 量化 KV Cache 格式

量化 KV Cache 的字节级布局直接固化在 `csrc/cuda_kernels/kv_cache_format.h` 中：

```cpp
// 每个 V4.1 token 存 [raw data, 1-byte scales]，含 RoPE 维度：
// FP8: 512 B e4m3 + 16 B ue8m0；FP4: 256 B e2m1 + 32 B e4m3
template <ModelType MT> struct KVCacheFormat {
    static constexpr int D_QK   = 512;      // QK 总维度
    static constexpr int D_ROPE = 64;       // RoPE 维度
    static constexpr int D_NOPE = D_QK - D_ROPE;   // 非 RoPE 维度（448）
    static constexpr int D_FP4  = IS_FP4 ? D_QK : 0;  // fp4 e2m1 存的数量
    static constexpr int D_FP8  = IS_FP4 ? 0 : D_QK;  // fp8 e4m3 存的数量
    static constexpr int QUANT_TILE_SIZE = IS_FP4 ? 16 : 32;  // 共享一个 scale 的维度数
    static constexpr int NUM_SCALES_EACH_TOKEN = D_QK / QUANT_TILE_SIZE;  // 16 或 32 个 scale
    static constexpr int QUANT_BYTES = D_FP4 / 2 + D_FP8;    // 量化数据字节数
    static constexpr int BYTES_PER_TOKEN = QUANT_BYTES + NUM_SCALES_EACH_TOKEN;  // 528 / 288
};
// 一个 token 被 CTA 共享时的切片：CTA0 单独加载 scale，CTA1 的 TMA 视图含尾部 scale
template <typename F, int NUM_CTAS, int CTA> struct KVCachePart {
    static constexpr int QUANT_DIMS      = F::D_QK / NUM_CTAS;
    static constexpr int RAW_TOKEN_OFFSET   = CTA * QUANT_BYTES;         // raw 数据偏移
    static constexpr int SCALE_TOKEN_OFFSET = F::QUANT_BYTES + CTA * NUM_SCALES;  // scale 偏移
    static constexpr bool SEPARATE_SCALES  = NUM_CTAS == 2 && CTA == 0;
};
```

这段定义体现了三个设计取舍：

1. 量化密度：FP8 每 token 仅 528 字节（512B e4m3 数据 + 16B ue8m0 scale），FP4 仅 288 字节（256B e2m1 + 32B e4m3），RoPE 维度（64）也被量化，KV cache 的内存占用与访存带宽随之下降；
2. token 交错的 scale 布局：`RAW_TOKEN_OFFSET` 与 `SCALE_TOKEN_OFFSET` 紧邻（"Raw Scale Raw Scale…"），每个 token 的量化数据与其缩放因子物理相邻，有利于访存局部性；
3. 按 scale 分组的量化粒度：`QUANT_TILE_SIZE=32/16` 决定多少个维度共享一个 scale（`NUM_SCALES_EACH_TOKEN=16/32`），在精度与压缩率之间折中。

## 6.2 NVIDIA 后端

NVIDIA 侧（`csrc/cuda_kernels/sm100/`，面向 SM100/SM103）的核心是融合 kernel：把 Q-norm、Q-RoPE、核心注意力、O-RoPE（共轭）、FP8 cast 融合为单一 kernel，消除多个小 kernel 的启动开销，代价是需要预先对 `q_b_proj`/`wv_proj` 权重做排列（仅 CUDA 需要）。配合 token 级稀疏注意力（DSA，通过 `indices` 张量 `(batch, seq_len_q, topk)` 只计算部分 token）与上述量化 KV 格式，B200 上融合 prefill 达 1460 TFlops，稀疏 prefill 达 1350 TFlops。

## 6.3 昇腾后端

昇腾侧（`csrc/ascend_kernels/prefill/sparse/`）同样实现了"融合 + 稀疏"的组合，融合维度在 Config 中显式声明（节选自 `kernel.h`）：

```cpp
struct Config {
    SparseAttnFwdMode FWD_MODE;
    uint32_t H_Q;                       // Query head 数
    uint32_t INDEX_BLOCK_SIZE;          // 稀疏索引块大小
    bool HAVE_ATTN_SINK;                // 注意力 sink
    ModelType MODEL_TYPE;               // KV cache 量化格式（FP8/FP4）
    ModelType EXTRA_MODEL_TYPE;         // 额外 fp4 cache 配对
    bool HAVE_Q_O_ROPE_AND_O_CAST;      // 融合 Q-RoPE + O-RoPE(共轭) + O cast-to-fp8
    bool HAVE_Q_NORM;                   // 融合 Q 的 RMSNorm
};
```

`HAVE_Q_NORM` / `HAVE_Q_O_ROPE_AND_O_CAST` 这两个开关与 NVIDIA 侧的"融合 Q-norm + Q-RoPE + Attn + O-RoPE + FP8 cast"一一对应，说明昇腾版复用了相同的融合粒度；差异只在底层实现（Ascend C，AIV/AIC 混合核 + UB）及昇腾专项优化（2026-11-26 新增融合 kernel 与 head128 支持、优化 cache hint）。性能上，稀疏 prefill 达 425 TFlops（98.5% 硬件峰值），稀疏 decoding 达 372 TFlops（86.1%）。

## 6.4 对比

| 维度 | NVIDIA | 昇腾 |
|------|--------|------|
| 目标架构 | SM100/SM103（Blackwell） | Ascend 950（dav-3510） |
| 融合策略 | Q-norm+Q-RoPE+Attn+O-RoPE+FP8（需权重重排） | 相同粒度（`HAVE_Q_NORM`/`HAVE_Q_O_ROPE_AND_O_CAST` 开关） |
| 稀疏注意力 | DSA（token 级 indices） | 相同（`INDEX_BLOCK_SIZE`） |
| KV 量化格式 | FP8 528B / FP4 288B，token 交错 | 相同（`ModelType` 共用同一格式） |
| 底层实现 | CUDA kernel（sm100） | Ascend C（AIV/AIC + UB） |
| 峰值占比 | 1460 TFlops（B200 峰值更高） | 425 TFlops，98.5% 峰值 |

量化格式（`KVCacheFormat`）与融合粒度（`Config` 的 `HAVE_*` 开关）两端共用，差异只在把融合后的 tile 操作映射到何种矩阵核/向量核。稀疏 prefill 达到 98.5% 硬件峰值，说明这套芯片无关的设计在昇腾上同样接近算力上限。

---

# 7. DeepSelect

DeepSelect 是为 DeepSeek 稀疏注意力（DSA）与采样器定制的高性能 TopK 算子，相比原生 `torch.topk` 可加速 2~20 倍。它的优化重心在算法而非硬件，下面依据官方算法分析（`docs/DeepSelect-deep-dive.zh.md`）与代码展开。

## 7.1 算法核心：扫描-筛选-压缩

DeepSelect 的算法维护一个单调递增的 top-k 阈值，循环执行三步（节选自官方 deep-dive 文档）：

```text
DeepSelectTopk(x[0:N), k, B, B2):
    topk_candidate = []                     # 存于 shared memory
    topk_threshold = -inf                   # 当前 top-k 阈值
    p = random_permutation(ceil_div(N, B))  # 与 x 独立的随机块顺序

    for block in p:
        lo, hi = block * B, min((block + 1) * B, N)
        for j in range(lo, hi):             # ① 扫描 + ② 筛选
            if x[j] > topk_threshold:
                topk_candidate.append((x[j], j))
        if len(topk_candidate) >= k + B2:   # ③ 压缩：候选过大时精简
            topk_candidate = RadixSelectTopK(topk_candidate, k)
            topk_threshold = min(v for v, _ in topk_candidate)
    return RadixSelectTopK(topk_candidate, k)
```

算法有三个要点：阈值单调递增，后续元素通过筛选的概率随之降低；块顺序随机，避免已排序输入导致退化；额外空间仅 O(k+B+B2)，候选缓冲可放入 shared memory。官方给出了随机块顺序下的期望上界：所有 TopK 调用处理元素总数的期望为 `O((1+k/B2)(k+B+B2)·log(N/B))`，当 `B,B2=Θ(k)` 时额外计算量为 `O(k·log(N/k))`，远小于输入规模 N。

## 7.2 平台探测与后端选择

Python 入口 `deep_select/interface.py` 通过文件系统探测在运行时选择后端：

```python
_IS_ASCEND = os.path.exists("/dev/davinci_manager")     # 昇腾设备节点探测

def _import_backend():
    name = "deep_select_npu" if _IS_ASCEND else "deep_select_cuda"   # 选择后端
    return importlib.import_module(f".{name}", __package__)

def topk(input, topk, sorted=False, begin=None, end=None,
         indices_type=torch.int64, sorted_index=False,
         return_value=True, abort_when_nan_found=True, ...):
    # 输出张量按后端要求的 stride 对齐
    output_val = get_empty_and_aligned_tensor(N, topk, ...) if return_value else None
    output_idx = get_empty_and_aligned_tensor(N, topk, ...) if output_idx is None else output_idx
    _backend.topk(input, topk, begin, end, sorted, sorted_index,
                  output_val, output_idx, ...)          # 调用已选后端
    return output_val, output_idx
```

`_IS_ASCEND` 一行探测、`_import_backend` 一行切换，上层 `topk()` API 不变，与其他组件的后端选择方式一致。

## 7.3 NVIDIA 后端：PTX 级优化

NVIDIA 侧（CUDA C++）在 Scan-Filter-Compact 框架上做了大量底层 PTX 优化（节选自官方分析，对应 `csrc/cuda_kernels/common_parts.cuh`）：

1. mask 位运算替代两遍扫描：筛选时第一遍生成一个 `uint32_t` mask（第 i 位记录第 i 个元素是否大于阈值），放置元素时用 `__ffs(mask)` 找最低 1 位、`mask &= mask - 1u` 消去它，避免"统计 + 重扫"两遍开销；
2. PTX 指令加速 mask 生成：`set.s32.bf16x2`、`prmt.b32`、`dp4a.s32.s32` 等；
3. 浮点加法替换整数加法：当 `0<=x,y<=2^22` 时，`x+y = __float_as_uint(__uint_as_float(x) + __uint_as_float(y))`，把整数加法改走浮点通路，因为比较与位运算会和整数加法抢占硬件资源，而浮点通路吞吐更高；
4. warp 级前缀和、字节提取、直方图构建等；
5. Threadblock Cluster：小 batch 场景把一个序列切到多个 SM，每个 CTA 求本份 top-k，再汇总到 CTA0 取前 k 大。

TopK 的瓶颈不在访存而在比较与位运算的指令数，这组优化都指向降低指令开销。

## 7.4 昇腾上的代码实现

昇腾版（2026-09-30 首发，11-26 补 float32）沿用相同的 Scan-Filter-Compact 算法，候选缓冲与 radix-select 落到昇腾的片上存储与向量核上，并针对昇腾做了约束与修复：

- bfloat16 输入：支持 `int32` 索引、不按值排序；
- float32 输入：额外支持 `int64` 索引与 `sorted=True`；
- 修复了 page-map race、clamp 越界 row length 等问题。

昇腾版的关注点从"NVIDIA 的 warp/block 级 shared memory + PTX 位运算"转向"昇腾 UB（统一缓冲）/向量核上的候选缓冲与 radix-select 实现"。

## 7.5 对比

| 维度 | NVIDIA | 昇腾 |
|------|--------|------|
| 算法 | Scan-Filter-Compact + radix-select（相同） | 相同 |
| 后端选择 | `_IS_ASCEND` 探测 → `deep_select_cuda` | `deep_select_npu` |
| 候选缓冲位置 | shared memory | UB/片上存储 |
| 底层优化 | PTX 位运算（`__ffs`/`set.s32.bf16x2`/`dp4a`）、浮点替换整数加法 | 向量核适配 |
| dtype 支持 | bfloat16 / float32 | bfloat16（int32 索引）/ float32（int64 索引 + sorted） |
| 加速比 | 2~20x vs torch.topk | 2~20x vs torch.topk |
| 分 tier | Lightning Indexer / Sampling | 相同 |

扫描-筛选-压缩算法及其复杂度保证不依赖硬件特性，移植到昇腾只需把 shared memory 上的 radix-select 与 PTX 位运算换成片上存储的等价实现。算法收益两端共享，硬件特化各自完成。

---

# 8. DeepInfer

DeepInfer 是支撑 DeepSeek 线上服务的推理框架，也是前文各组件的集成层。2026 年 12 月 1 日，DeepSeek 开源了它在昇腾上的生产级推理代码。

## 8.1 系统定位与架构

DeepInfer 提供离线推理能力，当前支持 DeepSeek-V4.1-Flash 模型。它基于 vLLM 构建，并借鉴了 SGLang 与 TensorRT-LLM 的设计，主要特性包括：

- 算子与运行时：集成 FlashMLA、DeepGEMM、DeepEP、TileKernels、DeepSelect 以及自定义 TileLang kernel，覆盖模型计算与采样全流程；
- 并行策略：Attention DP / 均衡 CP（Context Parallelism），MoE EP + EPLB（Expert Parallel Load Balancing）；
- 投机解码与验证：DSpark 加置信度调度验证（draft token + confidence-scheduled verification）；
- 解码侧 SWA 有界重放（bounded replay）：只重放有界后缀，减少解码阶段的 prefill 工作量；
- 异步调度：CPU 批处理调度与设备执行重叠（zero-overhead batch scheduler）；
- 批不变推理（batch-invariant）、确定性采样与结构化输出（regex / JSON schema / EBNF 语法约束）。

需要说明的是，完整推理服务所需的部分组件本次未开源，包括 KV Cache 系统、VE/Prefill/Decode 分离（大部分引擎功能已实现）、数据并行副本间的负载均衡。

## 8.2 统一框架：并行策略与推理入口

DeepInfer 的框架层芯片无关：同一套 Python 推理入口在 NVIDIA 与昇腾上通用，只有构建时的 `DEEPINFER_ACCELERATOR` 环境变量不同。下面节选自 `examples/offline_inference.py`：

```python
parser.add_argument("--ep", default=8, type=int)        # 专家并行（MoE EP）
parser.add_argument("--dp", default=None, type=int)     # 数据并行（Attention DP）
parser.add_argument("--cp", default=1, type=int)        # 上下文并行（CP）
parser.add_argument("--disable_eplb", action="store_true")  # EPLB 负载均衡开关

def main(dp_size, dp_rank):
    eplb_on = not args.disable_eplb
    setup_common_env(model_name=model_name, sampler_force_topk=..., enable_eplb=eplb_on, ...)
    os.environ.setdefault("DEEPINFER_BATCH_INVARIANT", "1")   # 批不变推理

    llm = create_llm(                                         # 统一引擎入口
        model_name, dp_rank,
        ep_size=ep_size, cp_size=cp_size, data_parallel_size=dp_size,
        max_num_batched_tokens=32768, max_model_len=32768,
        gpu_memory_utilization=0.85,
        lookahead_tokens=min(1, int(os.getenv("DEEPINFER_USE_NEXTN_DECODE", "5"))),  # DSpark 前瞻
    )
    outputs = llm.generate(prompts=..., sampling_params=..., multi_modal_data=...)   # 推理
    # 投机解码统计：draft_tok（草稿 token）、accept_tok（接受 token）
    num_draft_tokens = sum(x.draft_tok for x in output) - num_target_tokens
    num_accepted_draft_tokens = sum(x.accept_tok for x in output) - num_target_tokens
    accept_rate = f"{100 * num_accepted_draft_tokens / num_draft_tokens:.0f}%"
```

这段入口代码体现了框架层的芯片无关性：`--ep/--dp/--cp` 解耦三种并行维度，`--disable_eplb` 控制专家负载均衡，`DEEPINFER_BATCH_INVARIANT=1` 开启批不变推理，`lookahead_tokens` 控制 DSpark 的草稿长度，`draft_tok/accept_tok` 用于统计投机接受率。这些逻辑与具体硬件无关。

## 8.3 NVIDIA 上的实现

NVIDIA 侧面向 SM100 GPU（Blackwell，CUDA 13.2+），构建时 `export DEEPINFER_ACCELERATOR=nvidia`。系统级优化包括：

- 算子层：复用 NVIDIA 版组件（FlashMLA 稀疏注意力、DeepGEMM、DeepSelect 等），使用 SM100 的 TMA、tcgen05 等硬件特性；
- 运行时层：把目标采样与验证捕获进 CUDA Graph，配合融合的 pinned-host I/O，并将 prefill 后处理与模型执行重叠；
- 视觉编码器：融合 GEMM epilogue，优化图像元数据准备与降采样。

性能基准（SM100）中，prefill 用 4 卡、decode 用 64 卡，每个配置在单个 scale-up 域内运行。

## 8.4 昇腾上的实现

昇腾侧是本次开源的重点，面向 Ascend 950 NPU（aarch64 主机，CANN 9.3+），构建时 `export DEEPINFER_ACCELERATOR=ascend`，同一套框架逻辑即落到昇腾组件上。昇腾专项优化包括：

算子与计算层（2026-11-28 更新）：
- 新增融合 attention、Mega Gate、Mega-MHC、FP8 einsum 输出、原生 DeepSelect；
- 支持批不变推理与确定性采样。

通信与内存管理：
- 用 UDMA 优化 EPLB 专家重排（expert shuffling）；
- 用 hugepages 优化 KV Cache 分配。

推理流程与调度：
- 在 device graph 中捕获目标采样与验证，融合 pinned-host I/O（对应 NVIDIA 的 CUDA Graph）；
- 将 prefill 后处理与模型执行重叠，优化 CP、SWA、EPLB 与启动流程；
- 异步调度默认开启，使 CPU 批处理调度与设备执行重叠。

## 8.5 线上性能与对比

生产环境实测（昇腾 950DT-PC16 UBL128 机型，DeepSeek V4.1 Flash）：

| 指标 | 数值 |
|------|------|
| 平均输入长度 | 98K tokens |
| P50 首字时延 | 277 ms |
| 单流输出速度 | 138 tokens/s |
| 每卡每小时收入（闲时价） | 118 元 |

NVIDIA 与昇腾的实现对比：

| 维度 | NVIDIA（SM100） | 昇腾（Ascend 950） |
|------|------------------|---------------------|
| 构建配置 | `DEEPINFER_ACCELERATOR=nvidia` | `DEEPINFER_ACCELERATOR=ascend` |
| 框架逻辑 | EP/DP/CP + EPLB、DSpark、批不变（芯片无关） | 完全相同 |
| 底层组件 | NVIDIA 版 FlashMLA/DeepGEMM/DeepEP… | 昇腾版同名组件 |
| 运行时图 | CUDA Graph + 融合 pinned-host I/O | device graph + 融合 pinned-host I/O |
| 专家重排 | — | UDMA 优化 EPLB |
| KV Cache 分配 | — | hugepages 优化 |
| 系统级优化 | 视觉编码器融合 GEMM epilogue | 融合 attention / Mega Gate / Mega-MHC |
| 硬件要求 | CUDA 13.2+ | CANN 9.3+，aarch64 主机 |

前六个组件回答"单算子与通信能否跑满硬件"，DeepInfer 回答"如何把这些能力编排成低延迟、高吞吐的线上服务"。框架层（EP/DP/CP、DSpark、批不变、异步调度）芯片无关，切换 `DEEPINFER_ACCELERATOR` 即可；昇腾侧在复用框架逻辑的同时，用 UDMA、hugepages、device graph 等做系统级定制，最终对应 138 tokens/s、118 元/卡/小时的线上指标。

---

# 9. 总结：DeepSeek 优化非 NVIDIA 芯片的方法论

综合上述组件与 DeepInfer，可以把 DeepSeek 的优化方法归纳为六条可复用的原则：

1. 用高级 DSL 建立算法-硬件解耦层。TileLang 把算子的 tile 级逻辑与具体硬件指令分离，同一份逻辑编译到 CUDA 与 Ascend C，移植成本从重写 kernel 降为适配后端。

2. 统一 API 加运行时 JIT。所有组件在两种硬件上提供相同的 Python API 与开发流程，kernel 由 DeepJIT 运行时编译、按 shape 选配置，上层框架切换硬件时基本无感。

3. 用抽象屏蔽硬件特有的复杂度。NVIDIA 侧封装 CUTLASS/CuTe 概念与 TMA，昇腾侧封装 MAD 原语、fractal 布局与对齐约束，上层 kernel 因此保持简洁。

4. 硬件特化决定性能上限。抽象层之上仍需针对硬件优化：NVIDIA 用 TMA、warp specialization、copy engine，昇腾用稀疏数据加载、协程流水、AIV epilogue、HCOMM-UBMEM-URMA。抽象保证可移植，特化保证性能。

5. 算法级优化是跨平台红利。kernel 融合（FlashMLA）、扫描-筛选-压缩 TopK（DeepSelect）、通信-计算重叠（DeepEP）、量化 KV 交错存储等都不依赖特定硬件，一次设计即可双端受益。

6. 系统层集成把算力转化为服务能力。单算子跑满硬件还不够，需要推理框架把算子、通信、内存、调度编排起来，包括 device graph 捕获、异步调度、UDMA 专家重排、hugepages KV Cache 等优化，最终对应 277 ms 首字时延、138 tokens/s、118 元/卡/小时的线上指标。

概括起来，这套方法是在 TileLang 上把算法做对、在后端把硬件吃满、在框架层把系统跑通。对昇腾之外的其他国产 AI 芯片，这条"DSL 解耦、后端特化、框架集成"的路线同样适用。

---

# 10. 参考文献

1. DeepSeek 开源生产级昇腾推理代码（DeepInfer）：https://mp.weixin.qq.com/s/8Y1J1SYx3F6qTCtIlD3pWg
2. DeepSeek 开源昇腾基础组件：https://mp.weixin.qq.com/s/X41mKH4Ds-VXUAnK6M8Eww
3. TileLang 论文《TileLang: A Composable Tiled Programming Model for AI Systems》: https://arxiv.org/abs/2504.17577
4. TileLang 仓库: https://github.com/tile-ai/tilelang
5. DeepGEMM Ascend: https://github.com/deepseek-ai/DeepGEMM-Ascend
6. DeepEP Ascend: https://github.com/deepseek-ai/DeepEP-Ascend
7. TileKernels: https://github.com/deepseek-ai/TileKernels
8. FlashMLA: https://github.com/deepseek-ai/FlashMLA
9. DeepSelect: https://github.com/deepseek-ai/DeepSelect
10. DeepGEMM（NVIDIA）: https://github.com/deepseek-ai/DeepGEMM
11. DeepEP（NVIDIA）: https://github.com/deepseek-ai/DeepEP
12. DeepSelect 算法深度分析：https://github.com/deepseek-ai/DeepSelect/blob/main/docs/DeepSelect-deep-dive.zh.md
13. DeepInfer（推理框架）: https://github.com/deepseek-ai/DeepInfer
