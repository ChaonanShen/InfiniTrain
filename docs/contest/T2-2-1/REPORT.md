# InfiniTrain View / Stride / Transpose 功能开发

2026 秋季启元人工智能大赛 · 训练系统赛道 T2-2-1 · [ChaonanShen](https://github.com/ChaonanShen)

## 中期结果

在一张 RTX 5090 上，以 Llama-3.2-1B、BF16、序列长度 64 测试，每次更新处理 5,120 个 token。两组实验分别回答容量和性能问题。

- **容量**　批量 80、累积 1 次、不开启激活重计算，连续完成 48 步。独立计时的后 24 步平均 219.04 ms/步，吞吐 23,375 token/s，整卡采样峰值 29,992 MiB。此配置没有完整的原始实现配对。
- **性能**　同卡比较时，原始实现与优化版均用微批量 10、梯度累积 8 次、重算前 8 层。统一测试脚本下，平均步时从 608.36 ms 降到 324.16 ms，下降 46.72%。48 步损失最大绝对差 0.001848。

原始实现为 [bf8d208](https://github.com/InfiniTensor/InfiniTrain/commit/bf8d20836ba800084e78caface3022bcb282f964)。23 个代码提交按依赖顺序组织，可逐项评审。5090 实验使用整理提交历史前的版本，已核对其最终 Git 树与 23 个代码提交的末端一致，树 ID 为 `e4000d0fc7b1f0f3400a7a979de9c389743884d8`。该值指添加报告和附件之前的代码快照。

## 一、设计与实现

### 存储、布局与反向传播

`TensorBuffer` 管理共享存储。每个 Tensor 保留自己的形状、步长、存储偏移和梯度关系。公开步长和偏移以元素为单位，兼容构造函数的相对偏移以字节为单位。内核收到的 `DataPtr()` 已包含起始偏移。最后一个引用释放前，视图持有的存储保持有效。

| 操作 | 前向与复制边界 | 反向 |
|---|---|---|
| Slice、Narrow | 通过起点、步长和长度描述子区域 | 将梯度写入选中位置，其他位置为零 |
| Transpose、Permute | 同时重排形状和步长 | 逆置换恢复原轴序 |
| View、Reshape | 分段匹配兼容步长。View 不兼容时报错，Reshape 必要时复制 | 依据传入梯度自身的步长恢复输入形状 |
| Expand | 广播轴采用零步长 | 沿广播轴累加，低精度归约使用 FP32 中间结果 |
| Split、Chunk | 各段持有同一存储，可保留不等长尾块 | 未使用的分块贡献零梯度 |

同存储别名共享修改计数器。前向保存张量时记录版本，反向取回时检查修改。普通复制拒绝内部重叠的目的布局。源和目标的存储区间可能互相覆盖时先保留源快照。常数填充可先折叠广播轴。自动求导从当前损失统计可达边，避免闲置分支阻塞反传。

### 核心算子与回退

`Function::Apply` 与反向入口分别检查输入和梯度。逐元素运算、Cast、Fill 和归一化内核按实际步长处理已适配布局。Linear、Matmul、BMM 根据末两轴计算转置标记和主维长度。规则批次直接传批步长，交错批次可在设备上生成矩阵指针表。布局超出内核能力时按逻辑顺序连续化。

在训练程序前设置 `GLOG_v=2` 查看形状、步长、偏移、操作方向及复制路径。`INFINITRAIN_TRACE_LAYOUT=1` 可配合 Nsight Systems 观察布局区间。视图日志中的逻辑字节数可能对应共享存储，实际搬运需结合 CopyFrom、CUDA 复制事件和内核调用判断。

### 从基础视图到训练路径

1. 通用注意力路径按投影宽度拆 Q、K、V，利用分组视图表达多个查询头共享 K/V 的关系。反向累加各组梯度，减少中间张量。
2. 在符合条件的 BF16 分组注意力中，打包处理交错 RoPE。序列长和头宽均为 64、32 个查询头和 8 个 KV 头，且掩码、对齐和设备检查通过时，SM 120 融合路径计算分数、掩码、Softmax 和加权输出。前向保留反向所需概率。非匹配形状仍有分步路径。
3. 将部分类型转换并入 SwiGLU 和投影损失的反向计算，独占缓冲区允许直接累加梯度。权重缓存依赖存储标识和修改版本。在固定形状、单流、满足生命周期条件的训练中复用空闲投影缓冲区。
4. 核心入口见 `infini_train/src/tensor.cc`、`infini_train/src/autograd/{function,transform}.cc`、`infini_train/src/kernels/cuda/`、`infini_train/src/nn/modules/transformer/causal_self_attention.cc`、`infini_train/src/optimizer.cc` 以及 `example/llama3/main.cc`。

## 二、行为对照

- 非连续张量仍可能共享存储地变形。例如从连续的 `[2,6]` 取奇数列得到 `[2,3]`、步长 `[6,2]`、偏移 1，展平后步长为 2，可继续共享。相反，将连续 `[2,3]` 转置后直接展平无法用一个步长描述，严格 View 报错，Reshape 按逻辑顺序复制。
- 单元测试同时检查共享写入、未选中位置梯度为零、Split 只使用中间输出、低精度广播归约、保存后别名修改和优化器状态恢复。重点用例在 `tests/tensor/test_tensor.cc`、`tests/autograd/` 和 `tests/checkpoint/test_optimizer_state.cc`。
- PyTorch 用于数值和行为参考。测试范围限于已实现接口、设备和输入族。任意重叠写入、任意布局的原生内核支持和多卡运行均不能由现有用例推定。

## 三、测试与性能

### 单卡回归与数值检查

2026-12-23，Ubuntu 24.04、GCC 13.3、CUDA 12.8.61、Release，单张 RTX 5090（32,607 MiB）。CPU-only 构建 CTest 332 通过、30 跳过、0 失败。CUDA + NCCL 构建 357 通过、30 跳过、0 失败，包含 CPU 条目。两种构建的通过数不相加。PyTorch 2.6.0a0 对照 CPU、CUDA 各 18 组，绝对和相对容差均为 1e-5，最大绝对差约 3.204e-7。

[CPU 与 CUDA 测试截图](evidence/01-cpu.png) · [逐项数值差异](evidence/parity.csv)

### 统一脚本的单卡子集

同一批预训练权重与 TinyShakespeare 数据，BF16、T64、学习率 1e-5、48 步。取第 2–48 步的日志步时及 token/s 各自的算术均值，逐步比较全部 48 步损失。原始实现采用其独立构建产物，优化版采用同一源码树的重编译产物。两侧分别核对了构建日志和预编译程序摘要。

| 配置 | 平均 ms/步，原始 → 优化 | 平均 token/s，原始 → 优化 | 最大损失绝对差 |
|---|---:|---:|---:|
| Llama 微批量 10，累积 8 次，full/block/8 | 608.36 → 324.16 | 8,416.15 → 15,794.68 | 0.001848 |
| GPT-2 批量 16，累积 1 次 | 18.89 → 14.61 | 54,357.55 → 70,103.72 | 0.000000 |
| Llama 批量 80，累积 1 次，无重计算 | — → 219.79 | — → 23,294.79 | — |

优化版 3 项均完成，2 个可配对配置的 loss、TPS 比较均为 2/2 通过。GPT-2 的零差异仅指日志精度。原始实现 B10×8 无重计算的额外尝试在第 5 步显存不足，故配对时双方均启用 block/8。B80 不引用该配对的提升百分比。

[5090 训练日志截图](evidence/02-rtx5090.png) · [逐步训练明细](evidence/training.csv)

### 独立计时与分阶段验证

每次 48 步，以后 24 步总 token 数除以总耗时计算吞吐。整卡峰值取 50 ms 间隔采样的最大值，区别于 CSV 中 CUDA 显存池的 used 和 reserved。阶段编号按本次 23 个代码提交排列。

| 实现阶段 | 微批量 × 累积，重计算 | ms/步 | token/s | 整卡峰值 MiB |
|---|---|---:|---:|---:|
| 原始实现 | 10×8，block/8 | 606.86 | 8,437 | 29,352 |
| 第 15 笔，分组 KV 视图 | 10×8，block/8 | 460.81 | 11,111 | 28,170 |
| 第 17 笔，融合注意力 | 10×8，block/8 | 429.86 | 11,911 | 29,960 |
| 第 23 笔，含训练更新优化 | 10×8，block/8 | 323.02 | 15,850 | 25,544 |
| 第 23 笔，无重计算 | 80×1，无 | 219.04 | 23,375 | 29,992 |

各阶段叠加了多项改动。第 17 笔的显存峰值比原始实现高 608 MiB，最终 B10 版本低 3,808 MiB。B80 已用池峰值 28,931 MiB，损失由 4.726999 降至 3.497689。此处的 B80 与统一脚本是两次独立运行。

### RTX 5090 内核统计与微基准

- **Nsight Systems**　5090 上独立采样 B4、T64 两步。原始 SliceForward、SliceBackward、TransposeForward 分别 291、224、320 次，优化版这三类调用合计从 835 降至 0。全部 GPU 内核从 7,042 降至 1,732，含 32 次 FusedGqa。此处统计的是指定内核启动次数，融合内核仍有必要读写，尚未用这组数字验证 B80 的搬运降幅。[统计截图](evidence/03-nsys.png) · [完整内核统计](evidence/kernels.csv)
- **已知反例**　带填充列主序 FP32 Linear 训练微基准中，输入与输出梯度为 512×1024，权重为 1024×1024。直接读取耗时中位数 127.14 μs，先连续化输入与权重为 117.22 μs。该布局下仍需改进路径选择。

## 四、复核方式与局限

先按仓库说明准备子模块、工具链及合法取得的模型权重和数据。构建 SM 120 时，原工程的 CUDA 内核目标需要覆盖默认架构。下方为在仓库根目录新建独立构建目录的示例。`DATA` 指向本机已准备好的 Llama 资产目录。

```bash
mkdir -p build-local
printf '%s\n' 'cmake_language(DEFER CALL set_target_properties infini_train_cuda_kernels PROPERTIES CUDA_ARCHITECTURES 120)' > build-local/sm120-local.cmake
cmake -S . -B build-local -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON -DUSE_NCCL=ON -DUSE_OMP=ON -DBUILD_TEST=ON \
  -DCMAKE_PROJECT_infini_train_INCLUDE="$PWD/build-local/sm120-local.cmake"
cmake --build build-local -j6
ctest --test-dir build-local --output-on-failure

./build-local/llama3 --device=cuda --dtype=bfloat16 --batch_size=80 \
  --sequence_length=64 --total_batch_size=5120 --num_iteration=48 \
  --learning_rate=1e-5 --overfit_single_batch=false --freq_generate_txt=99999 \
  --input_bin="$DATA/tiny_shakespeare_train.bin" \
  --input_val_bin="$DATA/tiny_shakespeare_val.bin" \
  --llmc_filepath="$DATA/llama3.2_1B_fp32.bin"
```

同配置对照时，两版都将 `--batch_size` 改为 10，保持总 token 数 5,120，并追加 `--activation_recompute=true --recompute_granularity=full --recompute_method=block --recompute_num_layers=8`。GPT-2 对照用 B16、T64、每步 1,024 token。

统一脚本使用从 `scripts/test_config.json` 派生的单卡子集。按上述参数配置各自的模型、数据和输出目录。原始实现只运行两组配对项，优化版另跑 B80。此次复用了各自预先编译的 Release 程序，将副本放在独立的临时构建目录中运行。以下命令中的 `CFG` 为本机配置文件的绝对路径，另外两个变量分别指向仅含两组同名配对日志的目录。

```bash
(cd scripts && bash run_models_and_profile.bash --test-config "$CFG")
python3 scripts/compare_loss.py "$BASE_LOGS" "$NEW_LOGS"
python3 scripts/compare_tps.py "$BASE_LOGS" "$NEW_LOGS"
```

明细表中 `runner` 和 `standalone` 区分统一脚本与独立计时，`timed=1` 表示计时窗口内的步骤。`kernels.csv` 提供两步合计次数和 GPU 时间。截图由已保存日志重新排版后截取，未打包原始权重、可执行程序或含私有路径的运行目录。

现有结果覆盖单卡子集，未运行正式比赛平台、全模型矩阵和真实多卡通信，也未据短程测试判断长程收敛。后续优先验证更多布局、通信边界与 B80 采样。
