# T2-2-1 参考资源与辅助工具说明

赛题为 InfiniTrain View / Stride / Transpose 功能开发。参赛账号为 [ChaonanShen](https://github.com/ChaonanShen)。以下按资源用途区分框架原有实现、接口与行为参考、验证工具和提交材料整理工作。

## 1. InfiniTensor / InfiniTrain

- **来源与版本**  [InfiniTrain 原始实现 bf8d208](https://github.com/InfiniTensor/InfiniTrain/tree/bf8d20836ba800084e78caface3022bcb282f964)，采用 [MIT 许可证](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/LICENSE)。
- **沿用部分**  原有的 [Tensor 与 TensorBuffer](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/infini_train/src/tensor.cc)、[Function 与反向调度](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/infini_train/src/autograd/function.cc)、CPU/CUDA 算子分派、Transformer 模块和 [Llama 训练示例](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/example/llama3/main.cc)。
- **本次改动**  在现有缓冲区上实现可共享的步长与偏移语义，将多类视图的创建和反向映射统一到框架层。补充别名版本检查、低精度广播梯度归约、不规则批量矩阵乘法、分组注意力、参数更新和缓冲区复用。具体改动及对应测试见 [技术报告](docs/contest/T2-2-1/REPORT.md)。
- **验证依据**  使用项目的 `scripts/test_config.json` 派生单卡配置，以 `scripts/run_models_and_profile.bash` 执行子集，以 `compare_loss.py` 和 `compare_tps.py` 核对结果。单独计时和性能采样另行统计。

## 2. PyTorch 的视图语义和数值参考

- **资料**  [Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html)、[Tensor.view](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html)、[Tensor.expand](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.expand.html)、[Autograd 的原地修改检查](https://docs.pytorch.org/docs/stable/notes/autograd.html#in-place-correctness-checks)。PyTorch 项目采用 [BSD 风格许可证及所列第三方条款](https://github.com/pytorch/pytorch/blob/v2.6.0/LICENSE)。
- **参考范围**  参考尺寸与步长对变形的约束、广播视图的零步长、连续化的复制边界、保存张量后的修改检测。数值测试使用 PyTorch 运算和自动求导生成独立参考结果，覆盖切片、广播、Linear、BMM、归一化和 Adam 等。
- **本次实现**  结合 InfiniTrain 的 `TensorBuffer`、`FunctionCtx` 和 Dispatcher，在 `infini_train/src/tensor.cc`、`autograd/transform.cc` 和 `autograd/function.cc` 中实现布局推导、共享修改计数及可达边调度。适配范围和回退条件见报告，不主张与 PyTorch 全部接口等价。

## 3. NVIDIA CUDA、cuBLAS 与性能分析工具

- **资料**  [CUDA C++ Programming Guide 12.8](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html) 的 Warp Matrix Functions 和内存访问章节，[cuBLAS 12.8](https://docs.nvidia.com/cuda/archive/12.8.0/cublas/index.html) 中的 `cublasGemmStridedBatchedEx`、`cublasGemmBatchedEx` 及 cuBLASLt 接口，[Nsight Systems 用户指南](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) 的 CUDA trace 和统计导出说明。
- **参考范围**  矩阵转置标记、主维长度、批步长、指针数组、混合精度矩阵乘法及 GPU 时间线分析。
- **本次实现**  在 `infini_train/src/kernels/cuda/` 下用 `matmul.cu` 和 `common/gemm.cu` 判断批次布局，处理交错矩阵地址。在 `rotary.cu` 和 `softmax.cu` 中适配分组旋转与注意力计算。性能统计区分训练计时和独立的内核采样。
- **许可**  NVIDIA 开发工具、库与文档适用各自的 [CUDA Toolkit 许可条款](https://docs.nvidia.com/cuda/eula/index.html) 及产品条款。提交材料不包含 NVIDIA 工具或库的安装文件。

## 4. 测试资产

使用 [Meta Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B)、GPT-2 124M 及 TinyShakespeare 训练数据验证。资产格式及获取方式见 [InfiniTrain 资产准备说明](https://github.com/InfiniTensor/InfiniTrain/blob/bf8d20836ba800084e78caface3022bcb282f964/README.md#prepare-datasets-and-weights)。Llama 权重适用对应的 [Llama 3.2 社区许可](https://huggingface.co/meta-llama/Llama-3.2-1B/blob/main/LICENSE.txt)。测试使用已有的本地资产，提交材料只提供实验参数、指标和测试结果，不分发权重、训练语料或访问凭据。

## 5. 开发辅助与材料整理

- 截图由已保存的日志和统计表重新排版、在本地浏览器中截取。训练明细、内核调用计数和数值误差另以 CSV 提供。截图省略了机器路径、进程信息和无关行。
- 诚信守则取自 [2026 秋季赛事页](https://www.infinitensor.com/contests/autumn2026) 的“大赛文档”。所链接的 [模板](https://oss.infinitensor.com/prod/courses/spring2026/HONOR_CODE.md) 仍标注春季，本稿将两处赛季名称调整为本届秋季，保留承诺条款。
