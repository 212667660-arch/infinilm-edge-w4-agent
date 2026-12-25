# InfiniLM 边端推理引擎自主进化智能体

2026 秋季启元人工智能大赛 · 智能体赛道 · 赛题二

本项目让智能体在固定范围内提出优化，再用真实输出和计时决定是否采纳。指定模型为 **Qwen3.8-27B**，目标是边端 **W4** 推理。当前公开的是开发阶段代码和可离线复核的实验记录，覆盖真实模型提案、InfiniLM 原生 W4 投影、MLP、单层及连续两层验证。整模原生 W4 生成和组委会指定设备验收尚未完成。

## 快速复核

在已经安装 Git 和 Python 的电脑上执行。开发环境为 Windows x64、Python 3.9.5、PyTorch 2.8.0+cpu。只做复核时无需显卡、服务器、模型权重或 API 密钥。

```bash
git clone https://github.com/212667660-arch/infinilm-edge-w4-agent.git
cd infinilm-edge-w4-agent
python -m pip install -r requirements.txt
python verify.py
```

最后出现 `PASS: offline evidence replay only` 表示保存的证据通过复核。输出中的 `Native patch ... accepted: False` 是预期结果：程序正确拒绝了不稳定的改动。复核会重新计算误差、核对文件摘要、检查反馈历史，并用已保存的计时做出判决，不会重新测量 GPU 性能。

想在自己的 CPU 上**实际运行一次优化循环**，可再执行：

```bash
python agent_mvp/w4_search.py --device cpu
python -m unittest discover -s agent_mvp -p "test_*.py"
```

第一条命令生成合成 W4 输入，实测不同解包和分块实现，将候选代码、误差、计时和判决写入 `agent_mvp/artifacts/w4_search/`。硬件和负载会影响选择，`baseline` 表示没有候选稳定胜出。第二条命令覆盖错误输出、缺失样本、篡改反馈及回退逻辑。缺少真实权重切片时跳过两项测试。

## 从提案到判决

| 实验 | 如何验证 | 结果与限制 |
| --- | --- | --- |
| [九个投影](agent_mvp/edge_w4_suite.py) 与 [MLP](agent_mvp/edge_w4_mlp.py) | 两个随机种子，1、16、128 行，原生 W4 对照 FP32 | 离线包留有九投影摘要及 MLP 的输出和 FP32 参考，可重算 MLP 的 6 组误差。 |
| [模型提案](agent_mvp/layer_proposal.py) 与 [反馈](agent_mvp/edge_w4_agent.py) | Qwen 在限定候选中逐轮打分，下一轮读取上轮实测反馈 | 分块 8 因输出或缓存差异拒绝；32、16 依次通过。原始 [三轮请求和判决](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r12_agent/verified.json) 可复核。 |
| [文本回归](agent_mvp/edge_w4_text.py) | 中文、英文、Python 代码各 8 种前缀 | 固定分块 16 仅 18/24 完全一致。预填超过 16 时回退 64，保留四点卷积，24/24 与本机原版一致。这是针对已发现问题的回归测试。 |
| [进程复用](agent_mvp/edge_w4_resident.py) | 同一层、同一配置，英文 22 token 的 8 种切分合计，预热后轮换测量 6 轮 | 八个进程 1.972 秒；单进程含加载 1.104 秒；常驻复用 0.514 秒。包括 CPU 状态、通信和校验，不能当作整模吞吐。 |
| [连续两层](agent_mvp/edge_w4_two_layers.py) | 第 0 层 BF16、第 1 层原生 W4 投影，两层分别维护缓存 | 两层增量模式 24/24 通过，最差单 token 相对 L2 为 0.749%。独立 CPU 参考的第 0 层使用整段预填。 |
| [源码实验](agent_mvp/edge_w4_native_agent.py) | 定位 `W4Execution::forward`，生成并检查 [补丁](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r18_native/candidate.patch)，隔离编译原版和候选 | 二维张量跳过同形视图。54 组输出摘要均一致，但两组速度变化 +2.045%、−6.536%，存在单项退化，拒绝。见 [原始计时](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r18_native/samples.json)。 |

源码实验对每个投影、每个种子交替执行 4 对独立进程。每个进程每种行数预热 10 次，测量 9 组、每组 20 次前向后同步。取进程内中位数，再按行数和投影做配对判决。内部要求：输出摘要一致、相对 L2 不超过 1%，综合速度增益至少 3%，任一测试项耗时退化不超过 3%，至少三分之二的配对达到门槛。两个种子须分别通过。以上是项目内部标准。

## 代码与环境边界

- 基于 [InfiniLM 固定版本](https://github.com/InfiniTensor/InfiniLM/tree/a9bb25572831ecc299b6f3c8af178f4e62970c8f)。[原生测试入口](native/) 调用 `W4Execution`，使用 NVIDIA Marlin。构建记录对应 RTX 4060 Laptop，单卡测试构建省略未调用的分布式入口。仓库中没有上游完整代码或预编译二进制。
- 权重来源为 [Qwen3.8-27B-AWQ 社区量化版本](https://www.modelscope.cn/models/bchen61/Qwen3.8-27B-AWQ)，固定修订 `687c9f992120467f0b0a1b026697b3588921eee0`。布局转换代码见 [awq_layout.py](agent_mvp/awq_layout.py) 和 [mixed_awq.py](agent_mvp/mixed_awq.py)。三个 `.public.zip` 仅含 CPU 参考输出、测试激活和结果元数据；原始实验记录保留源包摘要，复核代码另校验公开精简包摘要。
- 模型选择来自 C500 主机 CPU 对 64 层文本模型的打分，W4 权重在 CPU 上解包为 BF16。该运行环境使用 Transformers 5.17.0，与上面的本机离线复核环境分开。三轮通过请求和响应文件交接。分块回退、进程复用和 C++ 候选规则由开发者实现，模型没有直接生成或执行任意代码。
- 若需重做原生实验，需另行准备上游源码、固定权重和索引、MSVC/CUDA、InfiniRT、InfiniOps 以及开发机构建依赖。先将 `native/*.cpp` 放入上游 `InfiniLM/test/native/`；[`build_stream.cmd`](_review_build/w4_cuda/build_stream.cmd) 记录开发机所用路径。`--measure` 依赖已准备的 `resident` 对象和两套完整测试输入；公开版默认走离线复核，不含这些本机依赖。
