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

最后出现 `PASS: offline evidence replay only` 表示保存的证据通过复核。输出中的 `Native patch ... accepted: False` 是预期结果：程序正确拒绝了不稳定的改动。复核使用已记录的模型回复和计时，不会下载权重、启动云主机或重测 GPU 性能。

想在自己的 CPU 上**实际运行一次优化循环**，可再执行：

```bash
python agent_mvp/w4_search.py --device cpu
python -m unittest discover -s agent_mvp -p "test_*.py"
```

第一条命令生成合成 W4 输入，实测不同解包和分块实现，将候选代码、误差、计时和判决写入 `agent_mvp/artifacts/w4_search/`。硬件和负载会影响选择，`baseline` 表示没有候选稳定胜出。第二条命令覆盖错误输出、缺失样本、篡改反馈及回退逻辑。缺少真实权重切片时跳过两项测试。

## 中期报告与证据对应表

| 报告内容 | 代码与实验记录 | `python verify.py` 复核范围 |
| --- | --- | --- |
| 一、二：C500 调参和独立复测 | [模型回复](agent_mvp/artifacts/c500_tuning_20261218/generation.jsonl)、[候选与计时](agent_mvp/artifacts/c500_tuning_20261218/tuning/)、[调参逻辑](agent_mvp/qwen_agent.py) | 用原回复重新生成两个候选和补丁，核对反馈与输出摘要，按 9 轮配对计时重判。`num_warps=2` 入选，4 淘汰；种子 46 复测单个 K 投影延迟下降 **7.1472%**。 |
| 三：64 层文本模型 | [加载与生成记录](agent_mvp/artifacts/c500_mixed_runtime_20261223_r4/)、[运行入口](agent_mvp/c500_mixed_text.py) | 核对代码摘要、67 个分片、346 个量化线性层、1,320 个 AWQ 和 507 个 BF16 张量的匹配计数。固定题 `19 + 23` 在两次运行中的提示摘要与输出 token 一致，均答 `42`。仅为控制题。 |
| 三：InfiniLM 权重映射 | [AWQ 补丁](agent_mvp/infinilm_patch/qwen35_awq.patch)、[映射测试](agent_mvp/infinilm_patch/result.json)、[混合布局](agent_mvp/artifacts/mixed_awq/)、[逐模块记录](agent_mvp/artifacts/qwen38_ct_awq_full_verify_20261222.json) | 核对补丁摘要、12 个匹配张量、25 项异常拒绝记录及 346 个模块拆分后的 440 个投影。完整权重比对需自备模型。 |
| 四：C500 动态解包对照 | [实现](agent_mvp/infinilm_patch/metax_provider/)、[正确性](agent_mvp/artifacts/metax_provider_dynamic_qkvz_correctness_20261219.json)、[配对计时](agent_mvp/artifacts/metax_provider_dynamic_qkvz_benchmark_20261219.json) | 核对 Q、K、V、Z 权重和输出摘要，重算中位数与判决。单行 Q 从 88.62 增至 217.88 μs，保留基线。两份记录删去构建日志，`original_sha256` 对应删减前的文件。 |
| 五：本机原生 W4 九投影 | [种子 46](agent_mvp/artifacts/edge_w4_suite_20261224/)、[种子 97](agent_mvp/artifacts/edge_w4_suite_20261224_seed97/)、[测试程序](agent_mvp/edge_w4_suite.py) | 从 18 份 `result.json` 汇总 54 组已记录误差并复算计时中位数，最大单行相对 L2 为 0.2558%。不含九投影完整输出和 FP32 参考。 |
| 五：合并 QKV 和 Z | [配对实验](agent_mvp/edge_w4_pair.py)、[两次判决](agent_mvp/artifacts/edge_w4_pair_20261224_r2/summary.json) | 比较两侧输出摘要，重算延迟分别增加 **0.79%**、**1.75%**。两侧均在数值容差内，但输出未逐字节一致，拒绝合并。 |
| 五：完整 MLP 链路 | [原生输出、FP32 参考和计时](agent_mvp/artifacts/edge_w4_mlp_20261224/)、[测试程序](agent_mvp/edge_w4_mlp.py) | 从原生 BF16 输出与 FP32 参考直接重算 6 组误差，核对重复输出摘要与计时。 |

**如何读 7.1472%：** 先对 1、16、128 行各取 9 轮延迟中位数，再对三种行数等权平均，最后计算 `1 − 候选平均延迟 / 基线平均延迟`。测量对象是第 4 层（索引 3）的 K 投影解包与 BF16 矩阵乘法，不能外推为整模加速。

**历史版本：** `c500_tuning_20261218/tuning/baseline.py` 是当时的 `c500_awq.py`；`c500_mixed_runtime_20261223_r4/c500_text.py` 是 12 月 23 日使用的版本。归档脚本用于核对源码，主目录版本已继续开发。若在独立环境重建历史运行，请按对应的 `environment.json` 或 `load.json` 选版本。`qwen35_awq.patch` 和 [qwen35_mixed.patch](agent_mvp/infinilm_patch/qwen35_mixed.patch) 分别基于同一上游提交，**分开检验，不叠加应用**。

## 从提案到判决

| 实验 | 如何验证 | 结果与限制 |
| --- | --- | --- |
| [模型提案](agent_mvp/layer_proposal.py) 与 [反馈](agent_mvp/edge_w4_agent.py) | Qwen 在限定候选中逐轮打分，下一轮读取上轮实测反馈 | 分块 8 因输出或缓存差异拒绝；32、16 依次通过。原始 [三轮请求和判决](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r12_agent/verified.json) 可复核。 |
| [文本回归](agent_mvp/edge_w4_text.py) | 中文、英文、Python 代码各 8 种前缀 | 固定分块 16 仅 18/24 完全一致。预填超过 16 时回退 64，保留四点卷积，24/24 与本机原版一致。这是针对已发现问题的回归测试。 |
| [进程复用](agent_mvp/edge_w4_resident.py) | 同一层、同一配置，英文 22 token 的 8 种切分合计，预热后轮换测量 6 轮 | 八个进程 1.972 秒；单进程含加载 1.104 秒；常驻复用 0.514 秒。包括 CPU 状态、通信和校验，不能当作整模吞吐。 |
| [连续两层](agent_mvp/edge_w4_two_layers.py) | 第 0 层 BF16、第 1 层原生 W4 投影，两层分别维护缓存 | 两层增量模式 24/24 通过，最差单 token 相对 L2 为 0.749%。独立 CPU 参考的第 0 层使用整段预填。 |
| [源码实验](agent_mvp/edge_w4_native_agent.py) | 定位 `W4Execution::forward`，生成并检查 [补丁](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r18_native/candidate.patch)，隔离编译原版和候选 | 二维张量跳过同形视图。54 组输出摘要均一致，但两组速度变化 +2.045%、−6.536%，存在单项退化，拒绝。见 [原始计时](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r18_native/samples.json)。 |
| [同进程复测](agent_mvp/edge_w4_paired.py) | 同一组权重轮换运行原版、相同原版对照和候选；另测完整 MLP | [60 组输出一致](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r19_paired/result.json)，九投影速度变化 +0.426%、−0.684%，仍拒绝。独立的 [gate/up 合并实验](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r19_paired/mlp_control.json) 在两组输入分别有 7,655、7,634 个 BF16 值不同，即使误差在容差内也拒绝。 |

源码实验对每个投影、每个种子交替执行 4 对独立进程。每个进程每种行数预热 10 次，测量 9 组、每组 20 次前向后同步。取进程内中位数，再按行数和投影做配对判决。内部要求：输出摘要一致、相对 L2 不超过 1%，综合速度增益至少 3%，任一测试项耗时退化不超过 3%，至少三分之二的配对达到门槛。两个种子须分别通过。以上是项目内部标准。

## 多请求合批：同一批固定输入要跑多久

[调度代码](agent_mvp/edge_w4_batch.py) 把不同请求的投影放在一起计算，卷积历史和递归状态仍按请求保存。每步轮换请求顺序，已完成的请求退出。预热一次后交错测量 9 轮。每轮都比对完整输出、逐帧门控和最终缓存的摘要；两层实验还核对第 0 层输出和缓存。下表为本机 RTX 4060 Laptop 和两线程 CPU 的**整组增量解码耗时中位数**，不含加载和预填。

| 范围与增量 token 数 | 逐路 | 仅第 1 层合批 | 两层合批 | 最后一种可用方式相对逐路 |
| --- | ---: | ---: | ---: | ---: |
| [第 1 层，三条文本，65](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r20_batch/result.json) | 0.351 s | 0.261 s | — | 1.3464×，9/9 轮达标 |
| 第 1 层，24 种前缀组合，335 | 1.915 s | 1.085 s | — | 1.7649×，9/9 轮达标 |
| [第 0–1 层，前缀 1/4/7，65](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r21_batch_layers/result.json) | 2.530 s | 2.405 s | 2.050 s | 1.2339×，9/9 轮达标 |
| 第 0–1 层，前缀 15/16/17，29 | 1.124 s | 1.090 s | 0.922 s | 1.2192×，8/9 轮达标 |

24 种组合来自中文、英文和代码各 8 种切分，其中 3 种只有预填，每批最多 16 路。两层中第 0 层用 CPU BF16，第 1 层用 InfiniLM 原生 W4 投影和 CPU 状态计算。边界组只合批第 1 层时，5/9 轮达到 3% 增益，未通过稳定性要求。两层都合批在两组中均通过。结果只覆盖固定输入，不代表单个用户的等待时间或整模生成速度，不能把各行加速比相乘。

单独重判可执行 `python agent_mvp/edge_w4_paired.py`、`python agent_mvp/edge_w4_batch.py`、`python agent_mvp/edge_w4_batch.py --two`。公开版根据已保存的摘要和逐轮计时做复核。重测合批需要另备真实权重切片、投影输入及本机常驻程序，在合批命令后追加 `--exe _review_build/w4_cuda/resident/test_w4_projection.exe --output 新目录`。

### 错峰请求：从空缓存开始，计入预填

[错峰测试](agent_mvp/edge_w4_arrivals.py) 按预定调度步加入请求。每条请求独立预填，之后只合批已就绪的单步解码。结束时校验并移除两层缓存。整组计时包含最终缓存摘要计算，不含模型加载、分词和最后拼接输出计算摘要的时间。请求完成时间从加入的调度步开始，到最后一步交付为止；到达间隔按步数固定，不模拟固定的每秒请求量。

| 输入 | 逐路中位数 | 合批中位数 | 总耗时下降 | 达到 3% 速度增益 |
| --- | ---: | ---: | ---: | ---: |
| 3 条请求，13 个预填和 64 个增量 token | 3.871 s | 3.467 s | 10.43% | 8/9 轮 |
| 4 条请求，含 1 条仅预填，49 个预填和 50 个增量 token | 4.439 s | 3.948 s | 11.07% | 9/9 轮 |

两组仍使用上述三条固定文本，分别试验不同前缀和到达顺序。7 次请求的完成耗时中位数均下降。任一请求中位数变慢超过 3%，即使整组更快也拒绝。运行 `python agent_mvp/edge_w4_arrivals.py` 可从 [调度表和逐轮计时](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r22_arrivals/samples.json) 重算 [判决](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r22_arrivals/result.json)。

### 模型根据错峰结果选择第 0 层预填分块

Qwen 根据上面两组实测耗时，从 8、16、32 中[选择分块 8](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r23_prefill/rank.json)。前缀较长时仍使用 64。本机逐项比对两层输出、门控和最终缓存，24 种切分中仅 14 种完全一致。`zh_4`、`en_4` 的输出没有变化，但第 0 层缓存与原版不同，只检查输出会漏掉这两项。程序[拒绝这个候选](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r23_prefill/result.json)，未测速。

执行 `python agent_mvp/edge_w4_prefill.py` 可从[逐项摘要](agent_mvp/artifacts/edge_w4_decoder_local_20261225_r23_prefill/checks.json)重新判定。只有 24 项全部一致后，程序才比较新分块与原有两层合批方案的错峰耗时。

程序把 10 项差异和其中两项仅缓存不一致的情况反馈给 Qwen，排除分块 8。模型在 16 和 32 之间[选择了 16](agent_mvp/artifacts/edge_w4_decoder_local_20261226_r24_prefill/rank.json)，[24 项全部一致](agent_mvp/artifacts/edge_w4_decoder_local_20261226_r24_prefill/checks.json)。下一步在同一个进程内交替测量，基线与候选都使用两层合批，只改变第 0 层短前缀预填分块。下表为本机整组耗时中位数。

| 错峰请求 | 原方案 64 | 候选 16 | 耗时变化 | 达到 3% 速度增益 |
| --- | ---: | ---: | ---: | ---: |
| overlap，3 条 | 3.672 s | 3.749 s | 增加 2.12% | 3/9 轮 |
| churn，4 条 | 4.293 s | 4.113 s | 减少 4.19% | 4/9 轮 |

两组均未达到至少 6/9 轮的稳定性要求，因此保留 64。执行 `python agent_mvp/edge_w4_prefill.py --retry` 可核对反馈、模型打分、[逐轮计时](agent_mvp/artifacts/edge_w4_decoder_local_20261226_r24_prefill/timing/samples.json)和[最终判决](agent_mvp/artifacts/edge_w4_decoder_local_20261226_r24_prefill/result.json)。

## 代码与环境边界

- 基于 [InfiniLM 固定版本](https://github.com/InfiniTensor/InfiniLM/tree/a9bb25572831ecc299b6f3c8af178f4e62970c8f)。[原生测试入口](native/) 调用 `W4Execution`，使用 NVIDIA Marlin。构建记录对应 RTX 4060 Laptop，单卡测试构建省略未调用的分布式入口。仓库中没有上游完整代码或预编译二进制。
- 文本推理与本机原生实验使用 [bchen61/Qwen3.8-27B-AWQ](https://www.modelscope.cn/models/bchen61/Qwen3.8-27B-AWQ)，固定修订 `687c9f992120467f0b0a1b026697b3588921eee0`。早期单 K 投影调参、四路映射和动态解包使用 [philbert440/Qwen3.8-27B-W4A16-AWQ](https://huggingface.co/philbert440/Qwen3.8-27B-W4A16-AWQ/tree/7908d42a71077a5e4dc458f273682b12dfe384a0) 的样本。二者都是社区版本。
- 布局转换代码见 [awq_layout.py](agent_mvp/awq_layout.py) 和 [mixed_awq.py](agent_mvp/mixed_awq.py)。三个 `.public.zip` 仅含 CPU 参考输出、测试激活和结果元数据；原始实验记录保留源包摘要，复核代码另校验公开精简包摘要。
- 模型选择来自 C500 主机 CPU 对 64 层文本模型的打分，W4 权重在 CPU 上解包为 BF16。该运行环境使用 Transformers 5.17.0，与上面的本机离线复核环境分开。三轮通过请求和响应文件交接。分块回退、进程复用和 C++ 候选规则由开发者实现，模型没有直接生成或执行任意代码。
- 若需重做原生实验，需另行准备上游源码、固定权重和索引、MSVC/CUDA、InfiniRT、InfiniOps 以及开发机构建依赖。先将 `native/` 中的 `.cpp` 和 `.hpp` 放入上游 `InfiniLM/test/native/`；[`build_stream.cmd`](_review_build/w4_cuda/build_stream.cmd) 和 [`build_mlp_pair.cmd`](_review_build/w4_cuda/build_mlp_pair.cmd) 记录开发机所用路径。`--measure` 依赖已准备的 `resident` 或 `mlp` 对象和两套完整测试输入；公开版默认走离线复核，不含这些本机依赖。
