# InfiniLM 边端推理引擎自主进化智能体

2026 秋季启元人工智能大赛 · 智能体赛道 · 赛题二

本项目让 **Qwen3.8-27B** 根据实测反馈选择推理优化方案，再由程序验证输出、测量性能并决定是否保留。C500 上，模型选出的向量解包配置让四个短请求的耗时下降 **31.23%**，另三道独立多步题下降 **35.73%**。这是 Transformers + Triton 的开发实验。另一条路线已用 InfiniLM `W4Execution` 完成混合推理。两条路线都尚未通过组委会指定边端设备验收。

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

## C500 上的自主选择和独立复测

1. [控制题](agent_mvp/artifacts/c500_holdout_20261226/generation.jsonl)：核对 64 层、67 个分片、346 个量化模块，模型分别答出 `42`、`北京`、`Paris`、`3`。
2. [投影搜索](agent_mvp/artifacts/c500_vector_20261226/)：在五种投影形状上，45 组融合 GEMV 计时未达门槛，部分输出发生变化。25 组向量解包计时通过，解包值与矩阵乘输出均一致。原始 `task.py` 保留了当时的实验路径，仅用于追溯。
3. [模型打分](agent_mvp/artifacts/c500_vector_20261226/r30_c500_01/rank.json)：把三种配置的五项耗时之和写入提示，A、B、C 分别为 1152.9、1154.7、1122.0 微秒。模型比较三个选项的 logits，选 C（`pack=512, num_warps=4`）。[执行程序](agent_mvp/c500_evolve.py)逐字节对照 346 个模块再计时。

| 预热后交替测 9 对 | 原版 | 向量解包 | 耗时下降 | 达标对数 |
| --- | ---: | ---: | ---: | ---: |
| [四个短请求](agent_mvp/artifacts/c500_vector_20261226/r30_c500_01/samples.json) | 1.5679 s | 1.0783 s | 31.2282% | 9/9 |
| [逆序、中文复述、Python 列表](agent_mvp/artifacts/c500_vector_20261226/r31_long01/trials.jsonl) | 7.7356 s | 4.9714 s | 35.7333% | 9/9 |

表中为各请求耗时中位数之和，计入分词、生成和同步，排除模型加载、打分和预热。独立三题各生成 7、16、22 个 token（包括结束符），两侧每轮均与预期答案和完整 token 序列一致。接受条件为整体速度提升至少 3%，至少 6/9 对达到 3%，且没有单题耗时中位数上升超过 3%。这些是小样本开发数据，不能叠加，也不能代表通用精度或正式成绩。权重以 W4 保存，运行时仍须解包到临时 BF16，再执行 GEMM。

单独离线复核用 `python agent_mvp/c500_replay.py`。要在另一台单卡 MetaX C500 重测，需另备固定版本原始文本分片和 `mixed_awq.py` 的 67 分片导出，设置 `C500_SOURCE`、`C500_MIXED` 分别指向这两个目录。实测环境为 Python 3.12.11、PyTorch 2.10.0+metax3.8.4.1、Triton 3.6.0、Transformers 5.17.0；不要用离线复核的 `requirements.txt` 覆盖它。以下命令在仓库根目录执行，要求两个输出目录均不存在：

```bash
repo="$PWD/agent_mvp"
mkdir short-run && (cd short-run && python "$repo/c500_evolve.py" "$repo/artifacts/c500_vector_20261226/vector01/probe.json")
mkdir long-run && (cd long-run && python "$repo/c500_long.py")
```

短题重测读取随仓库发布的固定投影反馈并重新打分；长题独立使用已核验的历史 C 策略，不读取新短题的输出。实际显卡耗时会变动。

### 原生 MetaX 解包：无卡预检

[原生实现](agent_mvp/infinilm_patch/metax_provider/provider.maca)保留逐元素解包，并增加每线程解包一个 32 位字（8 个 W4 值）的入口。二者都使用 InfiniOps BF16 GEMM。用 Linux、g++ 和 Python 即可单独检查索引：

```bash
python agent_mvp/infinilm_patch/metax_provider/check_words.py
```

该检查从源码提取两个内核，用 `float` 模拟 BF16，12 种形状共比对 3,335,920 个值并检查尾部越界。另在无卡 C500 实例上用 MACA、`mxcc` 和 MetaX PyTorch 编译通过，两个动态接口加载和空指针拒绝检查通过。**尚无这版内核的显卡精度或性能结果，也未接入 InfiniLM 整模执行。**

`SDK` 指向含 `InfiniRT/` 和 `InfiniOps/` 源码的父目录，`C500_MIXED` 指向前述混合权重导出。以下命令会新建 `native-build/`，核对动态库摘要、导出名和五个投影的索引，不读取权重张量：

```bash
audit=agent_mvp/artifacts/qwen38_ct_awq_full_verify_20261222.json
python agent_mvp/c500_native_compare.py native-build "$C500_MIXED" "$audit" --build-from "$SDK"
```

后续再次预检可去掉 `--build-from "$SDK"`；仅在单卡 C500 上显式追加 `--run` 才会测量，结果写入当前目录的新文件 `trials.jsonl`。两种原生实现分别和模型选择的 Triton `(512,4)` 比较，逐投影检查解包摘要、1/16/128 行输出字节和相对误差，合格后才进行 9 轮配对计时，初选通过还会更换随机种子复测。

### InfiniLM 单投影构建

[MetaX 补丁](agent_mvp/infinilm_patch/metax_awq.patch)为 InfiniLM `W4Execution` 增加一条显式开启的路径。构建脚本将补丁应用到副本，定义 `INFINILM_METAX_AWQ`，直接读取 AWQ 权重，调用逐字解包和 InfiniOps GEMM。当前只覆盖无偏置的 BF16 AWQ GEMM、G128、`alpha=1`，不支持图捕获。关闭开关时，两个文件的预处理结果与上游一致。

在 Linux 上准备 Git、g++、nm、MACA 3.8.4 和 MetaX PyTorch。`SDK` 下需有 `InfiniLM/`（`a9bb25572831ecc299b6f3c8af178f4e62970c8f`）、`InfiniRT/`、`InfiniOps/`、`InfiniCCL/` 源码。若缺少 JSON 和 spdlog 子模块，追加 `--include` 指定同时含 `nlohmann/` 与 `spdlog/` 的目录。

```bash
python agent_mvp/infinilm_patch/metax_provider/build_smoke.py "$SDK" smoke-build
```

输出目录须不存在。脚本检查链接符号并启动 `w4_smoke`，输出 `LINK_ONLY`。[构建记录](agent_mvp/artifacts/c500_native_20261226_r33/result.json)中 `device_run` 为 `false`，仅证明程序可构建和启动。后续在单卡 C500 上运行 `./smoke-build/w4_smoke --run`，才会通过 `W4Execution` 对两组不同零点和缩放值做合成投影，逐字节检查 1、16、128 行的输出。该测试无需模型，不衡量整模型性能。

### r34：桥接验证

[桥接库](agent_mvp/infinilm_patch/metax_provider/w4_bridge.cpp)借用 PyTorch 的输入、权重和输出缓冲区，调用 InfiniLM 的 `W4Execution`。已在无卡环境用 20 个对象文件[链接并加载](agent_mvp/artifacts/c500_native_20261226_r34/result.json)，空指针被拒绝。r34 复用的是重新构建的 `w4_smoke`，可执行文件摘要以桥接记录内的 `smoke.executable` 为准。

[CPU 字节审计](agent_mvp/artifacts/c500_native_20261226_r34/bytes.json)覆盖 346 个量化模块的 1,320 个 AWQ 字段，共 11,829,637,120 字节，逐字段匹配 CT 审计摘要。其余 507 个 BF16 字段只核对索引、键名和类型。离线 `verify.py` 核对记录摘要并从字段形状重算字节数，不含权重。**尚无本版本的 C500 显卡前向结果。**

沿用上面的 `SDK`、`C500_MIXED`、`audit` 和 `smoke-build`。构建新目录时，缺少头文件可同样指定 `--include`。以下预检不执行显卡计算；加 `--check-bytes` 才会重新读取全部 AWQ 字节。

```bash
python agent_mvp/infinilm_patch/metax_provider/build_bridge.py "$SDK" smoke-build bridge-build
python agent_mvp/c500_bridge.py "$C500_MIXED" "$audit" --smoke smoke-build --bridge bridge-build
```

仅在单卡 C500 上执行下列命令。它先核验构建并自动执行三组合成样例，通过后才检查第 1 层 Q、V、out、gate、down 和合并 QKV（5120 × 10240），每项覆盖 M=1、16、128。输出文件必须不存在。

```bash
python agent_mvp/c500_bridge.py "$C500_MIXED" "$audit" --smoke smoke-build --bridge bridge-build \
  --run --projection all --output bridge-result.json
```

先核对解包权重摘要，再用相同输入比较桥接输出与 Triton `(512,4)` 解包加 BF16 矩阵乘的输出。要求 BF16 字节完全一致，两路相对 FP32 参考的整批和最差单行相对 L2 都小于 1%。每次桥接调用会新建 Runtime，仅判正确性。上面的独立算子计时不经过桥接，不能作为整模或指定边端设备成绩。

## 64 层文本生成和本机自主优化

历史实验在 8 GB RTX 4060 Laptop 上运行。346 个 W4 模块使用 InfiniLM 的 `W4Execution`，高精度投影、注意力状态和选词在 CPU 上计算。

模型的量化权重在拆分 Q/K/V 后对应 440 次原生投影。每次前向流式加载约 11 GiB 的 AWQ 数据。程序将 1,320 个权重字段逐个与 C500 布局报告的摘要核对。第 0 层、全注意力的 Q/K/V 和词表等保留检查点原有 BF16 精度。独立控制题的结果如下。

| 输入 | 本机贪心生成 | 参考结果 |
| --- | --- | --- |
| [19 + 23，只回答整数](agent_mvp/artifacts/edge_w4_decoder_local_20261226_r25_stack/integer.json) | `[19, 17, 248046]`，即 `42` 和停止标记 | 与 C500 历史生成的三个 token 一致 |
| [同一算式的四选一题](agent_mvp/artifacts/edge_w4_decoder_local_20261226_r25_stack/letter.json) | `[33]`，即 `B`，限一个 token | 与 C500 控制题首选一致 |

这两种问法检查生成和选词流程，不构成模型精度评测。每轮对比先检查生成 token、全部 64 层输出、完整词表分数和最终缓存摘要。每个请求清空推理缓存；常驻的投影权重可以跨请求复用。两种策略预热后在同一进程轮换先后顺序，测 9 对。测速含分词、生成、CPU/GPU 间传输和摘要记录，不含初始模型校验、权重转换、模型选策略和程序启动。原方案仍逐投影加载，预热后的常驻权重在两侧计时期间都占用显存。

[本机模型的打分记录](agent_mvp/artifacts/edge_w4_decoder_local_20261226_r26_evolve/rank.json)选择 B：常驻第 1 至 8 层的 W4 投影。两份请求合计的耗时中位数由 **48.224 秒降至 43.130 秒**，下降 **10.56%**，9/9 对达到至少 3% 的速度提升。整数题中位数 33.522 → 29.782 秒，选择题 14.581 → 13.341 秒。可查看[原始计时](agent_mvp/artifacts/edge_w4_decoder_local_20261226_r26_evolve/samples.json)和[判决](agent_mvp/artifacts/edge_w4_decoder_local_20261226_r26_evolve/result.json)。此对比限于上述两个短请求的预热后结果。

下一轮模型根据上轮反馈选择对全部流式读取复用主机缓冲区。[补丁生成器](agent_mvp/edge_w4_patch.py)让已有的缓冲区路径保留第 1 至 8 层常驻策略。[同轮对照](agent_mvp/artifacts/edge_w4_decoder_local_20261226_r27_patch/result.json)从 42.523 秒降至 34.671 秒，9/9 对达标。离线复核会重建补丁、检查构建记录并重算配对结果，不会编译二进制。

离线重判：`python agent_mvp/edge_w4_stack.py`、`python agent_mvp/edge_w4_evolve.py` 和 `python agent_mvp/edge_w4_patch.py`。要在同构开发环境重测，先按文末准备原生依赖和模型，再运行：

```powershell
python -B _review_build/ms-687c9f99/fetch_full.py
python -B agent_mvp/edge_w4_stack.py --exe _review_build/w4_cuda/tune/test_w4_projection.exe --output _review_build/my-generation
python -B agent_mvp/edge_w4_evolve.py --exe _review_build/w4_cuda/tune/test_w4_projection.exe --output _review_build/my-policy
```

第一行会按固定版本下载约 21 GB 的文本分片及配置。转换另外占用约 12 GB，需预留磁盘空间。第二行独立重做控制题；第三行读取仓库中保存的生成记录作为基准，在本机重新打分和测速。新程序同时支持 `--stack` 和 `--tune`，记录的两个历史二进制文件摘要不同。使用现有单卡构建环境可通过 `_review_build/w4_cuda/build_tune.cmd` 构建；公开仓库不附本机编译缓存或 DLL。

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
- 早期分块实验使用 C500 主机 CPU 和 Transformers 5.17.0 打分，W4 权重在 CPU 上解包为 BF16。后续的权重调度实验使用本机 64 层混合推理打分。模型只能从列出的候选中选择，分块回退、进程复用和 C++ 修改规则由开发者实现。
- 若需重做原生实验，需另行准备上游源码、固定权重和索引、MSVC/CUDA、InfiniRT、InfiniOps 以及开发机构建依赖。先将 `native/` 中的 `.cpp` 和 `.hpp` 放入上游 `InfiniLM/test/native/`；[`build_stream.cmd`](_review_build/w4_cuda/build_stream.cmd) 和 [`build_mlp_pair.cmd`](_review_build/w4_cuda/build_mlp_pair.cmd) 记录开发机所用路径。`--measure` 依赖已准备的 `resident` 或 `mlp` 对象和两套完整测试输入；公开版默认走离线复核，不含这些本机依赖。
