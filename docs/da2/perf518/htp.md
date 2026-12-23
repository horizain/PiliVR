# 518 端侧推理第一阶段对照

本轮以 [`236de12`](https://github.com/horizain/PiliVR/commit/236de12e40b252e255066f5869b23e045c64aa19) 的 E4 W8A16 为基线，对应[第一阶段代码 `1a767fa`](https://github.com/horizain/PiliVR/commit/1a767fa9aa8883fc3574b535ea15b6e494ba61b9)。默认构建继续校验两份原始 context 的 SHA-256，优先尝试独立的输入和输出共享缓冲区，失败后回退到 RAW。两套 Attention 切分只在指定实验包里生效。保留此前的预读、归一化、时序、字幕和双眼绘制逻辑。

**两种分块方案在 38 帧对照中都复现了 E4 的原始深度，在连续 26 帧行人镜头中也复现了双眼 RGB。** 这项结果只验证了所选片段的离线画质。尚未在 PICO 4 Ultra 上执行，暂不能判断两套候选谁更快，也无法确认 30 fps、实际 DDR 流量和热稳态。

## 同片对照

| 构建参数 `--e4-trial` | 518 图 | 输入／输出 | 比较方法 |
| --- | --- | --- | --- |
| `raw` | E4 | 强制 RAW | 基线 |
| `shared` | E4 | 尝试 SHM | 与 raw 比较跨进程传输和整帧开销 |
| `heads2` | 三组双头 | 尝试 SHM | 与 shared 比较，每组独立处理两头 |
| `query128` | 五块 128 行加一块 138 行 | 尝试 SHM | 与 shared 比较，每块访问全部 K 和 V |

四包均启用原版 E4 448 作为对照。普通包同组内比较，诊断包另行比较。核对 `IO` 读数后才可归因于共享内存。若完全回退至 RAW，图切分仍可在相同 I/O 条件下比较。若中途发生回退，单独记录该窗口。

[普通包摘要](../results/htp518/packages.json)和[诊断包摘要](../results/htp518/packages-test.json)记录 APK、原生库、DEX、模型和片源摘要。每组中，相对 shared，raw 只替换 `libpilivr.so`，另两包只替换 518 context。相同签名和包名，安装会覆盖旧版。两组对照包都使用同一段 1920×1080、30 秒、900 帧片源，FFmpeg 检查 899 个帧间隔一致。片源从原 25 fps 演示视频重新定时，仅用于固定供帧。

## 量化图与内存

[构建器](../../../bench/da2_attention.py)校验 E4 518 context、QAIRT 生成的 C++ 图和权重文件，复用其量化参数与原始 MatMul、Softmax 参数。[分块代码](../../../bench/da2_attention.hpp)在 12 个 ViT Block 中切分 QKᵀ、Softmax、AV，再按原顺序拼回输出。未拆分 Softmax 的 778 个 Key，未更改 QKV 投影、Token 数、权重或分支标定。完整张量以 A16 计，峰值按单块分数张量计算。

| 518 方案 | 单块分数张量 | spillFillBufferSize（字节） | opDataSize（字节） | context（字节） |
| --- | ---: | ---: | ---: | ---: |
| E4 | 6.93 MiB | 8,978,432 | 5,447,168 | 27,930,624 |
| heads2 | 2.31 MiB | 8,912,896 | 5,598,464 | 27,987,968 |
| query128 | 1.23 MiB | 8,716,288 | 6,386,688 | 28,459,008 |

表中后三列来自 QAIRT 2.53 的 context 元数据及文件大小。高通编译器可能自行分块。相对 E4，两个候选的溢出缓冲区需求仅减少 64 和 256 KiB，算子数据分别增加 151,296 和 939,520 字节。三份图的 `constSize` 均为 25,440,256 字节，`ddrTensorSize` 均为 101,888 字节。这些静态分配量不能用来估计每帧访存次数或加速比。保留原图直到真机比较完成。

最初的 Query 方案为六块 128 行和一块 10 行。该图编译成功，x86 `libQnnHtp.so` 在首帧执行时收到 SIGSEGV。改为将尾部 10 行合入前一块后通过对照。未证明崩溃发生的底层原因。失败产物未打包。

## 离线画质结果

| 518 候选 | 原始深度逐字节一致 | 最大绝对误差 | 相邻帧变化误差 | 行人双眼 RGB 一致 |
| --- | ---: | ---: | ---: | ---: |
| [heads2](../results/htp518/heads2-summary.json) · [逐帧数据](../results/htp518/heads2-frames.csv) | 38/38 | 0 | 31 对均为 0 | 26/26 |
| [query128](../results/htp518/query128-summary.json) · [逐帧数据](../results/htp518/query128-frames.csv) | 38/38 | 0 | 31 对均为 0 | 26/26 |

两套候选分别用自己的深度输出重跑了行人片段。单眼 1920×1080，关闭插帧。完整报告与[原 E4 行人报告](../results/halo/walk-fixed-test.json)的 SHA-256 相同，双眼偏移跨度中位数均为 48.14 px。未检测到采样反转、极端步长或非局部取色。新旧日常 APK 解包后，除签名外，只有 AndroidManifest.xml 和 libpilivr.so 不同。[双眼报告及日常包校验摘要](../results/htp518/verification.json)

## 离线验证边界

- 对照集包含 [36 帧 518 输入](../results/perf518/inputs.csv)和行人镜头的 26 帧。使用已记录的 E4 深度、输入摘要和原生 NHWC RGB8，另重跑基线前 5 帧核对缓存。实验库在 x86 HTP 仿真执行，V69 context 另外编译并校验接口。
- 每个候选先取站台暗场、人群运动、公园、天空字幕、晚餐、工厂、行人各两帧，随后补齐行人第 38–63 帧。合计 6 个双帧片段和 1 个连续 26 帧片段。各场景按时间顺序计算，跨片段不做帧差。62 帧全部用于模拟驱动测试，其中 38 帧用于各候选的 x86 HTP 推理。
- [逐帧评分脚本](../../../bench/da2_attention_eval.py)比较未经归一化或时序滤波的 FP32 深度。先检查尺寸、非有限值和常量图，再逐帧比较文件 SHA-256。CSV 中 `temporal_mae` 是候选与 E4 的相邻帧深度变化之差的平均绝对值，每段首帧留空。31 对结果为 0 表明这些帧的变化与 E4 一致，实际视频闪烁程度仍需另测。
- [共享内存](../../../player/native/qnn_shared_io.h)使用两个不同的 FastRPC 缓冲区，`isSafeShareIO=0`，输入和输出不复用同一块地址。注册后直接打包 RGB，归一化在下一次同步推理前读完深度。可选的 `libcdsprpc.so`、分配、fd、注册或执行不可用时回退。释放顺序为先注销，再释放缓冲区，最后销毁 context。参见 [FastRPC 接口](https://github.com/quic/fastrpc/blob/master/inc/rpcmem.h)及[高通共享缓冲区说明](https://docs.qualcomm.com/nav/home/htp_shared_buffer_tutorial.html?product=924033590759186372)。
- [模拟驱动](../../../player/tests/QnnRuntimeTest.cpp)在 Linux ASan 和 UBSan 下覆盖 23 个用例。62 对缓存数据分别测试 SHM 和 RAW 的 RGB 打包与深度读取。模拟驱动只回送缓存预测，真实 FastRPC 权限、缓存一致性及驱动行为仍须上机确认。
- 原版 E4 在 Mesa GLES 回放 518 行人 26 帧与 448 车流 25 帧，完整双眼报告和上一轮逐字节一致。另通过 31 个 GLSL 变体、7 项 GLES 规则、7 项采集与计时解析测试、6 项输入打包、12 项时序、9 项 Stage B、4 个立体压力场景及空间深度单调性检查。

## 离线复现

在仓库根目录运行。Linux 需 QAIRT 2.53.0.261127 的 Python 环境、x86 工具链和 GLES。沿用[双眼回放的准备步骤](../../DA2_SBS.md)和[上次 CPU 对照](README.md)中的缓存。下例以 `DATA` 指向包含 `onnx`、`calib_data`、`eval_data` 的本地目录，`WALK` 指向包含 `frames.json`、视频路径和 `qnn` 的 E4 行人缓存。若已有原始 E4 生成文件，直接设置 `BASE` 并跳过第一条模型编译。请使用空的实验输出目录。

~~~bash
set -e
WORK=$(mktemp -d)
python bench/da2_qnn.py "$DATA" "$WORK/e4" --mode a16 --width 518
BASE="$WORK/e4/da2_518_a16"
python player/tests/qnn_runtime.py --cache "$DATA/eval_data" "$WALK"
python player/tests/video_timing.py
for plan in heads2 query128; do
  python bench/da2_attention.py "$BASE" "$WORK" "$plan"
  model="$WORK/$plan/da2_518_a16"
  result="$WORK/eval/$plan"
  python bench/da2_attention_eval.py "$model" "$DATA/eval_data" "$WALK" "$result"
  python player/tests/da2_halo_test.py "$WALK" --candidate "$result" --report "$result/stereo.json"
  cmp "$result/stereo.json" docs/da2/results/halo/walk-fixed-test.json
  install -D -m 644 "$model/da2_518_a16_htp_v69.bin" "bench/.cache/da2/e4_trials/$plan/da2_518_a16_htp_v69.bin"
done
~~~

默认 `sequence` 复现上述 38 帧。仅需快速检查时用 `--suite pairs`，完整 62 帧推理用 `--suite all`。两帧抽查不能用于完整行人回放。不同 GLES 驱动可能产生舍入差异。模型生成脚本依赖该版转换器的输出结构，遇到不同版本或不同量化图会停止。原始片源、生成的模型库、实验 context 和 APK 保留在本地。

Windows 构建用已有工具链和 `player/build/demo-clock.mp4`。若缺少已重新定时的片源，试验构建会先用 imageio-ffmpeg 生成。每次只替换指定的实验 APK，默认 E4 模型校验规则保持不变。

~~~powershell
foreach ($plan in 'raw','shared','heads2','query128') {
    bench\.venv\Scripts\python.exe player/build.py --e4-trial $plan
    bench\.venv\Scripts\python.exe player/build.py --e4-trial $plan --test
}
python player/tests/e4_trials.py
python player/tests/e4_trials.py --test
~~~

普通包路径为 `player/build/PiliVR-518-<方案>-30fps.apk`，诊断包为 `player/build/PiliVR-518-<方案>-30fps-test.apk`。日常包仍用 `python player/build.py` 构建，可用 `--qnn-raw` 单独关闭共享内存。日常包自带的演示片为 25 fps，不能用于验收真实 30 fps。

## 真机验收待办

1. 固定播放、单眼宽度、字幕和立体参数，关闭插帧。普通对照包开启「深度图 → 画中画」观察 [HTP、NPU、WAIT、RPC、VTCM、P95、IO](../../DA2_E4_BASELINE.md#无-adb-时检查-518-档)，再关闭预览做持续播放。
2. 等 ADB 恢复并安装匹配的诊断包后，可用 `python player/collect.py --e4-trial shared --depth 518` 做短窗口采集，分别替换方案名。校验已安装 APK 后才启动固定片源，沿用现有休眠检查。采集入口不安装 APK。设备执行、RPC、资源等待可能互相包含，不相加。
3. 比较各包的 RAW／SHM 状态、真实出帧、输入供给、HTP 和 PIPE 分位数、掉帧与 XR 实际提交。再用同一持续片源跑 15 分钟检查热稳态。30 fps 的帧间隔为 33.33 ms，需给无法重叠的工作留余量。只有深度和实际双眼画面通过、持续吞吐确有改善，才考虑调整默认模型。
