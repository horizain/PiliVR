# PiliVR DA2 R5 / R6 Reproducible Training, Export & W8A16 Evaluation Suite

本目录归档 PiliVR 深度模型 `R5.0 → R5_v2 → R6-A (冠军) → R6-B` 的核心训练、多教师蒸馏、ONNX 导出（含非对称 `K-L2Norm` 与无损 `SmoothQuant-V`）、0-CU HTP V69 硬件门控及 6 代真 W8A16 闭环评测代码。完整方法论、踩坑清单与 6 代实测结论见 [R5/R6 训练实战手册](../../docs/da2/r6/README.md)。

## 文件索引

| 脚本 | 职责 |
|---|---|
| `stage0_quant_audit.py` | 0-CU QNN HTP V69 逐层张量量化步长审计（定位 L03 K 37.7× 离群） |
| `stage0_r6_gates_clean.py` | 0-CU HTP V69 硬件门控（验证 SmoothQuant-V、12 层 K-L2Norm、4 端口跨帧注意力，拦截 `--use_per_row_quantization` Bug） |
| `r5_model.py` / `r5_export.py` | R5 骨干 QAT 封装、`r5_convgru_v2` 静态零泄漏时序头与原生分辨率 ONNX 导出 |
| `r5_teachers.py` / `r5_train.py` / `r5_refine_head.py` | R5.0 双教师（DA3-Base + VDA-Small）蒸馏与 R5_v2 时序头精调 |
| `r6_model.py` | R6-A（12 层非对称 `K-L2Norm` + 训练期 `DualDPTAuxHead`）与 R6-B（4 端口 84-Token 跨帧注意力）统一架构 |
| `r6_teachers.py` / `fetch_r6_models.py` | DA3-Base（含单帧与真 8 帧多视角 + OOM 递归兜底）与 VDA-Small 离线蒸馏及依赖锁定 |
| `r6_train.py` / `r6_colab_driver.py` | R6-A / R6-B 端到端 Colab T4 High-RAM 并发驱动与双点位（`pre_qat` + `best_qat`）训练 |
| `r6_probe.py` | 为每组检查点生成 10 步 PyTorch 探针，也可补齐旧归档 |
| `da2_paths.py` / `model_pipeline.py` / `artifact_cache.py` | 数据目录、导出和编译流程、基于内容的缓存校验 |
| `r6_export.py` | R6 ONNX 导出（自动剪除 `DualDPTAuxHead` + 注入 `LpNormalization` + 数学无损 `SmoothQuant-V` + 10 步闭环校验） |
| `r5_local_eval.py` / `run_r5v2_full_eval.py` | 160 帧闭环 QNN V69 编译与 `Blind-R5` / `long_q` / `sensorq` / `irr_drift` / HUD-Strobe 真 W8A16 评测引擎 |
| `eval_r6a.py` / `eval_r6b.py` | R6-A 与 R6-B 全自动导出、HTP V69 编译及 6 代同场真 W8A16 决选脚本 |

## 标准复现流程

以下本地命令在仓库的 `bench/da2_r6` 目录运行。脚本从当前检出版本导入。训练数据、权重、评测基线、QAIRT 和本地共享库需另备。默认数据根目录是与仓库同级的 `PiliVR_DA2_Opt`，也可以指定一份可写副本。

```bash
export PILIVR_DA2_ROOT=/data/PiliVR_DA2_Opt
export QNN_SDK_ROOT=/opt/qairt/2.53.0.261127
export PATH="$QNN_SDK_ROOT/bin/x86_64-linux-clang:$PATH"
export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$QNN_SDK_ROOT/lib/python:${PYTHONPATH:-}"
```

Linux/WSL 本地 Python 环境需有 NumPy、OpenCV、onnx、onnxruntime、safetensors。编译另需 QAIRT 的 Python 依赖和 clang++。可设置 `PILIVR_QNN_STAGE` 指向空间充足的临时目录。只做 ONNX 导出时可省略 SDK。

### 1. 准备输入

下表中的相对路径均从 `PILIVR_DA2_ROOT` 开始。每个阶段还需要它之前的产物。

| 阶段 | 额外输入 |
|---|---|
| 导出 | `r3_depth_1224/joint/onnx/da2_vits_518x294_fused_fp32.onnx`、`r5_depth_1225/r5_calib_clips/*.npz` 和训练解包目录 |
| 编译 | `calib_data/raw_u8_518x294/*.raw` 共 20 帧，校准 NPZ 共提供 140 帧（每段最多 4 帧），`colab_m1_1224/diverse/u1/qnn/{io.yaml,htp.json}` |
| 评测 | `r5_depth_1225/{qnn_seq_runner.so,blind_r5_cache,stage0,baselines,eval_r5,eval_r5v2}`，Blind 片段要有同名 JSON。另需 `r4_depth_1225/{host/replay.so,h976/replay.so,sensor4.npz,physical4.py,gt_metrics.py,motion_truth.py,R4-review}` 和 `next_depth_1224/replay_cache`（含 long_q 计划引用的片段和 cadence Dancers） |
| 可选的训练前门控 | `python3 stage0_r6_gates_clean.py` 另需 `r5_depth_1225/R5_main` 的 ONNX、QNN 元数据和 `workdir.txt` 指向的编译目录 |

### 2. 在 Colab T4 High-RAM 训练

已有检查点可跳到下一步。把本目录中的 `fetch_r6_models.py`、`r5_{model,teachers,train}.py`、`r6_{model,teachers,train,probe,colab_driver}.py` 放在 `/content`。同时从数据根目录复制以下外部依赖到 `/content`。

- `r5_depth_1225/{r5_acquire.py,r5_manifest.json}`
- `r4_depth_1225/{nyu.py,groundtruth.py,motion_truth.py}`
- 将 `r5_depth_1225/R5_v2/{backbone,head}.safetensors` 放在 `/content/R5_v2/`。

环境需要 CUDA PyTorch、Transformers、safetensors、OpenCV（含 FFmpeg）、NumPy、SciPy、h5py、requests 和 Git。模型下载版本见 `fetch_r6_models.py`。准备阶段默认限时 7200 秒，可用 `--prepare-timeout` 调整。缺文件、子进程失败、未生成完成标记或超时会中止，日志见 `/content/r6_*.log`。

```bash
cd /content
python3 -u r6_colab_driver.py --mode r6a --init_dir /content/R5_v2 \
    --warmup_steps 0 --joint_steps 1400 --qat_steps 600
```

将产出的 `r6a_bundle.tar.gz` 解包到本地 `$PILIVR_DA2_ROOT/r6_depth_1225/`。R6-B 以 R6-A 为初始权重，使用 `--mode r6b --multiview 8`。每个候选目录包含 `backbone.safetensors`、`head.safetensors`、`config.json`、`best_dev.json` 和该组权重独立生成的 `probe.npz`。

### 3. 用本地检查点导出、编译和评测

旧归档若缺少 `pre_qat/probe.npz`，可在副本上用原始基座和该检查点重新生成。以下命令需要 PyTorch、Transformers、safetensors、NumPy。输入只读取 RGB，深度和状态均重新计算。基座取自 `fetch_r6_models.py` 锁定版本的 `Depth-Anything-V2-Small-hf`。

```bash
run="$PILIVR_DA2_ROOT/r6_depth_1225/R6_A"
python3 r6_probe.py "$run/pre_qat" --base-model /data/Depth-Anything-V2-Small-hf \
    --frames "$run/probe.npz"
```

按需要选择下面一条命令。默认检查点路径如上，可通过 `--run-dir` 指向其他副本。导出和编译产物写入各个候选目录，全量评测结果写入 `$PILIVR_DA2_ROOT/r6_depth_1225/eval_r6a`。评测 R6-B 时使用 `eval_r6b.py`，六代对比读取 R6-A 完整评测写入的 `eval_r6a/winner.json`。旧归档只有一个盲测候选时，可自动识别该候选。

```bash
python3 -u eval_r6a.py --export-only   # 导出并验证 pre_qat 和 QAT
python3 -u eval_r6a.py --prepare-only  # 再编译两个 160 帧闭环 W8A16 上下文
python3 -u eval_r6a.py                 # 再跑 long_q、sensorq 和胜出模型的盲测、漂移、HUD/Strobe
```

导出时检查 10 步 PyTorch/ONNX 闭环，深度和状态的最大绝对误差均须小于 `0.006`。缺少探针、数据非有限或超差均会报错。V69 编译只启用 `--use_per_channel_quantization`，禁止启用 `--use_per_row_quantization`。

缓存通过旁边的 `*.cache.json` 校验输入文件内容、运行参数和输出摘要。只有旧结果文件时，首次运行会重新生成产物。请用数据副本保留历史结果。

### 回归测试

在本目录执行 `python3 -m unittest discover -s . -p 'test_r6*.py' -v`。测试使用临时文件和短生命周期的子进程，不下载数据或启动训练。进程组相关用例在 Linux/WSL 上运行。训练探针回归需要 CPU 版或 CUDA 版 PyTorch，缺少时该项会跳过。
