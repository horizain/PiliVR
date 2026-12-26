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
| `r6_export.py` | R6 ONNX 导出（自动剪除 `DualDPTAuxHead` + 注入 `LpNormalization` + 数学无损 `SmoothQuant-V` + 10 步闭环校验） |
| `r5_local_eval.py` / `run_r5v2_full_eval.py` | 160 帧闭环 QNN V69 编译与 `Blind-R5` / `long_q` / `sensorq` / `irr_drift` / HUD-Strobe 真 W8A16 评测引擎 |
| `eval_r6a.py` / `eval_r6b.py` | R6-A 与 R6-B 全自动导出、HTP V69 编译及 6 代同场真 W8A16 决选脚本 |

## 标准复现流程

1. **0-CU 本地 HTP V69 硬件门控**（在已加载 QAIRT `2.53.0.261127` 的 Linux/WSL 环境下）：
   ```bash
   python3 stage0_r6_gates_clean.py
   ```
2. **Colab T4 High-RAM 训练（以 R6-A 冠军为例，约 4.6 CU）**：
   ```bash
   python3 -u r6_colab_driver.py --mode r6a --init_dir /content/R5_v2 --warmup_steps 0 --joint_steps 1400 --qat_steps 600
   ```
3. **本地导出、160 帧闭环编译与全套真 W8A16 验收（0 CU）**：
   ```bash
   python3 -u eval_r6a.py
   ```
   > 编译 HTP V69 context 时严格仅使用 `--use_per_channel_quantization`，**禁止**传 `--use_per_row_quantization`。
