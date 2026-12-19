# 深度模型二次训练（Colab）可行性评估

> **真机更新**　[首轮评测](PICO_DEPTH_BENCHMARK.md) 后，优先评估 ZipDepth 在目标片源上的表现。若时序和边界处理仍无法满足要求，再把轻量模型作为待微调对象。尚未使用 Colab 机时。

> 问题：挑一个基础深度模型，用 Google Colab 的 GPU 做二次训练，是否可行？
> 结论：**技术上可行、成本很低；但它应该是「零样本评测之后」的可选优化，不是第一步。**

## 1. 结论

- **可行**：DA2-Small（24.8M）这类模型很小，免费档 Colab（T4 16GB 左右）开 AMP + gradient checkpointing 就能跑
  518×518 / batch 4–8 的微调；LoRA / 只训 DPT head 更省。
- **先别急着训**：先完成「Unity 环境 + 真机测速 + 零样本质量评测」。如果零样本在真实 B 站片源上已经够用，
  二次训练就是纯cost；如果不够（比如番剧边缘断、闪），再训。
- **Colab 是实验环境，不是生产环境**：会话会断、有配额，必须存 checkpoint 到 Drive 做续训。
- **能带来什么**：域适应（番剧、游戏实况、Vlog 风格）、时序稳定、蒸馏/量化（把大 teacher 压到可实时的小 student）。
- **不能解决**：没有真值（只有伪标签，天花板=teacher）；不能把推理变快（除非蒸馏）；泛化可能变差。

## 2. 许可（先看这个，影响能不能商用）

| 模型 | 许可 | 能否当基础/teacher 用于商用 |
|---|---|---|
| Depth Anything V2 **Small** | Apache-2.0 | ✅ |
| Depth Anything V3 **Small / Base** | Apache-2.0 | ✅（Base 可当 teacher） |
| Depth Anything V2 **Base / Large** | CC BY-NC 4.0 | ❌ 仅研究 |
| Depth Anything V3 **Large / Giant** | CC BY-NC 4.0 | ❌ 仅研究 |

- 自采的 B 站视频帧：仅用于个人/研究没问题；商用要评估 B 站 ToS 与内容版权。
- 公开深度数据集（NYUv2、KITTI、DIODE 等）各自有 license，注意别混入商用数据集。
- 「用 CC BY-NC 的 teacher 生成的标签来训一个 Apache 的 student」也有风险，商用管线请只用 Apache-2.0 的 teacher（如 DA3-Base）。

## 3. 可行的训练方案（按推荐顺序）

### A. 自蒸馏 / 域适应（推荐，不需要 GT）
1. 抽 20k–50k 帧：B 站真实片源，覆盖番剧 / 游戏 / Vlog / 影视；留 5–10% 做验证。
2. 用更大的 teacher（DA3-Base，Apache-2.0；研究可用 DA3-Large）打伪深度标签。
3. Student = DA2-Small（或 DA3-Small）。
4. Loss：scale-shift-invariant depth loss（深度仅相对，不能用 L1 绝对值）+ 边缘感知平滑 + 可选时序一致性（相邻帧光流 warp 后深度一致）+ 原数据集混采防遗忘。
5. 先 LoRA（r=8–16 加在 ViT attention 的 qkv + 全训 DPT head）；效果不够再全参。
6. 导出 ONNX/量化 → 回到 Pico 4 Ultra 测速（**延迟不能超标**）。

### B. 用公开 GT 数据集微调
- 有真值，但域偏差大（室内/自动驾驶）；主要作为「防遗忘」混采数据，而不是主力。

### C. 蒸馏（如果 DA3-Small 质量好但太慢）
- 用 DA3-Small/Base 当 teacher 训 DA2-Small，把质量压到 24.8M 的小模型里；对实时更有意义。

### D. 量化感知训练（QAT）
- 先 PTQ（int8/q4）在设备上测；掉点明显再做 QAT。

## 4. Colab 操作要点

- 免费档：T4 16GB 量级，单次会话常 8–12h 就会断；Pro/Pro+ 才有更强 GPU。
- 必须：`torch.cuda.amp` + gradient checkpointing + 定期 `save_pretrained` 到 Google Drive + 可续训。
- 数据先打成一个 zip（512px JPEG，2 万张约 1–3GB）放 Drive，别存十万张 PNG。
- 训练完导出 ONNX（ops 与 Unity Sentis 2.6.1 对齐测一遍）；量化后还要再测设备时延。
- 参考：HuggingFace `transformers` 已有 `DepthAnythingForDepthEstimation` 可加载 DA2-Small。

## 5. 推荐的决策门槛

```
环境 → 真机测速 → 零样本评测（30–60 个 20s 片段）
        ├─ 够用 → 不做训练，把时间花在 DIBR/补洞/性能
        └─ 不够（番剧炸边 / 闪烁明显）
             → Colab 自蒸馏/域适应（2 周内实验）
             → 评测 flicker / 边缘 / VR 主观；达标才替换默认模型
```

一句话：**Colab 二次训练是「可行、便宜、留作后手」的选项；先证明零样本不够用再花这个时间。**
