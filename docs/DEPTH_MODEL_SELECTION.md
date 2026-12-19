# PiliVR 深度估计模型选型

> **真机更新 · 2026-12-19**　以下为上机前的调研记录。最新实测推荐 [ZipDepth](https://github.com/fabiotosi92/ZipDepth) 移动版权重，320×192 作为 30 Hz 原型起点，384×224 留作 24/25 fps 候选。DA2、DA3 暂作画质对照。比较范围与数据见 [1080P 真机报告](PICO_DEPTH_BENCHMARK.md)。

> 用途：Pico 4 Ultra 上对 B 站 2D 视频做**实时 2D→3D**（DIBR，深度图 → 左右眼偏移）。
> 约束：PICO OS 5 / 骁龙 XR2 Gen 2（Adreno 740 + Hexagon NPU）/ 90Hz；Unity 6 + Sentis（可换 NCNN/QNN）；**每帧或隔帧**要出深度。
> 日期：2026-12-19

## 结论（先看这里）

| 角色 | 模型 | 为什么 |
|---|---|---|
| **基线 / 第一个上机版本** | **Depth Anything V2 Small**（24.8M，Apache-2.0，ONNX 量化版 18–26MB） | 够小、生态最全：Unity Sentis 现成包（`DepthAnythingSentis`）、`ncnn-android-depth_anything` 现成 Android demo、onnx-community 提供 fp16/int8/q4 量化；我们已经用它的 ONNX 跑通 DIBR PoC。 |
| **升级候选（A/B 对比）** | **Depth Anything V3 Small**（HF 权重约 34M，Apache-2.0，ONNX 100MB） | DA3 几何质量优于 DA2（官方称 monocular 明显超过 DA2）；有 Qualcomm AI Hub 的 QNN/TFLite/ONNX 优化版；支持多帧 any-view（可拿上一帧做参考稳时序）。但要实测，Sentis 未必兼容其全部算子。 |
| 不要选 | DA2 Base/Large、DA3 Base/Large、Depth Pro 2、Video Depth Anything | 参数/显存过大、不能实时（或非商用许可）。详见下表。 |

> 选型原则：**先用最小可用模型打通闭环（DA2-Small），把「质量更好」当升级项（DA3-Small）去 A/B，而不是一开始追 SOTA。** 因为瓶颈是 XR2 Gen 2 的推理速度，论文分数第二。

---

## 候选模型对比（2026-12 能查到的事实）

| 模型 | 参数 | 许可 | 导出/大小 | 时序 | 适合我们的点 / 问题 |
|---|---:|---|---|---|---|
| **Depth Anything V2 Small** | 24.8M | Apache-2.0 | ONNX fp32 94.5MB / fp16 47.3MB / int8 26MB / q4 18.2MB | 逐帧，需自己平滑 | ✅ 生态最好；Sentis 包直接可用；ncnn Android 有 demo；**首选** |
| **Depth Anything V3 Small (DA3-Small)** | HF weights 约 34M（README 表 0.08B） | Apache-2.0 | ONNX 100MB（fp32） | 逐帧；any-view 可用多帧 | ✅ 质量更好；Qualcomm AI Hub（QNN DLC / TFLite / ONNX float）可转；⚠️ 接入要另写，需验证 Sentis |
| Depth Anything V2 Base / Large | 97.5M / 335.3M | Apache-2.0 | — | 逐帧 | ❌ 设备端太重 |
| DA3 Base / Large | 135M / 0.35B | Base Apache-2.0；**Large+ 非商用 CC BY-NC** | — | — | ❌ 太重 / 许可 |
| Video Depth Anything Small | 28.4M | Apache-2.0 | ONNX fp32 116.5MB，输入 1×32×3×H×W | ✅ 强时序一致（32 帧窗口） | ⚠️ 要缓冲 32 帧 → 延迟 ≥ 1 秒；显存/算力大（官方建议 504×280）；**不适合实时播放首版**，可作离线/后处理 |
| Depth Pro 2 S | 24.3M（+焦距 23.5M） | Apple AMLR（非 Apache/MIT） | PyTorch/safetensors；B200 1080p 约 45fps | ✅ 视频一致、metric | ❌ 许可受限制；还要焦距估计器；移动端跑不动（自己看吞吐） |
| DA2 Metric / VDA Metric / UniDepth / Metric3D | — | — | — | — | ❌ 我们要相对逆深度做视差，不要米制距离 |
| StereoCrafter / 生成式 2D→3D | 数十亿级扩散 | 研究 | — | 视频扩散 | ❌ 离线非常慢；等以后要“高质量离线转换”再说 |
| MiDaS small / FastDepth 等轻量 | 5–25M | 多 | 可 ONNX | 逐帧 | 备选：如果 DA2-Small 也跑不动时的降级（质量明显差） |

### 我们实测的 CPU 数字（只作相对参考，不是手机性能）

同一台 PC、onnxruntime 1.32 CPU、fp32、518×518、单帧：
- Depth Anything V2 Small：**0.21 s**
- Depth Anything V3 Small：**0.26 s**（+24%）

→ DA3-Small 的算力代价没有参数数看起来那么夸张，值得在真机上 A/B；但必须上 Pico 4 Ultra 测（Adreno 740 / NPU）才知道。

### 一个容易踩的输出差异

- **DA2**：输出“相对逆深度”，**数值越大越近**；归一后直接当 `d`（near=1）用。
- **DA3**：输出的是“深度”（**数值越大越远**）；要先 `d = 1 − norm(depth)` 或 `disp = 1/depth` 再进 DIBR。

---

## 我们怎么选：三步决策法

### 第 1 步：硬门槛（不过就淘汰）

1. **时延/帧率**：XR2 Gen 2 上，深度推理要在 15–30Hz 的异步预算内。粗略目标：单次 ≤ 30–50ms（30Hz）或 ≤ 60ms（15Hz）；必须用分帧调度（Sentis 的 `ScheduleIterable` 已经是这样），不能让一帧卡死。
2. **内存/体积**：模型 ≤ ~100MB 存储，峰值 working set ≤ ~1GB（含激活）。
3. **输入分辨率**：能用 322×182 / 448×252 / 518×308 这类 14 对齐的小输入跑（不直接吃 1080p）。
4. **许可**：商用只考虑 Apache-2.0 / MIT；**DA3 Large/Giant 是 CC BY-NC**，不能用；Depth Pro 2 的 Apple 许可是自定义协议。
5. **可导入**：ONNX（Sentis / onnxruntime）、NCNN、QNN 至少一条路。

### 第 2 步：质量对比（用我们真实的片源）

做 30–60 个 20 秒片段（**番剧 / 游戏实况 / 影视 / Vlog / 体育/高速运动** 各 5–10 条），离线跑 DA2-Small vs DA3-Small：

- 主观：人/手/字幕边缘有没有“片状”断裂；背景大平面是否稳定；快速镜头切时是否乱跳。
- 客观（自动）：相邻帧深度的变化量（flicker 指标）、前背景分离度；DIBR 后的遮挡裂缝宽度。
- 在 VR 里实际戴：晕不晕、出屏感是否自然（**最终审判**）。
- 注意番剧：二次元线条/平涂对深度模型是弱项，要单独看。

### 第 3 步：决定默认档 + 降级档

建议的档位（设置页里暴露，免得反复 release）：

| 档 | 模型 | 输入 | 频率 | 用途 |
|---|---|---|---|---|
| Fast（默认） | DA2-Small int8/fp16 | ~448×252 | 15–30Hz | 日常流畅 |
| Quality（A/B 后决定） | DA3-Small fp16 | ~448×252 | 15Hz | 画质党 |
| 降级 | DA2-Small int8 更低分辨率（322×182） | 15Hz | 低端/发烫时自动切 |

---

## 选型时还要同时定的三件事

1. **时序平滑**：无论用哪个单帧模型，都要做「每帧 min/max 归一化会呼吸」的修复：
   - 用 1%–99% 分位 + EMA / 滑窗；`DepthAnythingSentis` 的 `DepthPostProcessor` 自带 0.2s 平滑（R 通道 0..1，near=1）。
   - 镜头切换检测 → 重置 range。
2. **推理位置**：Unity Sentis（GPU compute）最省事；不行再上 NCNN Vulkan；再不行 QNN NPU（Snapdragon，Hexagon）。
   - DA2-Small 有现成 ncnn安卓 demo（`FeiGeChuanShu/ncnn-android-depth_anything`）。
   - DA3-Small 有 Qualcomm AI Hub 的 QNN/TFLite/ONNX（`qualcomm/Depth-Anything-V3`）。
3. **DIBR 衔接**：深度图要 0..1、near=1、和视频同宽高比；`disp = (d − focus) × strength`，强度默认 ≤ 屏宽 1–2%。
   - 让 `focus` 可调（默认 ~0.35），把“屏幕平面”放在画面中部——不然人会晕。

---

## 推荐路线（写进 backlog）

1. **先上 DA2-Small**（`DepthAnythingSentis` 已内置 V2-Small ONNX + 归一）；在 Pico 4 Ultra 上量 Fast/Balanced/Detail 的 ms。
2. 上机同时缓存 30 个片段做质量基线；**再下载 DA3-Small ONNX（100MB）做 A/B**：
   - 若 DA3-Small 在 15Hz 内跑得动且质量更好 → 默认切 Quality 档（保留 DA2-Small 为 Fast 档）。
   - 若跑不动 → 继续 DA2-Small，考虑 int8/q4/NCNN/QNN；不做无谓的模型替换。
3. Video Depth Anything / Depth Pro 2：只在「离线导出高质量 3D 视频」时考虑，不进实时路径。
4. 如果 DA2-Small 还太慢（概率低）：降到 322×182 或 15Hz；再不行用 MiDaS-small 等备选。

## 依据 / 链接

- Depth Anything V2 Small (HF, ONNX/量化): https://huggingface.co/onnx-community/depth-anything-v2-small
- Depth Anything V3 (GitHub, 模型表/许可): https://github.com/ByteDance-Seed/Depth-Anything-3
- DA3-Small ONNX: https://huggingface.co/onnx-community/depth-anything-v3-small
- Qualcomm AI Hub DA3（QNN/TFLite/ONNX 导出）: https://huggingface.co/qualcomm/Depth-Anything-V3
- Video Depth Anything: https://github.com/DepthAnything/Video-Depth-Anything
- Depth Pro 2 (Apple): https://huggingface.co/apple/DepthPro2-S （许可 apple-amlr）
- Unity Sentis 包装: https://github.com/ashkonk/DepthAnythingSentis
- ncnn Android demo: https://github.com/FeiGeChuanShu/ncnn-android-depth_anything
