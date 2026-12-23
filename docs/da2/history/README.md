# P2 · E4 518 历史背景恢复与双眼投影

**保留原版 518。** 两次历史观测都支持的补图只能覆盖 3.92% 的候选边界行。人物身后刚刚露出的背景，在历史帧里往往还被身体挡着。允许额外前看 3 帧后，覆盖率升至 14.76%，多人和反向骑行的拉伸、帧差和旧前景残留都有改善。运动背景仍可能补错，车流改善很小。

本轮只在 Linux 主机离线验证。未改 Android 路径、E4 权重、HTP 共享内存、时序处理、解码预读或着色器。没有 ADB 实测，不能由此推断 PICO 4 Ultra 的帧率、舒适度或功耗。

## 直接看画面

| 片段 | 原片帧号，从 0 开始 | 五倍慢放 | 逐帧数据 |
|---|---:|---|---|
| 多人交错 | 38–63 | [历史恢复](walk-compare.mp4) · [前看 3 帧](walk-ahead.mp4) · [正向投影](walk-projection.mp4) | [walk](../results/history/walk/) |
| 骑车人穿行 | 0–15 | [历史恢复](bike-compare.mp4) | [bike](../results/history/bike/) |
| 人物与自行车交叉 | 16–37 | [历史恢复](pass-compare.mp4) | [pass](../results/history/pass/) |
| 反向骑行与远景 | 64–99 | [历史恢复](cross-compare.mp4) · [前看 3 帧](cross-ahead.mp4) | [cross](../results/history/cross/) |
| 多车遮挡 | 52–76 | [历史恢复](road-compare.mp4) | [road](../results/history/road/) |

历史恢复视频依次为原版、同区域只用当前帧补边、历史恢复。前看视频依次为原版、历史恢复、再加后续 3 帧。正向投影视频第三列换成匹配视差的 ParallaxRT 投影。上两行是左右眼，末行为其中一眼的两倍放大。每列使用同帧同区域。交互页还提供无损裁切、取色区域开关和 3840×1080 原速左右视频。

先看多人前看视频第 51 帧右眼，手臂右侧有露出的路面。只读过去时，上一轮标出的 78 个人物轮廓窗口一个也没改到。允许前看后有 48 个窗口发生变化。骑车人为 1 / 64 和 1 / 64，车流为 0 / 44 和 0 / 44。这里检查的是原片标记投影后前后各 24 px、上下各 3 px 的窗口，任一眼有像素变化便计入。变化本身不代表改善。

## 变量控制与结果

沿用 [P1](../layers/README.md) 的 E4 518×294 W8A16 及原片。新增 58 帧使用相同的 QAIRT x86 HTP 图和 Mesa GLES 原版双眼输出。四段行人取自同一条 pedestrian_area 的不重叠时段，覆盖全部 100 帧。车流为 rush_hour 的 25 帧。合计 5 秒，每段独立清空状态。新时段没有重新手标人物，使用全幅自动采样。样本来自两条短视频，不能代表整部电影。

表中每格依次是 **原版 518 / P2 历史恢复 / P2 再前看 3 帧**。数值越低越好。所有取样在视频编码前进行。

| 片段 | 候选边界行 | 历史命中 / 前看新增 | 背景间距误差 px | 静态背景帧差，色阶 | 旧前景残留率 % |
|---|---:|---:|---|---|---|
| 多人 | 38,014 | 1,144 / 10,906 | 3.121 / 3.055 / 2.517 | 5.099 / 4.836 / 4.493 | 2.027 / 2.027 / 1.413 |
| 骑车人 | 40,379 | 665 / 2,560 | 2.557 / 2.534 / 2.454 | 2.857 / 2.779 / 2.743 | 0.334 / 0.334 / 0.305 |
| 人车交叉 | 74,775 | 2,913 / 2,648 | 2.246 / 2.186 / 2.058 | 3.377 / 3.162 / 3.132 | 0.524 / 0.524 / 0.450 |
| 反向骑行 | 28,622 | 2,013 / 6,905 | 2.062 / 2.030 / 1.432 | 2.753 / 2.737 / 2.469 | 0.950 / 0.950 / 0.679 |
| 车流 | 33,415 | 1,692 / 323 | 1.778 / 1.776 / 1.775 | 2.080 / 2.080 / 2.080 | 0.563 / 0.563 / 0.563 |

- **覆盖** 按扫描行上的候选深度边界计数，一行可能有多个。215,205 个候选中，历史恢复命中 8,427 个，前看新增 23,342 个。这个比例不能解释为改善了多少画面面积。全程有 19 帧完全回退，全部保护区外的双眼 RGB 与原版逐字节相同。
- **拉伸** 在露出侧原片轮廓外 8 和 22 px 处找两块有纹理的颜色样本，在输出眼图中搜索对应位置，统计间距偏离 14 px 的平均绝对值。重复纹理可能误匹配。没有直接给历史补图虚构一个当前帧的采样坐标。
- **果冻感** 以可见背景的纹理间距和相邻帧颜色波动作为间接指标。在轮廓外 6 至 24 px 取样，要求前后原图均为背景，原色绝对差小于 4、远端投影变化小于 1 px，再看同一显示位置的 RGB 平均绝对变化。指标包含采样、边缘位移及其他变化，无法量化主观舒适度。
- **拖影** 在旧帧为前景、本帧为背景且颜色相差超过 24 个色阶的样本上，统计渲染颜色到旧前景的误差比到当前背景的误差低至少 6 色阶的比例。背景参考位移在轮廓外 52 px 取得。前后景判断仍来自相对深度，没有真实双目标签。
- **接缝** 单行置信度突变会形成短横纹。在同一支持区内限制相邻行的透明度变化后，多人片段中新增垂直色差超过 16 色阶的相邻对由 0.513% 降至 0.045%。前看扩大了处理区，反向骑行的联合处理区仍有 0.082% 的新增强跳变。分母不同，不能把两组处处相减。

## 历史帧补图的准确性

[历史恢复实现](../../../bench/da2_history.py)逐行寻找深度阶跃，用半高交点纠正平台定位偏差，再用原图颜色确定边缘。只改露出背景的一只眼。通过光流往返检查与可见背景颜色核对，在最近四帧里寻找两次连续、深度和颜色都相符的观测。用较近一次的原始 RGB，另一帧确认。原始背景能看见的部分按背景层重投影，切镜、非连续输入和未通过验证的区域回到原版。不会递归使用已经生成的画面。

三种方案的露出区 RGB 平均绝对误差如下。用渲染未读过的第 5、第 6 个历史帧作近似参考，要求两帧在目标处都看得到背景、颜色接近、外侧背景与当前帧相符。只对过去可见且相对静止的区域成立。前看实验未用这个指标下结论。

| 片段 | 可复核像素样本 | 原版 | 同几何当前帧补边 | P2 历史恢复 |
|---|---:|---:|---:|---:|
| 多人 | 7,358 | 26.01 | 26.02 | 21.25 |
| 骑车人 | 847 | 22.23 | 22.35 | 19.55 |
| 人车交叉 | 16,144 | 26.43 | 26.48 | 24.50 |
| 反向骑行 | 1,817 | 22.57 | 22.44 | 21.50 |
| 车流 | 6,756 | 19.89 | 19.83 | 19.69 |

可见背景的间距和帧差在两种补边方式下很接近。额外历史取色的价值主要在真正被挡住的窄条。候选在局部直接对原始 RGB 双线性采样，未再走播放器的锐化和抖动，微小色差也可能来自这个区别。

另做了[已知原色的遮挡实验](../../../bench/da2_history_control.py)。在实拍视频上叠加每帧移动 18 px 的不透明矩形，背景按平面处理，保留遮挡前的原图作为答案。这一项人工构造了几何，不计入前面的真实双眼样本。在前进侧，多人片段全遮挡测试带的误差由 9.85 降至 7.34，骑车人由 6.78 降至 6.71，车流由 8.63 降至 8.33。车流快速变色位置更像上一帧的比例却由 30.26% 增至 30.68%。在另一侧使用未来帧，骑车人误差由 1.89 增至 1.97。即使两次观测一致，仍然可能带入旧纹理或提前出现的纹理。

## 两个外部项目带来的对照

### ParallaxRT 的投影

[ParallaxRT 逐行投影](https://github.com/QT-SAMA/ParallaxRT/blob/c04fe7b3715432bc1f92ccd5c805c847fc89bf80/core/stereo_projection.h#L271-L390)先判定可见层，再按覆盖权重合成颜色，允许出现空洞并从背景找补丁。[CPU 渲染器](https://github.com/QT-SAMA/ParallaxRT/blob/c04fe7b3715432bc1f92ccd5c805c847fc89bf80/core/dibr_renderer.cpp#L110-L245)还做颜色边缘对齐和邻行修补。原版 PiliVR 保持逆映射连续，避免采样翻折，代价是明显的深度突变也要经过一段过渡。

[独立实验](../../../bench/da2_projection_probe.py)直接编译上游 CPU 的 renderStereo 函数体和投影头文件。统一输入为 E4 518 限幅前表面，按单眼位移换算双眼强度，使用 PiliVR 的舒适度曲线和汇聚点，已用正负位移色条核对眼序。双方的边缘处理、斜率限制、锐化和取色仍有区别。结果仅适用于匹配强度的投影对照，未运行其完整 Windows 应用、模型或 CUDA 路径。

| 片段 | 有效轮廓 / 相邻对 | 较宽眼 RGB 宽度 px，原版 → 正向投影 | 颜色轮廓双眼视差变化 px，原版 → 正向投影 |
|---|---:|---:|---:|
| 多人 | 66 / 57 | 14.33 → 10.71 | 2.27 → 4.52 |
| 骑车人 | 47 / 39 | 13.11 → 10.51 | 4.48 → 6.84 |
| 车流 | 43 / 41 | 12.71 → 13.99 | 1.54 → 1.97 |

同一原片颜色轴、同一 ±20 px 搜索窗，取两眼较宽的 20% 至 80% 颜色过渡宽度中位数，并计算两眼颜色中点之差的逐帧绝对变化均值。只保留三种输出都有效的点。真实运动和轮廓误配也会影响结果，不能与 P1 的视差半高指标混用。正向投影在两段人物静帧更利落，连续运动的轮廓稳定性仍需单独处理。

### Stereo3DStudio 的视频路径

[应用预设](https://github.com/drewmedina55-ux/Stereo3DStudio/blob/df27e3fe735459ca4125b9a609fc6bdcc23f93c7/app/stereo3dstudio/settings.py#L174-L195)中，Film/TV 采用 DA V2 Large、644 分辨率设置和 mlbw_l2_inpaint，低闪烁预设另选 VDA Large。iw3 的[视频补图队列](https://github.com/drewmedina55-ux/Stereo3DStudio/blob/df27e3fe735459ca4125b9a609fc6bdcc23f93c7/engine/iw3/base_inpaint.py#L331-L363)以 12 帧为一组，[默认前后重叠](https://github.com/drewmedina55-ux/Stereo3DStudio/blob/df27e3fe735459ca4125b9a609fc6bdcc23f93c7/engine/iw3/mlbw_inpaint.py#L197-L216)各 3 帧。

本轮只借鉴了可以使用后续画面的思路，未运行 Stereo3DStudio 模型。[前看实验](../../../bench/da2_history_lookahead.py)只在 P2 回退的位置尝试后 3 帧中的两次一致观测，不能覆盖已通过的历史补图。25 fps 时需提前取得 120 ms 的素材，30 fps 时为 100 ms。这是时间窗口，实际增加的播放延迟取决于预读、同步和推理队列，尚未验证。下一项值得验证的是对文件播放做有限预读，并记录切镜、跳转、音画同步和前景提前出现的概率。

## 复现

依赖与[双眼回放](../../DA2_SBS.md)相同。需要 Linux、QAIRT x86 HTP、Mesa、Python OpenCV、支持 WebP 的编解码器。投影对照还需 OpenCV C++、pkg-config 和上面链接中固定版本的 ParallaxRT 源码目录。实验入口只从该目录读取哈希匹配的头文件和函数，不会下载或执行其安装器。使用全新临时目录。

~~~bash
set -eu
work=$(mktemp -d)
python player/tests/da2_history_test.py
while read -r key video start count; do
    python bench/da2_sbs.py infer "bench/.cache/$video.mp4" "$work/$key-infer" \
        --e4 "$E4_DIR" --width 518 --start "$start" --count "$count"
    python bench/da2_contour.py "$work/$key-infer" "$work/base/$key"
done <<'CLIPS'
walk pedestrian_area 38 26
bike pedestrian_area 0 16
pass pedestrian_area 16 22
cross pedestrian_area 64 36
road rush_hour 52 25
CLIPS
python bench/da2_history.py "$work/base" "$work/cache"
python bench/da2_history_eval.py "$work/base" "$work/cache" "$work/reports"
python bench/da2_history_control.py "$work/base" "$work/reports"
python bench/da2_history_control.py "$work/base" "$work/reports" --ahead
python bench/da2_history_lookahead.py "$work/base" "$work/cache" "$work/reports" --media "$work/future"
python bench/da2_projection_probe.py "$PARALLAXRT_DIR" "$work/base" "$work/cache" "$work/projection" walk bike road pass cross
python bench/da2_history_review.py "$work/base" "$work/cache" "$work/review" --projection "$work/projection"
python bench/da2_history_review.py "$work/base" "$work/cache" "$work/review" --ahead "$work/future" "$work/reports"
python bench/da2_history_review.py "$work/base" "$work/cache" "$work/review" --projection "$work/projection" --index-only "$work/reports"
~~~

打开生成的 review/index.html。也可省略投影步骤及两个 `--projection` 参数。额外两组诊断仅跑 walk、bike、road，在单独缓存目录向 da2_history.py 分别传 `--single` 或 `--no-feather`，再用评测脚本计算。前者只需要一次可见观测，后者关闭相邻行透明度约束。原始计数和每组有效样本量见[实验数据](../results/history/)。
