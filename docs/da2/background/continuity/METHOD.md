# 背景修正量连续性实验

## 验收前锁定的设置

基于工作区 `41e1b87` 和本地已有的[背景采样工具](../METHOD.md)。只在离线回放新增 `--continuity`。模型仍是 E4 518×294 W8A16，GPU 时序滤波、前处理、视差强度、会聚、斜率限制与播放器一致。未调整播放器运行时代码。原版、单帧候选和连续性候选使用同一帧输入、深度和限幅前表面，均输出 3840×1080 左右并排画面。

- 主验收按有效点数汇总。运动背景拖动误差至少减少 10%，人物轮廓的双眼视差跳动至少减少 5%。同时列出每个片段，检查是否有明显退化。零样本留空，不能当成改善。
- 延续[既有评测](../README.md)的 `bg_moving_abs_residual_px` 和 `rgb_jump`。后者会选到物体边缘，所以进一步用[预选的人物区域](crops.json)交叉检查。区域为源图的矩形并集，仍可能包含背景，不能等同于逐像素人物标注。区域只用于分组，不参与渲染。
- 观察立体感、前景轮廓、折返、极端步长、新接缝和运动拖影。离线耗时不代表头显性能。若不能稳定超过原版，实验到此为止。没有根据新片分数调整参数。

## 唯一候选

对能够通过单帧背景保护的像素，在同一只眼中沿当前到前一帧的背景光流取样。在前帧原版和前帧修正版两张映射中投影同一背景点，得到已施加的校正量 C。再用两帧原始映射计算背景相对远侧参考的有符号运动 R，朝向人物为正。候选目标为 C + 0.85 R，每次最多增减 0.75 个投影像素。若 R 不大于零，修正不能继续增大。两眼分别做 5×5 平滑，之后重新施加逐点限制。背景证据缺失、首帧、断帧和切镜时用原版映射。

投影位移按局部导数转换为逆采样位移，受单帧安全范围和 1 px 硬上限约束。安全范围缩小或历史失效时优先服从安全约束，0.75 px 不是最终输出的无条件保证。最后使用原有的防折返和步长保护，更新区域用当前帧 RGB 重新采样。没有混合历史颜色，没有重训或切换模型。

## 独立片源

实拍视频取自 [Xiph 测试序列目录](https://media.xiph.org/video/derf/y4m/)。每段在第 0–63 帧中取偶数帧，4K 片段从 4096×2160 中心裁到 3840×2160，再 Lanczos 缩到 1920×1080，60 fps 变为 30 fps。四段独立样本共 128 帧，约 4.27 秒。另有一段 1080p50 以 25 fps 回放。已核对五段所有处理后源帧，160 个哈希互异，均未命中上一轮 221 帧。人群奔跑曾用于 E5 和 E6，尽管它未命中上一轮哈希，仍单独作为回归对照。

| 编号 | 片源 | 画面内容 |
|---|---|---|
| market | [FoodMarket](https://media.xiph.org/video/derf/y4m/Netflix_FoodMarket_4096x2160_60fps_8bit_420.y4m) | 搬运者、长叶和背景摊位，近景横穿 |
| dancers | [Dancers](https://media.xiph.org/video/derf/y4m/Netflix_Dancers_4096x2160_60fps_8bit_420.y4m) | 黑色舞台、浅色衣物，开场低运动对照 |
| tango | [Tango](https://media.xiph.org/video/derf/y4m/Netflix_Tango_4096x2160_60fps_8bit_420.y4m) | 近处帽檐、多人转身、手臂相互遮挡 |
| ritual | [RitualDance](https://media.xiph.org/video/derf/y4m/Netflix_RitualDance_4096x2160_60fps_8bit_420.y4m) | 逆光击鼓、快速手部运动、后方人群 |
| crowd | [Crowd Run](https://media.xiph.org/video/derf/y4m/crowd_run_1080p50.y4m) | 远近人群奔跑，仅回归 |

## 复算

在已配置 QAIRT 2.53、EGL、Mesa 和 Python 依赖的 Linux 环境使用[原版回放流程](../../../DA2_SBS.md)。`E4` 指向含 `da2_518_a16` 的编译目录。x86 HTP 仿真实际加载同一次转换的 x86 模型库，并检查配套 V69 context 的 SHA-256 为 `74da88dde1e9a131c48303852b6dea7377bd37f3031c09e993200b823f2166d7`。本机为节省时间把每段静态深度推理分为四组，每组 8 帧，按源帧序号合并并校验输入和输出。GPU 时序和候选回放始终按每段 32 帧连续运行。下列命令给出整段推理入口。

~~~bash
set -euo pipefail
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 OPENCV_FFMPEG_THREADS=2
work=$(mktemp -d)
ff=$(python -c 'import imageio_ffmpeg as f;print(f.get_ffmpeg_exe())')
crops=docs/da2/background/continuity/crops.json
while read -r k name fps; do
  end=849347003
  if [ "$k" = crowd ]; then end=199066019; fi
  curl -fsSL --retry 3 -r "0-$end" --max-filesize "$((end+1))" \
    "https://media.xiph.org/video/derf/y4m/$name.y4m" -o "$work/$k.part"
  test "$(stat -c%s "$work/$k.part")" -eq "$((end+1))"
  "$ff" -v error -f yuv4mpegpipe -i "$work/$k.part" \
    -vf "select='not(mod(n,2))',setpts=N/($fps*TB),crop='min(iw,ih*16/9)':ih,scale=1920:1080:flags=lanczos" \
    -threads 2 -frames:v 32 -r "$fps" -pix_fmt yuv420p -strict -1 -f yuv4mpegpipe "$work/$k.y4m"
  python bench/da2_sbs.py infer "$work/$k.y4m" "$work/infer/$k" --e4 "$E4" --width 518 --start 0 --count 32
  python bench/da2_contour.py "$work/infer/$k" "$work/base/$k" --modes 518
  python bench/da2_background_draw.py --continuity "$work/base" "$work/out" "$k"
done <<'INPUT'
market Netflix_FoodMarket_4096x2160_60fps_8bit_420 30
dancers Netflix_Dancers_4096x2160_60fps_8bit_420 30
tango Netflix_Tango_4096x2160_60fps_8bit_420 30
ritual Netflix_RitualDance_4096x2160_60fps_8bit_420 30
crowd crowd_run_1080p50 25
INPUT
for pool in heldout regression; do
  keys=(market dancers tango ritual)
  if [ "$pool" = regression ]; then keys=(crowd); fi
  python bench/da2_background_eval.py "$work/base" "$work/out" "$work/$pool" "${keys[@]}" --jobs 4
  python bench/da2_background_audit.py "$work/base" "$work/out" "$work/$pool" "${keys[@]}"
  python bench/da2_background_review.py "$work/base" "$work/out" "$crops" "$work/media/$pool" "${keys[@]}"
done
~~~


[原始前缀及回放视频哈希](../../results/background/continuity/input.sha256)与[实现及区域哈希](../../results/background/continuity/checked.sha256)可用于复核。前者的 part 哈希只取恰好 64 个完整源帧，含文件头。四段新片的 128 份 RGB 输入也与本机 88 份同尺寸校准、评测 raw 比较过，兼顾 NCHW 和 NHWC 排列，没有完全相同的输入。此检查无法证明训练集从未出现类似场景。

### 指标解释

- 背景拖动沿原版边缘向背景侧取 6–32 px 的点，在原视频匹配相邻帧，比较靠近前景的点与远侧 45–65 px 背景的相对移动。运动组使用 0.5 px 的源图运动门槛。两眼中一眼用于露出侧，另一眼独立作为对照。光流、深度和颜色检查会排除一部分困难点。
- 轮廓跳动由两眼颜色边缘位置之差给出视差，再跟踪相邻帧求变化绝对值。全图使用原评测器，区域复核直接调用同一 `da2_p3_eval.automated` 和 `da2_history_eval.Score`，只在送入时筛选符合矩形并集的原版检测边缘。坐标原点在左上，左和上边界包含，右和下边界不包含。无样本时不计入相应加权均值。区域复核是本轮分析，未另增评测命令。
- 每帧双眼水平视差第 95 和第 5 百分位之差用于检查整体立体幅度。边缘及前景内侧 16 px 的双眼投影变化由独立几何审计检查。全图检测防折返、步长范围、非局部颜色和越界修改。结果来自编码前坐标和像素，MP4 只用于观看。
- 旧素材只用于复核上次的异常样本。沿用[原始标记与分组](../person/README.md)，对 walk 和 bike 另跑一次 `--continuity`，向 `da2_person_drift.py` 传入原始 probes.csv 和本次映射。旧数据完全排除在新片验收汇总之外。

### 自测

~~~bash
python player/tests/da2_background_test.py
python player/tests/da2_background_motion_test.py
python player/tests/da2_person_gates_test.py
python player/tests/da2_background_continuity_test.py
~~~

19 项用例通过。新增两项覆盖左右眼、起始帧、空边缘、重复帧、断帧、切镜、背景恢复时不新增修正、轻微回落时延续历史、单帧范围、修正方向和防折返。`--motion` 与 `--continuity` 互斥。
