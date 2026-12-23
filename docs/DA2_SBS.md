# E4 双眼回放与字幕检查

## 在头显内使用

打开「播放设置 → 字幕处理」。每次启动默认关闭，选择在本次会话内有效。播放控制条、菜单和其他播放器界面沿用已有 OpenXR 图层，不进入深度模型。

- **硬字幕保护**适合已烧进画面、下方居中、深色描边的白色字幕。仅对 DA2 估深的普通单目视频生效，需要关闭插帧。启用插帧会退出硬字幕保护。逐帧查找一至两行文字，在模型输入和引导图上用上下邻域填充文字列，渲染后在双眼相同位置覆盖带羽化边缘的原图区域。它会压平字间的一部分背景。没有识别文字内容，彩色字幕、台标、竖排、偏置字幕可能漏检，亮窗或护栏可能误检。深度调试画面不叠加字幕。
- **内封首轨**请求 VLC 的第一条字幕轨，使用单独的透明 SurfaceTexture，在双眼合成后按屏幕平面混合。进入或离开本模式会重开当前媒体，并使用当前位置请求续播，位置精度取决于片源。无字幕轨的视频不会生成字幕。片源切换或拖动时丢弃旧字幕状态。字幕纹理在视频发布时更新，暂停时不会单独刷新。全屏左右格式、透明度、VLC 首轨选择、同步、切片和跳转恢复尚需真机检查。外部文件自动搜索保持关闭。
- 可在冷启动时通过布尔参数 protectCaptions 或 embeddedSubtitles 选中模式。两者同时设置时优先内封首轨。

## 离线出片

在已配置 QAIRT 2.53 的 Linux 或 WSL 环境运行。需要 g++、EGL、GLES 3.1、NumPy、OpenCV、ONNX、imageio-ffmpeg，离线软字幕另需 Pillow 与包含对应字形的字体。脚本默认使用 Mesa 软件渲染器。输入限定帧率固定、横向 16∶9 的 SDR 视频，选择 1920×1080 片源可以避免模型缩放前的额外重采样。输出为无声 H.264 全宽左右视频，左眼在左，保留片源帧率。

在仓库根目录运行以下命令。先将环境变量 `E4_DIR` 设为两个编译目录 `da2_448_a16` 和 `da2_518_a16` 的父目录。每个目录都应包含 x86 模型库、backend.json、context.json 和 V69 二进制。SDK 环境需提供 qnn-net-run 和 QNN_SDK_ROOT。推理命令要求工作目录不存在。请给输出视频指定独立路径。

~~~bash
python player/tests/da2_sbs_test.py
python bench/da2_sbs.py infer bench/.cache/pedestrian_area.mp4 /tmp/pili-walk \
    --e4 "$E4_DIR" --width 518 --start 38 --count 26
python bench/da2_sbs.py render /tmp/pili-walk /tmp/walk-Full-SBS.mp4 --eye 1920 --audit

python bench/da2_sbs.py infer bench/.cache/rush_hour.mp4 /tmp/pili-road \
    --e4 "$E4_DIR" --width 448 --start 52 --count 25
python bench/da2_sbs.py render /tmp/pili-road /tmp/road-Full-SBS.mp4 --eye 1920 --audit
~~~

同一份推理可多次重放。--eye 支持 960、1280、1920、2400。--dump-rgb 可保存编码前的逐帧 RGB，1920 单眼约 12.44 MB/帧。比较硬字幕时，对同一烧录源分别推理两次，只第二次添加 --protect-captions。验证软字幕时，在干净视频的 render 命令附加 --srt 文件路径和 --font 字体路径。使用原片起始时间的 UTF-8 SubRip 纯文本，开始含、结束不含。主机用 RGBA 纹理替代 Android 外部纹理，验证合成顺序和双眼位置，未运行 VLC 字幕解码器。

## 与播放器共享的范围

1. 从解码后的 1920×1080 RGB 开始。提取播放器 reduce2d、顶点着色器、纹理采样状态和 packRgb，产生 NHWC 原生 UINT8。核对固定的 E4 V69 哈希及图输入输出，保存 x86 模型库哈希、完整命令和逐帧摘要。实际推理由 QNN x86 HTP 模型库执行。
2. 从 video.h 提取归一化、场景切换和时序参数代码，使用 DisparityGpu 的 GLES 计算着色器，保留跨帧历史和 R16F 深度纹理。按标准强度、基线 10000、空间深度 100、银幕宽 5.2 米和观看距离 3.1 米运行。
3. 使用原始 stereo2d 着色器分别绘制两眼。导出时翻转 GL 行序。渲染前检查取景方向和已知近景位移，渲染后解码核对帧数、尺寸与帧率。没有模拟 MediaCodec、QCOM 插帧、OpenXR 显示、头显光学或实机延迟。
4. --audit 在输出读回后另绘一次采样位置和水平变形量。每眼单独计算相邻可见像素的水平逆映射步长，排除浮动窗和左右眼接缝。偏移按 16 位定点编码。小于 −0.005 像素计入 fold_pairs，inner_fold_pairs 另排除两侧各 5%。小于 0.5 或大于 2 的步长计入 extreme_pairs。结果描述局部映射风险，未测量真实遮挡真值或主观重影。裁切图从左到右为原图、左眼、右眼、两眼水平变形量最大值。变形量取横向采样步长与 1 的绝对差，热图按 1 截断。普通 PNG 取变形最密集的内部区域，edge.png 取最小步长附近。开启字幕时统计对应字幕混合之前的立体变形。

## 人物轮廓回归

[修复记录与真实视频对照](da2/halo/README.md)包括修复前后的五倍慢放、逐帧数据、九组排查实验和旧版本复测方法。

运行上面的 infer 命令之后，用相同的未加字幕缓存做逐帧回归。测试独立于 MP4 编码，并校验帧号、帧率、图哈希及每一帧的源图、网络输入和深度哈希。可用 --report 导出 JSON。

~~~bash
python player/tests/da2_sbs_test.py
python player/tests/da2_halo_test.py /tmp/pili-walk --report /tmp/walk-check.json
python player/tests/da2_halo_test.py /tmp/pili-road --report /tmp/road-check.json
~~~

后两个检查用于指定的行人和车流片段。两眼每帧不得有映射反转、极端步长或超出局部颜色范围的样本。脚本在中央 90% 区域按 4×4 网格每格取一点，用采样位置周围 5×3 像素的各通道范围估算合法颜色，允许 RCAS 最大过冲及 4 个灰阶的误差。还要求整段的双眼水平偏移差 P95−P5 中位数至少为 10 像素，防止平面输出误通过。这个下限不适用于本来就很平的片源。该测试可以检出明显的远处取色，不能判断所有遮挡和时序问题。

## 打开本地检查页

在同一目录放置 MP4 和同名 JSON。带审计记录的片段还需保留同名 .crops 目录。

~~~bash
python bench/da2_sbs_review.py /tmp/walk-Full-SBS.mp4 /tmp/road-Full-SBS.mp4
~~~

直接打开 /tmp/review.html，可选择片段、倍速循环、单步检查和跳到反转最多的一帧。逐帧定位以源视频的固定帧率计算。裁切图来自压缩前的 RGB，播放器的 MP4 已经过有损编码。
