# P6 新片源与复现

从 [Xiph 测试视频目录](https://media.xiph.org/video/derf/y4m/) 取四段实拍，各保留起始 48 帧中的第 0、2、…、46 帧。每段 24 帧，不做运动插帧。选区在查看原片后、查看 P6 渲染结果前确定，保存在 [crops.json](crops.json)。三段 30 fps 和一段 25 fps 共 3.36 秒。新片 96 个源帧哈希互不重复，也未命中 P5 的 125 个旧帧哈希。

| 标识 | 原始文件与下载 | 尺寸与帧率 | 重点观察 |
|---|---|---|---|
| street | [Netflix Crosswalk](https://media.xiph.org/video/derf/y4m/Netflix_Crosswalk_4096x2160_60fps_8bit_420.y4m) | 4096×2160，60 fps | 近处行人、头发和浅色衣物重叠 |
| boxing | [Netflix BoxingPractice](https://media.xiph.org/video/derf/y4m/Netflix_BoxingPractice_4096x2160_60fps_8bit_420.y4m) | 4096×2160，60 fps | 逆光人影、拳套和沙袋 |
| meeting | [FourPeople](https://media.xiph.org/video/derf/y4m/FourPeople_1280x720_60.y4m) | 1280×720，60 fps | 人头与印刷海报、细字和衣领 |
| park | [Parkrun](https://media.xiph.org/video/derf/y4m/720p50_parkrun_ter.y4m) | 1280×720，50 fps | 撑伞跑动、树枝、栏杆和雪地纹理 |

4K 画面中心裁至 3840×2160，720p 画面保留全幅。均用 Lanczos 缩放至 1920×1080、8 位 YUV420。720p 放大不会增加真实纹理细节。下表为含 Y4M 文件头及恰好 48 个完整帧的前缀哈希、处理后 24 帧的 Y4M 文件哈希。用恰好 48 帧的前缀重做并逐字节核验过四段输入。

| 标识 | 原始前缀 SHA-256 | 输入 SHA-256 |
|---|---|---|
| street | `c6773d9a32e38a8534a1509e894649b9b4397a90fabc5ddbc358dcb08ad664e8` | `e09382ae882661e6f3aa41f7f1ef19a1080a3bf49d0190b1eab8805ada4da3d4` |
| boxing | `d2988360a67594102df5971f83f409312e9ced70f429fd2bc2ee0795e70ffa1f` | `fdc8de95c13e9f500e12be4d8e576cb1967afb5e1bf81aa5d69b59efdcf7ab35` |
| meeting | `a57719790d50753d195a4d4bbb642fe49f8ce26217a094a29f590b38ca166e19` | `8dff0553117283c885d719fcea74dad607fbb86d3b5ae88dda2211d522c92611` |
| park | `c6f51faa95cb6685662a173ce636abf6d714a65d478c0136ac5fe180f4c1c806` | `93630422a19352125344f61260b9ab7eafa2b31ef19627199ee89b1161c4e8f0` |

## 生成输入

沿用 [E4 双眼回放环境](../../DA2_SBS.md)，从仓库根目录运行。使用 imageio_ffmpeg 提供的 FFmpeg，实测版本 n9.0.2-17-g2a571b6068-20260930。不同构建的文件头及缩放结果可能不同，须核对哈希。以下字节范围是闭区间。

~~~bash
set -euo pipefail
work=$(mktemp -d)
mkdir -p "$work/src" "$work/infer" "$work/base" "$work/out"
cp docs/da2/p6/crops.json "$work/out/"
ff=$(python -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')
while read -r k filename end fps; do
  curl -fsSL --retry 3 -r "0-$end" --max-filesize "$((end+1))" \
    "https://media.xiph.org/video/derf/y4m/$filename.y4m" -o "$work/src/$k.part"
  test "$(stat -c%s "$work/src/$k.part")" -eq "$((end+1))"
  "$ff" -v error -f yuv4mpegpipe -i "$work/src/$k.part" \
    -vf "select='not(mod(n,2))',setpts=N/($fps*TB),crop='min(iw,ih*16/9)':ih,scale=1920:1080:flags=lanczos" \
    -threads 3 -frames:v 24 -r "$fps" -pix_fmt yuv420p -strict -1 \
    -f yuv4mpegpipe -n "$work/src/$k.y4m"
  sha256sum "$work/src/$k.part" "$work/src/$k.y4m"
done <<'SOURCES'
street Netflix_Crosswalk_4096x2160_60fps_8bit_420 637010267 30
boxing Netflix_BoxingPractice_4096x2160_60fps_8bit_420 637010267 30
meeting FourPeople_1280x720_60 66355546 30
park 720p50_parkrun_ter 66355522 25
SOURCES
~~~

## 输出同帧结果

E4_DIR 指向包含 da2_518_a16 的目录。每段只推理一次。四个双眼版本共用该段深度、姿态参数及原始 RGB。推理和回放目录均需为新目录。原始帧缓存包含绝对路径，完成评测前保留工作目录。

~~~bash
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 OPENCV_FFMPEG_THREADS=2
clips=(street boxing meeting park)
for k in "${clips[@]}"; do
  python bench/da2_sbs.py infer "$work/src/$k.y4m" "$work/infer/$k" \
    --e4 "$E4_DIR" --width 518 --start 0 --count 24
  python bench/da2_contour.py "$work/infer/$k" "$work/base/$k"
done
python player/tests/da2_p6_test.py -v
python bench/da2_p6_eval.py "$work/base" "$work/out" "${clips[@]}"
python bench/da2_p6_roi.py "$work/base" "$work/out" "${clips[@]}"
python bench/da2_p6_control.py "$work/base" "$work/out" "${clips[@]}"
python bench/da2_p6_review.py "$work/base" "$work/out" "$work/review" "${clips[@]}"
python bench/da2_p6_review.py "$work/base" "$work/out" "$work/review" "${clips[@]}" --index-only
~~~

打开 review/index.html 查看片段。要复查旧片，按照 [P4 复现](../p4/README.md#复现)生成原版双眼缓存。把 `$src/base` 作为 BASE，向评测、局部检查和导出脚本传入 bike、pass、cross、walk、road。若将旧片一起编入预览页，可把旧版 BASE 下对应的片段目录软链接到新的 BASE，再给 --index-only 同时传入两组标识。控制实验只使用新片。
