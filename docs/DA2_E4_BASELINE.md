# PiliVR · DA2 R1、E4 基线与 E8 对照

默认 518×294 使用 DA2 Small R1 Local 1215，448×252 保留单帧 E4。两档均为 V69 W8A16，图像输入为 RGB8。构建保留原有资源路径及参数名，图名和 SHA-256 见[模型表](da2/README.md)。

## R1 接口与验证范围

518 的图名为 `da2_r1_518`。模型以 U1 为底座，在 DPT 特征及当前深度上学习局部时序修正。输入依次为 `image_rgb_u8` 和 `state_in`，输出依次为 `state_out` 和 `depth_map`。两个状态端口均为 NHWC FP32，形状为 1×21×37×16，每个占 49,728 字节。运行时按名称识别端口，按编译顺序提交。共享内存注册覆盖全部四个端口，切换到 RAW 时清空历史并重试当前帧。

[状态管理](../player/native/r1_state.h)使用两次成功推理间的源帧 PTS 差，每次输入只衰减一次，系数为 `exp(-Δt/180ms)`。首帧、切镜、预览、暂停、设置变化、非正时间差和间隔超过 80 ms 时从零状态开始。失败或无效输出不保留历史。光流传播帧和显示插帧不更新状态。

对比 U1（`2c05883`），39 个独立片段中有 36 个在 CPU 回放中改善。按每眼 2400 像素折算，运动补偿后的平均视差残差从 1.058 降至 0.871 px，降幅为 17.66%。固定机位静态区下降 19.62%。5 段 TUM RGB-D 的近邻前后次序正确率从 86.91% 降至 86.05%，纵深变化方向正确率从 64.37% 升至 67.01%。量化图仅做了 3 帧 x86 HTP 状态回灌抽检。头显 P95 时延、长时热稳定性和实看片段仍待验证。

## 历史基线

U1 冻结 ViT 编码器，在首轮蒸馏后继续使用 132 个筛选通过的 [YouTube UGC](https://media.withyoutube.com/) 镜头微调解码器，共 528 步。在 54 个留出镜头的前 8 帧上，FP32 运动残差均值相对原版下降 3.63%，其中 46 个镜头改善。该指标为光流对齐后按片段深度跨度归一化的帧间绝对差，包含真实运动。量化图仅在 x86 HTP 后端抽检，头显时延与双眼观感待测。

下文基于 `4b9f102` 的历史对照使用原版 E4。复现旧结果时请使用替换前的 `fa71987` 版本及其 518 校验值，避免混用深度缓存。上游 Stage B 的黑边处理、会聚限速、非线性视差、遮挡补全、悬浮视窗和非有限值保护在同一代码版本内比较。不要用旧 APK 的时延或旧版线性视差误差直接评价此版本。

## 构建

在仓库根目录的 PowerShell 中运行。沿用现有 Android、QAIRT 2.53 和 OpenXR 构建环境。默认的两份 V69 context 已随仓库提供，构建时从正式资源目录读取并校验。当前摘要见 [model_assets.py](../player/model_assets.py)。替换模型时先核对图名、SDK、目标 SoC 和 IO，再显式更新基线。

- `player/assets/qnn/e4/da2_448_a16_htp_v69.bin`
- `player/assets/qnn/e4/da2_518_a16_htp_v69.bin`

```powershell
$python = ".\bench\.venv\Scripts\python.exe"
& $python player/build.py
& $python player/verify.py
& $python player/build.py --test --da2 mp
& $python player/build.py --test --da2 e7
& $python player/build.py --test --da2 e8
& $python player/build.py --test --da2 e4
```

E4 和 E8 共用已提交的二进制。mp、e7 等实验选项需要另外生成相应的 context，放到 bench/.cache/da2 下的同名图目录。各方案的取舍、原始数据和复现方法见[实验记录](da2/README.md)。

日常包为 `player/PiliVR-3D.apk`。诊断构建生成 `player/build/test.apk` 及带版本名的副本，最后一次构建决定 test.apk 的内容。无参数、`--da2 e4`、`--da2 a16` 均使用 448 E4 和 518 R1。旧构建入口仍可用 `--model stock`。日常与测试包使用同一包名和签名，不可并排安装。

| 诊断包 | 使用的 context | 时序路径 |
|---|---|---|
| DA2-e4-stageB.apk | a16 | 448 E4 和 518 R1 |
| DA2-mp-stageB.apk | mp | E3 性能对照 |
| DA2-e7-stageB.apk | e6 | E7 加强滤波 |
| DA2-e8-stageB.apk | a16 | 默认模型加 GPU 运动重投影 |

E4 的输入契约为 `image_rgb_u8`、NHWC、UFIXED_POINT_8、scale 1、offset 0，输出为 `depth_map`、FLOAT_32。通过上游输入类型分派和本地布局检查后，只执行一次 RGBA 到 RGB 的打包。首次使用默认 518×294，沿用有效的保存档位。

## E8 的边界

只在 E8、插帧关闭、具备 8×8 搜索块及 GLES 计算能力时启用。按 [Khronos QCOM 运动估计规范](https://registry.khronos.org/OpenGL/extensions/QCOM/QCOM_motion_estimation.txt) 使用 960×536 亮度纹理和 120×67 双向运动纹理。逐像素反投影上一帧深度和色彩，检查运动往返误差、深度差及光度改善。越界、无效向量、深度层不符或没有可靠对应时，使用原滤波路径。切镜、时间跳跃和档位切换重置历史。不会额外运行深度模型或生成插帧。亮度复制和双向运动估计有额外 GPU 成本，未增加运动纹理的 CPU 读回。插帧开启时仍走已有的运动先验和插帧管线。

## 离线验证

WSL 需有 g++、Mesa EGL/GLES 和项目 Python 环境。使用已有的 QNN x86 HTP 深度、FP32 参考和相同的 RGB 输入。脚本会核验输入摘要并编译播放器实际时序着色器。

```bash
source /root/.venvs/pilivr-qnn/bin/activate
cd /mnt/d/Pico_Dev/PiliVR
LP_NUM_THREADS=5 python bench/da2_e8.py /mnt/d/Pico_Dev/PiliVR_DA2_Opt/eval_data --output /tmp/e8.json
python player/tests/glsl_lint.py
```

回放以未加时序滤波的 FP32 视差作为固定参考，包含新 Stage B 归一化、会聚限速与视差压缩。静态场景用同位置误差。运动场景对反投影位置计算视差帧差及其相对参考的误差。光流来自 OpenCV Farneback，不能代替真机运动估计。评估截止到立体渲染前的浮点视差表面，不包含头显成像或观看舒适度。FP32 也有逐帧波动。

## 真机对照

优先测 518 E4、448 E4、518 mp、518 E7，再比较 518 E8。安装对应测试包后，在已授权 USB 头显、既有两部测试片和持久读取许可的环境下，使用同一片段及单眼宽度。已有 collect.py 会核对设备上的包摘要、唤醒测试设备并启动测试计划。

```powershell
& $python player/collect.py --variant e4 --film avc --eye 2400 --depth 518
& $python player/collect.py --variant e4 --film avc --eye 2400 --depth 448
```

指定 variant 时关闭插帧。脚本在 `player/build/v051` 输出区分版本的日志及计时 JSON，剔除第一个视频统计窗口，分别统计打包、graphExecute、两者总计的 P50/P95、各窗口输出帧率及跳帧。QNN 调用时延不包含视频解码、异步 GPU 完成与实际显示。短测后仍需持续播放确认热稳态、真实输出帧率和拖影。仅在 E4 不能满足目标时启动降成本工作，优先对比 448 E4，再查模型和渲染的实际瓶颈。

### 无 ADB 时检查 518 档

[518 性能优化与离线对照](da2/perf518/README.md)记录了 CPU 分段计时、预读顺序验证、51 帧双眼回放和恒定 30 fps 片源的制作方法。

普通包的内置「1080P 测试片」为 25 fps。验收 30 fps 时选用已知恒定 30 fps 的片源，关闭插帧，固定单眼宽度、立体强度和字幕设置，选择「深度图 → 画中画」。并排模式会缩小视频绘制区域。切换档位后先等模型载入和计数稳定。依次比较 E4 518、E4 448，必要时对比相同片源的 E3 518。

| 画中画读数 | 如何理解 |
| --- | --- |
| 第一行 | 每秒处理的真实视频帧和包含插帧的输出帧。OFF 表示插帧关闭。头显刷新率及 XR 实际提交的新画面另计 |
| SRC | VLC 视频轨道声明的帧率。元数据不可用时显示短横线，变帧率片源可能与瞬时帧率不同 |
| IN | SurfaceTexture 新帧回调次数除以统计时间，受解码、队列反压和回调合并影响 |
| HTP | 成功调用 QNN graphExecute 的平均墙钟毫秒数，含运行时和通信开销，不含输入打包 |
| PIPE | 从 RGB 缩放开始到真实帧发布的平均毫秒数，含 HTP、读回和提交绘制，不含等待片源与最终显示 |
| NPU | 高通事件 3012，加速器执行时间，排除等待与资源获取 |
| WAIT | 同次采样中事件 3004 减 3012，含等待和资源获取。缺少任一事件或相减为负时显示短横线 |
| RPC | 事件 3001，主机端 RPC 整段时间，可能包含设备计算，不能当成纯通信成本 |
| VTCM | 事件 3010，等待获得 VTCM 的时间，单位为毫秒 |
| P95 | 当前约 1 秒统计窗口内成功 graphExecute 的第 95 百分位耗时，最多取 128 帧 |
| IO | SHM 表示已注册独立输入与输出缓冲区，RAW 表示原始普通内存。窗口内切换时显示短横线 |

[518 共享内存与分块对照](da2/perf518/htp.md)说明对照包、采样和验收方法。普通包仅在查看深度时采样，诊断包持续采样，两者均每 8 次推理采 1 次 BASIC 事件。NPU、WAIT、RPC、VTCM 显示窗口内可用样本的均值，驱动未提供时显示短横线。各项存在嵌套，不能相加。尺寸过小的预览仅保留原先五行。

读数约每秒更新。30 fps 每帧预算为 33.33 ms。每个真实视频帧串行执行一次推理。若 HTP 均值持续超过预算，单这一项就会限制吞吐。若 HTP 有余量但输出仍低，结合 IN、PIPE 和下面的分段计时排查。相邻帧可能重叠，不能只用 PIPE 的倒数推断帧率。画中画本身也有绘制成本。

### 视频阶段计时

普通包直接使用当前深度纹理，关闭插帧时不保存插帧专用 CPU 历史，也不读取整张视差表做统计。开启插帧后，只有有效连续帧才轮换历史缓冲区。PBO 每轮最多申请 1 ms 等待预算，RGB 与两张运动图共享，到期后先检查退出、跳转与设置变化。驱动调度可能让实际耗时超过预算。

关闭插帧时，切镜检测沿用全图每 16 个像素采样一次的网格，黑边区域也保留采样历史。普通 DA2 视频路径在当前视差已提交、下一帧已到达且播放配置稳定时，先向另一张 RGB 纹理复制下一帧并提交读回，再绘制当前双眼。下一帧的 HTP 有机会与本帧的双眼绘制重叠。没有下一帧时直接绘制。E8 及插帧路径保留原顺序。

测试包用下列字段定位开销。运行 `python player/tests/video_timing.py` 可离线检查日志解析。

| 字段 | 含义 |
| --- | --- |
| processMs | 取到视频帧后，从 RGB 缩放前到真实帧发布的主机墙钟时间，包含取回像素、推理、提交渲染和等待可用输出槽。显示完成需另看 DELIVERY |
| captureMs | 从本帧缩放开始至 PBO 取回完成，可能覆盖前一帧的部分工作 |
| postMs | 深度推理函数总耗时扣除 QNN 调用，包含深度归一化、时序参数及少量主机开销 |
| HTP_PROFILE | 采样窗口中的 accelMs（含等待）、npuMs、waitMs、hostRpcMs、dspRpcMs、vtcmMs、powerMs。缺失值不计入分位数 |
| io_samples | 按成功推理次数分列 shared 和 raw，检查共享路径是否回退 |
| slotMs | 为真实帧获取输出槽的主机耗时 |
| dispHostMs | 视差计算的主机调用耗时，包含提交或 CPU 回退 |
| dispGpuMs | GPU 计时查询覆盖的视差处理区间，跳过 CPU 回退 |
| stereoGpuMs | 真实帧双眼绘制的 GPU 区间，包括启用的深度预览或字幕绘制 |
| flowGpuMs | 有成对运动估计时的亮度提取和双向光流 GPU 区间，排除只生成亮度的首帧 |
| waits / misses / prefetched | PBO 轮询暂未就绪次数、实际排队或读回失败次数、提前排入的下一帧数。一次读回可能产生多次 waits |
| over_30fps_budget | 完整稳定窗口中 executeMs 和 processMs 分别超过 33.33 ms 的样本数，不等于丢帧数 |
| stage_samples | 各计时字段有效样本数。设备缺少扩展、查询无效或该阶段未执行时，零样本不生成分位数 |

GPU 与主机时间可能重叠，不可相加。测试包每隔约三秒在下一次 PBO 就绪后读取上一帧视差供诊断，切换视频或模式时丢弃待采样数据。诊断采样与日志本身会占用主机时间，最终帧率还需用普通包复核。
