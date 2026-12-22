# PiliVR · DA2 E4 基线与 E8 对照

本轮集成基于 `4b9f102`。默认使用 DA2 Small 全图 W8A16 的 E4，两档输入均为原生 RGB8。上游 Stage B 的黑边处理、会聚限速、非线性视差、遮挡补全、悬浮视窗和非有限值保护在同一代码版本内比较。不要用旧 APK 的时延或旧版线性视差误差直接评价此版本。

## 构建

在仓库根目录的 PowerShell 中运行。沿用现有 Android、QAIRT 2.53 和 OpenXR 构建环境。默认 E4 的两份 V69 context 已随仓库提供，构建时从正式资源目录读取并校验。E4 的摘要见 [model_assets.py](../player/model_assets.py)。替换模型时先核对图名、SDK、目标 SoC 和 IO，再显式更新基线。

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

日常包为 `player/PiliVR-3D.apk`。诊断构建生成 `player/build/test.apk` 及带版本名的副本，最后一次构建决定 test.apk 的内容。无参数、`--da2 e4`、`--da2 a16` 均指向 E4。旧构建入口仍可用 `--model stock`。日常与测试包使用同一包名和签名，不可并排安装。

| 诊断包 | 使用的 context | 时序路径 |
|---|---|---|
| DA2-e4-stageB.apk | a16 | 基线 |
| DA2-mp-stageB.apk | mp | E3 性能对照 |
| DA2-e7-stageB.apk | e6 | E7 加强滤波 |
| DA2-e8-stageB.apk | a16 | E4 加 GPU 运动重投影 |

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

### 视频阶段计时

普通包直接使用当前深度纹理，关闭插帧时不保存插帧专用 CPU 历史，也不读取整张视差表做统计。开启插帧后，只有有效连续帧才轮换历史缓冲区。PBO 每轮最多申请 1 ms 等待预算，RGB 与两张运动图共享，到期后先检查退出、跳转与设置变化。驱动调度可能让实际耗时超过预算。

测试包用下列字段定位开销。运行 `python player/tests/video_timing.py` 可离线检查日志解析。

| 字段 | 含义 |
| --- | --- |
| processMs | 取到视频帧后，从 RGB 缩放前到真实帧发布的主机墙钟时间，包含取回像素、推理、提交渲染和等待可用输出槽。显示完成需另看 DELIVERY |
| dispHostMs | 视差计算的主机调用耗时，包含提交或 CPU 回退 |
| dispGpuMs | GPU 计时查询覆盖的视差处理区间，跳过 CPU 回退 |
| flowGpuMs | 有成对运动估计时的亮度提取和双向光流 GPU 区间，排除只生成亮度的首帧 |
| stage_samples | 各计时字段有效样本数。设备缺少扩展、查询无效或该阶段未执行时，零样本不生成分位数 |

GPU 与主机时间可能重叠，不可相加。测试包每隔约三秒在下一次 PBO 就绪后读取上一帧视差供诊断，切换视频或模式时丢弃待采样数据。诊断采样与日志本身会占用主机时间，最终帧率还需用普通包复核。
