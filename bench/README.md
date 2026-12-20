# PiliVR 真机深度基准

[结果与判读](../docs/PICO_DEPTH_BENCHMARK.md) · [直接打开对比页](results/compare.html) · [原始汇总](results/summary.json)

在 Windows PowerShell 里运行。程序用 USB ADB 在 PICO A9210 的 `/data/local/tmp/pilivr_depth_bench_1/` 独立运行，不安装 APK。复跑会更新同名测试结果，如需保留旧结果先复制 `results/`。查看结果无需连接设备。对比页所需的 `frames/` 和 `data.js` 已保存在同一目录。

## 已准备好的工作区

以下命令可复测 320 档，以三个 100 帧 1080P 文件为输入。先确保仅一台授权的 USB 头显在线。去掉 `--wake` 就不主动唤醒设备。脚本记录起止唤醒状态。

```powershell
Set-Location D:\Pico_Dev\PiliVR\bench
$py = '.\.venv\Scripts\python.exe'
& .\.tools\platform-tools\adb.exe devices -l
& $py run_video.py zip_320 --tag repeat --wake
```

## 从空缓存重建

环境用 Python 3.13、Android NDK r29、ncnn 和 pnnx 20261020、ONNX Runtime Android 1.22.0。依赖、模型、数据集、构建缓存分别保存在本地的 `.venv`、`.tools` 和 `.cache`。原有 DA2 和 DA3 ONNX 文件在工作区的 `poc/` 下。

```powershell
Set-Location D:\Pico_Dev\PiliVR\bench
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
& $py prepare.py
& $py export_models.py zip_256 zip_320 zip_384 zip_448 zip_512 da2_252 da2_322
& $py da3_export.py da3_322
.\build.ps1 depthbench
.\build.ps1 decodecheck
.\build.ps1 videobench
.\build.ps1 record
```

只重建部分输入可以运行 `prepare.py tools zipdepth video` 等。完整复现还需要 `rgbd` 和 `middlebury`。下载来自 Android、Maven Central、ncnn、pnnx、ZipDepth、TUM、Middlebury 及 Xiph 的发布地址。ZipDepth 固定为 `91f3fd21e131641f51e8d35736d1958350180e3a`，选用 `zipdepth_base_npu.pth`，通过 TorchScript 保留原模型的全局上下文运算。DA3 用单视图，重排 Q/K/V 并将固定位置的相机令牌更新等价改写成切片拼接，导出时与原始 ONNX 数值对照。

## 完整复测

用同一台设备串行测量，保持头显状态一致，避免同时启动其他基准。测试不强制锁频，也不会修改系统电源设置。完整复测会消耗电量，低电量时先充电。

```powershell
& $py run_bench.py zip_320 zip_448 zip_384 zip_512 zip_256 da2_322 da3_322 --wake
& $py quality.py
& $py check_conversion.py
& $py hd_quality.py --collect
& $py run_video.py zip_320 zip_384 zip_448 --wake
& $py run_video.py zip_320 --clips pedestrian_area --tag guide --guided --wake
& $py run_video.py zip_320 --clips pedestrian_area --tag flat --span 0 --wake
& $py sustain.py
& $py record.py zip_320 zip_384
& $py collect_results.py
& $py verify_results.py
```

各脚本的用途如下。

- `run_bench.py` 将 240 帧已解码 RGB 载入内存，计时准备、推理、回读和检查，按帧输出深度及耗时。模型一律以 `vk` 做主比较。CPU 与其他运行时是诊断选项。
- `quality.py` 对 TUM 视频作相对深度与时序评估。更换窗口后重新生成 `tum.rgb`、`tum_gt.npy` 和 `frames.json`，并刷新对应光流缓存。
- `hd_quality.py` 用六张原生高清裁图测边缘误差。加 `--collect` 会先跑真机模型，否则只重算指标。联合插值是离线模拟，`guide` 测试另外计入同类着色器的开销。
- `run_video.py` 接受本次固定规格的三个 BT.709 AVC 片段，默认保留每帧深度和每段末帧的双眼 RGBA。当前原型处理高通线性 NV12。其他格式需另行适配。
- `sustain.py` 连续提交 3,000 帧，保留原始时间戳，按 30 Hz 的外部时钟加速处理。进程初始化时间单独记录。排除起始 30 帧是稳态统计口径。
- `record.py` 从相同的双眼帧缓冲直接送入头显硬件编码器，随后在电脑逐帧解码，抽查三个片段的末帧方向与左右眼顺序。样片仅输出到电脑结果目录，不会自行发布或导入头显媒体库。
- `results/` 保留原始 CSV、统计 JSON、独立截图与 MP4。各 JSON 中的三元耗时数组依次是 P50、P95、P99，单位毫秒。

每次测试结束可运行 `& $py cleanup_device.py`，仅清理测试目录中已知的临时文件。它不接触 `Movies/`。本轮头显测试临时目录已经清理。

## 目标空间图片回归

`target_stereo_regression.py` 使用 `3d_picture/` 中的七张 SBS 成品作为视差参考，使用 `player/build/frompico/` 中的单目原图回放当前 ZipDepth、视差曲线和边界保护。它不会把右眼 RGB 当作逐像素真值。

```powershell
Set-Location D:\Pico_Dev\PiliVR\bench
& .\.venv\Scripts\python.exe target_stereo_regression.py --write-outputs
```

当前目标档验收全图 P95 为 52–68 像素，P99 为 60–70 像素，前景区域 P90 为 54–70 像素。脚边遮挡和孔洞仍需独立的 z-buffer 回归。
