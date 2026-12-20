# PiliVR · PICO 4 Ultra 原生 VR 视频播放器

**0.5.1 选片与实时 3D 放映**　[播放器说明](player/README.md) · [安装包](player/PiliVR-3D.apk) · [播放设置预览](player/checks/v050/controls-preview.png) · [本次 PICO 验证](player/checks/v051/headset.md)

首页支持手柄拖动、摇杆滚动、站内搜索和本地片库。播放时轻点画面显隐控制栏，左手菜单键直接打开播放设置。可切换 320、384、512 三档估深，深度图支持并排或画中画。按住窗口底部横条移动手臂，拖动四角即可调节大小。登录时在手机上确认，头显再读取账号状态。

![暮湖环境和播放设置桌面预览](player/checks/v050/controls-preview.png)

## 当前工程

| 位置 | 用途 |
|---|---|
| [player/kotlin/shared](player/kotlin/shared) | Kotlin 选片页面、导航、账号状态、B 站 API、取流与本机片单，和桌面预览共用 |
| [player/kotlin/android](player/kotlin/android) | Android Canvas、网络封面与本地缩略图、系统输入、应用私有设置 |
| [player/java](player/java) | Activity 生命周期、授权文件、LibVLC 播放器、银幕和标定 |
| [player/native](player/native) | C++ OpenXR 会话、控制器、ncnn Vulkan 推理、双目视差与合成 |
| [player/desktop](player/desktop) | 电脑预览和验证工具，单独编译 |
| [bench](bench) | 设备和模型基准测试 |
| [src/PiliVR.Core](src/PiliVR.Core) · [src/PiliVR.Probe](src/PiliVR.Probe) | 早期 .NET 协议验证，作为 Kotlin 实现的参考 |
| [空间界面方案](docs/concepts/spatial-player-01/index.html) | 选片窗口和暮湖背景已接入。暖木影厅和 MR 客厅留待后续 |

0.3.0 本地版的 [真机数据](player/checks/v030/summary.json)、[银幕设置](player/checks/v030/preview.png)、[1080P 测试报告](docs/PICO_DEPTH_BENCHMARK.md) 和 [估深对比](bench/results/compare.html) 单独归档。单眼分辨率、估深输入和源视频画质是三个独立参数。

## 早期 .NET 原型已验证（2026-12-19，直连真实 B 站接口）

```
dotnet run --project src\PiliVR.Probe -- BV1GJ411x7h7
```
输出（匿名态，无 cookie）：
- `view` 成功：标题 / aid / cid / 播放 / 作者 / 时长
- `playurl`（WBI 签名）成功：`quality=64`，`dashVideo=6 dashAudio=3`；`dash.video` 里 qn 32 / 16 各 3 种编码（hev1 / avc1 / av01）
- `PlayUrlSelector` 选中 qn=32 (852×480 avc1) + audio 30280
- `search`（WBI 签名）成功：20 条，HTML 高亮标签已清理
- `popular` 成功：3 条

这里的结果只对应给定样片和当次游客请求。当前 APK 使用账号实际可用的视频轨，扫码登录操作在头显上完成。早期技术路线见 [设计记录](docs/APP_DESIGN.md)。

## 与 PiliPlus 的关系

- 业务逻辑参考：`D:\Pico_Dev\PiliPlus`（GPL-3.0）。移植的是**接口协议和参数**（B 站公开 API），没有复制其 Flutter 代码。
- 上游 PiliPlus 是 GPL-3.0，若本新 app 包含其代码的衍生（这里基本是重写），对外分发时请自行确认许可合规。
- 原 PiliPlus 继续保留可用；本 app 是替代方案，不修改它。
