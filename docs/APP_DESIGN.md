# PiliVR — 产品设计与移植计划

## 当前实现 · 0.5.1

[可安装 APK](../player/PiliVR-3D.apk) · [操作和复现](../player/README.md) · [播放设置](../player/checks/v050/controls-preview.png) · [真机记录](../player/checks/v051/headset.md)

原生播放器用 Kotlin 编写页面和视频业务，Java 管理 Android 生命周期、授权文件和 LibVLC，C++ 管理 OpenXR、手柄射线、ZipDepth 和双眼画面。手柄动作依据 [PICO 手柄指南](https://developer-cn.picoxr.com/document/web/design-interaction-controllers/) 和这台 5.15.8 设备内置的《使用引导》。具体应用方式见[操作说明](../player/README.md#手柄)。

| 流程 | 进展 |
|---|---|
| 选片 | 推荐、热门、主题、搜索、详情、分集、评论、关联视频和本地片库。左右手都可滚动，返回保留当前列表位置。搜索沿用同一个 XR 窗口。 |
| 放映 | 点影片或空白显隐控制栏。面板只在选中项上绘制薄玻璃，切换时平滑移动，白色高光随射线变化。3D 可与同帧的深度图并排显示或叠加画中画。 |
| 窗口 | 拖底条移动，前后推拉改变远近，四角等比例缩放。选片与银幕的距离和宽度分开记忆。 |
| 账号 | 仅由 B 站扫码授权。确认后延迟同步时支持再次确认。公开封面、二维码生成、账号模拟及实际扫码结果分开记录。 |
| 空间环境 | 暮湖全景已独立合成。暖木影厅和 MR 客厅保留后续计划。 |

## 早期方案与历史记录

以下保留最初的 Unity 和 C# 设计。当前开发和构建以 [播放器文档](../player/README.md) 为准。

> **本地影院 0.3.0**　[真机播放器](../player/README.md) 使用 ncnn Vulkan 跑 ZipDepth 320×192、384×224、512×288。OpenXR 分开合成左右眼影片与界面，手柄射线走透明投影层。每眼渲染分辨率 1920、2400、2880 独立于估深档位，支持幕宽、观看距离和虚拟眼距调节，优先使用 90 Hz 并显示实际值。下文的 DA2 + Sentis 是前期计划。选型过程见 [真机结果与待验证项](PICO_DEPTH_BENCHMARK.md)。

> 目标设备：**Pico 4 Ultra**（PICO OS 5 / 骁龙 XR2 Gen 2 / 90Hz）
> 定位：**全新的 VR 界面 + 从 PiliPlus 移植的 B 站业务层 + 实时 AI 2D→3D 播放**
> 日期：2026-12-19

---

## 1. 为什么是新 app

- PiliPlus 是 Flutter 手机/桌面客户端：只有一路 mp4 播放，没有 OpenXR/双目渲染。
- 上一轮结论：真立体 3D 必须走 PICO 的 VR 管线（Unity 6 + PICO Unity Integration SDK 3.4.0）。
- 用户决定：**不再改造 PiliPlus 的壳**，而是新做 app —— 业务（B 站 API/登录/取流/模型）从 PiliPlus 移植，界面完全重写。

**全新产品名：PiliVR**（暂定）。
**一句话**：戴上 Pico 4 Ultra，像走进一间私人影院；搜到 B 站视频，一键“3D 播放”，AI 实时给出左右眼视差。

---

## 2. 技术栈（已定）

| 层 | 选型 | 理由 |
|---|---|---|
| VR 引擎 | **Unity 6000.x LTS** | PICO 官方推荐 PICO Unity Integration SDK 3.4.0（Unity 2021.3.26–6.3） |
| 设备 SDK | **PICO Unity Integration SDK 3.4.0** | Pico 4 Ultra（OS 5）官方 SDK；系统 ≥5.14.0 |
| 业务层 | **C# / netstandard2.1**（`PiliVR.Core`） | 与 Unity 通用；无 UnityEngine 依赖，可用 `dotnet test` 单测 |
| JSON | Newtonsoft.Json 13.0.3（Unity 的 `com.unity.nuget.newtonsoft-json`） | Unity 生态最稳 |
| 深度模型 | **Depth Anything V2 Small**（ONNX / Unity Sentis 2.6.1） | 现成 Unity 包，GPU compute，带 0–1 归一 |
| 3D 渲染 | **DIBR shader** + PICO 双目 XR rig | 2D→3D 的主流非生成式做法 |
| 解码 | v0: Unity VideoPlayer + MP4 durl；v1: media3 ExoPlayer 插件（DASH 双轨） | 先简单后完整 |

### 2.1 开发机：Windows 还是 macOS？

**结论：用现有的 Windows 就行（本机就是）；要买新机优先 Windows + NVIDIA 独显；要选 Mac 就选 Apple Silicon（M 系），别选 Intel Mac。**

| 维度 | Windows | macOS |
|---|---|---|
| PICO Unity Integration SDK 3.4.0 | ✅ 支持（官方推荐 Windows 10） | ✅ 支持（macOS Sierra 10+；intel i5 / Apple M1+） |
| PICO Developer Center 1.5.1 | ✅ Win10 20H2+ | ✅ 有 Intel 与 Apple Silicon 版 dmg |
| Unity 6 + Android Build Support | ✅ | ✅（M 系原生） |
| OS 6 / PICO Spatial SDK（以后若做 Space Pro） | ✅ Win10/11 64 位、16GB+、GTX1060+、40GB | ⚠️ macOS 14 + **M1 Pro 起；Intel Mac 不支持**；要求 16GB+、40GB |
| 高通 QNN / NPU 工具链（可选） | ✅ 工具链更全 | ⚠️ 支持不佳 |
| 常见坑 | 路径不能有空格/中文；PDC 的 cmd 要英文；USB 选择性暂停；ADB 驱动 | 首次导入要 `sudo xattr -r -d com.apple.quarantine <sdk>`（`libPicoAmbisonicDecoder.dylib` 未签名告警）；需手动处理 adb 路径 |
| 本机现状 | **就是 Windows：`D:\Pico_Dev`，已开工** | 无 |

硬件建议：16GB+ 内存（官方最低 8GB）、NVIDIA GTX 1060 以上、USB 3.0、可用磁盘 50GB+（Unity + Android + SDK）。

> PiliPlus 的 Dart 业务层**不能直接跑在 Unity**：逐模块人工移植（下文 §4），只搬协议、参数和模型，不搬 UI。

---

## 3. 全新的 UI 设计

### 3.1 设计原则

1. **为 2–3m 的阅读距离设计**：最小字号 24（1m 画布 1080p 基准的 24–32px）；卡片大、点击目标 ≥ 48dp。
2. **深色玻璃面板**：底色 `#0B0D12`，卡片 `rgba(255,255,255,.08)` + 1px 亮边 + 大圆角 24；主色 B 站粉 `#FB7299` + 冷青 `#2BD9FE`。
3. **手柄优先**：右手柄射线（trigger = click），摇杆上下滚动；手部追踪可选；所有界面都要有**头控/自动跟随**回退。
4. **永远只有一个主动画面**：屏幕浮在眼前，切换时淡入淡出；不需要用鼠标键盘。
5. **3D 是主角**：视频详情页与播放器最显眼的位置就是“**3D 播放**”。

### 3.2 信息架构（5 个屏）

```
┌────────────────────────────────────────────────────────────────┐
│  ░░ PiliVR                          [🔍 搜索]      [👤 我]      │
│                                                                │
│  [ 推荐 ]  [ 热门 ]  [ 历史 ]  [ 设置 ]                           │
│                                                                │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌──────────┐  │
│  │  thumbnail │  │  thumbnail │  │  thumbnail │  │  ...      │  │
│  │  title...  │  │  title...  │  │  title...  │  │           │  │
│  │  UP · 12万  │  │  UP · 8万  │  │  UP · 3万  │  │           │  │
│  └────────────┘  └────────────┘  └────────────┘  └──────────┘  │
│  ░░ 弧形 3 列卡片架；远端自动渐隐                                  │
└────────────────────────────────────────────────────────────────┘
```

| 屏 | 内容 | 从 PiliPlus 移植/对应的数据 |
|---|---|---|
| **Home（首页）** | 顶部栏（Logo、搜索、头像）；Tab：推荐 / 热门 / 历史 / 设置；3 列大卡片（封面 + 标题 + UP + 播放量/时长） | 热门：`GetPopularAsync` ✅；推荐：待移植 `rcmd`；历史：本地 |
| **Search（搜索）** | 搜索框 + 结果卡片列表；支持系统输入/软键盘；分页 | `SearchVideoAsync` ✅（title 清 HTML） |
| **Detail（视频详情）** | 大封面、标题、UP、播放量/弹幕/日期、简介（折叠）、分P列表、画质选择；主按钮 **“3D 播放”**，副按钮“2D 播放” | `GetVideoViewAsync` ✅（含 pages） |
| **Player（播放）** | 2–3m 处巨幕（可调大小/距离）；底部 dock：⏮ 播放/暂停 ⏭、进度条、时间、`3D 开关`、`强度`、`画质`、`退出`；左上角标题 | `GetPlayUrlAsync` + `PlayUrlSelector` ✅；Depth+DIBR（见技术方案） |
| **Login（登录）** | 三选一：扫码登录（v2）、Cookie 粘贴、游客浏览 | Cookie 入口已有（`BiliClient.SetCookie`）；二维码登录待移植 |
| **Settings（设置）** | 账号/cookie 状态；深度模型档位 Fast/Balanced/Detail；默认强度/聚焦；屏幕大小；关于 | 本地设置（PlayerPrefs / JSON） |

### 3.3 Player 屏（最重要）

```
┌──────────────────────────────────────────────────────────────┐
│  ← 退出    【标题…】                                          │
│                                                              │
│               ╔═══════════════════════════════════╗          │
│               ║                                   ║          │
│               ║        video（左眼/右眼 DIBR）     ║  2–3m    │
│               ║                                   ║          │
│               ╚═══════════════════════════════════╝          │
│                                                              │
│  ──────────────────────────────────────────────────────────  │
│  ▶  ─────●──────────────────────  01:23 / 04:56              │
│  [ 3D ]  [ 强度 ▮▮▮▮▯ ]  [ 画质 1080P ]  [ 深度档 Fast ]  [ ⟳ ]│
└──────────────────────────────────────────────────────────────┘
```

- `3D` 开关：关 = 普通 2D（单眼原图）；开 = DIBR 立体（可随时切换）。
- `强度` 滑杆：max disparity（0–100%，默认约 1–2% 屏宽）；`聚焦`放设置里。
- `画质`：1080P / 720P / 480P（未登录限 480P）。
- 进度条：射线拖拽；`+15s/-15s`。
- 自动隐藏：松手 4 秒后淡出，点在视频上显示。

### 3.4 交互

- 右手柄射线 + trigger；摇杆：上下滚列表 / 左右拖进度条。
- `PICO XR` 的 input mapper / InteractionKit 可选用（PICO SDK 3.4.0 里有）。
- 眼睛/头控悬停高亮可选。
- 所有按钮加回馈音/微震（`UnityEngine.XR` haptic）。

---

## 4. 从 PiliPlus 移植的业务层（已落地 / 待移植）

`PiliVR.Core` = PiliPlus 的 `lib/http` + `lib/utils/wbi_sign.dart` + `lib/models*` 的 C# 重写。

### 4.1 已移植并验证（本仓库）

| PiliVR.Core（C#） | PiliPlus 参考 | 说明 |
|---|---|---|
| `BiliClient` | `lib/http/init.dart`（Dio + cookie jar） | 共用 cookie、UA、Referer、gzip、超时 20s |
| `WbiSigner` | `lib/utils/wbi_sign.dart` → `getMixinKey/encWbi/getWbiKeys` | `/x/web-interface/nav` 取 `wbi_img`，按天缓存 mixinKey，md5(query+mixinKey) |
| `BiliApi.GetVideoViewAsync` | `lib/http/video.dart` videoIntro (`/x/web-interface/wbi/view`) | 标题/UP/stat/pages 等 |
| `BiliApi.GetPlayUrlAsync` | `lib/http/video.dart:239` `videoUrl()` | `fnval=4048`、`fnver=0`、`fourk=1`、`try_look=1`，WBI 签名 `/x/player/wbi/playurl` |
| `PlayUrlSelector` | `lib/pages/video/controller.dart` `findVideoByQa()` / `updatePlayer()` | 按 qn + codec 偏好（avc1 > hev1 > av01）选 video；按 bandwidth 选 audio |
| `BiliApi.SearchVideoAsync` | `lib/http/search.dart` `searchByType()` | `search_type=video` + WBI；清 `<em>` 标签 + HTML 解码 |
| `BiliApi.GetPopularAsync` | PiliPlus 热门/热门列表 | `/x/web-interface/popular` |
| `Models/*` | `lib/models/video/play/url.dart` 等 | 只保留 MVP 用到的字段 |

**Probe 实跑**（匿名）：view ✅、playurl ✅（返回 6 video + 3 audio）、select ✅ (qn 32, avc1, audio 30280)、search ✅、popular ✅。

### 4.2 下一步要移植

| 优先级 | 功能 | PiliPlus 参考 | 说明 |
|---|---|---|---|
| P0 | Cookie 登录校验 / 账号信息 | `lib/pages/login/controller.dart` `loginByCookie()`；`lib/http/login.dart` | `BiliClient.SetCookie` 已有；还要一个 `/x/web-interface/nav` 结果判断 + 保存 |
| P0 | **推荐 feed** | `lib/http/video.dart` `rcmdVideoListApp()`（或 web wbi rcmd） | 首页默认 tab |
| P0 | 视频相关/推荐列表 | `lib/http/video.dart` related | detail 页底部 |
| P1 | 二维码登录 | `lib/http/login.dart` `getHDcode()` / `codePoll()`（TV 登录） | 或 web passport qr |
| P1 | 评论 | `lib/http/reply.dart`（REST，不是 gRPC） | 详情页评论区（可折叠） |
| P1 | 弹幕 | `lib/http/danmaku.dart`（protobuf 拉取） | 2D 层可选，先不做 |
| P1 | 历史 / 收藏 / 稍后再看 | `lib/http/` 对应 | 本地 + 接口 |
| P2 | PGC / 直播 / 动态 / 私信 / 投稿 等 | PiliPlus 全量很大 | MVP 不做 |
| — | **不移植**：gRPC / protobuf 生成代码（大量）| — | 只做 REST，够 MVP |

---

## 5. Unity app 结构（待建）

```
Assets/PiliVR/
  Scripts/
    App/        AppRoot.cs        状态机：Boot → Home ↔ Search ↔ Detail ↔ Player
                ScreenStack.cs    只保留一个 active screen
    Bili/       PiliVR.Core 源码（见 src/PiliVR.Core）
    Player/     VideoSource.cs      解出的 videoUrl/audioUrl + 头部
                VideoDecodeLayer.cs  v0 VideoPlayer | v1 ExoPlayer(media3)
                DepthEstimator.cs    DepthAnythingSentis 包装
                DibrRenderer.cs      shader 参数（强度/聚焦/开关）
    UI/         HomeScreen.cs / SearchScreen.cs / DetailScreen.cs
                PlayerScreen.cs / LoginScreen.cs / SettingsScreen.cs
                Widgets/ VideoCard.cs TopBar.cs BottomDock.cs Toast.cs
    Input/      LaserPointer.cs    手柄射线 → EventSystem
  Shaders/      StereoDibr.shader
```

**启动流程**

```
AppRoot.Awake():
  BiliClient(Cookie from PlayerPrefs) → BiliApi
  ScreenStack push HomeScreen
HomeScreen:
  api.GetPopularAsync(page) → 渲染 cards
  on card click → push DetailScreen(bvid)
DetailScreen:
  api.GetVideoViewAsync(bvid) → 渲染
  on "3D 播放": api.GetPlayUrlAsync(bvid, cid, qn) → PlayUrlSelector.Select
                → push PlayerScreen(SelectedStream, meta)
PlayerScreen:
  VideoDecodeLayer.Play(stream) → videoTexture
  DepthEstimator.Process(videoTexture) → depth (30Hz async)
  DibrRenderer.SetDepth(depth); 每眼 shader 偏移 → 输出
```

**解码选择**
- v0: `VideoPlayer.url` 需要 MP4 直链。`playurl(fnval=1)` 返回 durl（MP4，360P/480P）。需要本地 127.0.0.1 代理补 `Referer/UA`。
- v1: 原生 media3 `ExoPlayer` + `MergingMediaSource(video-only, audio-only)`（B 站 DASH 是整文件 URL）。通过 Android 插件把 `SurfaceTexture` 给 Unity 或直接在原生里做 GL 后处理。
- 试流时 PiliPlus 的 `VideoUtils.getCdnUrl()` 里选 `backup_url` 的规则可以照抄。

**Cookie / header**
- 一律 `Referer: https://www.bilibili.com/`，UA 用 `BiliClient.UserAgent`。
- Cookie 存在 `PlayerPrefs` 里（应用私有），不要打日志。

---

## 6. 开发顺序

| 阶段 | 产出 | 验收 |
|---|---|---|
| ✅ S0 | `PiliVR.Core` 业务层 + Probe | 真实接口 view/playurl/search/popular 通过 |
| S1 | Unity 6 工程 + PICO SDK 3.4.0；世界空间 uGUI 框架；Home/Search/Detail 接真实接口 | 头显里能看首页、搜到视频、进详情 |
| S2 | Player：VideoPlayer 播放 2D（先用 durl MP4 + 本地代理） | 能看视频 |
| S3 | Depth Anything（Sentis）+ DIBR shader：3D 开关 | 眨眼/开/关 有视差；在 Pico 4 Ultra 上量出 ms |
| S4 | 登录（cookie）、推荐 feed、历史；UI 打磨 | 日常能当 B 站客户端用 |
| S5 | media3 ExoPlayer DASH（1080P+）、弹幕/字幕、评论 | 完整 |

---

## 7. 待确认 / 风险

- 推荐 feed 的接口：PiliPlus 用 app 端 `rcmdVideoListApp`（参数多）；先用 web 端 `wbi/index/top/feed/rcmd` 或热门兜底。
- Cookie 登录：v1 用粘贴 Cookie（PiliPlus 的 `loginByCookie` 模式）；扫码要移植 `getHDcode` + `codePoll`。
- 中文搜索/内容有风控（v_voucher）——需要在 UI 上提示重试。
- 性能与 DIBR 细节见 `../Pico4Ultra_3D播放_技术方案.md`。
- PiliPlus 是 GPL-3.0；本 app 为协议/思路级重写，分发前请确认许可与 B 站条款。
