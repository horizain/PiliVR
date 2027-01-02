# PiliVR 3D · PICO 4 Ultra 选片与播放

**0.9.0 影院版**　从此 Git 标签复现 PICO 4 Ultra 试戴版本，请在 `player` 目录运行 `python3 build.py --hybrid-518`，安装 `build/PiliVR-3D-hybrid-518.apk`，在「PiliVR 3D · 影院」中选择 518。该构建和普通版可并存，普通构建不启用此连续投影路径。标签标识源代码版本，沿用原 APK 的 Android 版本字段。

518 为轻微、标准、增强三档共用同一连续曲面，主要改善人物边缘破碎、暂停掉回平面以及 HUD 显隐时的画面跳动。贴近物体的背景线条仍可能跟着前景移动。详见[投影路径和真机检查](tests/hybrid_518.md)。

[默认 APK](PiliVR-3D.apk) 使用 DA2 Small W8A16。首次使用以 518×294 的 R6-A 递归模型启动，可切换到原版 E4 448×252。保留有效的历史选择。[R6-A 模型与 E8 运动补偿](../docs/DA2_E4_BASELINE.md) 记录模型来源、构建与同片对照方法。

**播放设置 → 运动插帧**有三档。首次启动默认关闭。选择 **2 倍** 时，30 fps 片源的目标是每秒 30 张新深度图和 60 张双眼画面。选择 **省电 40 帧** 时，目标约为 20 张新深度图和 40 张双眼画面。两档都沿用选定的估深分辨率和单眼分辨率。播放栏显示实测的估深、生成和提交速度。头显刷新率单独协商，这台设备提供 72 和 90 Hz。

**播放设置 → 显示档位**提供 **1920 · 72 Hz** 和 **2400 · 90 Hz**。点击后立即应用并记住单眼分辨率与播放刷新率。插帧、估深分辨率、3D 强度、银幕尺寸和距离保持原值。要使用其他组合，在「分辨率与刷新率」中单独调整，再点「保存并返回」。自动刷新率或其他组合不会选中任一快捷档。

**电池放电对照**。单眼影片层从 2400×1350 降到 1920×1080，像素数减少 36%。本地 1080p30 AV1 片段在 72 Hz 下，2 倍档测得 30.00 fps 估深、60.00 fps 提交，省电档测得 20.01 和 40.00 fps。两档分别约 10.79 W、9.93 W，换成 90 Hz 分别约 11.82 W、10.14 W。2400 档、90 Hz、2 倍插帧时约 12.95 W。测试使用同一台 PICO 4 Ultra、电池供电、DA2 518×294、增强档、隐藏控制栏，取同一片段第 12–110 秒内的完整计数窗口。整机功耗按每秒电池电流与系统上报电压估算，受电量、温度和后台负载影响，小差异只供参考。

**快捷档真机复测**。同一部本地 1080p30 AV1 影片，接外部电源，仅测试帧率。从 2400 / 90 Hz 切到 1920 / 72 Hz 后保留 2 倍插帧。1920 档第 12–250 秒内完整窗口平均接收 30.00 张新深度图、向 OpenXR 提交 60.00 张新双眼画面，7,038 张原帧全部配对，未漏交。连续约 12 秒的最低提交速度为 59.92 fps。PICO 的 235 个系统样本中有 4 个报告迟帧。省电档反向切换后仍保持约 20 帧估深、40 帧提交。结果仅覆盖这段影片，不能据此判断面板实际出光或头动时是否撕裂。

**此前的本地 AV1 2 倍插帧测试**使用本机编译的 Mac 版和 PICO 4 Ultra。1080p30 硬解、DA2 518×294、单眼 2400×1350、90 Hz，第 8–401 秒内的完整采样窗口平均每秒提交 30.00 次估深、接收 29.98 张新深度图、向 OpenXR 提交 60.00 张新画面。11,726 张原帧全部配对，其中 7 张切镜中间帧使用单向预测。测试在 6 分 41.8 秒时因头显休眠结束。结果仅覆盖该本地片段。下方 B 站点播记录来自此前的测试。

**B 站 30 fps 点播**可先用 1920 · 72 Hz、DA2 518 和 2 倍插帧。常速播放时，播放器保留一帧画面，等对应的深度图到达后一起绘制。若连续掉帧，可改用省电 40 帧或关闭插帧。早期版本曾在单眼 2400×1350、1080p30 点播上测得关闭插帧时估深 30.00 fps、提交 30.02 fps，开启插帧时为 24.93 和 50.62 fps。该记录只适用于当时的版本、片段和设置。

在「播放设置 → 字幕处理」中可按需开启硬字幕保护或内封字幕首轨。默认关闭。参见 [E4 双眼回放与字幕检查](../docs/DA2_SBS.md)。

### 历史版本与验证记录

[最终 APK 副本](build/PiliVR-3D-final-temporal.apk) · [原版模型回退包](build/v060/PiliVR-3D-stock.apk) · [立体渲染试戴版](build/PiliVR-3D-stereo.apk) · [播放设置预览](checks/v050/controls-preview.png) · [控制栏预览](checks/v050/transport-preview.png) · [0.5.0 选片图册](checks/v050/index.html) · [v060 真机验证](checks/v060/headset.md)

旧版 ZipDepth APK 是最终时序优化模型版本，包含 B 版四列首页、浅色玻璃浏览、影片与 UI 双窗口合成层、90 Hz 请求、1920/2400/2880 单眼档、320/384/512 ZipDepth 档、深度图调试、动态玻璃设置面板、瞳距辅助标定、系统文件选择、扫码登录、双眼立体渲染和可关闭的插帧。Edge01 回退包保存在 `build/before-final-temporal/PiliVR-3D-edge01.apk`，原版模型回退包保存在 `build/v060/PiliVR-3D-stock.apk`。这轮真实头显短测记录在 [v060 真机验证](checks/v060/headset.md)，其中 320 档插帧稳定生成约 50 帧/秒，OpenXR 实际报告 90 Hz。512 档仍保留用于画质比较，但当前设备上不承诺实时插帧。

**0.5.1** 沿用包名 `dev.pilivr.zipplayer` 和本机签名。已在 PICO 4 Ultra 覆盖安装，保留两部本地影片的读取授权。选片、播放、手柄与暮湖背景用 OpenXR 合成，未更改系统全局键位。暖木影厅与 MR 客厅后续开发。

## 选片与播放

- 点选片页右上角的**月亮**开启夜间模式，点**太阳**恢复浅色。也可以在「设置 → 播放与外观」中选择主题。看片时按左手菜单键，在播放设置顶部直接切换。首次使用默认为浅色，选择保存在这台头显上。主题仅调整界面和封面亮度，影片、弹幕和系统亮度保持原样。
- **推荐**页顶部优先显示未看完的影片和上次进度，点 **3D 续播** 可继续观看。下方点 **换一批** 可刷新推荐。推荐服务不可用时尝试热门，断网仍可打开本地视频。
- **搜索**。点放大镜，用手柄输入拼音、关键词或 BV 号。可选联想词，也能打开系统键盘或用蓝牙键盘。搜索记录保存在这台设备上，可手动清空。
- **详情**。点封面打开简介、分集、相关视频和热门评论，选 3D 或 2D 播放。首选画质有自动、480P、720P 和 1080P，自动优先取可用的最高普通档位，最高请求 1080P。实际轨道尺寸受片源和账号权限影响。没有可用的授权轨道时会给出提示。
- **本地**。从顶栏文件夹选《捕风追影》《让子弹飞》、12 秒的 1080P 测试片或 **打开其他视频**。文件选择器授予单个视频读取权限，片库保留最近加入的十个入口，也支持从文件管理器打开视频。
- **我的**。头像页提供观看历史、收藏、稍后看和登录入口。本机片单与 B 站账号列表相互独立，收藏和稍后看按钮只写入本机。扫码登录后可以读取关注更新、稍后看、历史和收藏夹。没有点赞、关注、投稿或上报观看进度等写入操作。
- **设置**。顶栏滑杆图标可修改估深、强度、播放画质、银幕和瞳距。浏览时暂停放映。按 B 或 Y 逐级返回，首页可点 **返回播放**。手动暂停仍保留。本地影片可从选片设置切换音轨和从头播放。
- **账号**。在头像页点 **扫码登录** 即请求二维码。正式账号状态保存在应用私有目录中，使用 Android Keystore 加密，最多保留七天。密钥不可用时仅保存在内存中。退出本机账号时，删除登录状态，保留本机片单和历史记录。

### 戴着头显扫码

按设备内《使用引导》操作。将电脑和头显连接到同一局域网，在 **控制中心 → 投屏 → 投至浏览器** 查看网址。在自己的电脑上用 Chrome 或 Edge 打开网址，点击 **建立投屏**，在头显内允许。进入 **我的 → 扫码登录**，点二维码放大，用手机哔哩哔哩 App 扫电脑屏幕，在手机确认后结束投屏。请勿把二维码发给他人。

手机确认后，应用会等待账号服务同步，遇到短暂超时自动复查。若显示 **等待账号同步**，先点 **重新确认**。过期或未获得登录状态时再生成新码。日志只记录登录阶段名和数值结果码。

## 播放时比较画质

1. 点影片显示控制栏，再点滑杆图标，或按左手菜单键。在 **播放设置** 中可调整立体强度、估深分辨率、深度图、运动插帧和字幕处理。浅色模式用白字和玻璃高光显示当前选项，夜间模式用青色文字和描边标出当前选项。
2. 保持银幕和立体强度不变，点暂停，在同一帧比较 DA2 的 **448×252、518×294** 两档。使用旧模型的构建可比较 **320×192、384×224、512×288**。可以观察人像发丝、手指和栏杆，再继续播放看运动边缘。点 2D 对比原画。关闭面板不会改变暂停状态。
3. 对照模型输出时，在 **深度图** 选择 **并排** 或 **画中画**。控制栏上的深度图图标也可循环切换。近处亮，远处暗，左右眼共用同一张灰度图，隐藏控制栏后仍可看到。3D 和 2D 使用同一条深度亮度刻度（3D 时把视差曲线还原回深度再显示），3D 画面另外包含参与视差计算的清理、边缘对齐与包络。深浅表示相对关系，不能当作米制测距。
4. 点 **显示档位** 中的 **1920 · 72 Hz** 或 **2400 · 90 Hz** 可直接切换。点 **分辨率与刷新率** 查看 1920、2400 或 2880 单眼档、幕宽、观看距离和实际刷新率。拖动滑杆或点击加减调整幕宽与距离。在 **播放刷新率** 一行选择 **自动**、**72 Hz** 或 **90 Hz**。点 **保存并返回** 保存，按 B 或 Y 撤销本次设置。单眼渲染分辨率和模型输入分别调整。

## 银幕和合成层

默认每眼 **2400**，幕宽 **5.2 m**，距离 **3.1 m**，正中水平视角约 **80°**。幕宽范围 3.2–7.2 m，设置页加减每步 0.2 m。观看距离 2.2–5.0 m，每步 0.1 m。宽度、距离变化时界面保持固定视角。**恢复默认** 后需要再保存。可从选片页右上方的播放设置进入同一页，用摇杆上下选择、左右调节，按 A / X 确认。

| 单眼渲染 | 每眼影片层或选片页 | 控制栏和标定层 | 头显接收的手柄投影层 |
|---|---|---|---|
| 1920×1920 | 1920×1080 | 1920×800 | 1920×1920 |
| 2400×2400 | 2400×1350 | 2400×1000 | 2400×2400 |
| 2880×2880 | 2880×1620 | 2880×1200 | 2880×2880 超采样后缩至 2560×2560 |

这台 A9210 的 OpenXR 会话报告推荐投影尺寸 1920×1920，单眼投影矩形上限 2560×2560，独立纹理上限 16384×16384。影片左右眼分别用一个 [OpenXR 四边形合成层](https://registry.khronos.org/OpenXR/specs/1.0-khr/html/xrspec.html#XrCompositionLayerQuad)，界面另用一层，最上方的透明投影层绘制手柄射线。插帧播放时，控制栏、射线和透视都隐藏后可以省去空投影层。显示控件或运行时要求投影时自动恢复。影片和界面不经过投影层缩放。标定时隐藏影片，界面拆成左右两层。每次重绘都沿用相同的逻辑坐标与射线命中区域。

提高单眼档位会增加影片视差采样和文字栅格化的分辨率。1080P 片源的原始细节和面板物理像素不会增加。调整银幕大小或距离会改变画面在视野中占用的面积。关闭插帧后电影按片源帧率更新，头部追踪、射线和合成器可独立刷新。

播放刷新率只对当前应用生效。默认按片源和插帧档位自动匹配。播放器通过 [XR_FB_display_refresh_rate](https://registry.khronos.org/OpenXR/specs/1.0/man/html/xrRequestDisplayRefreshRateFB.html) 查询当前会话的可用频率。手动值仅在播放中使用，暂停和浏览时恢复界面刷新策略。设备不提供所选档位时自动匹配。控制栏和银幕页显示运行时回报的频率，实际提交速度见日志。对照测试可用 `--ei displayPreset 1920` 或 `--ei displayPreset 2400` 选择对应的快捷档。也可在打开影片时传入 `--ei renderEye 1920 --ei playbackHz 72`，以上参数仅对本次会话生效，不会改写系统开发者选项和应用保存的设置。传入 `--ei playbackHz 0` 可切回自动。用 `collect.py --status` 的 `DISPLAY preset` 核对快捷档请求，`XR rate` 和 `XR eye` 核对实际刷新率和单眼档位。

此前在这台设备上，电量 22% 时即使省电开关关闭，OpenXR 和单应用性能工具也都只列出了 72 Hz。充到 25% 后，系统重新提供 90 Hz。已在 **设置 → 开发者 → 性能调试工具 → PiliVR 3D** 单独选择 **90** 并保存，分辨率、CPU、GPU、固定注视点渲染保留跟随系统。若再遇到 72 Hz，先充电，再重开播放器查看刷新率。高刷会增加耗电和发热。按系统提示，设备交给他人使用前，在同一页恢复默认设置并保存。

## 手柄

| 操作 | 播放时 | 选片或设置时 |
|---|---|---|
| 任一手扳机或摇杆点按 | 点画面或空白显隐控制，点播放键暂停或继续。按住进度条拖动，松开跳转 | 点击射线指向的项目，按住列表拖动 |
| 拨动任一摇杆 | 移动控制栏或设置的焦点 | 上下滚动列表，左右移动焦点。银幕页上下选项、左右调节 |
| A 或 X | 确认当前焦点，隐藏时先显示控制栏 | 确认当前选项或对话框 |
| B 或 Y | 从播放设置返回，播放时回到选片 | 逐级返回，或撤销未保存的调整 |
| 左手菜单键 | 打开或收起播放设置 | 打开或返回设置页 |
| 按住下方横条移动手臂 | 移动银幕，前后推拉改变距离 | 移动选片窗口，前后推拉改变距离 |
| 指向窗口按住抓握键 | 可移动银幕，前后推摇杆调远近 | 可移动窗口，前后推摇杆调远近 |
| 射线对准四角，按住拖动 | 显示控制栏后，拖银幕角落等比例缩放 | 拖选片窗口四角等比例缩放 |
| 长按 PICO 键 | 系统重置视野 | 系统重置视野 |

手柄对应关系来自 [PICO 开发者手柄指南](https://developer-cn.picoxr.com/document/web/design-interaction-controllers/)、[PICO 4 Ultra 输入映射](https://developer.picoxr.com/zh/document/unity/input-mapping/) 和 [PICO OpenXR 配置](https://github.com/Pico-Developer/PICO-Unity-SDK/blob/main/XR/Runtime/Scripts/OpenXRFeatures/Interactions/PICO4UltraControllerProfile.cs)。手柄均使用独立的瞄准姿态和白色射线。角落出现双向箭头时表示可缩放。系统 Home 和截屏键保持系统用途。

PICO 4 Ultra 的 5.15.8 内置《使用引导》在“如何调整全景屏？”介绍了按住导航栏下方控制条，移动手臂调整位置和远近。在“如何调整窗口？”介绍了拖底条移动和拖四角缩放。抓握键配合摇杆见 [5.12.0.U 系统更新记录转载](https://news.nweon.com/125410)。这里在 OpenXR 窗口和独立银幕上实现了对应操作。窗口与银幕的宽度、距离分开保存，空间位置在重新居中后重置。

## 瞳距与辅助标定

按菜单键，点 **瞳距与标定**。也可在选片窗口的设置中选 **瞳距与辅助标定**。进入标定时影片暂停。

- **镜片瞳距**。左侧读数来自 OpenXR 两个视点的空间距离，只反映当前运行时眼位。点 **打开系统瞳距** 进入 PICO 的瞳距设置，由佩戴者确认调整。关闭 PICO 浮窗后回到标定图。[PICO 4 Ultra 规格](https://www.picoxr.com/global/products/pico4-ultra/specs) 标明镜片间距范围为 58–72 mm。
- **对齐检查**。注视中央十字，检查双色竖线能否对齐。三个圆环分别演示近景、屏面和远景。参考环与影片使用相同的视差方向和银幕尺寸限制，影片会根据镜头内容自动调整会聚。标定图无法测出人的生理瞳距。
- **会聚平面**。从标准 0 开始，点「增强出屏」让物体靠近，点「推远画面」让物体后移。远景达到视差上限时，继续推远的效果会减弱。旧版保存的档位会保留，正负方向按修正后的规则生效。
- **影片虚拟眼距**。默认跟随系统，可点 ±0.5 或左右拨动摇杆，以 0.5 mm 为步长调节，范围 58–72 mm。手动值与运行时眼位间距的比值用来缩放影片视差和两侧参考点的偏移。控制界面、双眼追踪、镜片位置保持不变。点 **保存并返回** 记住调整，点 **恢复跟随系统** 再保存可还原。按 B 放弃本次影片调整。播放器不会撤销用户已在 PICO 系统中确认的镜片设置。

## 当前实现

- [Kotlin 页面与业务](kotlin/shared) 负责选片、搜索、详情、账号和网络请求。浏览页用 1536 × 1152 逻辑坐标，播放控制栏、银幕和标定页保持 1536 × 640。两者共用 [C++ 指向逻辑](native/panel_geometry.h)。浏览时暂停影片，复用闲置的 16∶9 四边形，返回时重新提交双眼画面。[暮湖](assets/README.md)采用独立全景合成层，背景渐变有单独缓存，文本和封面按当前单眼档位绘制。
- [Android 接口](kotlin/android) 接入系统输入、授权文件和本机偏好。[Java 播放器](java/Playback.java) 支持本地文件、单段 MP4 和 DASH 音视频双轨。根据实际返回的编码和画质选择常规视频轨道，优先 AVC，音频取可用的高码率轨，网络错误时尝试同轨备用地址。

- [LibVLC Android](https://repo.maven.apache.org/maven2/org/videolan/android/libvlc-all/3.7.8/) 从文件描述符读取片源，优先用 MediaCodec 硬解到 OES 外部纹理。音频输出为双声道，实时 3D 的基础音频补偿为 65 ms，用户调整量单独叠加。可选内封首轨独立合成。B 站弹幕单独绘制。暂不支持 DRM 播放，外部音轨与字幕未做自动匹配。
- 本地 AV1 影片在自动解码模式下由 [Av1Video](java/Av1Video.java) 探测首条视频轨，使用 Android 报告的兼容硬件解码器，直接向同一个 3D 视频 Surface 输出。带音轨的影片由 LibVLC 处理音频，视频时钟跟随音轨进度。无音轨影片使用单调时钟。硬解不可用、报错或启动后收不到连续画面时回到软件解码。在播放栏点亮“软解”可手动切换。内封字幕首轨需要 VLC 的视频输出，选择该模式后由 VLC 播放。在线点播、直播和其他编码沿用原有路径。
- 打开本地 23–30 fps 的单目 AV1 文件时，若已开启 3D 且设备支持运动插帧，播放器会尝试[保留解码队列中的各帧](https://developer.android.com/reference/android/media/MediaFormat#KEY_ALLOW_FRAME_DROP)，在追赶音频时限制连续送帧的速度。渲染器逐张取帧，避免忽略同时到达的通知。解码器不支持这一选项时会先重试默认硬解配置。这样也能在播放中途开启插帧。
- 在自动模式下用 `python3 collect.py --status --side-by-side` 检查 Mac 版。AV1 日志中 `decoder=c2.qti.av1.decoder` 且 `shown` 持续增加表示高通硬解已向视频表面交付新帧。核对 `CADENCE` 里的 `latchFps` 和 `presentFps` 可分别查看渲染器接收和提交的实际帧率。
- 视频线程提交缩小后的 RGBA 副本。[估深线程](native/depth_backend.h) 独占模型、递归状态和功耗配置，按需加载 DA2 或旧版 ZipDepth。[异步队列](native/async_depth.h) 仅保留最新待处理帧和最新完成结果。切档、跳转、换片和镜头切换会让旧结果失效。退出播放会话时才等待线程结束。
- 视频继续使用当前帧的颜色。有可用深度时，支持运动估计的设备可通过 GPU 将深度对齐到当前帧。播放中深度超过 100 ms 开始减弱，达到 160 ms 或尚无结果时显示平面画面。**高帧省电**仅控制高帧率视频是否隔帧提交估深，两种状态都异步。调试页 HTP 显示后台执行耗时，PIPE 显示视频线程耗时，两者可重叠。
- 双眼共享一张经过[归一化](native/depth_normalization.h)的深度图。空间深度可调 75%–135%。[局部视差约束](native/disparity.h)根据前景在每行的宽度和相邻背景的深度限制突出量，把同一物体内部的深度延伸至轮廓。超过标准档基准时，宽度约束按标准值与实际位移的几何平均值计算，并保留上限，避免把小主体的增强档增益完全抵消。开启头动视差后，高强度档会留出横向移动的余量。
- 常规 [GPU 视差处理](native/disparity_gpu.h)把场景表面和双眼视差分开保存。[表面跟踪](native/surface_history.h)比较相邻帧的外观、深度和双向运动，仅复用匹配的几何信息。如果细小轮廓延伸到较宽的前景，先检查轮廓两侧的背景和沿途的深度，再决定能否沿用主体深度。两条轮廓短暂靠在一起时，宽度改变对深度的影响会减小。刚露出的背景、跳转和换镜会放弃相应的旧数据。
- [双眼投影](native/stereo_projector.h)按扫描线从左右两个方向求可见位置。插帧先在相同的屏幕和会聚条件下分别投影两张原帧，再沿运动轨迹搬移两眼的可见位置。原帧和插帧共用同一个取样约束。在叠加头动之前，横向每走一格，采样点在原图上前进半格到两格，避免在边界重复采同一点或跳过大片细节。以三次 B 样条重建坐标，再读取全分辨率颜色。[遮挡处理](native/projected_layers.h)先检查相邻背景的深度和纹理能否对齐。如果纹理不足以定位，需要上下两侧都能印证露出的背景，缺少证据时保留原图取样。边缘像素混有原背景颜色时，按前景覆盖比例替换背景分量。单目画面没有记录被挡住的内容，发丝等细边和快速运动仍可能有误差。每眼影片层为 16∶9，1920×816 片源上下留黑。
- 依照 [PICO Native OpenXR](https://developer.picoxr.com/document/native/) 使用 Khronos Android Loader、OpenGL ES 3 和独立合成层。头部追踪与视频估深在独立线程上工作。画面按最新完整双眼帧提交，跟踪刷新不等待模型推理。
- 首次启动默认关闭**插帧**。播放器会先检查 Adreno 的 `GL_QCOM_motion_estimation` 能力，只有能力可用时才能从播放设置开启。视频线程使用跨上下文 GPU fence 交接成品纹理，避免 3D 渲染在每帧末尾被 CPU `glFinish` 阻塞。
- [运动插帧](native/video.h)在估计运动时加入颜色边缘，帮助区分亮度相近的物体和背景。前后帧的运动方向不一致时，播放器会检查候选位置的颜色、深度和双向运动，优先保留能对齐的轮廓。固定在画面中的细线和文字会与背景的运动分开判断，避免平移时出现副本。普通 3D 插帧先生成一张[共享的彩色中间帧](native/motion_surface.h)，再走原帧的双眼绘制流程。缺少必要的 GPU 能力或缓冲区时保留原有的单通道路径。原生左右格式、完整分层深度模式和切镜预测各自独立。
- [快速平移和切镜](native/motion_match.h)会结合相邻帧的实际颜色判断。亮度接近但颜色大面积变化时也会检查切镜。大范围运动必须能解释两帧之间的变化，才会按镜头平移处理。切镜时只使用上一镜头的可信运动做短时预测，缺少可用的历史运动时跳过该次插帧。
- [插帧时序](native/motion_pacer.h) 按预测显示时间逐帧选择已完成的双眼画面。24–30 fps 点播插帧时，先绘制中间帧，再在源帧周期中点附近绘制原帧。下一帧提前到达会结束等待。错过一次刷新后仍保留输出时钟的相位，持续接近满队列时才跳过整对画面。
- APK 在原有 OpenXR 权限上增加 INTERNET。无需相机、麦克风或整个媒体库的权限。已单独授权读取两部影片。两个原文件留在头显上，APK 内只有公开测试片和模型。内置片源见 [Taurus 测试序列](https://media.xiph.org/video/derf/ftp.ldv.e-technik.tu-muenchen.de/pub/test_sequences/1080p/ReadMe_1080p.txt) 和 [组件说明](notices/README.txt)。

## 0.3.0 真机记录

以下为历史本地播放数据。[0.4.0 本地和网络实测](checks/v040/headset.md) 与 [0.5.1 验证](checks/v051/headset.md) 单独记录。

PICO A9210 · PICO OS 5.15.8 · Adreno 740。测试版使用同一套原生渲染代码，播放时静音，避免改动日常使用的进度和参数。手柄操作测试采用确定的模拟射线与按键。真实手柄的旧版佩戴记录见 [0.2.0](checks/v020/controller.log)。

[首次日常版启动](checks/v030/first-release.log) 从《捕风追影》原有进度继续播放，单眼 2400、ZipDepth 512、标准立体强度。OpenXR 记录到 72 → 90 Hz 的变更，合成器随后报告 90/90。两个稳定窗口的 XR 提交速度为 90.0 和 89.8 帧/秒，影片更新都是 25.0 帧/秒。视频工作线程每帧平均约 29.5 ms，取帧至提交平均约 35.2 ms，期间未记录到回调跳过、双眼成品帧遗漏或 VLC 影片丢帧。合成器偶有迟帧，不能据此推断整部电影零迟帧。

[图层像素检查](checks/v030/layer-check.json) 基于公开测试片，分别读回左右眼影片、透明界面和射线。用投影层的双色标记交叉核对标定图，左右眼图层和 OpenXR 视图顺序一致。诊断图与性能采样分开录制。

[银幕切换](checks/v030/display.log) 覆盖三种分辨率、两根滑杆、保存、恢复默认和取消。按 384 档保持同一时间戳，三个尺寸都生成了独立的双眼画面。[估深对照](checks/v030/demo.log) 在同一帧依次比较 384、512、320、2D、320。2D 时双眼 RGB 差值为零，切回 320 后复现此前结果。

[日常版启动](checks/v030/installed.log) · [2880 搭配 512 的 72 Hz 初测](checks/v030/large.log) · [0.2.0 数据](checks/v020/summary.json)

断开 USB 快充前，90 Hz 持续播放短测覆盖《捕风追影》2400 搭配 512。银幕、标定、估深切换和 2880 档初测在 72 Hz 下完成。两部影片的 18 组 90 Hz 对照尚未采集。未采集项目列在 summary.json 的 not_recorded 中。

## 重装与复现

### macOS（Apple Silicon）

在 `player` 目录使用 Python 3.9 或更高版本和 PATH 中的 `adb`。先将环境变量 `PICO_IP` 设为头显的局域网地址。下面从已安装的 PiliVR 提取测试片并校验 SHA-256，随后将 Corretto 17、Android 35、NDK r29、QAIRT 2.53 的 QNN 头文件和库等依赖安装到 `.tools`。默认 DA2 构建使用仓库中的两份模型。已有 `build/demo-clock.mp4` 时可以直接运行 `python3 prepare.py`。

```sh
export ANDROID_SERIAL="${PICO_IP}:5555"
adb connect "$ANDROID_SERIAL"
mkdir -p .tools
adb pull "$(adb shell pm path dev.pilivr.zipplayer | tr -d '\r' | cut -c9-)" .tools/installed.apk
python3 prepare.py --demo-apk .tools/installed.apk
```

**保留无线 ADB**。用 USB 接入一台已授权的 PICO 4 Ultra，在可信的私有 Wi-Fi 下双击 `adb-wifi.command`，或执行 `python3 install.py --skip-install --remember-wifi`。脚本核对 USB 和无线连接的设备序列号，输出当前地址，不会安装应用或控制播放。拔线后可用 `export ANDROID_SERIAL=头显IP:5555` 选择无线连接。

普通 `adb tcpip 5555` 使用设备授权，传输没有 TLS 加密。端口会保留至系统重启或手动关闭。此处记忆的是 Mac 上的部署偏好，未修改头显启动项。系统重启后，重新接上 USB，取消原来的 `ANDROID_SERIAL`，正常运行 `install.py` 安装时会为同一头显和同名 Wi-Fi 重开端口，地址可随 DHCP 改变。也可以直接双击脚本恢复。仅执行状态查询不会重开端口。删除 `.tools/adb-wifi` 可取消记忆。要关闭当前 TCP 监听，在仅连接一台 USB 设备时执行 `adb -d usb`。

**覆盖安装**需要原构建机的 `.tools/pilivr-local.keystore`。可用 `--keystore` 指定现有文件。下列命令会先验证证书是否与头显里的 APK 一致，任一步失败就停止。安装使用 `adb install -r`，不会自动卸载或清除数据。

```sh
python3 build.py --match-apk .tools/installed.apk &&
python3 verify.py &&
python3 install.py --start
```

**并排安装**可保留原应用，独立包名为 `dev.pilivr.zipplayer.mac`，首次登录和设置独立。后续继续使用同一密钥和 `--side-by-side` 即可保留登录。未指定密钥且默认文件不存在时，普通构建会生成本地开发密钥，请妥善备份。若需要在另一台机器上签名，可用 `python3 build.py --unsigned` 生成已对齐的未签名包。

```sh
python3 build.py --side-by-side &&
python3 verify.py --side-by-side &&
python3 install.py --side-by-side --start &&
python3 verify.py --side-by-side --installed
python3 collect.py --status --side-by-side
```

`verify.py --installed` 会对照本机 APK 和设备安装包的 SHA-256。`--device` 还会核验两部本地影片的持久读取授权。Mac 上可用 `python3 verify.py --side-by-side --pc` 加跑离线页面和手柄回放，需要 Xcode Command Line Tools 提供的 clang++。

可选的 AV1 真机回归测试需要 Python 的 `imageio-ffmpeg` 及带有 libsvtav1、libx264 编码器的 FFmpeg。使用 `ANDROID_SERIAL="$PICO_IP:5555" python3 tests/android_av1.py`，脚本在本机生成静音样片，临时上传到头显并在独立进程中验证 8 位 MP4、10 位 MKV 的硬解首帧、暂停、倍速和前后跳转，同时验证 AVC 走原路径。测试结束后删除临时文件。脚本不启动播放器，也不读取片库。

**30 fps 真机检查**可使用 1080p、30 fps 点播源、DA2 518 增强档，关闭运动插帧、硬字幕保护和内封字幕。深度图画中画和并排模式也使用共享引导图，保留原始深度预览。25 fps 片源关插帧后按 25 fps 播放。对正常帧间隔的 24–30 fps 点播源，播放器在提交下一帧估深时绘制上一帧，按时间戳配对 RGB、引导图和深度。切镜时先收取已完成的上一帧结果，再重置模型。暂停、跳转时的单帧预览、直播和插帧使用各自的处理路径。核对 `VIDEO` 的 `exact`、`frames`、`flat` 和 `reused`。其中 `acceptedDepthFps` 表示每秒收到的新深度，`XR newVideo` 表示每秒提交的新画面，`display` 是 XR 渲染循环频率。

**2 倍插帧真机检查**。开启运动插帧并保持同一片段、画质和头显刷新率。用 `python3 collect.py --status --side-by-side` 核对 `VIDEO acceptedDepthFps`、`CADENCE outputFps` 和 `presentFps`。三者分别统计收到的新深度、生成的画面和成功提交到 OpenXR 的不同双眼画面。30 fps 片源的目标依次为 30、60、60。重复提交同一张视频帧只计一次。该指标无法测量屏幕实际出光。

在 23–30.1 fps 的 DA2 常速点播中，2 倍插帧会保留一帧 RGB、引导图和光流，按时间戳匹配深度。暂停会排空缓存。正常的局部运动用前后向光流和颜色复核，避免把持续运动误判成连续切镜。遇到真实切镜时，只在有可靠历史时用上一镜头单向预测，无法确认时跳过中间帧。直播、倍速、深度预览和硬字幕保护不使用这项插帧缓存。

- 本地 AV1 硬解支持按序输出时，解码器最多提前一个源帧加 20 ms 释放画面，音频时钟保持不变。省电档也可以使用这条路径。
- 普通 LibVLC 点播开启 2 倍插帧时，音频、播放器字幕和弹幕随视频额外推迟一个源帧，30 fps 时约 33 ms。切到 2D 或关闭 2 倍插帧时撤销这项补偿。双层轮廓的预读补偿独立计算，二者不会相加。

检查 `VIDEO` 的 `inputPts` 和 `pts` 可比较捕获与输出的时间戳（纳秒），`leadUs` 是请求提前的时间（微秒）。`exact`、`warped` 和 `flat` 分别记录匹配同帧的新深度、通过运动矢量对齐的深度，以及无有效深度的平面帧。`DELIVERY latchToEndAvg` 包含等待下一帧的时间，不能直接当作音画偏差。`DELIVERY pts` 是该次 OpenXR 提交的画面时间戳，未测量屏幕扫描或出光。

在 2 倍模式连续查看 `MOTION` 窗口。每个 `src` 原帧应有一张相邻的 `mid` 双向中间帧或 `predicted` 切镜预测帧。切镜时仅沿用上一个镜头的可靠运动，不混合新镜头。`pairs` 按原帧计入已提交的完整配对，可跨窗口。`cuts` 和 `unpaired` 记录没有中间帧的原帧，`omitted` 记录生成后跳过的画面，`maxGapMs` 是两次新画面之间最大的预测显示时间差。按预测显示周期将相邻新画面的间隔分到 `oneTick`、`twoTicks`、`threePlus` 三档。最后一档中，`withXrGap` 统计同时存在 XR 提交间隔超过 1.5 个刷新周期的次数。90 Hz 下的 60 fps 通常交替占用一个和两个刷新周期。72 Hz 下的 60 fps 每五张新画面约有四张占一个周期、一张占两个周期。两种情况下都要检查超过两个周期的间隔。`repeatedSpan` 记录连续两个相同的短间隔，`fourPlus` 是 `threePlus` 中至少四个刷新周期的间隔数。启动、跳转和稳态应分开统计。重复测试同一本地文件时，可在 `ACTION_VIEW` 上同时设置 `--ez fromStart true --ez preserveProgress true`，本次打开从头播放且不改写原进度。

**省电 40 帧真机检查**适用于常速、单目转 3D、关闭深度预览的 23–30.1 fps 点播。其他条件下暂时关闭该档插帧，播放栏显示“省电未启用”。[省电时序](native/eco_cadence.h) 保留每张解码图计算光流，按约 50 ms 的媒体时间间隔发起估深，用光流对齐未推理帧的深度，切镜时立即估深。每 25 ms 在相邻画面之间选取对应时刻，30 fps 片源可在四分之一、二分之一、四分之三处合成新画面。23.976 和 29.97 fps 片源的目标为 39.96 fps。该档使用独立时间轴，无需逐帧配对。90 Hz 下连续新画面通常相隔两到三个刷新周期，应检查 `oneTick`、`fourPlus`、`omitted` 和 `flat`。72 Hz 下通常相隔一个或两个刷新周期，应检查 `threePlus`、`omitted` 和 `flat`。浏览设置中的“高帧省电”单独控制高帧率片源的估深。

如果转头时出现横向断层，可同时看 `collect.py --status` 的 `METRIC` 行。PICO 的 `FPS` 显示应用帧率与头显刷新率，`FrmGpu` 和 `ATWGPU` 分别报告 GPU 帧耗时与重投影耗时，`FrmLate` 是迟帧计数。90 Hz 时单帧周期为 11.11 ms。结合相同片源、强度和预览模式比较这些字段，视频提交跟上片源时，合成仍可能迟帧。

指定 B 站视频的测试入口仅在 `--test` 编译时提供。可使用 `python3 build.py --side-by-side --test` 在 `build` 下生成 `PiliVR-3D-mac-test.apk`，以相同签名覆盖独立包，登录后执行以下命令。测试结束后再用上面的日常版覆盖。对照时核实 `DASH qn=80`、`TRACK size=1920x1080`，并对齐相同的播放时间区间。画中画、并排、普通 3D 分别用 `--ei testInspection 2`、`--ei testInspection 1`、`--ei testInspection 0`。测试包的 `QNN_TIMING` 计数反映推理完成次数，部分结果可能在绘制前失效。

```sh
adb shell am force-stop dev.pilivr.zipplayer.mac
adb shell am start -W -n dev.pilivr.zipplayer.mac/dev.pilivr.zipplayer.MainActivity \
  --ez testMuted true --es testBvid "$BVID" --ei testQuality 80 --ei testWidth 518 \
  --ei testStrength 3 --ei testEye 2400 --ez interpolation false
```

### Windows

在这个工作区的 PowerShell 中，以下命令用于安装同一签名的 APK。单独重新安装可以保留已有进度。使用 `--open` 时，按头显 Movies 目录里的文件名前缀唯一匹配，重复指定可依次加入影片，最后一部留在前台。需要一台已经授权 USB 调试的 PICO 4 Ultra。

```powershell
Set-Location D:\Pico_Dev\PiliVR\player
$py = '..\bench\.venv\Scripts\python.exe'
& $py install.py --start
& $py install.py --skip-install --open 'Let.The.Bullets.Fly.' --open '捕风追影.'
& $py verify.py --device
```

从源码重编时，先按 [bench 说明](../bench/README.md) 准备 NDK、ncnn、三段普通 MP4 和 QAIRT，另按 [模型说明](../docs/DA2_E4_BASELINE.md) 放置两份 context，随后运行以下命令。

```powershell
& $py prepare.py
& $py build.py
& $py verify.py
```

`build.py --model stock` 可生成原版模型回退包。首次启动默认关闭插帧，可在播放设置中打开，也可用启动参数 `--ez interpolation true --ez ecoMotion false` 短测 2 倍，或将 `ecoMotion` 改为 `true` 短测省电档。参数不改写保存的档位。

`prepare.py` 只在本目录的 `.tools` 中放入带摘要校验的 Temurin JDK 17、Android 平台与构建工具、OpenXR、LibVLC、Kotlin 编译器和 ZXing 等依赖。保留本地调试签名文件 `.tools/pilivr-local.keystore` 以便覆盖更新。日常版用本地开发签名，仅用于试用。复编后安装包摘要会随签名和打包时间变化。`verify.py` 默认检查当前 APK 和银幕逻辑，附加 `--legacy` 时单独复核旧版真机记录。

## 电脑预览与检查

在 macOS、Linux 或 WSL 的 `player` 目录下可离线检查异步估深。macOS 使用 `clang++`，可直接运行测试程序或用 `gtimeout` 设置超时。第一组使用播放器的实际队列和时间戳逻辑，模拟 40 ms 推理和 500 ms 卡顿。第二组仅适用于 Linux 或 WSL，用模拟驱动阻塞真实 QNN 封装的执行入口，验证切换视频后拒收旧结果。可选的第三组读取内置测试片的 300 帧，需安装 FFmpeg 并已生成测试片。这些结果只反映线程交接和深度选取，头显解码与显示帧率需单独测量。

```bash
mkdir -p build/async-depth
g++ -std=c++17 -O2 -I native tests/AsyncDepthTest.cpp -pthread -o build/async-depth/AsyncDepthTest
timeout 30 build/async-depth/AsyncDepthTest
QNN_SDK_ROOT=../../qairt/2.53.0.261127 python3 -B tests/qnn_runtime.py
ffmpeg -v error -i build/demo-clock.mp4 -an -vf scale=518:294 -pix_fmt rgba -f rawvideo - | build/async-depth/AsyncDepthTest --demo
```

双击 [启动桌面预览](preview.cmd) 可打开使用真实 B 站游客接口的桌面程序。鼠标左键选中，滚轮滚动，右键或 Esc 返回。系统键盘按钮在桌面上打开文字输入框。点播放会验证取流并显示分辨率，完整 3D 放映、账号登录和设备参数修改只在头显上进行。另可直接打开 [0.5.0 离线图册](checks/v050/index.html)。
 
```powershell
& $py verify.py --pc
& $py preview.py cinema
& $py preview.py network
& $py preview.py decode
& $py preview.py ocean
& $py preview.py guest
& $py preview.py shots
```

`--pc` 运行离线页面和输入测试，并使用本机 Visual Studio 2022 C++ 工具验证两种面板的手柄射线。网络检查只取游客公开内容。两项解码检查使用单独的 Windows LibVLC，静音并关闭视频窗口。首次运行会将校验过的 VLC 运行库解压到本地工具目录。最后两项分别更新游客预览和离线布局样例。桌面测试不安装应用，也不连接 USB。

## 开发者复测

[双眼回归测试](tests/StereoJbuTest.cpp)用合成画面直接检查 GPU 投影。编译后从仓库根目录执行 `./StereoJbuTest player/native/video.h --surface` 可检查前景接触、分离、细小轮廓连接、背景缝隙、切镜与跳转。测试还会用 3 种宽度、3 种运动和 2 种边缘方向生成独立的中间帧参照，检查轮廓分裂、宽度跳动、取样顺序和落点误差。改用 `--fusion` 可追加侧墙或人物平移一格后 60 帧内的视差、左右眼半脸宽度、头动、静止原帧与插帧的一致性、遮挡显露和连续斜面测试。用 `--invariants` 检查连续性、镜像和边界反例，用 `--border` 单独复测 R56。省略选项运行所有合成测试，有采集文件时也会回放真实帧。

在 `player` 目录下可用[统一入口](tests/stereo_quality.py)重新编译当前源码，依次验证 GLSL、播放器接线、深度归一化、视差、CPU/GPU 一致性和双眼输出。需要 C++17、EGL 和 GLES 3.1。Linux 或 WSL 可用 Mesa，macOS 沿用 `glsl_lint.py` 的本地 NDK 头文件和 VS Code 内置 ANGLE。

```bash
python3 tests/stereo_quality.py --quick
python3 tests/stereo_quality.py
PILIVR_XRAY_DIR=/path/to/capture python3 tests/stereo_quality.py --quality
```

[连续播放与固定负载回放](tests/stereo_motion.md)单独检查真实提交节奏、退平、投影成本和轮廓折线。运行 `python3 -m unittest discover -s tests -p 'stereo_*_test.py'` 可复测离线反例。R57 的常规回归锁住 v18 的表现，边缘修复放行还要求 `StereoJbuTest` 的 `--reveal-accept` 达到 0/864，并通过真机检查。

快速检查覆盖平滑面与真实台阶、单列边界、墙线原位与露出区、分数缩放横纹、镜像追踪和插帧端点。完整静态回归用 `--quality`，要求同一份 518×294 采集的 `xray_real_smooth.bin`、`xray_real_raw.bin`、`xray_real_bggeom.bin`、`xray_real_bgcol.rgba` 和 1920×1080 的 `xray_real_src.rgba`。这些文件不随仓库分发。真实帧检查两档的轮廓、暗线、小腿、膝盖和立体分离，合成测试另查单像素分布扰动与延迟切镜。修改边缘判断时，同时检查应当露出的台阶和不应露出的斜坡。

发包前还要实际编译 Android 版本并检查 APK。并行安装版可运行 `python3 build.py --side-by-side` 和 `python3 verify.py --side-by-side --pc`。

真机复测要固定片源、帧、会聚、幕宽与距离，分别核对新深度、OpenXR 提交的新画面和 `MOTION` 的 `omitted` 与 `threePlus`。面板刷新次数包括重复显示的画面。

常用的只读命令为 `& $py collect.py --status`。它只显示当前播放器进程中还可见的登录阶段代码和播放计数，不启动应用、不发送按键、不采集画面。设备日志缓存滚动后，早期事件会消失。

使用单独的测试进程验证 Android 兼容性。以下检查不会打开、替换或关闭播放器。测试仅将临时文件放在独立临时目录中。离线登录测试全部使用虚构值。游客检查使用无账号的公开请求，二维码仅在内存里验证，既不显示也不轮询确认。

```powershell
& $py tests/android_media.py --offline
& $py tests/android_media.py
& $py tests/android_layers.py
& $py verify.py --pc --device --require-90
```

图层检查在这台 PICO 的 GPU 上运行实际的透明界面、视差与深度图程序，输入为带方向标记的合成画面。它不采集头显画面，不能替代真实视频和佩戴者的体验。为避免影响观看，播放中会跳过 GPU 检查。

`verify.py --device` 比对本机 APK 摘要并检查两个影片授权。`--pc` 加跑 Kotlin 页面测试、双手操作回放、命中坐标、玻璃运动和视差检查。`--require-90` 使用本版已有的启动日志确认实际刷新率。`--record` 更新本版报告，`--full` 另要求 18 组片源、单眼分辨率和估深档位组合都已录制。0.3.0 的历史记录只通过 `--legacy` 单独检查。使用不同版本时请勿合并采样结果。

`build.py --test` 生成同包名的独立测试版本，`collect.py` 保留了无人佩戴时使用的测试入口。此前版本的屏幕坐标脚本仅供历史参考。日常安装包中不包含测试用的手柄模拟和画面读回入口。
