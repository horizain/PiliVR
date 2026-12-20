# PiliVR UI 架构重构方案 V2（兼顾 SBS 图片查看器复用）

> 本文基于 `PiliVR/player` 与 `SBSPlayer` 当前代码实查编写（约 8,086 行 Java/Kotlin/C++）。

## 1. 当前 UI 频繁出 Bug 的 4 个根因

| 根因 | 代码位置 | 直接导致的线上问题 |
|---|---|---|
| **三层分散状态机（无单一真相源）** | Kotlin `Portal.kt` / Java `MainActivity.java`(1010 行) / C++ `common.h`(`PanelKind`) / `theater.h`(`show`,`menu`,`r.filmId`) | 首页/浏览页残留上一部影片画面（如近期 `e33a4e2`、`6858589`、`27d6fbd`）；切换页签与焦点不同步 |
| **魔法枚举与硬编码尺寸散落** | `panel_geometry.h` (`PW=1536, PH=640, BROWSE_ROWS=1152`)、`theater.h` GLSL `(panelKind==6\|\|panelKind==8)?1152.:640.`、`controls.h` `isBrowseKind()` | 每次改宽高比都要连改多处（如 3:4 拖拽缩放多轮修补）；`menu = panelKind>=LIST && panelKind!=TOOLS` 极脆弱 |
| **渲染与命中分离** | `Pages.kt`(850 行) 手写像素坐标绘制 + 手工 `hit(key, Box)` 注册；`Hud.java` 用 `int[] rects` 和魔法 ID(`SEEK_BAR=100`, `WIDTH_TRACK=116`, `SPACE_DEPTH_TRACK=199`) | 按钮视觉位置与射线点击框漂移；滚动裁剪时命中框与绘制区域易错位 |
| **无复用边界，导致整仓复制** | `SBSPlayer` 直接复制了 `PiliVR` 的 `java/`、`kotlin/`、`native/` 再外挂 `SimpleGalleryHud.java` | 任何 OpenXR / 手势 / 渲染 / 视差优化无法自动同步到 SBS 图片应用 |

## 2. 目标架构：`spatial-kit` 共享内核 + 两个薄应用壳

```text
PicoSpatial/
├── spatial-kit/                    # 零业务依赖，PiliVR 与 SBSPlayer 共用
│   ├── core/                       # Kotlin 纯逻辑（桌面预览 & Android 共用）
│   │   ├── SceneState.kt           # 不可变单一真相源（窗口集合、媒体层、焦点、边缘模式）
│   │   ├── WindowSpec.kt           # 窗口注册表（替代 PanelKind 枚举与硬编码尺寸）
│   │   ├── UiNode.kt               # 声明式节点树（布局一次产出 DrawList + HitBox）
│   │   ├── Components.kt           # Grid / ScrollViewport / Card / Badge / Button / Slider / GlassPanel
│   │   └── MediaDescriptor.kt      # 统一描述 2D / 2D→3D / Full-SBS / Half-SBS / Cover|Contain
│   ├── android/                    # Android Canvas + 图片缓存 + 输入桥接
│   │   ├── NodeRenderer.kt         # 执行 DrawList，支持 dirty-version 缓存与局部重绘
│   │   ├── MediaFrameDecoder.kt    # 缩略图 / 高清静态图异步解码与 LRU 释放
│   │   └── SpatialHostActivity.kt  # 精简生命周期宿主，替代 1010 行 MainActivity
│   └── native/                     # C++ OpenXR 合成与立体管线
│       ├── window_registry.h       # 由 Kotlin 下发 WindowSpec（尺寸、比例、立体模式、位置）
│       ├── compositor.h            # 仅按 SceneSnapshot 声明式提交 Quad，不再猜状态
│       ├── stereo/                 # disparity.h + video.h + sbs_shader.h
│       └── input/                  # controls.h + pointing.h + gestures.h
├── app-pilivr/                     # 薄壳：B 站 API / WBI / 登录 / LibVLC / ZipDepth 切换
└── app-sbs-viewer/                 # 薄壳：本地目录扫描 / SBS 识别 / 缩放平移看图
```

## 3. 四个核心设计机制

### 3.1 单一真相源：`SceneSnapshot`

由 Kotlin `SceneStore` 原子发布不可变快照到 C++，OpenXR 合成器只做**无状态投影**：

```kotlin
data class WindowState(
    val id: String,
    val spec: WindowSpec,          // logicalW, logicalH, aspect, layerType, stereo
    val visible: Boolean,
    val contentVersion: Long,
    val placement: Placement,      // x, y, distance, width
    val edgeMode: EdgeMode,        // GLASS | FADE
)

data class MediaLayerState(
    val visible: Boolean,          // 彻底消灭 "BROWSE_HOME 是否残留 film" 的猜逻辑
    val streamId: Int,
    val presentation: MediaMode,   // MONO_2D | AUTO_3D | FULL_SBS | HALF_SBS
    val fit: FitMode,              // COVER | CONTAIN
    val pauseOnOverlay: Boolean,
)

data class SceneSnapshot(
    val mode: AppMode,             // HOME | BROWSE | WATCHING | SETTINGS | CALIBRATION | IMAGE_VIEWER
    val windows: List<WindowState>,
    val media: MediaLayerState,
    val focusId: String?,
)
```

收益：
- `theater.h` **不再**写 `panelKind>=LIST && panelKind!=TOOLS` 或 `(slot>=0 && panelKind!=CALIBRATION) || (isBrowseKind(panelKind) && r.filmId!=0)`。
- 切换回首页时，`media.visible = false` 由状态机保证，旧帧永不泄漏。
- GLSL shader 通过 uniform `vec2 panelSize` 读取当前窗口逻辑尺寸，消除硬编码 `1152./640.`。

### 3.2 同源布局与命中：`UiNode`

每个组件只定义一次几何约束：

```kotlin
sealed interface UiNode {
    val key: String
    val visible: Boolean
    val interactive: Boolean
    fun measure(maxW: Int, maxH: Int): Size
    fun layout(rect: Rect, outHits: MutableList<HitNode>)
    fun render(canvas: DrawCanvas)
}
```

- **一次 `layout()` 同时产出渲染节点和 `HitNode`**，按钮、滑块、滚动列表的点击框永远与画面像素 100% 一致。
- **滚动视口 `ScrollViewport` 内置裁剪 + 惯性 + 位置持久化**（按 `routeKey` 存取 `scrollY`），返回列表或收起双窗时天然不丢位置。
- **统一焦点与悬停态**：`Card` 组件本身支持 `focused / pressed / selected` 三态高亮，解决“只高亮封面边缘、不亮整卡”的问题。

### 3.3 直接复用到 SBS 图片查看器的组件

| `spatial-kit` 组件 | 在 `PiliVR` 中的用途 | 在 `SBSPlayer` 中的用途 |
|---|---|---|
| `WindowRegistry` + `compositor.h` | 首页、播放列表、播放控制栏、设置面板 | 相册窗、预览控制栏、信息面板 |
| `Grid` + `ScrollViewport` | 3/4 列视频流、分P、收藏夹 | 4 列本地图片/视频混合相册 |
| `MediaCard` + `Badge` | 封面/时长/3D 角标/整卡焦点 | SBS 左半幅缩略图/格式角标/整卡焦点 |
| `SbsImageSurface` + `sbs_shader.h` | 播放 Full-SBS 视频 / 封面大图预览 | 2D / Full-SBS / Half-SBS 无损看图、缩放平移 |
| `Slider` + `Toggle` | 视差强度、空间深度、屏宽/屏距 | 视差微调、边缘渐隐强度、缩放滑块 |
| `EdgeEffect` (GLASS / FADE) | 首页、列表、影片统一边缘模式 | 相册与看图器统一边缘模式 |

## 4. 渐进迁移路线（风险可控、每步可验证）

1. **P0（已完成一部分）**：先稳定 2D→3D 核心（`disparity.h` 零每帧堆分配 + `video.h` 修复场景切换死代码、运动补偿重复混合、2D 模式跳过无效推理、插帧边界钳制）。
2. **P1**：在 `PiliVR/player/native` 引入 `WindowSpec` 表（先替换 `panel_geometry.h` / `theater.h` 的硬编码尺寸与 `isBrowseKind` 分支），保留 `PanelGeometryTest` 41 万条射线回归全绿。
3. **P2**：在 Kotlin 侧引入 `SceneSnapshot` 单一状态源与 `UiNode` 组件层，先迁移 `HOME` 四列页与播放控制栏，逐步掏空 `MainActivity.java`（目标 < 300 行）。
4. **P3**：将 `spatial-kit` 抽成独立共享目录，让 `SBSPlayer` 直接依赖它并删除复制的 `java/kotlin/native` 副本。
