# 2D→3D 链路审查遗留清单与 E4 真机测试计划

- 基线提交：`cd57867`（分支 `feat/temporal-depth-anti-flicker`）
- 覆盖范围：NPU/QNN I/O、时域防闪烁、视差映射与空间计算、双目合成着色器（含 RCAS / IGN 去色带）、光流插帧与同步调度、字幕保护层及离线测试盲区（不含 UI 与网络视频业务代码）。

## 一、已在 `cd57867` 收口的修复（对照基线）

- `video.h`：noise-gated **RCAS** 自适应锐化（逐 tap 标量亮度、`lobe >= 0` 防 HDR 反转模糊、上限 `0.10`）；**IGN** 去色带改用源平面像素坐标消除 SBS 双眼视网膜竞争；`lipSpan` 同步到 `0.42`；`~Movie()` 加 `app.frameMutex` 摘取销毁共享帧；`app.screen` 在 `app.uiMutex` 下快照；`uploadPhoto` / `pollCapture` 补 `glActiveTexture(GL_TEXTURE0)` 并保持 `GL_UNPACK_ALIGNMENT = 1`。
- `disparity.h` / `disparity_gpu.h`：统一 Lipschitz 剪切限幅 `0.42 / 0.52`；提取 `Disparity::computeFgScale()` 并接入 GPU `pReliefRemap`（`uFgScale`）；修复 `pDespike` / `pReliefRemap` / `stepConvergence` / `shift` 的 NaN 防护与 `r==0.0` 安全 `pow`；修复 `DA2_FLOW` `reproject()` 否定式 NaN 判定及 `pGrad` unwarped 基准；关闭 temporal 时清 `tempHasHistory = false`；`readback()` 前补 `GL_BUFFER_UPDATE_BARRIER_BIT`。
- `temporal_depth.h`：`rawDepth` 有限性清洗、`denom`/`rawA`/`rawB` 校验、`alignMinInlierRatio` 防除零。
- `caption.h`：补齐 `box.left` / `box.right` 的 `[0, w]` 边界 clamp。
- `qnn_io_pack.h` / `qnn_depth.h` / `player.cpp`：`double` 域 clamp 后再转整型；`elemCount()` 溢出检查；`AAsset_getLength64` 符号检查与循环读取；`readTensorMeta` 指针与 `rank` 校验；反量化前校验 `SCALE_OFFSET`；统一 `isRawByteU8Quant`；`photo()` / `panel()` 的 `size_t` 与 `stride` 校验及 `GetStringUTFChars` 判空。

## 二、遗留未动刀问题清单（按优先级）

### P0（建议下一批优先处理）

1. **PBO 异步回读 1 ms 忙轮询与无超时熔断**（`video.h:1512-1517, 1580-1587, 1253`）
   - `pending.valid == true` 时跳过 `cv.wait_for`，每 1 ms 自旋 `glClientWaitSync`，若 fence 卡死将永久占满单核。
   - 修复：为 `pending` 增加最大等待上限（如 250 ms），超时后调用 `failPending()`、记入真实丢帧计数并回退。
2. **QNN / Surface 瞬态失败直接崩溃会话**（`video.h:265`, `video.h:1637`）
   - 单次 `qnn->infer()` 或 `ASurfaceTexture_updateTexImage` 失败直接 `require` 抛异常终止整个 OpenXR 会话。
   - 修复：`infer()` 失败时先 `flat()` 并限频日志（连续失败再 teardown）；`updateTexImage` 非零返回记录日志并 `continue`。
3. **QNN 非 fused 路径布局与空指针加固**（`qnn_depth.h:96-113, 128, 132, 355, 358, 380-400`）
   - 非 fused 分支未校验 `rgbLayout`（NHWC vs NCHW）及 `APP_WRITE` / `APP_READ`；`graphs` / `ins` / `outs` / `providers` / `sysProviders` 索引前未判空。
   - 修复：所有模式统一校验输入输出布局与 tensor type，索引前做空指针防御。
4. **`Da2Sbs.cpp` 软字幕回放纹理目标错配**（`player/tests/Da2Sbs.cpp:121-125` vs `caption_gl.h:60`）
   - `r.soft` 为 `GL_TEXTURE_2D`，`CaptionLayers::overlay()` 按 `GL_TEXTURE_EXTERNAL_OES` 绑定导致 `GL_INVALID_OPERATION`。
   - 修复：为离线回放增加 `GL_TEXTURE_2D` 重载或目标参数。

### P1（功能缺陷 / 竞态 / 功耗 / 画质）

5. **硬字幕保护与插帧冲突**（`video.h:1287`）：检查的是请求标志 `app.interpolate` 而非实际激活的 `interpolation`，且 `drawMid()` 未调用 `captions.protect()`。
6. **字幕零视差深度冲突与 GL 状态恢复**（`caption_gl.h:10-65`）：字幕恒在屏幕平面，压过出屏前景易眼累；`0.022` 羽化带可能双边缘；`GL_BLEND` / `GL_SCISSOR_TEST` 未恢复调用前状态。
7. **`app.cv` / `app.workMutex` 丢失唤醒竞态**（`common.h:235-236`, `player.cpp:86`, `video.h:1512-1517`）：修改原子谓词与 `notify_*` 未加 `workMutex`，极端时序下可能多等 100 ms。
8. **HTP 功耗与多分辨率实例驻留**（`qnn_depth.h:208-210, 419-441`, `video.h:414, 437-456`）：`powerConfigId_ == 0` 哨兵隐患，且 HTP 频率全程锁 MAX 电压（暂停/2D/后台不降频）；切换 `322/448/518/644` 后旧 `QnnDepth` 实例永不释放。
9. **曝光中心化切镜盲区与黑边污染**（`temporal_depth.h:289-333, 351-369, 475-521`）：亮→纯黑/爆闪硬切可能被 `expShift` 抵消（`photoDiff ≈ 0`）；高反差暗场淡出可能误切；letterbox/pillarbox 黑边未排除出曝光、运动统计和仿射 IRLS 回归。
10. **黑边引导滤波光晕与 `fgScale` 时间平滑**（`disparity.h:291-392, 452-465`, `disparity_gpu.h:162-393`）：引导滤波未接收 `ActiveFrameRect`；`fgScale` 使用硬阈值 `0.65` 且无时间 EMA，主体在 `6.5%` 面积附近徘徊时可能轻微呼吸。
11. **收敛下限与默认视距不一致**（`disparity.h:21, 66-72` vs `video.h:106, 342, 375, 1344, 1356`）：`0.04` vs `0.08`、`3.6m` vs `3.1m`，建议统一常量到 `disparity.h`。
12. **光流、PBO 与诊断埋点缺陷**
    - `video.h:1584-1587`：正常 `PollState::Pending` 被算入 `pboMiss`，需拆为三态枚举。
    - `video.h:1703-1728`：`queueCapture()` 失败前已执行 `copyLuma`/`estimate`，丢帧造成 PTS 断层。
    - `video.h:1717-1718`：`glTexEstimateMotionQCOM` 后缺少错误检查与回退。
    - `video.h:29-41`：`PixelReadback::ensure()` 未查 `GL_OUT_OF_MEMORY` 即改 `capacity`。
    - `video.h:1539-1542`：不带 `reset=true` 切流时旧软字幕残留。
    - `video.h:1671-1690`：SBS/透传模式 `sourcePeriod` EMA 缺 `[1ms, 200ms]` 限幅。
    - `video_diagnostics.h:50-70, 96-100`：缺 `begin()` 嵌套保护、`reset()` 未 `endQuery`、禁用时仍发无条件 `glMemoryBarrier`。
13. **`disparity_gpu.h` 其余细节**：`pLipH`（`:421-447`）在 Adreno 740 上按行跨步访存（non-coalesced）；`persistMinMag`（`:609`）硬编码 `0.014`；`estimateParamsRGBA()` 简版 EMA 长期可能与 GPU `bTempState` 漂移。
14. **`disparity.h` 32 位索引**：`:293, 339, 420, 456, 475, 502` 的 `int` 乘法/偏移统一改为 `size_t`。

### P2 / P3（性能优化、测试与代码卫生）

- **Adreno 740 着色器与 Compute 性能**：
  - `intermediate` 最坏 ~126 次纹理采样/px（`stereo2d` ~40 次）：将 `1.0 / textureSize(...)` 提取为 uniform，epipolar 搜索内复用 `deltaWarp`/`wbWarp`，非坐标权重降为 `mediump`。
  - `disparity_gpu.h` 15–16 次全局屏障 + `8×8` workgroup：可评估将 `pBoxR2*`/`pBox7*` 改为 `32×4` 或 `16×8` + shared memory，并提前调度 `pChromaDist`。
- **零拷贝与打包**：`qnn_depth.h` 评估 `QNN_TENSORMEMTYPE_MEMHANDLE`（DMA-BUF/RPCMEM）；非 fused `RawByteU8` 复用 NEON `packRgb`；将 `setenv("ADSP_LIBRARY_PATH")` 移至单线程启动期。
- **边界与卫生**：`stereo2d` `sbs==0` 时支持左右 pillarbox `activeX0/activeX1`；`stereo2d` SBS 竖直方向补 `halfPy` clamp；`layers.h:103-111` `beginEye()` 清屏前禁 `GL_SCISSOR_TEST`；`theater.h:409-415` 调 `copyImage` 前清残留 `glGetError()`；`player.cpp:15` 将 `Env j(a->vm)` 移入 `try`；`video_diagnostics.h:71-93` 将 `pollTimers()` 改为每循环调用一次；`common.h:118-122` 编译失败前 `glDeleteShader(sh)`。

## 三、接下来要做的测试计划（含新模型 E4）

### 1. E4 真机基准与 GPU 余量摸底（PICO 4 Ultra）

基于已合入的 `player/assets/qnn/e4/` 模型（`da2_448_a16_htp_v69.bin` 与 `da2_518_a16_htp_v69.bin`，QAIRT 2.53.0.261127，NHWC RGB8 直输 + FP32 输出）：

```bash
# 默认 518x294 基准采集
python3 player/collect.py --variant e4 --film avc --eye 2400 --depth 518

# 448x252 对比采集（验证温升、帧率与余量差异）
python3 player/collect.py --variant e4 --film avc --eye 2400 --depth 448

# 若需对比插帧开销，补充开启 interpolation 的同片源采集
```

**重点记录指标**：
- `processMs`（NPU 端到端）、`dispHostMs`、`dispGpuMs`、`flowGpuMs`、`pboMiss`（区分真实失败与异步轮询）、90 Hz 掉帧率。
- 连续播放 10–15 分钟后的稳态温度、HTP/GPU 是否降频（用于评估是否继续加 **FSR 1 EASU / Anime4K-lite** 或暗场去块降噪）。

### 2. `cd57867` 新增改动真机肉眼验收

- **RCAS 自适应锐化**：1080p 纹理/发丝/字幕边缘是否更实；暗场/低码率片源是否未放大颗粒；慢速摇镜下是否有亚像素 shimmer（若有，将 `w` 上限从 `0.10` 调到 `0.07–0.08` 或按 `stretchW` 衰减）。
- **IGN 去色带**：天空、暗墙、2.39:1 暗场渐变是否消除 8-bit 阶梯色带；静止凝视时左右眼是否无闪烁/视网膜竞争；浮动窗口黑边是否为纯黑 `0.0`。
- **GPU `0.42 / 0.52` Lipschitz 与 `fgScale`**：
  - 远景单人跳舞/小主体（占画面 `4%–10%`）是否不再出现重影和巨型气泡光晕。
  - 中近景人物（`25%–60%`）立体感是否保持饱满、边缘无明显吃腿/梳齿。
  - 主体面积在 `6.5%` 附近来回变化时，观察是否有深度呼吸（若有，优先补 `fgScale` 时间 EMA）。
- **E4 暗场与切镜**：纯暗场、亮→纯黑硬切、高反差淡入淡出、快速横摇、带内嵌硬字幕视频。

### 3. 离线测试与生产链路对齐（后续 PR 补齐）

- **更新 `StereoOfflineSim.cpp`**：将旧固定 `0.20` 锐化替换为与 `video.h` 一致的 noise-gated RCAS + 眼内对称 `ignDither`；增加真实 `convBase ∈ [0.080, 0.22]` 压测场景和左右 pillarbox 黑边场景。
- **补齐 GPU / 时域回归**：在 `TemporalDepthTest.cpp` 新增 NaN 注入、带纹理淡出、硬切纯黑/白闪、letterbox 黑边、`setConfig()` 变更、以及 `estimateParamsRGBA()` 长序列（>1000 帧）漂移用例。
- **修复 `Da2Sbs.cpp`**：解决 `GL_TEXTURE_2D` vs `GL_TEXTURE_EXTERNAL_OES` 错配，补通软/硬字幕离线回放回归。
- **预留对比验证**：E8（GPU 双向光流重投影）维持默认关闭，仅在 E4 稳态功耗和 `flowGpuMs` 明确有余量且真机盲测优于 E4 默认时才重新评估。
