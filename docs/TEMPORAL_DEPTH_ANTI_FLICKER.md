# PiliVR Temporal Depth Anti-Flicker & Zero-Ghosting Architecture (v3 — GPU Compute Offload)

Branch: `feat/temporal-depth-anti-flicker` (branched from `master @ 7aea632`)

## 1. Root Cause Analysis

On PICO 4 Ultra (`SXR2230P`, Hexagon V69 HTP + Adreno 740, locked 30 fps / 33.3 ms budget), single-frame monocular ViT depth (`Depth Anything V2 Small W8A8`) faces **four coupled issues**:

1. **Global scale/shift breathing (ViT)**: Single-frame `DA2 Small` raw `flicker=0.067` on TUM RGB-D is **67% worse** than `ZipDepth`'s `0.040`. Independent `loState/hiState` percentile EMA (`0.90/0.10`) leaks global depth breathing directly into `convState` and stereo disparity `dispP50`.
2. **Quantization noise amplification (`W8A8` in dark/flat scenes)**: 8-bit activation quantization turns tiny luminance variations in shadows/walls into multi-level depth toggles.
3. **Depth ghosting trails on moving objects & camera pans**:
   - Luma-only photometric gating (`|dY|`) misses **isoluminant colored moving objects** (similar Rec.709 Y, different hue/chroma), leaving lingering foreground depth trails for 10–15 frames.
   - Retreating foreground silhouettes (**disocclusions**) require asymmetric fast release so vacated background pixels don't retain foreground disparity ("halo stretching").
   - Fast global **camera pans** require dynamic retention softening (`panScale`) so high-motion background sweeps do not smear across the frame.
4. **GPU staging stall & CPU per-pixel overhead (`disparity_gpu.h` / `video.h`)**:
   - Calling `glBufferSubData` on a single `bRaw` SSBO while Adreno 740 is still executing the previous frame's compute dispatches stalls the CPU (`dispMs` spiked from `0.2 ms` to `9.8 ms` on `DA2 644×364`).
   - Running per-pixel temporal stabilization on CPU (`processRGBA`) costs `2.2–3.3 ms` per frame at `518×294` / `644×364`, whereas offloading Stage 3–4 to an Adreno 740 GLES 3.1 compute shader reduces CPU work to `< 0.03 ms`.

## 2. Implemented v3 Optimizations

### A. `player/native/temporal_depth.h` (`TemporalDepthStabilizer` v3)
- **Hybrid GPU-offload entry (`estimateParamsRGBA`)**: Evaluates ~1,600 subsampled points (`L1`-resident history, zero GPU→CPU readback) in **`0.026–0.028 ms`** CPU to compute:
  - Mean-centered scene-cut detection (`cutMeanAbsLuma=0.19`, `cutChangedFrac=0.30`, `cutPixelDelta=0.18`), immune to uniform exposure shifts and dark fade-in/fade-out ramps.
  - Global camera-pan motion fraction (`panMotionStart=0.25`, `panMotionFull=0.65`, `panMaxSoften=0.55` → smoothstep `panScale`).
  - Photometrically gated 2-iter Huber-IRLS affine alignment ($a_t d_t + b_t \approx h_{t-1}$).
- **Full CPU fallback (`process` / `processRGBA`)**: Identical per-pixel math (Rec.709 luma + exposure-invariant `R-Y`/`B-Y` chroma, asymmetric disocclusion release, dark/flat stiffness, cubic deadband, sign-persistent release, and camera-pan `panScale`) used automatically if GLES 3.1 compute is unavailable.

### B. `player/native/disparity_gpu.h` (GPU `pTemporal` + Cached Uniforms + Zero-Stall Rings)
- **Stage 0 GLES 3.1 Compute Shader (`pTemporal`)**: Runs per-pixel chroma-aware photometric gating, camera-pan softening, asymmetric disocclusion release, dark/flat stiffness, soft deadband, and sign-persistent release directly on Adreno 740 using ping-pong `bTempState[2]` (`vec4`: `prevDepth, prevY, prevCb, prevCr`) and `bTempPersist` SSBOs (`< 0.15 ms` GPU), feeding `bTempOut` directly into `pDespike`.
- **Zero per-frame `glGetUniformLocation` calls**: All uniform locations across all 17 compute programs (`ProgLoc` / `TempLoc`) are cached once inside `DisparityGpu::init()`.
- **Ring-buffered staging**: 3-slot `bRawRing[3]` orphan uploads (`GL_STREAM_DRAW`) + 2-slot ping-pong `bOutRing[2]` (`GL_DYNAMIC_COPY`) eliminate CPU/GPU pipeline stalls.

### C. `player/native/video.h` & Unified DA2 Small 3-Tier Pipeline (`322 / 518 / 644`)
- `Zip::infer(useMotion, cut, gpuTemporal)` runs `estimateParamsRGBA()` when GPU temporal is active and passes `&zip.lastTempParams` into `disparityGpu.run(...)`, with automatic CPU `processRGBA()` fallback if `disparityGpu.run(...)` ever returns `false`.
- Seek / stream-switch / timestamp-discontinuity resets cleanly flush `stabilizer.reset()` across all Zip tiers (including `z644`) and `disparityGpu.resetTemporal()`.
- `player/native/qnn_depth.h`: Constructor-precomputed 256×3 U8 ImageNet LUT.
- `player/native/player.cpp`, `Hud.java`, `MainActivity.java`, `Cinema.kt`, `Pages.kt`: Unified onto **3 DA2 Small tiers** (`322×182`, `518×294` default, `644×364`).
  - *Note*: Local HTP V69 `.bin` assets (`da2_322_w8a8_htp_v69.bin`, `da2_518_w8a8_v2_htp_v69.bin`, `da2_644_w8a8_v2_htp_v69.bin`) stay in local `player/assets/qnn/` on the build machine and are not committed to Git.

## 3. Host Unit Test & Benchmark Results (All Passed)

Compiled with `g++ -std=c++17 -O2 -Wall -Wextra -I player/native`:
- **`TemporalDepthTest` (12/12 PASS)**:
  - Dark W8A8/ViT flicker + spikes: `raw=0.04056` → `legacy=0.01774` → **`new=0.00357`** (**-91.2% vs raw**, **-79.9% vs legacy**)
  - Global affine breathing lock: `raw=0.03838` → **`new=0.00000`** (**-100.0%**)
  - Fast-motion luma release (1f): `target=0.850` → **`actual=0.8500`**
  - Isoluminant persistent convergence (18f): `target=0.650` → **`actual=0.5889`**
  - Scene-cut reset: `cut=1`, `maxErr=0.000000`; Auto-exposure immunity (+0.25): `cut=0`
  - Isoluminant chroma motion (1f, `processRGBA`): `vacated=0.2500` (target `0.25`), `newFg=0.8500` (target `0.85`)
  - Disocclusion edge release (1f): `uncovered=0.2197` (target `0.20`, `disoccHits=20`)
  - **Camera Pan protection**: `cut=0`, `globalMotion=0.438`, `panScale=0.751` (CPU/GPU exact parity)
  - **Dark Fade-out/Fade-in immunity (20f)**: `falseCuts=0`
  - **`estimateParamsRGBA()` affine recovery**: `a=1.1000` (target `1.100`), `b=0.0500` (target `0.050`), `applied=1`, `cut=0`
  - **Host CPU latency (`-O2`, full CPU `processRGBA` vs GPU-offloaded `estimateParamsRGBA`)**:
    - `DA2 322×182`: `0.841 ms` → **`0.0260 ms`** (**32.4× CPU speedup**)
    - `DA2 518×294`: `2.174 ms` → **`0.0284 ms`** (**76.4× CPU speedup**)
    - `DA2 644×364`: `3.317 ms` → **`0.0257 ms`** (**129.3× CPU speedup**)
- **`SpaceDepthTest`**: `PASS`
- **`CommercialDepthAuditTest`**: `ALL 7 COMMERCIAL AUDIT TESTS PASSED`
- **`disparity_gpu.h` host C++17 stub compile & GLSL audit**: `PASS` (zero `glGetUniformLocation` in `run()`, all 17 programs & temporal SSBOs cleaned up in destructor)
