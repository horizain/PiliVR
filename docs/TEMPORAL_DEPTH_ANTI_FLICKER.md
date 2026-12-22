# PiliVR Temporal Depth Anti-Flicker & Zero-Ghosting Architecture (v2)

Branch: `feat/temporal-depth-anti-flicker` (branched from `master @ 7aea632`)

## 1. Root Cause Analysis

On PICO 4 Ultra (`SXR2230P`, Hexagon V69 HTP + Adreno 740, locked 30 fps / 33.3 ms budget), single-frame monocular ViT depth (`Depth Anything V2 Small W8A8`) faces **four coupled issues**:

1. **Global scale/shift breathing (ViT)**: Single-frame `DA2 Small` raw `flicker=0.067` on TUM RGB-D is **67% worse** than `ZipDepth`'s `0.040`. Independent `loState/hiState` percentile EMA (`0.90/0.10`) leaks global depth breathing directly into `convState` and stereo disparity `dispP50`.
2. **Quantization noise amplification (`W8A8` in dark/flat scenes)**: 8-bit activation quantization turns tiny luminance variations in shadows/walls into multi-level depth toggles.
3. **Depth ghosting trails on moving objects**:
   - Luma-only photometric gating (`|dY|`) misses **isoluminant colored moving objects** (similar Rec.709 Y, different hue/chroma), leaving lingering foreground depth trails for 10–15 frames.
   - Retreating foreground silhouettes (**disocclusions**) require asymmetric fast release so vacated background pixels don't retain foreground disparity ("halo stretching").
4. **GPU staging stall (`disparity_gpu.h`)**: Calling `glBufferSubData` on a single `bRaw` SSBO while Adreno 740 is still executing the previous frame's compute dispatches stalls the CPU (`dispMs` spiked from `0.2 ms` to `9.8 ms` on `DA2 644×364`).

## 2. Implemented v2 Optimizations

### A. `player/native/temporal_depth.h` (`TemporalDepthStabilizer` v2)
- **Full RGBA entry (`processRGBA`)**: Computes Rec.709 luma + exposure-invariant chroma (`R-Y`, `B-Y`) so isoluminant colored objects release cleanly in **1 frame**.
- **Photometrically gated 2-iter Huber-IRLS affine alignment**: Fits $a_t d_t + b_t \approx h_{t-1}$ over ~1,600 static samples (`|photoDiff| < 0.045`), locking out **100%** of global ViT scale/shift breathing.
- **Asymmetric disocclusion release**: When foreground retreats (`prevDepth - curAligned > 0.075`) on a previous foreground edge or mild photometric change, immediately drops retention (`keep *= 0.12`) and bypasses `staticMaxStep` clamp.
- **Dark/flat stiffness + soft cubic deadband + sign-persistent release**: Crushes dark/flat W8A8 micro-flicker and outlier spikes by **> 91%** while avoiding permanent lag.

### B. `player/native/disparity_gpu.h` (Zero-Stall Ring-Buffered Compute Pipeline)
- Replaced single `bRaw` with **3-slot ring buffer `bRawRing[3]`** using `glBufferData(..., GL_STREAM_DRAW)` orphan uploads.
- Replaced single `bOut` with **2-slot ping-pong `bOutRing[2]`** so PBO texture upload (`glTexSubImage2D`) from frame $t-1$ never blocks frame $t$'s compute writes.

### C. Unified DA2 Small 3-Tier Pipeline (`322 / 518 / 644`)
- `player/native/qnn_depth.h`: Added `imageNetNorm` support with a **constructor-precomputed 256×3 U8 quantization LUT** (zero per-frame `std::floor` overhead).
- `player/native/player.cpp`: Fixed JNI `config()` mode clamp to allow `322 / 518 / 644` (default `518`).
- `player/native/video.h`, `Hud.java`, `MainActivity.java`, `Cinema.kt`, `Pages.kt`: Unified onto **3 DA2 Small tiers** (DINOv2 patch-14 aligned): `322×182`, `518×294` (default), `644×364`, wired to `stabilizer.processRGBA()`.
  - *Note*: Local HTP V69 `.bin` assets (`da2_322_w8a8_htp_v69.bin`, `da2_518_w8a8_v2_htp_v69.bin`, `da2_644_w8a8_v2_htp_v69.bin`) reside in local `bench/.cache/qnn/da2/` and are copied into `player/assets/qnn/` on the build machine before packaging the APK.

## 3. Host Unit Test Results (All Passed)

Compiled with `g++ -std=c++17 -O2 -Wall -Wextra -I player/native`:
- **`TemporalDepthTest` (9/9 PASS)**:
  - Dark W8A8/ViT flicker + spikes: `raw=0.04056` → `legacy=0.01774` → **`new=0.00357`** (**-91.2% vs raw**, **-79.9% vs legacy**)
  - Global affine breathing lock: `raw=0.03838` → **`new=0.00000`** (**-100.0%**)
  - Fast-motion luma release (1f): `target=0.850` → **`actual=0.8500`**
  - Isoluminant persistent convergence (18f): `target=0.650` → **`actual=0.5889`**
  - Scene-cut reset: `cut=1`, `maxErr=0.000000`; Auto-exposure immunity (+0.25): `cut=0`
  - **Isoluminant chroma motion (1f, `processRGBA`)**: `vacated=0.2500` (target `0.25`), `newFg=0.8500` (target `0.85`)
  - **Disocclusion edge release (1f)**: `uncovered=0.2197` (target `0.20`, `disoccHits=20`)
  - Host CPU `processRGBA` (`-O2`): `322×182` **0.761 ms**, `518×294` **2.068 ms**, `644×364` **3.190 ms**
- **`SpaceDepthTest`**: `PASS`
- **`CommercialDepthAuditTest`**: `ALL 7 COMMERCIAL AUDIT TESTS PASSED`
