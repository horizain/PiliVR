#!/usr/bin/env python3
"""Quantitative ablation for the Anime low-relief DisparityPreset in disparity.h.

Compiles a small ctypes wrapper around player/native/disparity.h into a temp dir,
builds synthetic cel-shaded anime depth+RGB scenes, sweeps reliefGain / sCurveGain /
chromaTrustScale and compares the Standard and Anime presets.

Usage:
  python3 bench/da2_anime_ablation.py [--out results.json]
"""

import argparse
import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

W, H = 518, 294
SHIFT = 0.027
ASPECT = float(W) / float(H)
K_LIP_DX, K_LIP_DX_SHIFT = 0.42, 42.0
K_LIP_DY, K_LIP_DY_SHIFT = 0.52, 52.0

WRAPPER_CPP = r"""
#include "disparity.h"

extern "C" {

void* pilivr_disparity_create() {
    return new Disparity();
}

void pilivr_disparity_destroy(void* p) {
    delete static_cast<Disparity*>(p);
}

const float* pilivr_prepare(void* p, const float* depth, int w, int h, float shift,
                            float aspect, const unsigned char* guide,
                            float reliefGain, float sCurveGain,
                            float chromaTrustScale, float depthScale) {
    auto* d = static_cast<Disparity*>(p);
    DisparityPreset preset;
    preset.reliefGain = reliefGain;
    preset.sCurveGain = sCurveGain;
    preset.chromaTrustScale = chromaTrustScale;
    preset.depthScale = depthScale;
    return d->prepare(depth, w, h, shift, aspect, 1.0f, guide, preset);
}

}
"""


def build_wrapper(repo_root: Path, build_dir: Path):
    src = build_dir / "anime_wrapper.cpp"
    lib = build_dir / "libanime_wrapper.so"
    src.write_text(WRAPPER_CPP)
    subprocess.run(
        [
            "g++", "-std=c++17", "-O2", "-shared", "-fPIC",
            f"-I{repo_root / 'player' / 'native'}",
            str(src), "-o", str(lib),
        ],
        check=True,
    )
    handle = ctypes.CDLL(str(lib))
    handle.pilivr_disparity_create.restype = ctypes.c_void_p
    handle.pilivr_disparity_destroy.argtypes = [ctypes.c_void_p]
    handle.pilivr_prepare.restype = ctypes.POINTER(ctypes.c_float)
    handle.pilivr_prepare.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_ubyte),
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    return handle


def run_prepare(lib, ctx, depth, rgba, preset):
    d = np.ascontiguousarray(depth, dtype=np.float32)
    g = np.ascontiguousarray(rgba, dtype=np.uint8)
    ptr = lib.pilivr_prepare(
        ctx,
        d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        W,
        H,
        ctypes.c_float(SHIFT),
        ctypes.c_float(ASPECT),
        g.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)) if g is not None else None,
        *map(float, preset),
    )
    return np.ctypeslib.as_array(ptr, shape=(H, W)).copy()


def box_mean_masked(img, mask, r):
    a = img * mask
    m = mask.astype(np.float64)
    h, w = img.shape
    pad_w = ((r, r + 1), (r, r + 1))

    def win_sum(arr):
        p = np.pad(arr, pad_w, mode="constant")
        c = np.pad(np.cumsum(np.cumsum(p, axis=0), axis=1), ((1, 0), (1, 0)), mode="constant")
        k = 2 * r + 1
        return (
            c[k : k + h, k : k + w]
            - c[:h, k : k + w]
            - c[k : k + h, :w]
            + c[:h, :w]
        )

    return win_sum(a) / np.maximum(win_sum(m), 1.0)


def build_suite():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    rng = np.random.default_rng(20261225)

    # (a) Flat cel-shaded anime face: dark lineart (eyes/mouth/nose), crisp cheek shadow line,
    # gentle smooth cheek curvature (+/-0.025 bump + tiny noise), background cliff fg=0.82 / bg=0.18.
    cx, cy, rx, ry = 259.0, 150.0, 100.0, 115.0
    r_norm2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    face_mask = r_norm2 <= 1.0
    face_inner = r_norm2 <= 0.62 ** 2

    z_a = np.full((H, W), 0.18, dtype=np.float64)
    cheek_bump = 0.025 * np.cos((xx - (cx - 10.0)) / 72.0) * np.cos((yy - (cy - 6.0)) / 80.0)
    face_depth = 0.82 + cheek_bump + rng.normal(0.0, 0.0035, (H, W))
    z_a[face_mask] = face_depth[face_mask]

    rgb_a = np.zeros((H, W, 3), dtype=np.float64)
    rgb_a[:] = (36, 48, 88)
    # Subtle painted background blocks (purely chromatic/tonal variation far behind the face).
    city_band = (yy > 205) & (~face_mask)
    rgb_a[city_band] = (24, 32, 64)
    rgb_a[city_band, 0] = 24 + (xx[city_band] // 19).astype(np.int64) % 3 * 6
    rgb_a[face_mask] = (255, 226, 204)

    # Sharp cel-shading shadow line across right cheek (zero true depth step).
    shadow_xs = {}
    for y in range(106, 204):
        xs = int(round(322.0 + 0.10 * (y - 150.0)))
        shadow_xs[y] = xs
        for x in range(xs, W):
            if face_mask[y, x]:
                rgb_a[y, x] = (218, 164, 152)

    # Dark lineart: eyes, iris fills, nose stroke, mouth line.
    def put_ellipse(img, ex, ey, erx, ery, color, only_mask=None):
        em = ((xx - ex) / erx) ** 2 + ((yy - ey) / ery) ** 2 <= 1.0
        if only_mask is not None:
            em &= only_mask
        img[em] = color

    for ex in (214.0, 284.0):
        put_ellipse(rgb_a, ex, 130.0, 23.0, 9.0, (26, 20, 30), face_mask)
        put_ellipse(rgb_a, ex, 131.0, 14.0, 6.5, (86, 138, 216), face_mask)
        put_ellipse(rgb_a, ex - 3.0, 128.0, 3.5, 3.0, (240, 246, 255), face_mask)
    put_ellipse(rgb_a, 250.0, 168.0, 3.5, 7.5, (70, 44, 44), face_mask)
    put_ellipse(rgb_a, 248.0, 197.0, 17.0, 3.2, (48, 26, 32), face_mask)
    rgb_a_u8 = np.clip(np.rint(rgb_a), 0, 255).astype(np.uint8)
    rgb_a_u8 = np.dstack([rgb_a_u8, np.full((H, W), 255, dtype=np.uint8)])

    # (b) Cel-shaded hair strands with highlight/shadow stripes on a uniform depth layer.
    hair_outer = ((xx - 250.0) / 195.0) ** 2 + ((yy - 142.0) / 122.0) ** 2 <= 1.0
    hair_inner = ((xx - 250.0) / 165.0) ** 2 + ((yy - 142.0) / 96.0) ** 2 <= 1.0
    z_b = np.where(hair_outer, 0.80, 0.18) + rng.normal(0.0, 0.0015, (H, W))
    z_b = np.clip(z_b, 0.0, 1.0).astype(np.float64)
    phase = ((xx - 250.0) + 0.12 * (yy - 140.0) + 8.0 * np.sin(yy / 55.0)) % 18.0
    is_highlight = (phase >= 2.0) & (phase < 5.0)
    is_dark = (phase >= 10.0) & (phase < 13.5)
    rgb_b = np.zeros((H, W, 3), dtype=np.float64)
    rgb_b[:] = (28, 34, 56)
    rgb_b[hair_outer] = (126, 86, 178)
    rgb_b[hair_outer & is_highlight] = (228, 206, 255)
    rgb_b[hair_outer & is_dark] = (62, 38, 106)
    rgb_b_u8 = np.dstack(
        [np.clip(np.rint(rgb_b), 0, 255).astype(np.uint8), np.full((H, W), 255, dtype=np.uint8)]
    )

    # (c) Layered anime foreground character + midground prop + far painted sky/cityscape.
    fg_char = (((xx - 165.0) / 95.0) ** 2 + ((yy - 165.0) / 125.0) ** 2) <= 1.0
    mid_prop = (xx >= 318) & (xx <= 362) & (yy >= 62) & (yy <= 258)
    z_c = np.full((H, W), 0.18, dtype=np.float64)
    z_c[mid_prop] = 0.55
    z_c[fg_char] = 0.84
    rgb_c = np.zeros((H, W, 3), dtype=np.float64)
    # Painted sky gradient + distant city skyline colors.
    sky_t = np.clip(yy / H, 0.0, 1.0)
    rgb_c[:] = np.stack([
        90 * (1 - sky_t) + 205 * sky_t,
        130 * (1 - sky_t) + 175 * sky_t,
        220 * (1 - sky_t) + 160 * sky_t,
    ], axis=-1)
    skyline = (yy > (222 - 18.0 * ((xx // 23) % 4))) & (yy < 275)
    rgb_c[skyline] = (88, 96, 138)
    rgb_c[mid_prop] = (176, 64, 58)
    rgb_c[fg_char] = (46, 62, 112)
    # A crisp costume collar accent inside fg character (purely chromatic).
    collar = fg_char & (np.abs(yy - (135.0 + 0.25 * np.abs(xx - 165.0))) < 4.0)
    rgb_c[collar] = (235, 232, 240)
    rgb_c_u8 = np.dstack(
        [np.clip(np.rint(rgb_c), 0, 255).astype(np.uint8), np.full((H, W), 255, dtype=np.uint8)]
    )

    fg_roi = ((xx - 165.0) / 60.0) ** 2 + ((yy - 165.0) / 80.0) ** 2 <= 1.0
    bg_roi = (xx >= 430) & (xx <= 495) & (yy >= 50) & (yy <= 190)

    scenes = {
        "face": (z_a.astype(np.float32), rgb_a_u8),
        "hair": (z_b.astype(np.float32), rgb_b_u8),
        "layers": (z_c.astype(np.float32), rgb_c_u8),
    }
    regions = {
        "face_inner": face_inner,
        "shadow_xs": shadow_xs,
        "hair_inner": hair_inner,
        "fg_roi": fg_roi,
        "bg_roi": bg_roi,
    }
    return scenes, regions


def lip_violations(surf):
    dx = min(K_LIP_DX, K_LIP_DX_SHIFT * SHIFT) / (SHIFT * W)
    dy = min(K_LIP_DY, K_LIP_DY_SHIFT * SHIFT) / (SHIFT * H * ASPECT)
    viol = 0
    ddx = np.abs(np.diff(surf, axis=1))
    ddy = np.abs(np.diff(surf, axis=0))
    viol += int(np.count_nonzero(ddx > dx + 1e-5))
    viol += int(np.count_nonzero(ddy > dy + 1e-5))
    xx = np.arange(W)
    room = dx * np.minimum(xx, W - 1 - xx)
    viol += int(np.count_nonzero(np.abs(surf - 0.5) > room[None, :] + 1e-5))
    return viol


def measure_row(lib, ctx, scenes, regions, preset):
    out_a = run_prepare(lib, ctx, scenes["face"][0], scenes["face"][1], preset)
    out_b = run_prepare(lib, ctx, scenes["hair"][0], scenes["hair"][1], preset)
    out_c = run_prepare(lib, ctx, scenes["layers"][0], scenes["layers"][1], preset)

    face_inner = regions["face_inner"]
    resid_a = (out_a - box_mean_masked(out_a, face_inner, 12))[face_inner]
    face_bulge_rms = float(np.sqrt(np.mean(resid_a ** 2)))
    face_bulge_max = float(np.max(np.abs(resid_a)))

    # Slope-detrended discontinuity across the flat shadow line: removes the true linear
    # cheek-slope contribution estimated from outer flanking bands so only the false
    # boundary kink/step remains.
    steps = []
    for y, xs in regions["shadow_xs"].items():
        if 114 <= y <= 196:
            inner_l = out_a[y, xs - 5 : xs].mean()
            inner_r = out_a[y, xs : xs + 5].mean()
            outer_l = out_a[y, xs - 24 : xs - 14].mean()
            outer_r = out_a[y, xs + 14 : xs + 24].mean()
            slope = (outer_r - outer_l) / 38.0
            steps.append(abs((inner_r - inner_l) - slope * 5.0))
    shadow_line_step = float(np.mean(steps))

    hair_inner = regions["hair_inner"]
    resid_b = (out_b - box_mean_masked(out_b, hair_inner, 6))[hair_inner]
    hair_stripe_step = float(np.sqrt(np.mean(resid_b ** 2)))

    fg_roi, bg_roi = regions["fg_roi"], regions["bg_roi"]
    layer_sep_abs = float(out_c[fg_roi].mean() - out_c[bg_roi].mean())

    viol = lip_violations(out_a) + lip_violations(out_b) + lip_violations(out_c)
    return {
        "face_bulge_rms": face_bulge_rms,
        "face_bulge_max": face_bulge_max,
        "shadow_line_step": shadow_line_step,
        "hair_stripe_step": hair_stripe_step,
        "layer_sep_abs": layer_sep_abs,
        "lipschitz_violations": viol,
        "lipschitz_ok": viol == 0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=str, default=None, help="Optional path to save JSON results")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    scenes, regions = build_suite()
    rows = []
    with tempfile.TemporaryDirectory(prefix="pilivr_anime_ablation_") as tmp:
        lib = build_wrapper(repo_root, Path(tmp))
        ctx = lib.pilivr_disparity_create()
        try:
            std_preset = (0.22, 0.35, 1.00, 1.0)
            anime_preset = (0.06, 0.12, 0.40, 0.88)
            special = [
                ("Standard preset", std_preset),
                ("Anime preset", anime_preset),
            ]
            std_metrics = measure_row(lib, ctx, scenes, regions, std_preset)
            sep_ref = std_metrics["layer_sep_abs"]

            for label, preset in special:
                m = measure_row(lib, ctx, scenes, regions, preset)
                m["layer_sep"] = m["layer_sep_abs"] / sep_ref
                rows.append({"label": label, "group": "preset",
                             "reliefGain": preset[0], "sCurveGain": preset[1],
                             "chromaTrustScale": preset[2], "depthScale": preset[3], **m})

            # Structured ablation sweep (depthScale held at 1.0 to isolate local operators).
            for relief in (0.22, 0.11, 0.06, 0.00):
                for scurve in (0.35, 0.12, 0.00):
                    for chroma in (1.00, 0.40, 0.15):
                        preset = (relief, scurve, chroma, 1.0)
                        m = measure_row(lib, ctx, scenes, regions, preset)
                        m["layer_sep"] = m["layer_sep_abs"] / sep_ref
                        rows.append({"label": f"r={relief:.2f}/s={scurve:.2f}/c={chroma:.2f}",
                                     "group": "sweep",
                                     "reliefGain": relief, "sCurveGain": scurve,
                                     "chromaTrustScale": chroma, "depthScale": 1.0, **m})
        finally:
            lib.pilivr_disparity_destroy(ctx)

    header = (
        "| Config | relief | sCurve | chroma | depthScale | face_bulge_rms | face_bulge_max "
        "| shadow_line_step | hair_stripe_rms | layer_sep | lip_viol |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['label']} | {r['reliefGain']:.2f} | {r['sCurveGain']:.2f} "
            f"| {r['chromaTrustScale']:.2f} | {r['depthScale']:.2f} "
            f"| {r['face_bulge_rms']:.6f} | {r['face_bulge_max']:.5f} "
            f"| {r['shadow_line_step']:.6f} | {r['hair_stripe_step']:.6f} "
            f"| {r['layer_sep'] * 100.0:.1f}% | {r['lipschitz_violations']} |"
        )
    table_md = "\n".join(lines)
    print(table_md)

    std_r = rows[0]
    ani_r = rows[1]
    print(
        f"\nAnime vs Standard: face_bulge_rms {std_r['face_bulge_rms']:.6f} -> {ani_r['face_bulge_rms']:.6f} "
        f"({(1.0 - ani_r['face_bulge_rms'] / std_r['face_bulge_rms']) * 100.0:.1f}% reduction), "
        f"shadow_line_step {std_r['shadow_line_step']:.6f} -> {ani_r['shadow_line_step']:.6f} "
        f"({(1.0 - ani_r['shadow_line_step'] / std_r['shadow_line_step']) * 100.0:.1f}% reduction), "
        f"layer_sep {ani_r['layer_sep'] * 100.0:.1f}% (must be >= 80%), "
        f"Lipschitz violations = {ani_r['lipschitz_violations']}."
    )

    if args.out:
        Path(args.out).write_text(json.dumps({
            "shift": SHIFT,
            "size": [W, H],
            "layer_sep_definition": "FG-to-BG mean disparity separation on scene (c) divided by Standard preset separation",
            "results": rows,
        }, indent=2))


if __name__ == "__main__":
    main()
