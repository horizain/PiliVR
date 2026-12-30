"""Render spatial/temporal background-fill candidate maps through the exact 518 player shader."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import sys
import tempfile

# Keep replay dependencies local so the GLSL lint can generate the same
# fragment shader on hosts without OpenCV or NumPy.
W, H = 1920, 1080
VARIANTS = ("spatial", "temporal")
STRAIN_FIELDS = ("strain_over_10pct", "peak_strain", "crop")
REQUIRED_STATS = ("edges", "proposed", "history", "spatial_pixels", "temporal_pixels")
SCRIPT = Path(__file__)

SPARSE_CPP = r'''
extern "C" int renderSparse(const uint8_t* rgb,const float* coords,int n,const char* fs,uint8_t* out) try {
    if(n<=0) return 0;
    static Source source;
    static GLuint prog=0, color=0, samples=0;
    static int cap=0;
    const int w=1024, h=(n+w-1)/w;
    if(!prog) prog=program(fs);
    if(h>cap){
        if(color) glDeleteTextures(1,&color);
        if(samples) glDeleteTextures(1,&samples);
        cap=h;
        color=makeTexture(w,cap,GL_RGBA8);
        samples=makeTexture(w,cap,GL_RGBA32F);
    }
    source.upload(rgb);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D,samples);
    glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RGBA,GL_FLOAT,coords);
    attach(source.fbo,color);
    glUseProgram(prog);
    glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source.rgb);
    glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,samples);
    glUniform1i(glGetUniformLocation(prog,"movie"),0);
    // Sparse draws have no sharpened prepass. Use the player's inline RCAS.
    glUniform1i(glGetUniformLocation(prog,"sharpMovie"),0);
    glUniform1i(glGetUniformLocation(prog,"uSharpenedSource"),0);
    glUniform1i(glGetUniformLocation(prog,"samples"),1);
    glViewport(0,0,w,h);
    glDrawArrays(GL_TRIANGLES,0,3);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glReadPixels(0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,out);
    glcheck("sparse");
    return 0;
} catch(const std::exception& e){LOGE("%s",e.what());return -1;}
'''


def shaders():
    import da2_sbs as sbs

    video = (sbs.NATIVE / "video.h").read_text()
    stereo = sbs.shader(video, "stereo2d")
    return stereo, sparse_fragment(stereo)


def sparse_fragment(stereo):
    # Reuse the player preamble through the RCAS function and source uniforms,
    # then just the colour filter and dither, without the eye/depth helpers.
    source = "uniform int uSharpenedSource;"
    start, end = "vec3 sampleAdaptive(", "float edgeFadeAlpha("
    if any(stereo.count(marker) != 1 for marker in (source, start, end)):
        raise ValueError("Unexpected stereo2d shader layout")
    header = stereo.index(source) + len(source)
    i = stereo.index(start, header)
    j = stereo.index(end, i)
    return (
        stereo[:header] + "\n"
        "uniform highp sampler2D samples;\nout vec4 color;\n"
        "const vec2 invMovieSize=vec2(1./1920.,1./1080.);\n"
        + stereo[i:j] +
        "void main(){\n"
        "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
        "    vec4 s=texelFetch(samples,p,0);\n"
        "    float q=s.x,row=s.y,code=s.z;\n"
        "    float x=q-floor(q/1920.0)*1920.0;\n"
        "    float off=(code/65535.0-0.5)*192.0;\n"
        "    vec2 src=vec2((x+0.5+off)/1920.0,(row+0.5)/1080.0);\n"
        "    vec3 fg=sampleAdaptive(src);\n"
        "    float d=ignDither(vec2(x,1079.0-row));\n"
        "    color=vec4(clamp(fg+d,0.0,1.0),1.0);\n"
        "}\n"
    )


def build_gl(tmp):
    import da2_sbs as sbs

    tmp = Path(tmp)
    tests = sbs.PLAYER / "tests"
    original = sbs.PLAYER
    copy = tmp / "player" / "tests"
    copy.mkdir(parents=True)
    text = (tests / "Da2Sbs.cpp").read_text()
    (copy / "Da2Sbs.cpp").write_text(text + "\n" + SPARSE_CPP)
    for name in ("Da2GlesReplay.cpp", "Da2Contour.h"):
        (copy / name).write_bytes((tests / name).read_bytes())
    try:
        sbs.PLAYER = copy.parent
        gl = sbs.build(tmp)
    finally:
        sbs.PLAYER = original
    gl.renderSparse.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_char_p, ct.c_void_p]
    gl.renderSparse.restype = ct.c_int
    return gl


def sparse(gl, frag, rgb, coords):
    import numpy as np

    n = len(coords)
    if not n:
        return np.empty((0, 3), "u1")
    width = 1024
    rows = (n + width - 1) // width
    buf = np.empty((rows * width, 4), "f4")
    buf[:n] = coords
    if n < len(buf):
        buf[n:] = (81.0, 0.0, 32768.0, 0.0)
    out = np.empty((rows * width, 4), "u1")
    if gl.renderSparse(np.ascontiguousarray(rgb).ctypes.data, buf.ctypes.data, n,
                       frag.encode(), out.ctypes.data):
        raise RuntimeError("Sparse GLES render failed")
    return out[:n, :3].copy()


def edge_alpha(code):
    import numpy as np

    c = code.astype("f4") / np.float32(65535.0) - np.float32(0.5)
    off = c * np.float32(0.1)
    local = np.tile(np.arange(W, dtype="f4"), 2)
    eye = np.r_[np.zeros(W, bool), np.ones(W, bool)]
    uv = (local + np.float32(0.5)) / np.float32(W)
    final = uv[None, :] + off
    outside = np.abs(final - np.clip(final, 0.0, 1.0))
    margin = np.maximum(np.float32(0.0), np.where(eye[None, :], off, -off))
    border = np.where(eye[None, :], 1.0 - uv[None, :], uv[None, :])
    excess = np.maximum(np.float32(0.0), margin - border)
    t = np.clip(np.maximum(outside, excess) / np.float32(0.008), 0.0, 1.0)
    mask = 1.0 - t * t * (3.0 - 2.0 * t)
    return np.rint(mask * np.float32(255.0)).clip(0, 255).astype("u1")


def code_metrics(code, alpha):
    import numpy as np

    c = code.reshape(H, 2, W)
    dx = np.diff(c.astype("f8"), axis=2) * (W / 655350.0) + 1.0
    a = alpha.reshape(H, 2, W)
    visible = (a[:, :, :-1] == 255) & (a[:, :, 1:] == 255)
    if not visible.any():
        raise ValueError("No visible decoded code pairs")
    folds = (dx < -.005) & visible
    severe = ((dx < .5) | (dx > 2.0)) & visible
    inner = folds[:, :, W // 20:-W // 20]
    yy, eye, xx = map(int, np.unravel_index(np.argmin(np.where(visible, dx, 10.0)), dx.shape))
    return dict(worst=[eye, xx, yy], inner_fold_pairs=int(inner.sum()),
                fold_pairs=int(folds.sum()), extreme_pairs=int(severe.sum()),
                visible_pairs=int(visible.sum()),
                min_dx=float(dx[visible].min()), max_dx=float(dx[visible].max()))


def validate_output(rgb, pixels, code):
    import numpy as np

    tests = str(SCRIPT.resolve().parents[1] / "player" / "tests")
    if tests not in sys.path:
        sys.path.insert(0, tests)
    from da2_halo_test import inspect

    alpha = edge_alpha(code)
    metrics = code_metrics(code, alpha)
    if metrics["fold_pairs"] or metrics["extreme_pairs"]:
        raise ValueError(f"Unsafe candidate warp: {metrics}")
    audit = np.empty((H, 2 * W, 4), "u1")
    audit[..., 0] = 0
    audit[..., 1] = (code >> 8).astype("u1")
    audit[..., 2] = (code & 255).astype("u1")
    audit[..., 3] = alpha
    rgba = np.empty((H, 2 * W, 4), "u1")
    rgba[..., :3] = pixels
    rgba[..., 3] = 255
    leaks, span = inspect(rgb, rgba, audit)
    if leaks:
        raise ValueError(f"Candidate has {leaks} nonlocal RGB samples")
    return metrics, int(leaks), float(span)


def render_candidate(gl, frag, rgb, pixels, base_code, cand_code):
    import numpy as np

    changed = cand_code != base_code
    ys, qs = np.nonzero(changed)
    n = len(ys)
    out = pixels.copy()
    if not n:
        return out, 0
    local = qs % W
    if ((local <= 80) | (local >= 1840)).any():
        raise ValueError("Candidate changed pixels outside strictly interior eye columns")
    code = cand_code[ys, qs]
    off = (code.astype("f8") / 65535.0 - .5) * .1
    uv = (local + .5) / W
    eye = qs >= W
    final = uv + off
    margin = np.maximum(0.0, np.where(eye, off, -off))
    border = np.where(eye, 1.0 - uv, uv)
    if np.any((final < 0) | (final > 1) | (margin > border)):
        raise ValueError("Candidate changed pixel has edgeMask < 1")
    coords = np.empty((n, 4), "f4")
    coords[:, 0] = qs
    coords[:, 1] = ys
    coords[:, 2] = code
    coords[:, 3] = 0
    out[ys, qs] = sparse(gl, frag, rgb, coords)
    return out, n


def check_parity(gl, frag, rgb, pixels, code):
    import numpy as np

    ys = np.arange(0, H, 32)
    xs = np.arange(96, 1824, 32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    yy = yy.ravel()
    xx = xx.ravel()
    rows = np.concatenate([yy, yy])
    local = np.concatenate([xx, xx])
    qs = local + np.concatenate([np.zeros(len(xx), "i"), np.ones(len(xx), "i")]) * W
    coords = np.empty((len(rows), 4), "f4")
    coords[:, 0] = qs
    coords[:, 1] = rows
    coords[:, 2] = code[rows, qs]
    coords[:, 3] = 0
    colors = sparse(gl, frag, rgb, coords)
    diff = np.abs(colors.astype("i") - pixels[rows, qs].astype("i"))
    if diff.max() > 2 or diff.mean() > .5:
        raise ValueError(f"Identity reprojection mismatch: max={int(diff.max())}, "
                         f"mean={float(diff.mean()):.3f}")


def check_code(cand, name, key, i):
    import numpy as np

    if (not isinstance(cand, np.ndarray) or cand.shape != (H, 2 * W)
            or cand.dtype != np.uint16):
        raise ValueError(f"{name} map invalid at {key} frame {i}")
    return np.ascontiguousarray(cand)


def normalize_stats(stats, spatial_changes, temporal_changes):
    import numpy as np

    if not isinstance(stats, dict):
        raise ValueError("Anchor stats must be a dict")
    out = {}
    for k, v in stats.items():
        if isinstance(v, np.integer):
            v = int(v)
        elif isinstance(v, np.floating):
            v = float(v)
        elif isinstance(v, np.bool_):
            v = bool(v)
        out[str(k)] = v
    for k in REQUIRED_STATS:
        if k not in out or isinstance(out[k], bool) or not isinstance(out[k], int) or out[k] < 0:
            raise ValueError(f"Missing or invalid Anchor stat {k}")
    if out["spatial_pixels"] != spatial_changes or out["temporal_pixels"] != temporal_changes:
        raise ValueError("Anchor pixel counts do not match candidate maps")
    json.dumps(out, allow_nan=False)
    return out


def provenance(base_bytes, stereo, motion_sha=None, continuity_sha=None):
    import da2_background
    import da2_history
    import da2_sbs as sbs

    tests = sbs.PLAYER / "tests"
    prov = {
        "method": ("continuity" if continuity_sha
                   else "motion" if motion_sha else "position"),
        "baseline": sbs.sha(base_bytes),
        "script": sbs.sha(SCRIPT.read_bytes()),
        "anchor": sbs.sha(Path(da2_background.__file__).read_bytes()),
        "history": sbs.sha(Path(da2_history.__file__).read_bytes()),
        "shader": sbs.sha(stereo.encode()),
        "harness": sbs.sha(SPARSE_CPP.encode()),
        "files": {
            "Da2Sbs.cpp": sbs.sha((tests / "Da2Sbs.cpp").read_bytes()),
            "Da2GlesReplay.cpp": sbs.sha((tests / "Da2GlesReplay.cpp").read_bytes()),
            "Da2Contour.h": sbs.sha((tests / "Da2Contour.h").read_bytes()),
            "video.h": sbs.sha((sbs.NATIVE / "video.h").read_bytes()),
        },
    }
    if motion_sha:
        prov["motion_sha"] = motion_sha
    if continuity_sha:
        prov["continuity_sha"] = continuity_sha
    return prov


def process_key(gl, frag, stereo, base_root, out_root, key, motion=False, continuity=False):
    import numpy as np
    import da2_history
    import da2_layers
    import da2_sbs as sbs
    from da2_background import Anchor
    from da2_contour_eval import load

    base_dir = base_root / key / "518"
    base_bytes = (base_dir / "replay.json").read_bytes()
    ref = json.loads(base_bytes)
    if "background" in ref:
        raise ValueError(f"Baseline already has background metadata: {key}")
    spec = {"start": ref["start"], "count": len(ref["frames"])}
    meta = da2_layers.metadata(base_dir, spec)
    if not meta["frames"]:
        raise ValueError(f"Empty baseline {key}")
    if meta.get("renderer") and gl.renderer().decode() != meta["renderer"]:
        raise ValueError(f"Different GLES renderer for {key}")
    dests = {v: out_root / v / key / "518" for v in VARIANTS}
    for dest in dests.values():
        if dest.exists():
            raise FileExistsError(f"Destination exists: {dest}")
    out_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_root) as tmp:
        stage = Path(tmp)
        for variant in VARIANTS:
            (stage / variant / "518").mkdir(parents=True)
        if motion and continuity:
            raise ValueError("motion and continuity are mutually exclusive")
        continuity_sha = None
        if continuity:
            import da2_background_continuity
            import da2_background_motion
            anchor = da2_background_continuity.Anchor()
            continuity_sha = sbs.sha(
                Path(da2_background_continuity.__file__).read_bytes())
            motion_sha = sbs.sha(
                Path(da2_background_motion.__file__).read_bytes())
        elif motion:
            import da2_background_motion
            anchor = da2_background_motion.Anchor()
            motion_sha = sbs.sha(Path(da2_background_motion.__file__).read_bytes())
        else:
            anchor = Anchor()
            motion_sha = None
        rows = {v: [] for v in VARIANTS}
        counts = {v: 0 for v in VARIANTS}
        source = sbs.frames(Path(meta["video"]), meta["start"], len(meta["frames"]))
        seen = 0
        for i, (rgb, rate) in enumerate(source):
            if i >= len(meta["frames"]):
                raise ValueError(f"Extra source frame {i} in {key}")
            row = meta["frames"][i]
            if (rate != meta["fps"] or row["index"] != meta["start"] + i
                    or not isinstance(row["cut"], bool) or sbs.sha(rgb) != row["source"]):
                raise ValueError(f"Mismatched source frame {i} in {key}")
            if rgb.shape != (H, W, 3) or rgb.dtype != np.uint8:
                raise ValueError(f"Invalid source frame {i} in {key}")
            pixels, code, before = load(base_dir / f"{i:03}.npz", row)
            if (pixels.shape != (H, 2 * W, 3) or pixels.dtype != np.uint8
                    or code.shape != (H, 2 * W) or code.dtype != np.uint16
                    or before.shape != (294, 518) or before.dtype != np.float32
                    or not np.isfinite(before).all()):
                raise ValueError(f"Invalid capture {i} in {key}")
            if i == 0:
                check_parity(gl, frag, rgb, pixels, code)
            now = da2_history.Source.make(rgb, before)
            e = da2_history.edges(now, code)
            spatial_code, temporal_code, stats = anchor.process(
                now, code, e, row["index"], cut=row["cut"])
            spatial_code = check_code(spatial_code, "spatial", key, i)
            temporal_code = check_code(temporal_code, "temporal", key, i)
            spatial_changes = int(np.count_nonzero(spatial_code != code))
            temporal_changes = int(np.count_nonzero(temporal_code != code))
            stats = normalize_stats(stats, spatial_changes, temporal_changes)
            for variant, cand, changes in zip(VARIANTS, (spatial_code, temporal_code),
                                              (spatial_changes, temporal_changes)):
                out_pixels, changed = render_candidate(gl, frag, rgb, pixels, code, cand)
                if changed != changes:
                    raise ValueError("Changed pixel count mismatch")
                metrics, leaks, span = validate_output(rgb, out_pixels, cand)
                new_row = {k: v for k, v in row.items() if k not in STRAIN_FIELDS}
                for k in stats:
                    if k in new_row:
                        raise ValueError(f"Stat {k} collides with replay field")
                new_row.update(metrics, span_px=span, nonlocal_rgb=leaks,
                               rgb=sbs.sha(np.ascontiguousarray(out_pixels)),
                               code=sbs.sha(cand), before=sbs.sha(before))
                new_row.update(stats)
                np.savez(stage / variant / "518" / f"{i:03}.npz",
                         pixels=out_pixels, code=cand, before=before)
                rows[variant].append(new_row)
                counts[variant] += changed
            seen += 1
        if seen != len(meta["frames"]):
            raise ValueError(f"Missing source frames in {key}")
        prov = provenance(base_bytes, stereo, motion_sha, continuity_sha)
        for variant in VARIANTS:
            info = dict(meta)
            info["variant"] = "518"
            info["frames"] = rows[variant]
            info["background"] = {"variant": variant, "provenance": prov}
            (stage / variant / "518" / "replay.json").write_text(
                json.dumps(info, indent=2, allow_nan=False) + "\n")
        for variant in VARIANTS:
            dest = dests[variant]
            dest.parent.mkdir(parents=True, exist_ok=True)
            (stage / variant / "518").rename(dest)
    print(key, len(meta["frames"]), "frames", "spatial", counts["spatial"],
          "temporal", counts["temporal"], flush=True)


def main():
    import cv2 as cv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--motion", action="store_true")
    mode.add_argument("--continuity", action="store_true")
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    cv.setNumThreads(1)
    stereo, frag = shaders()
    with tempfile.TemporaryDirectory() as tmp:
        gl = build_gl(Path(tmp))
        for key in args.keys:
            process_key(gl, frag, stereo, args.base, args.out, key,
                        motion=args.motion, continuity=args.continuity)


if __name__ == "__main__":
    main()
