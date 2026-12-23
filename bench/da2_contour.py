"""Full-SBS E4 contour experiment. Linux EGL only, no change to the Android app."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import sys
import tempfile

import cv2 as cv
import numpy as np

import da2_sbs as sbs

sys.path.insert(0, str(sbs.PLAYER / 'tests'))
from da2_halo_test import inspect

# Modes 1-3 share the high resolution pitch and final production slope limiter.
MODES = {"518": (518, 0), "448": (448, 0), "linear": (448, 1),
         "guided": (448, 2), "stable": (448, 3)}


def setup(gl, name):
    w, mode = MODES[name]
    h = sbs.TIERS[w]
    capture = np.empty((540, 960) if mode else (h, w), 'f')
    gl.enableContour.argtypes = [ct.c_int, ct.c_void_p]
    if gl.startReplay(w, h, 1920, 1):
        raise RuntimeError("GLES setup failed")
    if gl.enableContour(mode, capture.ctypes.data):
        gl.stopReplay()
        raise RuntimeError("Contour probe unavailable")
    return capture


def manifest(work, width):
    meta = json.loads((work / "frames.json").read_text())
    if (meta["width"] != width or meta["context"] != sbs.E4_HASHES[width]
            or len(meta["frames"]) < 2):
        raise ValueError(f"Expected an E4 {width} sequence")
    for i, row in enumerate(meta["frames"]):
        if row["index"] != meta["start"] + i or any(row.get("box", [])) or not row.get("depth"):
            raise ValueError(f"Expected complete consecutive uncaptioned frames at {work}:{i}")
    return meta


def replay(gl, name, work, out, probe):
    w, mode = MODES[name]
    h = sbs.TIERS[w]
    meta = manifest(work, w)
    rgb_out = np.empty((1080, 3840, 4), 'u1')
    audit = np.empty_like(rgb_out)
    state = np.empty(3, 'f')
    box = np.zeros(4, 'i')
    rows = []
    out.mkdir(parents=True, exist_ok=False)
    before = setup(gl, name)
    try:
        source = sbs.frames(Path(meta["video"]), meta["start"], len(meta["frames"]))
        for i, (rgb, rate) in enumerate(source):
            r = meta["frames"][i]
            small = np.fromfile(work / f"{i:05}.raw", 'u1').reshape(h, w, 3)
            raw = np.fromfile(work / f"qnn/Result_{i}/depth_map.raw", "<f4").reshape(h, w)
            if (rate != meta["fps"] or not np.isfinite(raw).all() or
                    [sbs.sha(x) for x in (rgb, small, raw)] != [r[k] for k in ("source","input","depth")]):
                raise ValueError(f"Bad E4 frame {i}")
            if gl.renderFrame(*(v.ctypes.data for v in (rgb, small, raw, rgb_out, audit, state, box)), None):
                raise RuntimeError(f"GLES failed on {i}")
            if not (np.isfinite(before).all() and np.isfinite(state).all()):
                raise ValueError(f"Nonfinite state on {i}")
            a, pixels = audit[::-1], rgb_out[::-1]
            frame = np.ascontiguousarray(pixels[..., :3])
            metrics = sbs.measure(a, frame, rgb, None)
            leaks, span = inspect(rgb, pixels, a)
            # 16-bit inverse sample offsets for both eyes, before H.264 encoding.
            code = a[..., 1].astype('uint16') * 256 + a[..., 2]
            np.savez(out / f"{i:03}.npz", pixels=frame, code=code, before=before)
            rows.append(dict(index=r["index"], source=r["source"], input=r["input"], depth=r["depth"],
                             rgb=sbs.sha(frame), code=sbs.sha(code), before=sbs.sha(before), shift=float(state[0]),
                             conv=float(state[1]), cut=bool(state[2]), nonlocal_rgb=leaks,
                             span_px=span, **metrics))
    finally:
        gl.stopReplay()
    meta.update(renderer=gl.renderer().decode(), frames=rows, variant=name,
                stereo=sbs.sha(sbs.shader((sbs.NATIVE/"video.h").read_text(),"stereo2d").encode()),
                probe=probe)
    (out/"replay.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(out, len(rows), 'frames', flush=True)


def freeze(gl, work):
    """An unchanged RGB frame and identical E4 result must not induce motion."""
    meta = manifest(work, 448)
    row = meta["frames"][0]
    rgb, fps = next(sbs.frames(Path(meta["video"]),meta["start"],1))
    small = np.fromfile(work/"00000.raw","u1").reshape(252,448,3)
    raw = np.fromfile(work/"qnn/Result_0/depth_map.raw","<f4").reshape(252,448)
    if (fps != meta["fps"] or not np.isfinite(raw).all() or
            [sbs.sha(v) for v in (rgb,small,raw)] != [row[k] for k in ("source","input","depth")]):
        raise ValueError("Invalid static control")
    pixels = np.empty((1080,3840,4),"u1")
    audit = np.empty_like(pixels)
    state = np.empty(3,"f")
    box = np.zeros(4,"i")
    report = {}
    for name in ("448","guided","stable"):
        before = setup(gl,name)
        diffs = []
        try:
            for i in range(5):
                if gl.renderFrame(*(x.ctypes.data for x in (rgb,small,raw,pixels,audit,state,box)),None):
                    raise RuntimeError("Static replay failed")
                if not i:
                    base, initial = before.copy(), pixels.copy()
                    continue
                delta = cv.absdiff(pixels,initial)
                diffs.append(dict(pre=float(np.max(np.abs(before-base))),max_rgb=int(delta.max()),
                                  changed=int(np.count_nonzero(delta.any(axis=2)))))
        finally:
            gl.stopReplay()
        report[name] = diffs
    if any(d["pre"] != 0 for d in report["stable"]):
        raise ValueError(f"Stationary pre-limit surface moved: {report}")
    return dict(index=row["index"],source=row["source"],repeats=report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, help="Completed da2_sbs.py infer cache")
    p.add_argument("dest", type=Path, help="Scratch directory for this clip, about 110 MB per source frame")
    p.add_argument("--modes", nargs="+", choices=MODES)
    p.add_argument("--freeze", action="store_true", help="Only check fixed input on an E4 448 sequence")
    args = p.parse_args()
    cv.setNumThreads(2)
    width = json.loads((args.work/"frames.json").read_text())["width"]
    modes = args.modes or [n for n, (w, _) in MODES.items() if w == width]
    with tempfile.TemporaryDirectory() as tmp:
        probe = sbs.sha((sbs.PLAYER/"tests/Da2Contour.h").read_bytes())
        gl = sbs.build(Path(tmp))
        if gl.checkEyes():
            raise RuntimeError("Unexpected eye order or orientation")
        if args.freeze:
            args.dest.mkdir(exist_ok=True,parents=True)
            (args.dest/"freeze.json").write_text(json.dumps(freeze(gl,args.work),indent=2)+"\n")
            return
        for name in modes:
            replay(gl, name, args.work, args.dest/name, probe)


if __name__ == "__main__":
    main()
