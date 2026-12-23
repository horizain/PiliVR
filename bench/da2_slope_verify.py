"""Verify actual GLES post-limit 518 slopes, border clamp and surface range."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

import cv2 as cv
import numpy as np

import da2_contour
import da2_contour_eval as ev
import da2_depth_stages as stages
import da2_sbs as sbs

WIDTH, NAME = 518, "518"
HEIGHT = sbs.TIERS[WIDTH]
ASPECT = 1920 / 1080
TOL = 1e-6
OLD, NEW = "read(low,w*h);", "read(gpu.bOutLast,w*h);"
PROPS = ("width", "offset", "amp")
TOP = ("width", "variant", "context", "model", "stereo", "start", "fps", "renderer", "video")
SAME = ("index", "source", "input", "depth", "cut", "shift", "conv", "rgb", "code")
PROV = ("source", "input", "depth", "rgb", "code", "surface_sha", "prelimit_sha",
        "probe", "probe_original", "stereo", "context", "model", "renderer", "script_sha256")
FRAME_FIELDS = (
    "arm", "key", "frame", "seq", "width", "height", "aspect", "shift", "conv", "cut",
    "dx", "dy", "max_dx", "max_dy", "surface_p5", "surface_p95", "surface_range",
    "room_error", "border_error", "finite", "surface_changed", *PROV)
TRACK_FIELDS = (
    "arm", "key", "frame", "seq", "track", "preset_x", "x", "y", "near", "edge_valid",
    "source_rgb", "raw_width", "raw_offset", "raw_amp",
    "limited_width", "limited_offset", "limited_amp",
    "sbs_width", "sbs_offset", "sbs_amp", "left_rgb", "right_rgb", *PROV)


def limits(shift):
    """Exact float32 parity with DisparityGpu::run() Lipschitz uniform setup."""
    s = np.float32(shift)
    dx = min(np.float32(0.42), np.float32(42.0) * s) / (s * np.float32(WIDTH))
    dy = (min(np.float32(0.52), np.float32(52.0) * s)
          / ((s * np.float32(HEIGHT)) * np.float32(ASPECT)))
    return float(dx), float(dy)


def measure(surface, shift):
    if (surface.shape != (HEIGHT, WIDTH) or surface.dtype != np.float32
            or not np.isfinite(surface).all()):
        raise ValueError("Invalid or nonfinite post-limit surface")
    dx, dy = limits(shift)
    max_dx = float(np.max(np.abs(np.diff(surface, axis=1))))
    max_dy = float(np.max(np.abs(np.diff(surface, axis=0))))
    xs = np.minimum(np.arange(WIDTH), WIDTH - 1 - np.arange(WIDTH)).astype(np.float32)
    room = np.float32(dx) * xs
    lo = np.float32(0.5) - room
    hi = np.float32(0.5) + room
    room_error = float(max(0.0, np.max(surface - hi), np.max(lo - surface)))
    border_error = float(max(np.max(np.abs(surface[:, 0].astype(np.float64) - 0.5)),
                             np.max(np.abs(surface[:, -1].astype(np.float64) - 0.5))))
    if max_dx > dx + TOL:
        raise ValueError(f"Post-limit x slope {max_dx!r} exceeds {dx!r} + {TOL}")
    if max_dy > dy + TOL:
        raise ValueError(f"Post-limit y slope {max_dy!r} exceeds {dy!r} + {TOL}")
    if room_error > TOL:
        raise ValueError(f"Post-limit border room violation {room_error!r}")
    if border_error > TOL:
        raise ValueError(f"Post-limit border value violation {border_error!r}")
    p5, p95 = np.percentile(surface.astype(np.float64), [5, 95])
    return dict(dx=dx, dy=dy, max_dx=max_dx, max_dy=max_dy,
                surface_p5=float(p5), surface_p95=float(p95),
                surface_range=float(p95 - p5), room_error=room_error,
                border_error=border_error, finite=True)


def validate_cached(meta, infer_meta, spec, label, probe_original):
    stereo = sbs.sha(sbs.shader((sbs.NATIVE / "video.h").read_text(), "stereo2d").encode())
    if (meta.get("width") != WIDTH or meta.get("variant") != NAME
            or meta.get("context") != infer_meta["context"]
            or meta.get("start") != infer_meta["start"]
            or meta.get("fps") != infer_meta["fps"]
            or meta.get("video") != infer_meta["video"]
            or meta.get("model") != infer_meta.get("model")
            or meta.get("stereo") != stereo
            or meta.get("probe") != probe_original):
        raise ValueError(f"Mismatched cached replay metadata for {label}")
    frames = meta.get("frames", [])
    if len(frames) != len(infer_meta["frames"]):
        raise ValueError(f"Mismatched cached frame count for {label}")
    if spec is not None:
        if (meta["start"] != spec["start"] or len(frames) != spec["count"]
                or any(len(t["x"]) != spec["count"] for t in spec["tracks"])):
            raise ValueError(f"Track marks do not match {label}")
    for i, (row, source) in enumerate(zip(frames, infer_meta["frames"], strict=True)):
        if (row["index"] != source["index"] or row["index"] != meta["start"] + i
                or any(row[k] != source[k] for k in ("source", "input", "depth"))
                or not isinstance(row.get("cut"), bool)
                or not np.isfinite(row.get("shift", np.nan)) or row["shift"] <= 0
                or not np.isfinite(row.get("conv", np.nan))):
            raise ValueError(f"Unpaired cached frame {label}:{i}")


def validate_pair(base, cand, key):
    for name in TOP:
        if base.get(name) != cand.get(name):
            raise ValueError(f"Unpaired cached metadata field {name} in {key}")
    for i, (a, b) in enumerate(zip(base["frames"], cand["frames"], strict=True)):
        if any(a[k] != b[k] for k in ("index", "source", "input", "depth")):
            raise ValueError(f"Unpaired cached source/QNN frame {key}:{i}")


def validate_temp(temp, cached, probe_patched, label):
    if temp.get("probe") != probe_patched:
        raise ValueError(f"Unexpected instrumented replay probe for {label}")
    for name in TOP:
        if temp.get(name) != cached.get(name):
            raise ValueError(f"Unpaired instrumented metadata field {name} in {label}")
    if len(temp["frames"]) != len(cached["frames"]):
        raise ValueError(f"Unpaired instrumented frame count in {label}")
    for i, (a, b) in enumerate(zip(cached["frames"], temp["frames"], strict=True)):
        if any(b.get(k) != a.get(k) for k in SAME):
            raise ValueError(f"Mismatched post-limit replay frame {label}:{i}")


def build_arm(arm, root, tests, patched):
    copy = root / "player" / "tests"
    copy.mkdir(parents=True)
    for name in ("Da2Sbs.cpp", "Da2GlesReplay.cpp"):
        (copy / name).write_bytes((tests / name).read_bytes())
    (copy / "Da2Contour.h").write_bytes(patched)
    modules = [sbs]
    if arm == "cand":
        import da2_slope
        if hasattr(da2_slope, "PLAYER"):
            modules.append(da2_slope)
    old = [(module, module.PLAYER) for module in modules]
    try:
        for module in modules:
            module.PLAYER = copy.parent
        return da2_slope.build(root) if arm == "cand" else sbs.build(root)
    finally:
        for module, value in old:
            module.PLAYER = value


def run_arm(arm, keys, specs, infer, base_root, cached_meta, probe_original,
            probe_patched, script):
    frame_rows, track_rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        gl = build_arm(arm, root, sbs.PLAYER / "tests", patched_header)
        try:
            for key in keys:
                spec = specs.get(key)
                work = infer / key
                cached = cached_meta[key]
                cached_dir = base_root / key / NAME
                temp_dir = root / "captures" / key / NAME
                da2_contour.replay(gl, NAME, work, temp_dir, probe_patched)
                temp_meta = json.loads((temp_dir / "replay.json").read_text())
                validate_temp(temp_meta, cached, probe_patched, f"{arm}/{key}")
                seen = 0
                source = sbs.frames(Path(cached["video"]), cached["start"], len(cached["frames"]))
                for i, (rgb, rate) in enumerate(source):
                    if i >= len(cached["frames"]):
                        raise ValueError(f"Unexpected source frame {i}")
                    r, a = cached["frames"][i], temp_meta["frames"][i]
                    if rate != cached["fps"] or sbs.sha(rgb) != r["source"]:
                        raise ValueError(f"Mismatched source frame {i}")
                    raw, ref_capture = stages.load_frame(work, cached, cached_dir, i)
                    temp_capture = ev.load(temp_dir / f"{i:03}.npz", a)
                    pixels, code, surface = temp_capture
                    if (pixels.shape != (1080, 3840, 3) or pixels.dtype != np.uint8
                            or code.shape != (1080, 3840) or code.dtype != np.uint16
                            or surface.shape != (HEIGHT, WIDTH)
                            or surface.dtype != np.float32):
                        raise ValueError(f"Invalid post-limit capture on frame {i}")
                    metrics = measure(surface, float(r["shift"]))
                    prov = dict(
                        source=r["source"], input=r["input"], depth=r["depth"],
                        rgb=a["rgb"], code=a["code"], surface_sha=a["before"],
                        prelimit_sha=r["before"], probe=probe_patched,
                        probe_original=probe_original, stereo=cached["stereo"],
                        context=cached["context"], model=cached["model"],
                        renderer=cached["renderer"], script_sha256=script)
                    frame_rows.append(dict(
                        arm=arm, key=key, frame=r["index"], seq=i,
                        width=WIDTH, height=HEIGHT, aspect=float(ASPECT),
                        shift=float(r["shift"]), conv=float(r["conv"]),
                        cut=bool(r["cut"]), **metrics,
                        surface_changed=a["before"] != r["before"], **prov))
                    if spec is not None:
                        for track in spec["tracks"]:
                            row = stages.mark_row(r["index"], track, i, raw, ref_capture, rgb)
                            for prop in PROPS:
                                row["limited_" + prop] = None
                            if row["edge_valid"]:
                                edge = (row["x"], row["y"],
                                        1 if track["near"] == "right" else -1)
                                result = ev.silhouette(temp_capture, edge)
                                if any(isinstance(v, float) and not np.isfinite(v)
                                       for v in result.values()):
                                    raise ValueError(f"Nonfinite silhouette on frame {i}")
                                for prop in PROPS:
                                    row["limited_" + prop] = result.get("pre_" + prop)
                                    if result.get("sbs_" + prop) != row["sbs_" + prop]:
                                        raise ValueError(f"Changed SBS silhouette on frame {i}")
                            track_rows.append(dict(
                                arm=arm, key=key, frame=r["index"], seq=i,
                                track=track["name"], preset_x=row["preset_x"],
                                x=row["x"], y=row["y"], near=row["near"],
                                edge_valid=bool(row["edge_valid"]),
                                source_rgb=row["source_rgb"],
                                raw_width=row["raw_width"], raw_offset=row["raw_offset"],
                                raw_amp=row["raw_amp"],
                                limited_width=row["limited_width"],
                                limited_offset=row["limited_offset"],
                                limited_amp=row["limited_amp"],
                                sbs_width=row["sbs_width"], sbs_offset=row["sbs_offset"],
                                sbs_amp=row["sbs_amp"],
                                left_rgb=row["left_rgb"], right_rgb=row["right_rgb"],
                                **prov))
                    seen += 1
                if seen != len(cached["frames"]):
                    raise ValueError(f"Mismatched source frame count {seen}")
                print(arm, key, len(cached["frames"]), "frames", flush=True)
        finally:
            gl.stopReplay()
    return frame_rows, track_rows


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("infer", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("cand", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    cv.setNumThreads(1)
    global patched_header
    specs = json.loads(ev.TRACKS.read_text())
    tests = sbs.PLAYER / "tests"
    header = (tests / "Da2Contour.h").read_text()
    if header.count(OLD) != 1:
        raise ValueError("Expected exactly one read(low,w*h); in Da2Contour.h")
    patched_header = header.replace(OLD, NEW).encode()
    probe_original = sbs.sha((tests / "Da2Contour.h").read_bytes())
    probe_patched = sbs.sha(patched_header)
    script = sbs.sha(Path(__file__).read_bytes())
    infer_metas, cached = {}, {"base": {}, "cand": {}}
    for key in args.keys:
        infer_meta = da2_contour.manifest(args.infer / key, WIDTH)
        spec = specs.get(key)
        infer_metas[key] = infer_meta
        for arm, root in (("base", args.base), ("cand", args.cand)):
            path = root / key / NAME / "replay.json"
            meta = json.loads(path.read_text())
            validate_cached(meta, infer_meta, spec, f"{arm}/{key}", probe_original)
            cached[arm][key] = meta
        validate_pair(cached["base"][key], cached["cand"][key], key)
    frame_rows, track_rows = [], []
    for arm, root in (("base", args.base), ("cand", args.cand)):
        frames, tracks = run_arm(arm, args.keys, specs, args.infer, root,
                                 cached[arm], probe_original, probe_patched, script)
        frame_rows.extend(frames)
        track_rows.extend(tracks)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "frames.csv", FRAME_FIELDS, frame_rows)
    write_csv(args.out / "tracks.csv", TRACK_FIELDS, track_rows)
    print(len(frame_rows), "frame rows", len(track_rows), "track rows", flush=True)


if __name__ == "__main__":
    main()
