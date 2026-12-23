"""Readback-only post-limiter 518 depth ablation on a temporary player copy."""
import argparse
import json
from pathlib import Path
import tempfile

import cv2 as cv
import numpy as np

import da2_contour
import da2_contour_eval as ev
import da2_depth_stages as stages
import da2_layers
import da2_sbs as sbs

WIDTH, NAME = 518, "518"
OLD, NEW = "read(low,w*h);", "read(gpu.bOutLast,w*h);"
PROPS = ("width", "offset", "amp")
HASHES = ("source", "input", "depth", "rgb", "code", "before")
TOP = ("width", "variant", "context", "model", "stereo", "start", "fps", "renderer", "video")
SAME = ("index", "source", "input", "depth", "cut", "shift", "conv", "rgb", "code")
ORDER = ("frame", "track", "x", "y", "pre_width", "pre_offset", "pre_amp",
         "limited_width", "limited_offset", "limited_amp",
         "sbs_width", "sbs_offset", "sbs_amp")
DESCRIPTION = (
    "Paired readback-only post-limiter depth ablation. A temporary Da2Contour.h changes only "
    "read(low,w*h); to read(gpu.bOutLast,w*h); so mode 0 captures final 518x294 depth after "
    "slope bounding instead of the pre-limiter surface. Da2Sbs.cpp, native code, parameters "
    "and shaders are unchanged."
)


def paired(ref, arm, probe_original, probe_patched):
    if (ref["probe"] != probe_original or arm["probe"] != probe_patched
            or arm["probe"] == ref["probe"]):
        raise ValueError("Contour probe hash mismatch")
    if len(arm["frames"]) != len(ref["frames"]) or any(arm[k] != ref[k] for k in TOP):
        raise ValueError("Unpaired post-limiter capture metadata")
    for i, (a, b) in enumerate(zip(ref["frames"], arm["frames"], strict=True)):
        if any(b[k] != a[k] for k in SAME):
            raise ValueError(f"Unpaired post-limiter frame {i}")
        if b["before"] == a["before"]:
            raise ValueError(f"Unchanged post-limiter readback on frame {i}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("infer", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    cv.setNumThreads(1)
    specs = json.loads(ev.TRACKS.read_text())
    original_player = sbs.PLAYER
    tests = original_player / "tests"
    sbs_cpp = (tests / "Da2Sbs.cpp").read_bytes()
    header = (tests / "Da2Contour.h").read_text()
    if header.count(OLD) != 1:
        raise ValueError("Expected exactly one read(low,w*h); in Da2Contour.h")
    patched = header.replace(OLD, NEW).encode()
    probe_original = sbs.sha((tests / "Da2Contour.h").read_bytes())
    probe_patched = sbs.sha(patched)
    script = sbs.sha(Path(__file__).read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        copy = root / "player" / "tests"
        copy.mkdir(parents=True)
        (copy / "Da2Sbs.cpp").write_bytes(sbs_cpp)
        (copy / "Da2GlesReplay.cpp").write_bytes((tests / "Da2GlesReplay.cpp").read_bytes())
        (copy / "Da2Contour.h").write_bytes(patched)
        try:
            sbs.PLAYER = copy.parent
            gl = sbs.build(root)
        finally:
            sbs.PLAYER = original_player
        for key in args.keys:
            if key not in specs:
                raise ValueError(f"No track marks for {key}")
            spec = specs[key]
            if any(len(t["x"]) != spec["count"] for t in spec["tracks"]):
                raise ValueError(f"Track length mismatch in {key}")
            ref_dir = args.base / key / NAME
            ref = da2_layers.metadata(ref_dir, spec)
            temp_dir = root / "captures" / key / NAME
            da2_contour.replay(gl, NAME, args.infer / key, temp_dir, probe_patched)
            arm = da2_layers.metadata(temp_dir, spec)
            paired(ref, arm, probe_original, probe_patched)
            rows, frame_rows = [], []
            rgb_same = code_same = before_changed = seen = 0
            for i, (rgb, rate) in enumerate(sbs.frames(Path(ref["video"]), ref["start"], len(ref["frames"]))):
                if i >= len(ref["frames"]):
                    raise ValueError(f"Unexpected source frame {i}")
                r, a = ref["frames"][i], arm["frames"][i]
                if rate != ref["fps"] or sbs.sha(rgb) != r["source"]:
                    raise ValueError(f"Mismatched source frame {i}")
                raw, capture = stages.load_frame(args.infer / key, ref, ref_dir, i)
                temp = ev.load(temp_dir / f"{i:03}.npz", a)
                if (temp[0].shape != (1080, 3840, 3) or temp[1].shape != (1080, 3840)
                        or temp[2].shape != (sbs.TIERS[WIDTH], WIDTH)
                        or not np.isfinite(temp[2]).all()):
                    raise ValueError(f"Invalid post-limiter capture on frame {i}")
                for track in spec["tracks"]:
                    row = stages.mark_row(r["index"], track, i, raw, capture, rgb)
                    for prop in PROPS:
                        row["limited_" + prop] = None
                    if row["edge_valid"]:
                        edge = (row["x"], row["y"], 1 if track["near"] == "right" else -1)
                        result = ev.silhouette(temp, edge)
                        if any(isinstance(v, float) and not np.isfinite(v) for v in result.values()):
                            raise ValueError(f"Nonfinite silhouette on frame {i}")
                        for prop in PROPS:
                            row["limited_" + prop] = result.get("pre_" + prop)
                            if result.get("sbs_" + prop) != row["sbs_" + prop]:
                                raise ValueError(f"Changed SBS silhouette on frame {i}")
                    rows.append({k: row[k] for k in ORDER}
                                | {k: v for k, v in row.items() if k not in ORDER})
                frame_rows.append(dict(index=r["index"], cut=r["cut"],
                    original={k: r[k] for k in HASHES}, stage={k: a[k] for k in HASHES}))
                rgb_same += a["rgb"] == r["rgb"]
                code_same += a["code"] == r["code"]
                before_changed += a["before"] != r["before"]
                seen += 1
            if seen != len(ref["frames"]):
                raise ValueError(f"Mismatched source frame count {seen}")
            dest = args.out / key
            dest.mkdir(parents=True, exist_ok=True)
            ev.csv_file(dest / "limit.csv", rows)

            def valid(*names):
                return sum(all(r[s + "_" + p] is not None for s in names for p in PROPS) for r in rows)

            counts = dict(frames=len(ref["frames"]), marks=len(rows),
                edge_valid=sum(bool(r["edge_valid"]) for r in rows),
                pre_valid=valid("pre"), limited_valid=valid("limited"), sbs_valid=valid("sbs"),
                paired_valid=valid("pre", "limited", "sbs"),
                cut_frames=sum(bool(r["cut"]) for r in ref["frames"]),
                unchanged_rgb=int(rgb_same), unchanged_code=int(code_same),
                changed_before=int(before_changed))
            info = dict(description=DESCRIPTION, clip=key, source_file=Path(ref["video"]).name,
                context=ref["context"], start=ref["start"], fps=ref["fps"],
                renderer=ref["renderer"], stereo=ref["stereo"], script_sha256=script,
                probe_original=probe_original, probe_patched=probe_patched,
                counts=counts, frames=frame_rows)
            (dest / "limit.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
            print(key, len(rows), "marks", counts["paired_valid"], "valid", flush=True)


if __name__ == "__main__":
    main()
