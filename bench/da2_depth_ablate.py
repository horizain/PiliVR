"""Paired E4 518 ablation: disable temporal disparity parameters during render."""
import argparse
import json
from pathlib import Path
import tempfile

import cv2

import da2_contour
import da2_layers
import da2_sbs as sbs

DESCRIPTION = (
    "Paired E4 518 temporal-depth ablation. In a temporary copy of Da2Sbs.cpp, only the "
    "renderFrame DisparityGpu::run temporal parameters argument is replaced with nullptr, "
    "disabling temporal disparity history for this render. Normalization, cut decision, "
    "shift/conv, shaders, contour probe and all other code are unchanged."
)
OLD = 'shift,16.f/9,params),"DisparityGpu failed"'
NEW = 'shift,16.f/9,nullptr),"DisparityGpu failed"'
PAIR = ("source", "input", "depth", "shift", "conv", "cut")
TOP = ("stereo", "renderer", "context", "fps", "start")


def paired(ref, arm, probe):
    if arm.get("probe") != probe or ref.get("probe") != probe:
        raise ValueError("Contour probe hash mismatch")
    if any(arm[k] != ref[k] for k in TOP) or len(arm["frames"]) != len(ref["frames"]):
        raise ValueError("Unpaired ablation metadata")
    for i, (a, b) in enumerate(zip(ref["frames"], arm["frames"], strict=True)):
        if b["index"] != a["index"] or any(b[k] != a[k] for k in PAIR):
            raise ValueError(f"Unpaired ablation frame {i}")
        if b["fold_pairs"] or b["extreme_pairs"] or b["nonlocal_rgb"]:
            raise ValueError(f"Unsafe ablation frame {i}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("INFER", type=Path)
    p.add_argument("BASE", type=Path)
    p.add_argument("OUT", type=Path)
    p.add_argument("keys", nargs="+")
    args = p.parse_args()
    cv2.setNumThreads(1)
    original_player = sbs.PLAYER
    tests = original_player / "tests"
    original = (tests / "Da2Sbs.cpp").read_bytes()
    text = original.decode()
    if text.count(OLD) != 1:
        raise ValueError("Expected exactly one temporal disparity call in Da2Sbs.cpp")
    patched = text.replace(OLD, NEW).encode()
    probe = sbs.sha((tests / "Da2Contour.h").read_bytes())
    provenance = {
        "script": sbs.sha(Path(__file__).read_bytes()),
        "original": sbs.sha(original),
        "patched": sbs.sha(patched),
        "disparity_gpu.h": sbs.sha((sbs.NATIVE / "disparity_gpu.h").read_bytes()),
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        copy = root / "player" / "tests"
        copy.mkdir(parents=True)
        (copy / "Da2Sbs.cpp").write_bytes(patched)
        for name in ("Da2GlesReplay.cpp", "Da2Contour.h"):
            (copy / name).write_bytes((tests / name).read_bytes())
        try:
            sbs.PLAYER = copy.parent
            gl = sbs.build(root)
        finally:
            sbs.PLAYER = original_player
        for key in args.keys:
            base = args.BASE / key / "518"
            raw = json.loads((base / "replay.json").read_text())
            spec = {"start": raw["start"], "count": len(raw["frames"])}
            ref = da2_layers.metadata(base, spec)
            dest = args.OUT / key
            da2_contour.replay(gl, "518", args.INFER / key, dest / "518", probe)
            manifest = json.loads((dest / "518" / "replay.json").read_text())
            manifest["ablation"] = {"description": DESCRIPTION, "provenance": provenance}
            (dest / "518" / "replay.json").write_text(json.dumps(manifest, indent=2) + "\n")
            arm = da2_layers.metadata(dest / "518", spec)
            paired(ref, arm, probe)
            frames, counts = [], {"frames": 0, "rgb": 0, "before": 0, "code": 0}
            for a, b in zip(ref["frames"], arm["frames"], strict=True):
                row = {"index": b["index"],
                       **{k: b[k] != a[k] for k in ("rgb", "before", "code")}}
                frames.append(row)
                counts["frames"] += 1
                for k in ("rgb", "before", "code"):
                    counts[k] += row[k]
            report = {"description": DESCRIPTION, "provenance": provenance,
                      "frames": frames, "counts": counts}
            (dest / "ablation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
