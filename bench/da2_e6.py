"""Prepare separate E6 development and transfer tests from fixed Xiph Y4M ranges."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from da2_eval import digest, read_video, save, TIERS, INPUT

# curl -fsSL -r 0-24885000 https://media.xiph.org/video/derf/y4m/NAME.y4m
SOURCES = {
    "dev": {
        "in_to_tree_1080p50": "98c82c1b58db639eb1159bb3cda4e5e9ca430c44f125aa8405e098ef6bd02765",
        "tractor_1080p25": "652f355cd5f62e8665dea73ff6cd03c2fec45947ef95a1eda1be30aa243d6c7c",
    },
    "test": {
        "old_town_cross_1080p50": "a87aaf809a863d4cc65bd702de9833ce5a9334b590075f37279223155a0bf1ac",
        "ducks_take_off_1080p50": "f6ce2f1607c68459a860486b88a427288c3a033df54f4bfaafa1495d7bb4117a",
    },
}


def prepare(root, source, work, split, exclude):
    sources = SOURCES[split]
    for name, expected in sources.items():
        if digest((source / (name + ".y4m")).read_bytes()) != expected:
            raise ValueError(f"Wrong source range for {name}")
    work.mkdir(parents=True, exist_ok=False)
    save(work / "sources.json", sources)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    for w, h in TIERS.items():
        tag = f"{w}x{h}"
        directory = work / str(w)
        directory.mkdir()
        calib = root / "calib_data" / ("raw_u8_" + tag)
        seen = {digest(np.fromfile(p, "u1").reshape(3, h, w).transpose(1, 2, 0).tobytes())
                for p in calib.glob("*.raw")}
        if not seen:
            raise ValueError("No calibration inputs")
        for other in exclude:
            for path in (other / str(w) / "inputs.txt").read_text().splitlines():
                seen.add(digest(Path(path).read_bytes()))
        model = root / "onnx" / f"da2_vits_{tag}_fused_fp32.onnx"
        fp = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        records, files = [], []
        for j, name in enumerate(sources):
            step = 2 if name.endswith("p50") else 1
            frames = list(read_video(name, 1, 2*step+1, source))[::step]
            for i, frame in enumerate(frames):
                rgb = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                if j == 0 and i == 1:
                    text = "Next stop" if split == "dev" else "Chapter 7"
                    for color, stroke in [(0, 4), (244, 1)]:
                        cv2.putText(rgb, text, (w*2//5, h*7//8), cv2.FONT_HERSHEY_SIMPLEX,
                                    w/740, (color,)*3, stroke, cv2.LINE_AA)
                key = digest(rgb.tobytes())
                if key in seen:
                    raise ValueError(f"Duplicate frame at {name}, {i}")
                seen.add(key)
                p = directory / f"{name}_{i}.raw"
                rgb.tofile(p)
                y, = fp.run(None, {INPUT: rgb.transpose(2, 0, 1)[None].astype("f")})
                y.astype("<f4").tofile(p.with_suffix(".ref"))
                files.append(str(p))
                records.append(dict(clip=name, frame=i, source_index=1+i*step,
                                    subtitle=j == 0 and i == 1, sha256=key))
        save(directory / "frames.json", records)
        (directory / "inputs.txt").write_text("\n".join(files)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("split", choices=SOURCES)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    args = parser.parse_args()
    prepare(args.root, args.source, args.work.resolve(), args.split, args.exclude)
