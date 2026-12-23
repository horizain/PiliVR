"""Replay the 518 holdout on x86 QNN HTP, comparing raw FP32 maps with pinned E4."""
import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess

import numpy as np
from da2_attention import BASE, BIN, GRAPH, TARGET, VARIANTS, context_stats, digest
from da2_qnn import save

MANIFEST = Path(__file__).resolve().parents[1] / "docs/da2/results/perf518/inputs.csv"


def samples(data, walk):
    items = []
    with MANIFEST.open() as stream:
        for r in csv.DictReader(stream):
            if r["width"] != "518":
                continue
            root = data / r["group"] / "518"
            rgb = root / r["rgb_file"]
            depth = root / GRAPH / f"Result_{r['index']}/depth_map.raw"
            items.append((rgb.stem.rsplit("_", 1)[0], rgb, depth, r["rgb_sha256"], r["depth_sha256"]))
    meta = json.loads((walk / "frames.json").read_text())
    if (meta["width"], meta["context"], meta["start"], len(meta["frames"])) != (518, digest(BASE), 38, 26):
        raise ValueError("Expected E4 walk frames 38-63")
    for i, r in enumerate(meta["frames"]):
        items.append(("walk", walk / f"{i:05}.raw", walk / f"qnn/Result_{i}/depth_map.raw",
                      r["input"], r["depth"]))
    if len(items) != 62 or len({x[1] for x in items}) != 62:
        raise ValueError("Expected 62 unique inputs")
    for _, rgb, ref, a, b in items:
        if (rgb.stat().st_size != 518*294*3 or ref.stat().st_size != 518*294*4
                or digest(rgb) != a or digest(ref) != b):
            raise ValueError(f"Invalid RGB or E4 reference for {rgb}")
    return items


def select(items, suite="sequence"):
    # Cover every scene. Keep the full continuous 26-frame walk by default.
    if suite == "all":
        return items
    selected = []
    for name in dict.fromkeys(x[0] for x in items):
        n = 26 if name == "walk" and suite == "sequence" else 2
        selected.extend([x for x in items if x[0] == name][:n])
    if len(selected) != (38 if suite == "sequence" else 14):
        raise ValueError("Incomplete holdout")
    return selected


def score(items, outputs):
    rows = []
    prev, previous_diff = None, None
    if len(list(outputs.glob("Result_*/depth_map.raw"))) != len(items):
        raise ValueError("Incomplete run or stale output directory")
    for i, (scene, rgb, ref, rgb_hash, ref_hash) in enumerate(items):
        test = outputs / f"Result_{i}/depth_map.raw"
        a, b = [np.fromfile(f, "<f4").reshape(294, 518).astype("f8") for f in (ref, test)]
        if not all(np.isfinite(x).all() and np.ptp(x) > 0 for x in (a, b)):
            raise ValueError(f"Invalid depth at {test}")
        diff = b-a
        candidate = digest(test)
        rows.append(dict(scene=scene, frame=rgb.name, rgb_sha256=rgb_hash,
                         baseline_sha256=ref_hash, candidate_sha256=candidate,
                         exact=ref_hash == candidate, max_abs=float(np.abs(diff).max()),
                         mae=float(np.abs(diff).mean()), corr=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
                         temporal_mae=float(np.abs(diff-previous_diff).mean()) if prev == scene else None))
        prev, previous_diff = scene, diff
    return rows


def evaluate(model, dest, items):
    info = json.loads((model / "experiment.json").read_text())
    if (info["plan"] not in VARIANTS or info["context_sha256"] != digest(model / BIN)
            or info["library_sha256"] != digest(model / "libs" / TARGET / f"lib{GRAPH}.so")
            or info["allocation"] != context_stats(model) or info["baseline_sha256"] != digest(BASE)):
        raise ValueError("Experiment context mismatch")
    dest.mkdir(parents=True, exist_ok=False)
    inputs = dest / "inputs.txt"
    inputs.write_text("".join(str(x[1]) + "\n" for x in items))
    lib = Path(os.environ["QNN_SDK_ROOT"]) / "lib" / TARGET
    cmd = ["qnn-net-run", "--backend", str(lib / "libQnnHtp.so"), "--model",
           f"libs/{TARGET}/lib{GRAPH}.so", "--config_file", "backend.json",
           "--input_list", str(inputs), "--use_native_input_files", "--output_dir", str(dest / "output")]
    (dest / "command.sh").write_text(f"cd {shlex.quote(str(model))}\n{shlex.join(cmd)}\n")
    with (dest / "run.log").open("w") as log:
        subprocess.run(cmd, cwd=model, stdout=log, stderr=subprocess.STDOUT, check=True)
    report(info, dest, items, dest / "output")


def report(info, dest, items, outputs):
    rows = score(items, outputs)
    with (dest / "frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    count = sum(x["exact"] for x in rows)
    save(dest / "summary.json", dict(**info, frames=len(rows), exact=count,
        worst_max_abs=max(x["max_abs"] for x in rows), min_corr=min(x["corr"] for x in rows),
        worst_temporal_mae=max(x["temporal_mae"] for x in rows if x["temporal_mae"] is not None),
        backend="x86_64-linux-clang/libQnnHtp.so"))
    print(f"{info['plan']} {count}/{len(rows)} exact")
    if count != len(rows):
        raise SystemExit("E4 bit equivalence failed; keep this candidate out of playback builds")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "eval_data", "walk", "dest"):
        p.add_argument(key, type=lambda s: Path(s).resolve())
    p.add_argument("--suite", choices=("pairs", "sequence", "all"), default="sequence")
    args = p.parse_args()
    evaluate(args.model, args.dest, select(samples(args.eval_data, args.walk), args.suite))
