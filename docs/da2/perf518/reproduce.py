"""Replay the 518 experiment from Git objects, without switching the checkout."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "perf518"
BEFORE = "99d4f0082aa2c4f1bcfcc4668cc84fbbe9004c0c"
AFTER = "ee6397b7e34f88a9a17a8aefe93010bbd08a979c"


def source(rev, name):
    return subprocess.check_output(
        ["git", "show", f"{rev}:player/native/{name}"], cwd=HERE, text=True
    )


def section(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


def zip_class(video, name):
    # Keep Zip's history, normalization and motion code. Omit the Android,
    # QNN and GLES calls, substituting cached predictions at the same point.
    body = f"struct {name} {{ int w,h,n;\n"
    body += section(video, "    pilivr::TemporalDepthStabilizer stabilizer;", "    Zip(AAssetManager")
    body += f"{name}(int width,int height)" + section(video, ":w(width),h(height),n(w*h)", "        auto t=Clock")
    body += "}\n"
    body += section(video, "    void retainMotionPrior(", "    void rotateDepthTexture(")
    body += section(video, "    static float luma709(", "    bool infer(")
    if name == "Before":
        body += "bool normalize(float* raw,bool useMotionPrior,bool externalCut,bool skipCpuTemporal,bool){\n"
        start = "        for(int i=0;i<n;i++){\n            if(!std::isfinite(raw[i]))"
    else:
        start = "    bool normalize(const float* raw,"
    return body + section(video, start, "struct Movie {")


def inputs(root, width, out):
    paths = []
    with (RESULTS / "inputs.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["width"]) != width:
                continue
            folder = root / row["group"] / str(width)
            depth = folder / f"da2_{width}_a16" / ("Result_" + row["index"]) / "depth_map.raw"
            for path, key in [(folder / row["rgb_file"], "rgb_sha256"), (depth, "depth_sha256")]:
                if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
                    raise ValueError(f"Input mismatch: {path}")
                paths.append(str(path))
    manifest = out / f"{width}.txt"
    manifest.write_text("\n".join(paths) + "\n")
    return manifest


def replay(out, cache):
    old = source(BEFORE, "video.h")
    new = source(AFTER, "video.h")
    for header in ("temporal_depth.h", "disparity.h"):
        text = source(AFTER, header)
        if text != source(BEFORE, header):
            raise ValueError(f"Different versions of {header}")
        (out / header).write_text(text)
    prefix = """#include <cassert>
#include <chrono>
#include "temporal_depth.h"
#include "disparity.h"
using Clock = std::chrono::steady_clock;
using GLuint = unsigned int;
"""
    (out / "zip.inc").write_text(prefix + zip_class(old, "Before") + zip_class(new, "After"))
    (out / "run.inc").write_text(section(new, "    void run() {", "\n};"))
    for target, flags in [("worker", ["-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all"]),
                          ("normalize", ["-O3"])]:
        subprocess.run(["g++", "-std=c++17", *flags, "-I", out, HERE / (target + ".cpp"),
                        "-o", out / target], check=True)
        subprocess.run([out / target], check=True, timeout=60)
    if cache:
        manifests = [inputs(cache, width, out) for width in (448, 518)]
        for _ in range(3):
            subprocess.run([out / "normalize", *manifests], check=True, timeout=120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-data", type=Path, help="E5/E7 RGB and cached E4 output root")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        replay(Path(folder), args.eval_data)
