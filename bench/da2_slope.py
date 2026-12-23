"""Offline 518 two-stage slope experiment on a temporary native copy."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import da2_contour
import da2_sbs as sbs

TEMPLATE = Path(__file__).with_name("da2_slope.comp")
ANCHORS = {
    "h": ('pLipH=compileCompute(R"glsl(', ')glsl","lipH");'),
    "v": ('pLipV=compileCompute(R"glsl(', ')glsl","lipV");'),
}
PAIR = ("index", "source", "input", "depth", "before", "shift", "conv", "cut")
UNSAFE = ("fold_pairs", "extreme_pairs", "nonlocal_rgb")


def shader_source(axis):
    if axis not in ANCHORS:
        raise ValueError("Axis must be 'h' or 'v'")
    if axis == "h":
        uniforms, step, out = "uDx", "uDx", "mid"
        setup = """    int y=int(gl_GlobalInvocationID.x);
    if(y>=uH) return;
    int base=y*uW;
    int stride=1;
    int n=uW;"""
    else:
        uniforms, step = "uDx,uDy", "uDy"
        out = "clamp(mid,0.5-room,0.5+room)"
        setup = """    int x=int(gl_GlobalInvocationID.x);
    if(x>=uW) return;
    int base=x;
    int stride=uW;
    int n=uH;
    float room=uDx*float(min(x,uW-1-x));"""
    text = (TEMPLATE.read_text(encoding="utf-8")
            .replace("@UNIFORMS@", uniforms)
            .replace("@SETUP@", setup)
            .replace("@STEP@", step)
            .replace("@OUT@", out))
    if "@" in text:
        raise ValueError("Unresolved slope shader placeholder")
    return text


def patch_header(text):
    for axis in ("h", "v"):
        start_anchor, end_anchor = ANCHORS[axis]
        if text.count(start_anchor) != 1 or text.count(end_anchor) != 1:
            raise ValueError(f"Expected unique {axis} slope anchors in disparity_gpu.h")
        start = text.index(start_anchor) + len(start_anchor)
        end = text.index(end_anchor)
        if end < start:
            raise ValueError(f"Disordered {axis} slope anchors in disparity_gpu.h")
        text = text[:start] + shader_source(axis) + text[end:]
    return text


def build(tmp):
    tmp = Path(tmp)
    original = sbs.NATIVE
    native = tmp / "native"
    shutil.copytree(original, native)
    header = native / "disparity_gpu.h"
    header.write_text(patch_header(header.read_text(encoding="utf-8")), encoding="utf-8")
    try:
        sbs.NATIVE = native
        return sbs.build(tmp)
    finally:
        sbs.NATIVE = original


def slope_metadata():
    return {
        "template": sbs.sha(TEMPLATE.read_bytes()),
        "shaders": {axis: sbs.sha(shader_source(axis).encode()) for axis in ("h", "v")},
        "header": sbs.sha((sbs.NATIVE / "disparity_gpu.h").read_bytes()),
        "script": sbs.sha(Path(__file__).read_bytes()),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("infer", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("keys", nargs="+")
    return parser.parse_args(argv)


def run(args, builder, slope):
    probe = sbs.sha((sbs.PLAYER / "tests/Da2Contour.h").read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        gl = builder(Path(tmp))
        for key in args.keys:
            ref = json.loads((args.base / key / "518" / "replay.json").read_text())
            if "slope" in ref:
                raise ValueError(f"Unexpected slope metadata in base for {key}")
            dest = args.out / key / "518"
            if dest.exists():
                raise FileExistsError(f"Destination exists: {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
                temp_dest = Path(temp) / "518"
                da2_contour.replay(gl, "518", args.infer / key, temp_dest, probe)
                path = temp_dest / "replay.json"
                arm = json.loads(path.read_text())
                fixed = lambda m: {k: v for k, v in m.items() if k not in ("frames", "slope")}
                if fixed(arm) != fixed(ref):
                    raise ValueError(f"Mismatched fixed replay metadata for {key}")
                if len(arm["frames"]) != len(ref["frames"]):
                    raise ValueError(f"Mismatched frame count for {key}")
                for i, (a, b) in enumerate(zip(ref["frames"], arm["frames"], strict=True)):
                    if any(k not in a or k not in b or a[k] != b[k] for k in PAIR):
                        raise ValueError(f"Unpaired slope frame {i} for {key}")
                    if any(k not in b or b[k] for k in UNSAFE):
                        raise ValueError(f"Unsafe slope frame {i} for {key}")
                arm["slope"] = slope
                if dest.exists():
                    raise FileExistsError(f"Destination exists: {dest}")
                path.write_text(json.dumps(arm, indent=2) + "\n")
                temp_dest.rename(dest)
            print(key, len(arm["frames"]), "frames", flush=True)


def main():
    run(parse_args(), build, slope_metadata())


if __name__ == "__main__":
    main()
