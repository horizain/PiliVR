"""E4 518 shoulder variant: modify only V GLSL combineEnvelopes.

With t=min(gap,knee) and a=t/knee, replace t*t*(0.5/knee) by
t*a*a*(1.0-0.5*a). Value matches the original at gap=0 and gap=knee;
derivative is a*a*(3.0-2.0*a), a smoothstep in [0,1], suppressing the
shoulder. H shader, sweeps, dispatches and all other shaders stay original.
"""
from pathlib import Path
import shutil
import sys

import da2_sbs as sbs
import da2_slope
import da2_slope_verify

ANCHOR = "return lower+(gap-t)+t*t*(0.5/knee);"
REPLACEMENT = "float a=t/knee; return lower+(gap-t)+t*a*a*(1.0-0.5*a);"


def patch_header(text):
    if text.count(ANCHOR) != 1:
        raise ValueError("Expected unique V combineEnvelopes anchor in disparity_gpu.h")
    return text.replace(ANCHOR, REPLACEMENT)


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


def shader_source(text, axis):
    start_anchor, end_anchor = da2_slope.ANCHORS[axis]
    if text.count(start_anchor) != 1 or text.count(end_anchor) != 1:
        raise ValueError(f"Expected unique {axis} shader anchors in disparity_gpu.h")
    start = text.index(start_anchor) + len(start_anchor)
    end = text.index(end_anchor)
    if end < start:
        raise ValueError(f"Disordered {axis} shader anchors in disparity_gpu.h")
    return text[start:end]


def slope_metadata():
    original = (sbs.NATIVE / "disparity_gpu.h").read_text(encoding="utf-8")
    patched = patch_header(original)
    return {
        "variant": "shoulder",
        "shaders": {
            "h": sbs.sha(shader_source(original, "h").encode()),
            "v": sbs.sha(shader_source(patched, "v").encode()),
        },
        "header": sbs.sha(original.encode()),
        "script": sbs.sha(Path(__file__).read_bytes()),
    }


def main():
    argv = sys.argv[1:]
    verify = bool(argv) and argv[0] == "verify"
    if verify:
        old = da2_slope.build
        da2_slope.build = build
        try:
            sys.argv = [sys.argv[0], *argv[1:]]
            da2_slope_verify.main()
        finally:
            da2_slope.build = old
            sys.argv = [sys.argv[0], *argv]
        return
    args = da2_slope.parse_args(argv)
    da2_slope.run(args, build, slope_metadata())


if __name__ == "__main__":
    main()
