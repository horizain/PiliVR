"""E4 518 balanced variant: modify only V GLSL combineEnvelopes.

With t=min(gap,knee) and a=t/knee, replace t*t*(0.5/knee) by
t*a*a*(2.0+a*(a-2.5)). Value matches the original at gap=0, gap=knee
and the midpoint. Derivative is a + a*(1-a)*(5*a*(1-a)-1) in [0,1],
and deviation from the original is knee*a*a*(1-a)*(1-a)*(a-0.5).
H shader, sweeps, dispatches and all other shaders stay original.
"""
from pathlib import Path
import shutil

import da2_sbs as sbs
import da2_slope
import da2_slope_shoulder

ANCHOR = da2_slope_shoulder.ANCHOR
REPLACEMENT = "float a=t/knee; return lower+(gap-t)+t*a*a*(2.0+a*(a-2.5));"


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


def slope_metadata():
    original = (sbs.NATIVE / "disparity_gpu.h").read_text(encoding="utf-8")
    patched = patch_header(original)
    return {
        "variant": "balanced",
        "shaders": {
            "h": sbs.sha(da2_slope_shoulder.shader_source(original, "h").encode()),
            "v": sbs.sha(da2_slope_shoulder.shader_source(patched, "v").encode()),
        },
        "header": sbs.sha(original.encode()),
        "script": sbs.sha(Path(__file__).read_bytes()),
    }


def main():
    da2_slope.run(da2_slope.parse_args(), build, slope_metadata())


if __name__ == "__main__":
    main()
