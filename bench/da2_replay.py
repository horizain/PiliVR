"""Replay a scored da2_eval directory through the player CPU fallback on Linux.

Reports stereo disparity in equivalent pixels at 2400 pixels per eye, before
rendering. The FP32 reference goes through the same processing as each model.
"""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from da2_eval import TIERS, digest, normalized, save

NATIVE = Path(__file__).resolve().parents[1] / "player/native"


def compile_replay(folder, *, diagnostics=False):
    # Isolate the host-compatible portions of video.h from Android and GLES.
    video = (NATIVE / "video.h").read_text()

    def section(start, stop):
        offset = video.index(start)
        return video[offset:video.index(stop, offset)]

    cpp = """
#include "disparity.h"
#include "temporal_depth.h"
""" + section("    static float luma709(", "    static float halfValue(") + """
extern "C" void replay_diagnostic(const float* maps, const uint8_t* pixels, float* norm,
                       float* filtered, float* stereo, int w, int h, int frames,
                       int flags, float* states) {
    int n=w*h;
    bool history=false, externalCut=false;
    float loState=0,hiState=0,convState=.080f,sceneScale=1.f;
    std::vector<float> lastLuma(n);
    constexpr bool useMotionPrior=false,keepMotionHistory=false;
    auto retainMotionPrior=[](){}; // no motion interpolation in this replay
    auto cfg=(flags&1) ? pilivr::TemporalDepthConfig::forDa2E7()
                       : pilivr::TemporalDepthConfig::forViTW8A8();
    if(flags&2) cfg.enableAffineAlign=false;
    pilivr::TemporalDepthStabilizer stabilizer(w,h,cfg);
    float firstScale=1.f, firstConv=.08f;
    Disparity disparity;
    for(int j=0;j<frames;++j){
        auto* raw=maps+j*n;
        auto* rgba=pixels+j*n*4;
        auto* smooth=filtered+j*n;
        bool cut=false;
        auto flat=[&](){
            std::fill(smooth,smooth+n,.5f);
            history=false;loState=hiState=0;convState=.080f;sceneScale=1.f;
            stabilizer.reset();
        };
        auto normalize=[&](){
""" + section("        // Detect and exclude cinemascope", "        bool finalCut=sceneCut;").replace("rgba.data()", "rgba") + """
            cut=sceneCut;
            history=true;
            return false;
        };
        const bool skip=normalize();
        std::copy(smooth,smooth+n,norm+j*n);
        if(!skip && !(flags&4)) stabilizer.processRGBA(smooth,rgba,cut);
        if(!j || cut || skip){ firstScale=sceneScale;firstConv=convState; }
        if(flags&8) sceneScale=firstScale;
        if(flags&16) convState=firstConv;
        const float shift=eyeShift(2,10000)*sceneScale;
        const float conv=computeSafeConv(convState,shift,5.2f,3.1f);
        if(states){
            states[3*j]=sceneScale;
            states[3*j+1]=conv;
            states[3*j+2]=float(skip || cut);
        }
        const float* surface=disparity.prepare(smooth,w,h,shift,16.f/9,1.f,rgba);
        for(int i=0;i<n;++i) stereo[j*n+i]=2400.f*2.f*shift*comfortableDisparityOffset(surface[i]-.5f-conv,shift);
    }
}
extern "C" void replay(const float* maps, const uint8_t* pixels, float* norm,
                       float* filtered, float* stereo, int w, int h, int frames) {
    replay_diagnostic(maps,pixels,norm,filtered,stereo,w,h,frames,0,nullptr);
}
"""
    src = folder / "replay.cpp"
    lib = folder / "replay.so"
    src.write_text(cpp)
    subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-I", str(NATIVE),
                    str(src), "-o", str(lib)], check=True)
    dll = ctypes.CDLL(str(lib))
    fn = dll.replay_diagnostic if diagnostics else dll.replay
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3
    if diagnostics:
        fn.argtypes += [ctypes.c_int, ctypes.c_void_p]
    fn.restype = None
    return fn


def compare(values, baseline):
    delta = np.diff(values, axis=0)
    delta_error = delta - np.diff(baseline, axis=0)
    return dict(mae=float(np.abs(values-baseline).mean()),
                change=float(np.abs(delta).mean()),
                change_p95=float(np.percentile(np.abs(delta), 95)),
                change_error=float(np.abs(delta_error).mean()),
                change_error_p95=float(np.percentile(np.abs(delta_error), 95)))


def replay(work, fn):
    scores = json.loads((work / "results.json").read_text())
    result = {}
    for w, h in TIERS.items():
        d = work / str(w)
        files = list(map(Path, (d / "inputs.txt").read_text().splitlines()))
        rows = json.loads((d / "frames.json").read_text())
        if len(files) != len(rows) or any(digest(f.read_bytes()) != row["sha256"]
                                           for f, row in zip(files, rows)):
            raise ValueError("Input manifest changed")
        models = [key for key in scores if key.startswith(f"da2_{w}_")]
        if not models:
            raise ValueError(f"No scores for {w}")
        for clip in dict.fromkeys(r["clip"] for r in rows):
            indices = [i for i, r in enumerate(rows) if r["clip"] == clip]
            rgb = np.stack([np.fromfile(files[i], "u1").reshape(h, w, 3) for i in indices])
            rgba = np.pad(rgb, ((0, 0), (0, 0), (0, 0), (0, 1)))
            lum = rgb.astype("f") @ np.array([.2126, .7152, .0722], "f") / 255
            ref = f"da2_{w}_fp32"
            for name in [ref, *models]:
                paths = [files[i].with_suffix(".ref") if name == ref else
                         d / name / f"Result_{i}/depth_map.raw" for i in indices]
                raw = np.stack([np.fromfile(p, "<f4").reshape(h, w) for p in paths])
                norm, filtered, stereo = (np.empty_like(raw) for _ in range(3))
                fn(*(a.ctypes.data for a in (raw, rgba, norm, filtered, stereo)), w, h, len(raw))
                if not all(np.isfinite(a).all() for a in (raw, norm, filtered, stereo)):
                    raise ValueError(f"Non-finite values in {clip} for {name}")
                if name == ref:
                    ref_filtered, ref_stereo = filtered, stereo
                diff = float(np.max(np.abs(norm - normalized(raw, lum))))
                result.setdefault(name, {})[clip] = dict(
                    normalization_max_abs_diff=diff, frames=len(raw),
                    filtered=compare(filtered, ref_filtered),
                    disparity_px=compare(stereo, ref_stereo))
    save(work / "replay.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        replay(args.work, compile_replay(Path(temp)))
