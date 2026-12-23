"""One matched-disparity ParallaxRT projection control. Linux only, no vendored code."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

import cv2 as cv
import numpy as np

from da2_contour_eval import X, crossings, csv_file, rgb_edge
from da2_history import Source, W, H, clips, load, read, sbs, verify
from da2_history_eval import Score, compare

REVISION = "c04fe7b3715432bc1f92ccd5c805c847fc89bf80"
# SHA-256 after normalizing CRLF. Compile only the inspected upstream functions.
FILES = {
    "dibr_renderer.cpp":"f7fd734294520498a0ad6f34b3b16b9a8181274daef9e35f00456ccb507c5c7e",
    "dibr_renderer.h":"67b24f15d4bf68efaf8794c3b33224e218f434462dd5df04f3fa157e2a96ae61",
    "stereo_projection.h":"5fe0d64394878ea4ef7bf3909d443e242ee482b0f38e000c4df3b83b2e780649",
}
ARMS = ("518","history","projection")


def build(upstream, tmp, *, audit=False):
    for name,digest in FILES.items():
        src = (upstream/'core'/name).read_text(encoding='utf-8')
        if sbs.sha(src.encode())!=digest:
            raise ValueError(f"Need ParallaxRT {REVISION} core/{name}")
        (tmp/name).write_text(src)
    original = (tmp/"dibr_renderer.cpp").read_text()
    # Keep the original CPU renderStereo body, shared headers and eye order.
    # Substitute only localization and the app-specific disparity response.
    wrapper = """
#include <opencv2/imgproc.hpp>
#include <cstring>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include "disparity.h"
#include "dibr_renderer.h"
#include "stereo_projection.h"
namespace parallaxrt {
const char* uiText(const char*,const char* message){return message;}
float comfortableDepthOffset(float depth,float maxDisp){
    return comfortableDisparityOffset(depth,maxDisp/(2.f*1920));
}
""" + sbs.section(original,"cv::Mat renderStereo(","void resetDibrTemporalState()") + """
extern "C" int render(unsigned char* bgr,float* depth,float shift,float conv,unsigned char* dst) try{
    cv::setNumThreads(2);
    DibrParameters p;
    p.focusDepth=0.5f+conv;
    p.maxDisparity=2.f*1920*shift;
    cv::Mat rgb(1080,1920,CV_8UC3,bgr), z(1080,1920,CV_32F,depth);
    auto result=renderStereo(rgb,z,p,OutputMode::FullSbs,stereoEdgeSearchRadius(1920,518));
    if(result.cols!=3840 || result.rows!=1080 || !result.isContinuous()) return -1;
    std::memcpy(dst,result.data,result.total()*3);
    return 0;
} catch(...) {return -1;}
}
"""
    if audit:
        # Observe the two coverage and resolved depth planes, including the
        # upstream eye swap. Projected weights stay zero for spatial hole fills.
        anchor = 'if (!parameters.swapEyes) {'
        if wrapper.count(anchor)!=1:
            raise ValueError("Projection audit anchor changed")
        wrapper = wrapper.replace('namespace parallaxrt {','''namespace parallaxrt {
thread_local float* capture=nullptr;
extern "C" void captureMaps(float* data){capture=data;}''')
        wrapper = wrapper.replace(anchor,'''if(capture){
            if(parameters.swapEyes) throw std::invalid_argument("Unexpected eye order");
            for(const auto& plane:{rightW,leftW,rightZ,leftZ,sharedShift}){
                if(!plane.isContinuous()) throw std::invalid_argument("Expected dense stereo maps");
                std::memcpy(capture,plane.ptr<float>(),plane.total()*sizeof(float));
                capture+=plane.total();
            }
            capture=nullptr;
        }
        '''+anchor)
    (tmp/'probe.cpp').write_text(wrapper)
    opencv = shlex.split(subprocess.check_output(["pkg-config","--cflags","--libs","opencv4"],text=True))
    lib = tmp/'probe.so'
    subprocess.run(["g++","-O3","-shared","-std=c++17","-fPIC","-I",str(sbs.NATIVE),
                    str(tmp/'probe.cpp'),"-o",str(lib),*opencv],check=True)
    dll = ct.CDLL(str(lib))
    fn = dll.render
    if audit:
        fn.capture = dll.captureMaps
        fn.capture.argtypes = [ct.c_void_p]
        fn.capture.restype = None
    fn.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_float,ct.c_float,ct.c_void_p]
    return fn


def render(fn, rgb, depth, shift, conv):
    if (rgb.shape!=(H,W,3) or rgb.dtype!=np.uint8 or depth.shape!=(H,W) or
            depth.dtype!=np.float32 or not depth.flags.c_contiguous):
        raise ValueError("Unexpected probe input")
    bgr = cv.cvtColor(rgb,cv.COLOR_RGB2BGR)
    dst = np.empty((H,2*W,3),'u1')
    if fn(bgr.ctypes.data,depth.ctypes.data,shift,conv,dst.ctypes.data):
        raise ValueError("Projection failed")
    return cv.cvtColor(dst,cv.COLOR_BGR2RGB)


def check(fn):
    # A coloured bar on a flat depth plane must move +/- 9.6px, without
    # eye swapping, collapse, or a channel reversal.
    rgb = np.zeros((H,W,3),'u1')
    rgb[:,800:1000,0] = 255
    for delta in (-.10,.10):
        out = render(fn,rgb,np.full((H,W),.58+delta,'f'),.05,.08)
        for j,v in enumerate(np.hsplit(out,2)):
            center = np.flatnonzero(v[500,:,0]>127).mean()
            if not np.isfinite(center) or abs(center-899.5-(1-2*j)*96*delta)>.6 or v[...,1:].any():
                raise ValueError("Unmatched direction, channel or strength")


def profile(rgb, views, code, edge):
    # One source-colour axis, identical search window and crossing definition
    # for every renderer. The observation is entirely in the output images.
    x,y,s = edge
    grid = np.arange(-20,21)
    def line(im, center):
        return np.stack([np.interp(center+s*grid,X,c) for c in im[y-3:y+4].mean(0).T],axis=1)
    template = line(rgb,x)
    axis = template[-5:].mean(0)-template[:5].mean(0)
    length = np.linalg.norm(axis)
    if length<24:
        return None
    result = [[] for _ in views]
    for j in (0,1):
        sl = slice(j*W,(j+1)*W)
        dx = (code[y,sl].astype('f')/65535-.5)*192
        center = np.interp(x,X+dx,X)
        for row,view in zip(result,views):
            p = crossings(line(view[:,sl],center)@(axis/length),grid,16)
            if p is None:
                return None
            row.append((p[0],center+s*p[1]))
    return [(max(a[0],b[0]),a[1]-b[1]) for a,b in result]


def run(fn, path, cache, dest, spec):
    from collections import deque
    m,manifest = verify(path,cache,spec)
    if not manifest['confirm'] or not manifest['smooth']:
        raise ValueError("Expected P2 dual observation")
    dest.mkdir(parents=True,exist_ok=False)
    totals = Score()
    past = deque(maxlen=6)
    previous = None
    records,sha = [],[]
    recent = {}
    for i,(rgb,rate) in enumerate(sbs.frames(m['video'],m['start'],spec['count'])):
        r = m['frames'][i]
        if r['source']!=sbs.sha(rgb) or rate!=m['fps']:
            raise ValueError("Unpaired reference")
        if r['cut']:
            previous = None
            past.clear()
            recent.clear()
        base,code,pre = load(path/f'{i:03}.npz',r)
        now = Source.make(rgb,pre)
        e,t = read(cache,i,manifest)
        out = render(fn,rgb,now.depth,r['shift'],r['conv'])
        views = base,t["history"],out
        # Reuse the exact P2 sample sites. Only the all-site scores are used.
        mask = np.zeros((H,W*2),'u1')
        totals.join(compare(now,code,views,e,mask,past,previous))
        for track in spec['tracks']:
            edge = rgb_edge(rgb,track,i)
            if edge is None:
                continue
            paired = profile(rgb,views,code,edge)
            if paired is None:
                continue
            for name,(width,disp) in zip(ARMS,paired):
                key = (track['name'],name)
                last,offset = recent.get(key,(-2,None))
                records.append(dict(index=r["index"],track=track['name'],variant=name,
                                    rgb_width=width,color_disparity=disp,
                                    jump=abs(disp-offset) if last==i-1 else None))
                recent[key] = i,disp
        previous = views,code,mask
        past.appendleft(now)
        sha.append(sbs.sha(out))
        np.save(dest/f'{i:03}.npy',out)
    metrics = ('stretch_px','static_delta','visible_mae','trail_pct','hidden_mae')
    data = dict(revision=REVISION,context=m["context"],hashes=sha,script=sbs.sha(Path(__file__).read_bytes()),
                samples={k:totals.count[k] for k in metrics},results={})
    for name,row in zip(ARMS,totals.rows().values()):
        values = [r for r in records if r["variant"]==name]
        jumps = [r['jump'] for r in values if r['jump'] is not None]
        data["results"][name] = dict(rgb_n=len(values),pairs=len(jumps),
            rgb_width=float(np.median([r["rgb_width"] for r in values])) if values else None,
            jump=float(np.mean(jumps)) if jumps else None,**{k:row.get(k) for k in metrics})
    if records:
        csv_file(dest/'projection.csv',records)
    (dest/'projection.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(dest.name,data['results'],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream","baseline","cache","dest"):
        p.add_argument(key,type=Path)
    p.add_argument("clips",nargs="*")
    args = p.parse_args()
    cv.setNumThreads(2)
    with tempfile.TemporaryDirectory() as directory:
        fn = build(args.upstream,Path(directory))
        check(fn)
        for k in args.clips or ("walk","bike","road"):
            run(fn,args.baseline/k/"518",args.cache/k,args.dest/k,clips()[k])
