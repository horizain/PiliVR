"""Compare foreground-first rendering with the same 518 E4 inference and RGB."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import tempfile

import cv2 as cv
import numpy as np

from da2_contour import inspect, sbs
from da2_contour_eval import TRACKS, X, csv_file, evaluate, load, rgb_edge

NAMES = ("518","bound","split","assisted")
STATS = ("edges","strong_px","hard_folds","hard_extreme","changed_1px","changed_8px")
SOURCE = sbs.PLAYER/"tests/Da2Layers.cpp"


class Renderer:
    def __init__(self, tmp):
        self.gl = sbs.build(tmp,layers=True)
        self.gl.layerPlan.argtypes = [ct.c_void_p]*2+[ct.c_float]*2+[
            ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
        self.gl.drawLayers.argtypes = [ct.c_void_p]*2+[ct.c_float]+[ct.c_void_p]*2
        if self.gl.startLayers():
            raise RuntimeError("Layer shader initialization failed")
        self.output = np.empty((1080,3840,4),'u1')
        self.audit = np.empty_like(self.output)

    def plan(self, pre, code, row, marks, variant):
        if (pre.shape!=(1080,1920) or pre.dtype!=np.float32 or
                code.shape!=(1080,3840) or code.dtype!=np.uint16 or
                not pre.flags.c_contiguous or not code.flags.c_contiguous or not np.isfinite(pre).all()):
            raise ValueError("Invalid pre-limit or inverse map")
        coords = np.empty_like(code,dtype="f")
        counts = np.zeros(len(STATS),'i')
        hints = np.asarray(marks,"f").reshape(-1,3)
        n = {"bound":-1, "split":0, "assisted":len(hints)}[variant]
        if self.gl.layerPlan(pre.ctypes.data,code.ctypes.data,row["shift"],row["conv"],
                             hints.ctypes.data,n,coords.ctypes.data,counts.ctypes.data):
            raise RuntimeError("Layer planning failed")
        return coords, dict(zip(STATS, map(int,counts)))

    def draw(self, rgb, coords, shift):
        if (coords.shape!=(1080,3840) or coords.dtype!=np.float32 or
                rgb.shape!=(1080,1920,3) or rgb.dtype!=np.uint8 or shift<=0 or
                not coords.flags.c_contiguous or not rgb.flags.c_contiguous or
                not np.isfinite(coords).all() or np.max(np.abs(coords))>=96):
            raise ValueError("Invalid layer projection")
        if self.gl.drawLayers(rgb.ctypes.data,coords.ctypes.data,shift,
                              self.output.ctypes.data,self.audit.ctypes.data):
            raise RuntimeError("Stereo readback failed")
        a, pixels = self.audit[::-1],self.output[::-1]
        code = a[...,1].astype("uint16")*256+a[...,2]
        return pixels,a,code


def metadata(root, spec):
    m = json.loads((root/"replay.json").read_text())
    if (m["context"]!=sbs.E4_HASHES[518] or m["width"]!=518 or m["variant"]!="518"
            or m["start"]!=spec["start"] or len(m["frames"])!=spec["count"]
            or m["stereo"]!=sbs.sha(sbs.shader((sbs.NATIVE/"video.h").read_text(),"stereo2d").encode())):
        raise ValueError("Expected current E4 518 baseline")
    for i,r in enumerate(m["frames"]):
        if (r["index"]!=m["start"]+i or r["fold_pairs"] or r["extreme_pairs"] or
                r["nonlocal_rgb"] or not 0<r["shift"]<=.1 or not np.isfinite(r["conv"])):
            raise ValueError(f"Invalid baseline frame {i}")
    return m


def render(renderer, src, dst, spec):
    m = metadata(src,spec)
    if renderer.gl.renderer().decode()!=m["renderer"]:
        raise ValueError("Use same GLES renderer for all variants")
    dst.mkdir(exist_ok=False,parents=True)
    # Reuse unmodified reference captures. The manifests include the source and
    # pre-limit hashes. No inference, normalization or temporal states are rerun.
    (dst/"518").symlink_to(src.resolve(),target_is_directory=True)
    rows = {key:[] for key in NAMES[1:]}
    for name in rows:
        (dst/name).mkdir()
    frames = sbs.frames(m["video"],m["start"],len(m["frames"]))
    for i,(rgb,rate) in enumerate(frames):
        r=m["frames"][i]
        if rate!=m["fps"] or sbs.sha(rgb)!=r["source"]:
            raise ValueError("RGB source mismatch")
        pixels,code,before = load(src/f"{i:03}.npz",r)
        if before.shape!=(294,518):
            raise ValueError("Wrong pre-limit grid")
        pre = cv.resize(before,(1920,1080),interpolation=cv.INTER_LINEAR)
        marks = [v for t in spec["tracks"] if (v:=rgb_edge(rgb,t,i)) is not None]
        # Null control: quantify the effect of reusing 16-bit sample coordinates.
        replay,_,actual = renderer.draw(rgb,(code.astype("f")-32767.5)*(192/65535),r["shift"])
        delta = cv.absdiff(pixels,replay[..., :3])
        residual = int(np.abs(actual.astype('i')-code).max())
        if residual>1 or delta.mean()>.1:
            raise ValueError(f"Coordinate replay drift on {i}: {residual}, {delta.mean()}")
        for name in rows:
            coords,stats = renderer.plan(pre,code,r,marks,name)
            out,a,c = renderer.draw(rgb,coords,r["shift"])
            frame = np.ascontiguousarray(out[..., :3])
            checks = sbs.measure(a,frame,rgb,None)
            leaks,span = inspect(rgb,out,a)
            if checks["fold_pairs"] or checks["extreme_pairs"] or leaks:
                raise ValueError(f"Sampling protection failed on {name} {i}: {checks}, leaks={leaks}")
            np.savez(dst/name/f"{i:03}.npz",pixels=frame,code=c,before=before)
            rows[name].append(dict(r,**checks,**stats,rgb=sbs.sha(frame),code=sbs.sha(c),
                                   span_px=span,nonlocal_rgb=leaks,control_rgb_mae=float(delta.mean()),
                                   control_max=int(delta.max()),control_code=residual))
    for name,items in rows.items():
        info = dict(m,variant=name,frames=items,layers=sbs.sha(SOURCE.read_bytes()),
                    track_marks=sbs.sha(TRACKS.read_bytes()))
        (dst/name/"replay.json").write_text(json.dumps(info,indent=2)+"\n")
    print(dst,len(m["frames"]),"paired frames",flush=True)


def verify(root, spec):
    m = metadata(root/"518",spec)
    data = {"518":dict(m,layers=sbs.sha(SOURCE.read_bytes()))}
    for name in NAMES[1:]:
        arm = json.loads((root/name/"replay.json").read_text())
        if (arm["variant"]!=name or arm["track_marks"]!=sbs.sha(TRACKS.read_bytes()) or
                any(arm[k]!=data["518"][k] for k in ("renderer","context","model","stereo","layers","fps","start"))):
            raise ValueError(f"Stale renderer or unpaired graph in {name}")
        for row,ref in zip(arm["frames"],m["frames"],strict=True):
            if (any(row[k]!=ref[k] for k in ("index","source","input","depth","before","conv","shift","cut"))
                    or row["fold_pairs"] or row["extreme_pairs"] or row["nonlocal_rgb"]):
                raise ValueError(f"Changed depth or unsafe sample in {name}")
        data[name]=arm
    return data


def profile(code,edge):
    x,y,sign=edge
    src=x+sign*np.arange(-48,49)
    cols=[]
    for view in np.hsplit(code[y],2):
        dx=(view.astype("f")/65535-.5)*192
        cols.append(np.interp(src,X+dx,X))
    return cols[0]-cols[1]


def measure_sides(root,spec,data,dest):
    """Compare the silhouette sides to the same fixed 518 interior values."""
    m=data["518"]
    rows=[]
    for i,(rgb,_) in enumerate(sbs.frames(m["video"],m["start"],spec["count"])):
        traces = {}
        for name in NAMES:
            with np.load(root/name/f"{i:03}.npz") as cap:
                code = cap["code"]
            for t in spec["tracks"]:
                edge=rgb_edge(rgb,t,i)
                if edge is not None:
                    traces.setdefault(t["name"],{})[name]=profile(code,edge)
        for track,curves in traces.items():
            ref=curves["518"]
            fg,bg=np.median(ref[-7:]),np.median(ref[:7])
            if fg-bg<3:
                continue
            for name,d in curves.items():
                # +/- 6..12 px relative to the *RGB* silhouette, before display.
                rows.append(dict(frame=m["start"]+i,track=track,variant=name,
                                 fg_px=float(np.mean(abs(d[54:61]-fg))),
                                 bg_px=float(np.mean(abs(d[36:43]-bg))),
                                 contrast=float(fg-bg)))
    csv_file(dest/"sides.csv",rows)
    report={}
    for name,arm in data.items():
        selected=[r for r in rows if r["variant"]==name]
        report[name]=dict(count=len(selected),
            fg_px=float(np.median([v["fg_px"] for v in selected])),
            bg_px=float(np.median([v["bg_px"] for v in selected])),
            **{k:sum(row.get(k,0) for row in arm["frames"]) for k in (*STATS,"strain_over_10pct")},
            control_mae=max(row.get("control_rgb_mae",0) for row in arm["frames"]))
    (dest/"sides.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path,help="da2_contour.py captures, one <clip>/518 per clip")
    parser.add_argument("work",type=Path,help="fresh scratch directory for the layer experiment")
    parser.add_argument("clips",nargs="*")
    parser.add_argument("--evaluate-only",action="store_true")
    args=parser.parse_args()
    cv.setNumThreads(2)
    specs=json.loads(TRACKS.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        renderer=None if args.evaluate_only else Renderer(Path(tmp))
        try:
            for clip in args.clips or specs:
                spec=specs[clip]
                root=args.work/"cache"/clip
                dest=args.work/"reports"/clip
                if renderer:
                    render(renderer,args.baseline/clip/"518",root,spec)
                data=verify(root,spec)
                evaluate(root,spec,dest,verified=data)
                measure_sides(root,spec,data,dest)
        finally:
            if renderer:
                renderer.gl.stopReplay()


if __name__=="__main__":
    main()
