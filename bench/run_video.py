"""Measure MP4 -> decoded NV12 -> depth -> 2 x 1920x1080 offscreen rendering."""
import argparse
import json
import re
import numpy as np
from run_bench import RAW, CACHE, REMOTE, adb, shell, state, push, deploy_runtime, device_model, dims

CLIPS=["pedestrian_area","sunflower","rush_hour"]
def latency(t):
    return t["finish_ms"]-t["start_ms"]

def describe(t):
    def stat(x):
        return [round(float(n),3) for n in np.percentile(x,[50,95,99])]
    total=latency(t)
    return dict(n=len(t),ms=stat(total),max_ms=round(float(total.max()),3),
                over30=int(np.sum(total>1000/30)),over25=int(np.sum(total>40)),
                stages={key:stat(t[key]) for key in
                        ["decode_ms","prep_ms","infer_ms","post_ms","draw_ms"]})

def video(model,clip,*,guided=False,smooth=True,repeat=1,rate=0,span=.015,
          tag="hd",dump=True,wake=False):
    assert clip in CLIPS and 1<=repeat<=200 and re.fullmatch("[a-zA-Z0-9_-]+",tag)
    assert 0<=rate<=120 and 0<=span<=.04 and model.startswith("zip_")
    name=f"{model}_{clip}_{tag}"
    w,h=dims(model)
    print(name,"starting",flush=True)
    device_model(model,"vk")
    push(CACHE/(clip+".mp4"))
    if wake and state()["wake"]!="Awake":
        shell("input keyevent KEYCODE_WAKEUP")
    before=state()
    if before["thermal"]>=3 or 0<=before["battery"]<12:
        raise RuntimeError("device hot or low battery")
    r=shell(f"cd {REMOTE} && LD_LIBRARY_PATH=. ./videobench {model} {w} {h} {clip}.mp4 "
            f"{repeat} {int(guided)} {int(smooth)} {float(rate)} {float(span)} {int(dump)}",
            limit=120+repeat*max(12,int(102/max(1,rate))),check=False)
    after=state()
    if r.returncode or "pass,i,pts_us" not in r.stdout:
        raise RuntimeError(f"{name} {r.stderr[-1600:]}")
    csv=RAW/(name+".csv")
    csv.write_text(r.stdout)
    t=np.genfromtxt(csv,delimiter=",",names=True)
    assert len(t)==100*repeat and np.array_equal(t["i"],np.tile(np.arange(100),repeat))
    assert np.array_equal(t["pts_us"],t["i"]*40000), "unexpected timestamps"
    if dump:
        for remote,ext,n in [("video.f32",".f32",100*w*h*4),("stereo.rgba",".rgba",3840*1080*4)]:
            dst=CACHE/(name+ext)
            adb("pull",f"{REMOTE}/{remote}",str(dst))
            assert dst.stat().st_size==n
    base=t[t["i"]>=10]
    info=dict(key=name,model=model,w=w,h=h,clip=clip,guided=guided,smooth=smooth,repeat=repeat,
              rate=rate,span=span,dump=dump,before=before,after=after,runtime=list(dict.fromkeys(r.stderr.splitlines())),
              first_ms=round(float(latency(t)[0]),3),all_frames=describe(t),steady=describe(base),
              loops=[describe(x[10:]) for x in np.split(t,repeat)])
    (RAW/(name+".json")).write_text(json.dumps(info,indent=2,allow_nan=False))
    print(name,"total ms",info["steady"]["ms"],"over 33.33",info["steady"]["over30"],
          "over 40",info["steady"]["over25"],"state",before["wake"],after["wake"],
          "battery",after["battery"],flush=True)
    return info

def main():
    p=argparse.ArgumentParser()
    p.add_argument("models",nargs="+",choices=["zip_256","zip_320","zip_384","zip_448","zip_512"])
    p.add_argument("--clips",nargs="+",choices=CLIPS,default=CLIPS)
    p.add_argument("--tag",default="hd")
    p.add_argument("--guided",action="store_true")
    p.add_argument("--no-smooth",action="store_true")
    p.add_argument("--no-dump",action="store_true")
    p.add_argument("--wake",action="store_true")
    p.add_argument("--repeat",type=int,default=1)
    p.add_argument("--rate",type=float,default=0)
    p.add_argument("--span",type=float,default=.015)
    args=p.parse_args()
    deploy_runtime()
    push(CACHE/"videobench")
    shell(f"chmod 755 {REMOTE}/videobench")
    for key in args.models:
        for clip in args.clips:
            video(key,clip,tag=args.tag,dump=not args.no_dump,repeat=args.repeat,rate=args.rate,
                  span=args.span,smooth=not args.no_smooth,guided=args.guided,wake=args.wake)

if __name__=="__main__":
    main()
