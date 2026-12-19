"""Aggregate the measured samples, preserve the real headset's output frames."""
import json
import subprocess
import cv2 as cv
import numpy as np
import imageio_ffmpeg
from run_bench import CACHE, RAW, dims
from run_video import CLIPS,describe

def load(name):
    return json.loads((RAW/name).read_text())

def frame99(clip):
    data=subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-nostdin",
             "-i",str(CACHE/(clip+".mp4")),"-vf","select=eq(n\\,99)","-frames:v","1",
             "-pix_fmt","rgb24","-f","rawvideo","pipe:1"])
    return np.frombuffer(data,np.uint8).reshape(1080,1920,3)

def pixels(name):
    return np.memmap(CACHE/(name+".rgba"),np.uint8,"r",shape=(1080,3840,4))[:,:,:3]

def write_image(name,rgb):
    path=RAW/"frames"/(name+".png")
    path.parent.mkdir(exist_ok=True)
    data=rgb if rgb.ndim==2 else cv.cvtColor(rgb,cv.COLOR_RGB2BGR)
    assert cv.imwrite(str(path),data,[cv.IMWRITE_PNG_COMPRESSION,3])
    np.testing.assert_array_equal(cv.imread(str(path),cv.IMREAD_UNCHANGED),data)

def main():
    out={"depth":{},"hd":{},"sustained":load("sustain.json")}
    for q in load("quality.json"):
        record=load(q["key"]+".json")
        out["depth"][record["model"]]=dict(ms=record["ready_ms"],hz=record["achieved_hz"],
            wake=[record["before"]["wake"],record["after"]["wake"]],**q["mean"])
    for clip in CLIPS:
        rgb=frame99(clip)
        write_image(clip+"-source",rgb)
    for width in (320,384,448):
        key=f"zip_{width}"
        w,h=dims(key)
        times=[]
        clips={}
        for clip in CLIPS:
            name=f"{key}_{clip}_hd"
            meta=load(name+".json")
            assert meta["before"]["wake"]==meta["after"]["wake"]=="Awake"
            assert meta["w"]==w and meta["h"]==h and meta["span"]==.015
            t=np.genfromtxt(RAW/(name+".csv"),delimiter=",",names=True)
            assert len(t)==100 and np.array_equal(t["pts_us"],np.arange(100)*40000)
            times.append(t[10:])
            frame=pixels(name)
            left,right=frame[:,:1920],frame[:,1920:]
            assert np.abs(left.astype("int16")-right).mean()>1
            write_image(f"{clip}-{w}-left",left)
            write_image(f"{clip}-{w}-right",right)
            d=np.memmap(CACHE/(name+".f32"),np.float32,"r",shape=(100,h,w))
            assert np.isfinite(d).all() and d.min()>=0 and d.max()<=1
            write_image(f"{clip}-{w}-depth",np.rint(d[-1]*255).astype("uint8"))
            clips[clip]=dict(ms=meta["steady"]["ms"],over30=meta["steady"]["over30"])
        hd=describe(np.concatenate(times))
        hd["clips"]=clips
        hd["spatial"]={r["up"]:r for r in load("hd_quality.json")["means"] if r["model"]==key}
        out["hd"][key]=hd
        print(key,hd["ms"],hd["over30"],hd["over25"],flush=True)
    flat=pixels("zip_320_pedestrian_area_flat")
    assert np.array_equal(flat[:,:1920],flat[:,1920:])
    out["flat_max_rgb_error"]=0
    (RAW/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    (RAW/"data.js").write_text("window.PILI_MEASUREMENTS="+json.dumps(out["hd"],allow_nan=False)+";\n")

if __name__=="__main__":
    main()
