"""Record and validate actual PICO-rendered stereo frames in an ordinary MP4."""
import json
import sys
import numpy as np
import imageio_ffmpeg
from run_bench import CACHE, RAW, REMOTE, adb, shell, push, state, deploy_runtime, device_model, dims
from run_video import CLIPS

def verify(path,model):
    # Check all frames, then compare the last frame in each clip to *both*
    # uncompressed eyes saved by the independent timed run.
    reader=imageio_ffmpeg.read_frames(str(path),pix_fmt="rgb24")
    info=next(reader)
    assert info["size"]==(3840,1080) and info["fps"]==25 and abs(info["duration"]-12)<.08,info
    result=[]
    n=0
    for n,buf in enumerate(reader,1):
        if n%100: continue
        clip=CLIPS[n//100-1]
        pred=np.frombuffer(buf,np.uint8).reshape(1080,3840,3)
        ref=np.memmap(CACHE/f"{model}_{clip}_hd.rgba",np.uint8,"r",shape=(1080,3840,4))[:,:,:3]
        # Grayscale differences on every other row. Ignore small color conversion
        # offsets from the AVC 4:2:0 round trip. A flipped or duplicated eye fails.
        a=pred[::2].mean(axis=2)
        b=ref[::2].mean(axis=2)
        err=np.abs(a-b)
        swap=np.abs(a-np.roll(b,1920,axis=1))
        result.append(dict(clip=clip,mae=float(err.mean()),swapped_mae=float(swap.mean()),
                           flipped_mae=float(np.abs(a-b[::-1]).mean())))
        assert err.mean()<swap.mean() and err.mean()<np.abs(a-b[::-1]).mean() and err.mean()<8,result
    assert n==300,n
    return dict(frames=n,width=3840,height=1080,fps=25,duration=info["duration"],
                bytes=path.stat().st_size,per_clip=result)

def main(model):
    deploy_runtime()
    assert model in ("zip_320","zip_384","zip_448")
    w,h=dims(model)
    device_model(model,"vk")
    push(CACHE/"record")
    for clip in CLIPS: push(CACHE/(clip+".mp4"))
    shell(f"chmod 755 {REMOTE}/record")
    if state()["battery"]<12: raise RuntimeError("battery low")
    args=" ".join(c+".mp4" for c in CLIPS)
    r=shell(f"cd {REMOTE} && LD_LIBRARY_PATH=. ./record {model} {w} {h} {args}",check=False)
    print(r.stdout,flush=True)
    if r.returncode: raise RuntimeError(r.stderr[-2500:])
    path=RAW/f"PiliVR-{w}x{h}-Full-SBS-LR.mp4"
    adb("pull",REMOTE+"/sample.mp4",str(path))
    result=verify(path,model)
    result["runtime"]=[s for s in r.stderr.splitlines() if not s.startswith("format=")]
    print(result,flush=True)
    path.with_suffix(".json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    for model in sys.argv[1:] or ["zip_320"]:
        main(model)
