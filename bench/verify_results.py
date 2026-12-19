"""Offline checks for a complete published benchmark. Does not require a connected device."""
import json
from pathlib import Path
import numpy as np
import imageio_ffmpeg
from PIL import Image
from run_bench import RAW,dims
from run_video import CLIPS,describe

def load(file):
    return json.loads((RAW/file).read_text())

def times(file,n):
    data=np.genfromtxt(RAW/file,delimiter=",",names=True)
    assert len(data)==n and np.array_equal(data["i"],np.arange(n))
    stages=sum(data[k] for k in ("prep_ms","infer_ms","post_ms","draw_ms","decode_ms"))
    np.testing.assert_allclose(stages,data["finish_ms"]-data["start_ms"],atol=.0004)
    assert np.all(np.diff(data["pts_us"])==40000)
    return data

def check():
    summary=load("summary.json")
    assert len(summary["depth"])>=7
    for key in summary["depth"]:
        info=load(key+"_vk_t2_tum.json")
        data=np.genfromtxt(RAW/(info["key"]+".csv"),delimiter=",",names=True)
        data=data[data["i"]>=0]
        assert len(data)==240 and np.all(data["max"]>data["min"])
        assert np.array_equal(data["frame"],np.arange(240))
        assert np.allclose(np.percentile(data["finish_ms"]-data["start_ms"],[50,95,99]),
                           summary["depth"][key]["ms"],atol=.00051)
    for width in (320,384,448):
        model="zip_"+str(width)
        runs=[]
        for clip in CLIPS:
            key=f"{model}_{clip}_hd"
            t=times(key+".csv",100)[10:]
            runs.append(t)
            assert describe(t)==load(key+".json")["steady"]
            for view in ("left","right","depth","source"):
                n="source" if view=="source" else f"{width}-{view}"
                with Image.open(RAW/"frames"/f"{clip}-{n}.png") as im:
                    assert im.size==(dims(model) if view=="depth" else (1920,1080))
                    im.verify()
        for k,v in describe(np.concatenate(runs)).items():
            assert summary["hd"][model][k]==v
    t=times("sustain.csv",3000)
    assert describe(t[30:])==summary["sustained"]["steady"]
    late=t["finish_ms"]>(t["i"]+1)*1000/30
    assert int(late[30:].sum())==summary["sustained"]["deadline_misses"]
    print("3000 frames, start-up late frames",late[:30].sum(),"steady late frames",late[30:].sum())
    assert summary["flat_max_rgb_error"]==0
    for w,h in ((320,192),(384,224)):
        path=RAW/f"PiliVR-{w}x{h}-Full-SBS-LR.mp4"
        meta=load(path.with_suffix(".json").name)
        assert meta["bytes"]==path.stat().st_size
        assert all(item["mae"]<min(item["swapped_mae"],item["flipped_mae"]) for item in meta["per_clip"])
        stream=imageio_ffmpeg.read_frames(str(path))
        info=next(stream)
        stream.close()
        assert info["size"]==(3840,1080) and info["fps"]==25
        n,seconds=imageio_ffmpeg.count_frames_and_secs(str(path))
        assert n==300 and abs(seconds-12)<.1
        print(path.name,n,"frames",seconds,"s")
    assert (RAW/"compare.html").is_file() and (RAW/"data.js").is_file()
    print("Verified depth, video, stereo samples, snapshots and timing summaries.")

if __name__=="__main__":
    check()
