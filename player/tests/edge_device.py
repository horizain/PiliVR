"""Matched PICO 4 Ultra ncnn runs in an isolated, temporary directory. No activity changes."""
import io,json,re,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model_assets import BENCH,ROOTS,SIZES,WEIGHTS,bundle
from install import adb,ROOT
from build import NCNN
OUT=ROOT/"build/v060/depth"
SAVED=ROOT/"checks/v060/depth"

def run():
    assert adb("shell","getprop","ro.product.model")=="A9210"
    OUT.mkdir(exist_ok=True,parents=True)
    SAVED.mkdir(exist_ok=True,parents=True)
    for name in WEIGHTS:bundle(name)
    temp=adb("shell","mktemp -d /data/local/tmp/pilivr-edge-XXXXXXXX")
    if not re.fullmatch(r'/data/local/tmp/pilivr-edge-[A-Za-z0-9]+',temp):raise RuntimeError("Invalid temporary directory")
    files=set()
    def put(p,name=None):
        path=temp+"/"+(name or p.name)
        files.add(path)
        adb("push",p,path)
    stats=[]
    try:
        put(NCNN/"lib/libncnn.so")
        put(BENCH/".tools/ort/jni/arm64-v8a/libonnxruntime.so")
        put(BENCH/".cache/depthbench")
        put(BENCH/".cache/tum.rgb")
        adb("shell","chmod","755",temp+"/depthbench")
        files.add(temp+"/output.f32")
        for width,height in SIZES.items():
            names=["stock","edge01"] if width!=384 else ["edge01","stock"]
            for name in names:
                safety=adb("shell","dumpsys thermalservice | grep 'Thermal Status:' || true")
                if re.search(r'Thermal Status: [3456]',safety):raise RuntimeError("Thermal throttling")
                key=f"{name}-{width}"
                for ext in ("bin","param"):
                    put(ROOTS[name]/f"zip_{width}.ncnn.{ext}","zip.ncnn."+ext)
                log=adb("shell",f"cd {temp} && LD_LIBRARY_PATH=. ./depthbench vk zip {width} {height} 2 tum.rgb 640 360 12 240 output.f32 0")
                start=log.index('i,frame,start_ms')
                csv=log[start:]+"\n"
                data=np.genfromtxt(io.StringIO(csv),delimiter=",",names=True)
                data=data[data['i']>=0]
                assert len(data)==240 and np.isfinite(data['max']).all() and (data['min']<data['max']).all()
                (SAVED/(key+".csv")).write_text(csv,encoding="ascii")
                latency=data['finish_ms']-data['start_ms']
                stats.append(dict(key=key,width=width,height=height,sha256=WEIGHTS[name],samples=len(data),
                    infer_percentiles=np.percentile(data['infer_ms'],[50,95,99]).round(3).tolist(),
                    ready_percentiles=np.percentile(latency,[50,95,99]).round(3).tolist(),
                    over_33ms=int((latency>1000/30).sum()),over_40ms=int((latency>40).sum())))
                fn=OUT/(key+".f32")
                adb("pull",temp+"/output.f32",fn)
                assert fn.stat().st_size==240*height*width*4
                print(stats[-1],flush=True)
                (SAVED/"latency.json").write_text(json.dumps(stats,indent=2)+"\n")
    finally:
        if files:adb("shell","rm","-f",*sorted(files))
        adb("shell","rmdir",temp)
if __name__=="__main__":run()
