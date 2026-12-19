"""High-resolution edge test. Uses the supplied perfect-rectification disparity maps."""
import json
import sys
import cv2 as cv
import numpy as np
from scipy.stats import spearmanr
from run_bench import CACHE,RAW,REMOTE,deploy,push,shell,adb,device_model,dims,state
from quality import normalized

SCENES=["Adirondack","Bicycle1","Motorcycle","Pipes","Playroom","Playtable"]
MODELS=["zip_320","zip_384","zip_448","zip_512","da2_322","da3_322"]
W,H=1920,1080
SPAN=.015

def crop(img):
    h,w=img.shape[:2]
    y,x=(h-H)//2,(w-W)//2
    assert x>=0 and y>=0
    return img[y:y+H,x:x+W].copy()

def frame(scene):
    return crop(cv.imread(str(CACHE/f"{scene}-im0.png")))[:,:,::-1].copy()

def disparity(scene):
    with (CACHE/f"{scene}-disp0.pfm").open("rb") as f:
        assert f.readline().strip()==b"Pf"
        w,h=map(int,f.readline().split())
        assert float(f.readline())<0
        return crop(np.fromfile(f,"<f4").reshape(h,w)[::-1])

def collect():
    deploy()
    with (CACHE/"middle.rgb").open("wb") as f:
        for scene in SCENES: frame(scene).tofile(f)
    push(CACHE/"middle.rgb")
    for key in MODELS:
        w,h=dims(key)
        device_model(key,"vk")
        print(key,state()["battery"],flush=True)
        shell(f"cd {REMOTE} && LD_LIBRARY_PATH=. ./depthbench vk {key} {w} {h} 2 middle.rgb 1920 1080 1 6 midd.f32 0")
        adb("pull",REMOTE+"/midd.f32",str(CACHE/(key+"_midd.f32")))

def depth(model,i):
    w,h=dims(model)
    raw=np.memmap(CACHE/(model+"_midd.f32"),np.float32,"r",shape=(len(SCENES),h,w))[i]
    return normalized(1/np.maximum(raw,1e-6) if model.startswith("da3") else raw)

def joint(depth,lum):
    # Same 2 x 2 joint bilateral interpolation policy as stereo.h
    h,w=depth.shape
    sml=cv.resize(lum,(w,h))
    x=(np.arange(W,dtype="float32")+.5)*(w/W)-.5
    y=(np.arange(H,dtype="float32")+.5)*(h/H)-.5
    bx=np.floor(x).astype("int32")
    by=np.floor(y).astype("int32")
    fx=(x-bx).astype("float32")
    fy=(y-by).astype("float32")
    value=np.zeros_like(lum)
    total=np.zeros_like(lum)
    for j,wy in enumerate([1-fy,fy]):
        for i,wx in enumerate([1-fx,fx]):
            idx=np.ix_(np.clip(by+j,0,h-1),np.clip(bx+i,0,w-1))
            weight=np.outer(wy,wx)/(1+(12*(sml[idx]-lum))**2)
            value+=depth[idx]*weight
            total+=weight
    return value/np.maximum(total,1e-6)

def summarize():
    rows=[]
    for i,scene in enumerate(SCENES):
        gt=disparity(scene)
        img=frame(scene)
        ok=np.isfinite(gt)
        lo,hi=np.percentile(gt[ok],[1,99]).astype("float32")
        gt=np.clip((gt-lo)/(hi-lo),0,1)
        # There must be valid observations on both sides of a depth jump.
        # Ignore holes for local extrema. Edge band radius 4 source pixels.
        kern=np.ones((9,9),"uint8")
        spread=cv.dilate(np.where(ok,gt,-1.),kern)-cv.erode(np.where(ok,gt,2.),kern)
        edge=ok & (spread>=.15)
        interior=ok & (spread<.03)
        lum=(img[:,:,0]*.2126+img[:,:,1]*.7152+img[:,:,2]*.0722).astype("float32")*(219/(255*255))+16/255
        for model in MODELS:
            d=depth(model,i)
            # Isolate spatial sampling loss: box-filter only valid GT samples.
            # This is a resolution control, not an attainable model accuracy.
            size=(d.shape[1],d.shape[0])
            support=cv.resize(ok.astype("float32"),size,interpolation=cv.INTER_AREA)
            small_gt=cv.resize(np.where(ok,gt,0),size,interpolation=cv.INTER_AREA)
            control=cv.resize(small_gt,(W,H))/np.maximum(cv.resize(support,(W,H)),1e-7)
            for up,pred in [("linear",cv.resize(d,(W,H))),("joint",joint(d,lum)),("gt_down_up",control)]:
                # Compare single-eye *sampling offsets*, not actual binocular
                # reconstruction error. Both maps are independently range-normalized.
                error=np.abs(gt-pred)*(.5*W*SPAN)
                row=dict(scene=scene,model=model,up=up,valid=int(ok.sum()),edge_count=int(edge.sum()),
                         rho=float(spearmanr(gt[ok][::53],pred[ok][::53]).statistic),
                         mae=float(error[ok].mean()),flat_mae=float(error[interior].mean()),
                         edge_mae=float(error[edge].mean()),edge_p95=float(np.percentile(error[edge],95)))
                rows.append(row)
    results=[]
    for m in MODELS:
        for up in ("linear","joint","gt_down_up"):
            subset=[r for r in rows if r["model"]==m and r["up"]==up]
            mean={k:round(float(np.mean([r[k] for r in subset])),5)
                  for k in ("rho","mae","flat_mae","edge_mae","edge_p95")}
            print(m,up,mean,flush=True)
            results.append(dict(model=m,up=up,**mean))
    (RAW/"hd_quality.json").write_text(json.dumps(dict(span=SPAN,means=results,scenes=rows),
                                               indent=2,allow_nan=False))

if __name__=="__main__":
    if "--collect" in sys.argv: collect()
    summarize()
