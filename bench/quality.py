"""Offline accuracy and temporal diagnostics. Not part of the headset timer."""
import json
import cv2 as cv
import numpy as np
from scipy.stats import spearmanr
from run_bench import RAW, CACHE

cv.setNumThreads(4)
SIZE = (320,180)

def normalized(d):
    lo,hi = np.percentile(d, [1,99]).astype(np.float32)
    return np.clip((d-lo)/max(hi-lo,1e-7),0,1)

def order_metric(gt, pr, seed):
    # Uniform random locations, same pairs for every model in this frame.
    valid = (gt>0)&np.isfinite(gt)
    g,p = gt[valid],pr[valid]
    i,j=np.random.default_rng(seed).integers(len(g),size=(2,6000))
    good=np.maximum(g[i],g[j])>1.1*np.minimum(g[i],g[j])
    delta=(g[i]-g[j])*(p[i]-p[j])
    return float(np.mean((delta[good]>0) + .5*(delta[good]==0)))

def warp(im,xy,nearest=False):
    return cv.remap(im,xy,None,cv.INTER_NEAREST if nearest else cv.INTER_LINEAR,
                    borderMode=cv.BORDER_CONSTANT,borderValue=0)

def references():
    meta=json.loads((CACHE/"frames.json").read_text())
    gt=np.load(CACHE/"tum_gt.npy",mmap_mode="r")
    rgb=np.memmap(CACHE/"tum.rgb",dtype="uint8",mode="r",shape=(len(meta),360,640,3))
    gray=np.stack([cv.cvtColor(cv.resize(im,SIZE,interpolation=cv.INTER_AREA),cv.COLOR_RGB2GRAY)
                   for im in rgb])
    z=np.stack([cv.resize(g,SIZE,interpolation=cv.INTER_NEAREST) for g in gt]).astype("float32")/5000
    z[(z<.4)|(z>6)]=0
    disp=np.divide(1.,z,where=z>0,out=np.zeros_like(z))
    return meta,gray,z,disp

def motion(meta,gray,z):
    cache=CACHE/"flow_refs.npz"
    if cache.exists() and cache.stat().st_mtime_ns>=max(
        (CACHE/name).stat().st_mtime_ns for name in ("tum.rgb","tum_gt.npy","frames.json")):
        with np.load(cache) as f:
            return f["maps"], f["valid"]
    xy=np.stack(np.meshgrid(np.arange(SIZE[0]),np.arange(SIZE[1])),axis=-1).astype("float32")
    maps=np.zeros((*gray.shape,2),np.float32)
    valid=np.zeros_like(gray,bool)
    def flow(a,b):
        return cv.calcOpticalFlowFarneback(a,b,None,.5,4,17,4,5,1.2,0)
    for k in range(1,len(meta)):
        if meta[k]["index"]==0 or not (meta[k]["use_gt"] and meta[k-1]["use_gt"]):
            continue
        back=flow(gray[k],gray[k-1])
        uv=xy+back
        maps[k]=uv
        fb=back+warp(flow(gray[k-1],gray[k]),uv)
        last_z=warp(z[k-1],uv,True)
        valid[k]=((np.sum(fb**2,axis=2)<1.) & (z[k]>0) & (last_z>0) &
                  (np.abs(last_z-z[k])<.025*z[k]) &
                  (cv.absdiff(warp(gray[k-1],uv),gray[k])<15))
    np.savez(cache,maps=maps,valid=valid)
    return maps,valid

def read_depth(run, directory=CACHE):
    pr = np.memmap(directory/(run["key"]+".f32"),dtype="<f4",mode="r",
                   shape=(run["frames"],run["h"],run["w"]))
    if run["model"].startswith("da3"):
        pr = 1 / np.maximum(pr, 1e-6)
    return pr

def summarize(rows):
    return {k:round(float(np.mean([r[k] for r in rows if k in r])),6)
            for k in ["rho","order","flicker","p95_delta","tracked_fraction"] if any(k in r for r in rows)}

def evaluate(run,refs,flow):
    meta,gray,z,disp=refs
    maps,valid=flow
    pred=read_depth(run)
    assert len(pred)==len(meta) and np.isfinite(pred).all()
    rows=[]
    for k, frame in enumerate(meta):
        p=cv.resize(pred[k],SIZE,interpolation=cv.INTER_LINEAR)
        d=normalized(p)
        row={"frame":k,"scene":frame["scene"]}
        if frame["use_gt"]:
            mask=(disp[k]>0)
            row["rho"]=float(spearmanr(p[mask][::5],disp[k][mask][::5]).statistic)
            row["order"]=order_metric(disp[k],p,k)
        if k>0 and valid[k].sum()>500:
            delta=np.abs(d-warp(last,maps[k]))[valid[k]]
            row.update(flicker=float(delta.mean()),p95_delta=float(np.percentile(delta,95)),
                       tracked_fraction=float(valid[k].mean()))
        last=d
        rows.append(row)
    scenes=sorted(set(r["scene"] for r in rows))
    result=dict(key=run["key"],n_groundtruth=sum("rho" in r for r in rows),
                n_temporal=sum("flicker" in r for r in rows),mean=summarize(rows),
                scenes={s:summarize([r for r in rows if r["scene"]==s]) for s in scenes})
    print(result["key"],result["mean"],flush=True)
    return result

def main():
    refs=references()
    flow=motion(*refs[:3])
    results=[]
    for file in sorted(RAW.glob("*_tum.json")):
        run=json.loads(file.read_text())
        if run["dump"] and run["frames"]==len(refs[0]):
            results.append(evaluate(run,refs,flow))
    (RAW/"quality.json").write_text(json.dumps(results,indent=2,allow_nan=False))

if __name__ == "__main__":
    main()
