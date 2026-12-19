"""Compare device depth with the original float32 models on the same RGB frames."""
import json
import sys
import cv2 as cv
import numpy as np
import torch
import onnxruntime as ort
from export_models import POC,CACHE
from run_bench import RAW

torch.set_num_threads(4)
def predict(key):
    run=json.loads((RAW/(key+".json")).read_text())
    w,h=run["w"],run["h"]
    family=run["model"].split("_")[0]
    pred=np.memmap(CACHE/(key+".f32"),np.float32,"r",shape=(run["frames"],h,w))
    frames=np.memmap(CACHE/"tum.rgb",np.uint8,"r",shape=(240,360,640,3))
    if family=="zip":
        net=torch.jit.load(CACHE/(run["model"]+".pt")).eval()
    else:
        path=POC/("da3/model.onnx" if family=="da3" else "depth_anything_v2_small.onnx")
        net=ort.InferenceSession(str(path),providers=["CPUExecutionProvider"])
    rows=[]
    for k in (0,13,37,62,79,115,131,162,181,207,225,239):
        if k>=len(pred): continue
        x=cv.resize(frames[k],(w,h),interpolation=cv.INTER_LINEAR).astype("float32")/255
        if family!="zip":
            x=((x-[.485,.456,.406])/[.229,.224,.225]).astype("float32")
        x=x.transpose(2,0,1)[None].copy()
        if family=="zip":
            with torch.inference_mode():
                ref=net(torch.from_numpy(x)).numpy().squeeze()
        else:
            ref=net.run(["predicted_depth"],{"pixel_values":x[None] if family=="da3" else x})[0].squeeze()
        rho=float(np.corrcoef(ref.ravel(),pred[k].ravel())[0,1])
        err=float(np.mean(np.abs(ref-pred[k]))/(np.ptp(ref)+1e-7))
        rows.append(dict(frame=k,correlation=rho,mae_over_range=err))
    print(key,"corr min/median",np.percentile([v["correlation"] for v in rows],[0,50]),
          "MAE/range",np.mean([v["mae_over_range"] for v in rows]),flush=True)
    return rows

if __name__=="__main__":
    keys=sys.argv[1:] or sorted(p.stem for p in RAW.glob("*_tum.json"))
    results={key:predict(key) for key in keys}
    (RAW/"conversion.json").write_text(json.dumps(results,indent=2,allow_nan=False))
