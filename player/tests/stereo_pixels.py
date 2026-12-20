"""Check A/B shader coordinates at 1080p after R16F quantization."""
from pathlib import Path
import cv2 as cv
import numpy as np

root=Path(__file__).resolve().parents[1]/'build'/'stereo-preview'
w,h=1920,1080
x=(np.arange(w,dtype=np.float32)+.5)/w
t=np.minimum(1,np.minimum(x,1-x)/.024)
fade=t*t*(3-2*t)
cv.setNumThreads(3)
print("clip,version,rms_dx_pct,over20_pct,peak_dx_pct,peak_dy_pct")
for clip in ['pedestrian_area','sunflower','rush_hour']:
    maps=np.memmap(root/(clip+'.bin'),np.float32,'r',shape=(100,2,224,384))
    for mode in (0,1):
        energy=0
        count=0
        peak=shear=0
        for pair in maps:
            depth=pair[mode].astype(np.float16).astype(np.float32)
            shift=(cv.resize(depth,(w,h))-.5)*(.01*w)
            if mode==0:shift*=fade
            dx=np.abs(np.diff(shift,axis=1))
            peak=max(peak,dx.max())
            shear=max(shear,np.abs(np.diff(shift,axis=0)).max())
            energy+=float(np.sum(dx*dx,dtype=np.float64))
            count+=np.count_nonzero(dx>.2)
            if mode:
                assert np.all(shift[:,[0,-1]]==0)
                assert dx.max()<.2 and shear<.32
        n=100*h*(w-1)
        print(f"{clip},{'AB'[mode]},{100*np.sqrt(energy/n):.3f},{count*100/n:.3f},{100*peak:.3f},{100*shear:.3f}",flush=True)
