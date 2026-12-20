"""Offline Full SBS comparison. Run tests/stereo.cmd build/stereo-preview first (directory must exist)."""
from pathlib import Path
import subprocess
import cv2 as cv
import numpy as np
import imageio_ffmpeg

root=Path(__file__).resolve().parents[1]
cache=root.parent/'bench'/'.cache'
out=root/'build'/'stereo-preview'
video=out/'PiliVR-AB-Full-SBS-LR.mp4'
ff=imageio_ffmpeg.get_ffmpeg_exe()
w,h=1920,1080
y,x=np.indices((h,w),dtype=np.float32)
t=np.minimum(1,np.minimum(x+.5,w-.5-x)/(.024*w))
fade=t*t*(3-2*t)
cv.setNumThreads(4)
with subprocess.Popen([ff,'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','3840x1080',
        '-r','25','-i','pipe:0','-c:v','libx264','-threads','6','-preset','veryfast','-crf','15',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE) as enc:
    for clip in ['pedestrian_area','sunflower','rush_hour']:
        maps=np.memmap(out/(clip+'.bin'),np.float32,'r',shape=(100,2,224,384))
        for mode,label in enumerate(['A   ORIGINAL','B   UPDATED']):
            cap=cv.VideoCapture(str(cache/(clip+'.mp4')))
            assert round(cap.get(cv.CAP_PROP_FPS),3)==25
            for frame in range(100):
                ok,img=cap.read()
                assert ok and img.shape==(h,w,3)
                depth=maps[frame,mode].astype(np.float16).astype(np.float32)
                shift=(cv.resize(depth,(w,h))-.5)*(.01*w)
                if mode==0:shift*=fade
                eyes=[]
                for sign in (-1,1):
                    eye=cv.remap(img,x+sign*shift,y,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
                    cv.rectangle(eye,(50,42),(304,91),(24,24,24),-1)
                    cv.putText(eye,label,(65,77),cv.FONT_HERSHEY_SIMPLEX,.9,(245,245,245),2,cv.LINE_AA)
                    eyes.append(eye)
                enc.stdin.write(np.hstack(eyes).tobytes())
            cap.release()
            print(clip,label,flush=True)
    enc.stdin.close()
    assert enc.wait()==0
cap=cv.VideoCapture(str(video))
assert cap.get(cv.CAP_PROP_FRAME_COUNT)==600 and cap.get(cv.CAP_PROP_FPS)==25
for i in range(600):
    ok,im=cap.read()
    assert ok and im.shape==(1080,3840,3)
    if i%100==50:
        assert cv.absdiff(im[:,:w],im[:,w:]).mean()>1
cap.release()
print('PASS 600 frames, 25 fps, 3840x1080 LR')
