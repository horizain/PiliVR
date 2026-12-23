"""Diagnostic arm: register the forward-rendered colour edge to the 518 disparity.

Limit corrections to equal and opposite displacements. This leaves the pair
midpoint alone and never accumulates RGB from earlier rendered views.
"""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_history import W, H, clips, project, sbs
from da2_p3_eval import frames

X,Y = np.meshgrid(np.arange(W,dtype='f'),np.arange(H,dtype='f'))


def limit(dx):
    # Overlapping correction bands at a crossing can have opposite signs.
    # Only constrain affected rows. Envelopes meet after <=38 steps for
    # shifts within +/-9 px. Do not extend corrections into untouched pixels.
    hot = np.flatnonzero(np.max(np.abs(np.diff(dx,axis=1)),axis=1)>.48)
    if len(hot):
        v = dx[hot]
        hi,lo = v.copy(),v.copy()
        kernel = np.ones((1,3),'u1')
        for _ in range(38):
            hi = np.maximum(hi,cv.dilate(hi,kernel)-.48)
            lo = np.minimum(lo,cv.erode(lo,kernel)+.48)
        dx[hot] = np.where(v>=0,np.maximum(0,lo),np.minimum(0,hi))
        # In a sign-changing interval, both sides may need adjustment.
        steep = hot[np.max(np.abs(np.diff(dx[hot],axis=1)),axis=1)>.48]
        if len(steep):
            dx[steep] *= .48/np.max(np.abs(np.diff(dx[steep],axis=1)),axis=1)[:,None]
    return dx


def offsets(rgb, image, code, e):
    x,y = e["x"],e["y"]
    if not len(x):
        return np.empty(0),np.empty(0),np.empty(0)
    current = cv.blur(rgb,(3,5))
    eyes = cv.blur(image,(3,5))
    trial = np.arange(-14,15)
    taps = np.arange(-6,7,2)
    template = current[y[:,None],x[:,None]+taps].astype('f')
    centers,delta = [],[]
    for eye in (0,1):
        mid = project(code,x,y,eye)
        q = np.rint(mid).astype(int)
        err = np.zeros((len(mid),len(trial)),'f')
        for j,tap in enumerate(taps):
            window = eyes[y[:,None],q[:,None]+eye*W+trial+tap]
            err += np.abs(window-template[:,j,None]).mean(2)/len(taps)
        # A small prior discourages jumps to repetitive texture. Subpixel
        # interpolation and the centre-coordinate correction avoid rounding drift.
        err += .012*trial**2
        idx = np.clip(err.argmin(1),1,len(trial)-2)
        k = np.arange(len(idx))
        a,b,c = err[k,idx-1],err[k,idx],err[k,idx+1]
        shift = trial[idx]+np.clip(.5*(a-c)/np.maximum(a+c-2*b,.001),-.5,.5)
        centers.append(mid)
        delta.append(q+shift-mid)
    return centers[0],centers[1],np.clip((delta[0]-delta[1])*.5,-9,9)


def anchor(rgb, image, code, e):
    left,right,delta = offsets(rgb,image,code,e)
    out = image.copy()
    if not len(delta):
        return out,dict(adjusted=0,peak=0.,step=1.)
    peak,step = 0.,1.
    for eye,center in enumerate((left,right)):
        # Combine adjacent rows before constructing a continuous inverse
        # map. Horizontal tent support is 32px on either side of the edge.
        q = np.rint(center).astype(int)
        y = e['y']
        impulse = np.zeros((H,W,2),'f')
        impulse[y,q,0] = delta
        impulse[y,q,1] = 1
        band = cv.GaussianBlur(impulse,(11,13),2, sigmaY=2.5)
        envelope = cv.boxFilter(band,-1,(31,1),normalize=False)
        envelope = cv.boxFilter(envelope,-1,(31,1),normalize=False)
        dx = envelope[:,:,0]/np.maximum(envelope[:,:,1],23.)
        dx = limit(dx*(1-2*eye))
        # Reject a discontinuous control field instead of hiding a fold.
        slope = np.diff(dx,axis=1)
        if not np.isfinite(dx).all() or np.max(np.abs(slope))>.5:
            raise ValueError("Unsafe registration slope")
        peak = max(peak,float(np.abs(dx).max()))
        step = min(step,float(1+slope.min()))
        sl = slice(eye*W,(eye+1)*W)
        out[:,sl] = cv.remap(image[:,sl],X+dx,Y,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    return out,dict(adjusted=int(np.any(out!=image,axis=-1).sum()),peak=peak,step=step)


def run(root, work, key):
    folder = work/'anchor'/key
    folder.mkdir(exist_ok=False,parents=True)
    info = []
    for i,r,now,code,e,views,_,_,_ in frames(root,work,key):
        out,stats = anchor(now.rgb,views[-1],code,e)
        np.save(folder/f'{i:03}.npy',out)
        info.append(dict(frame=r['index'],source=sbs.sha(views[-1]),rgb=sbs.sha(out),**stats))
    (folder/'manifest.json').write_text(json.dumps(dict(script=sbs.sha(Path(__file__).read_bytes()),
                                                      frames=info),indent=2)+'\n')
    print(key,min(a["step"] for a in info),max(a["peak"] for a in info),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","work"):
        p.add_argument(arg,type=Path)
    p.add_argument("clips",nargs="*")
    args = p.parse_args()
    cv.setNumThreads(2)
    for clip in args.clips or clips():
        run(args.root,args.work,clip)
