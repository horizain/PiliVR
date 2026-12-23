"""Causal, offline-only disocclusion probe on frozen 518 stereo captures.

A new layer can have no source in today's RGB. Keep its provenance separate
from the original inverse map. Never assign an invented disparity to a blend.
"""
import argparse
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_contour_eval import TRACKS, load, sbs
from da2_layers import metadata

W, H = 1920, 1080
AGES = 4
NAMES = ("518", "extend", "history")
SCRIPT = Path(__file__)


def clips():
    # These two ranges are disjoint from all three P0/P1 clips. No manual
    # landmarks are used in rendering or assigned to the additional footage.
    return {**json.loads(TRACKS.read_text()),
            "pass":dict(start=16,count=22,tracks=[]),
            "cross":dict(start=64,count=36,tracks=[])}


@dataclass
class Source:
    rgb: np.ndarray
    gray: np.ndarray
    depth: np.ndarray

    @classmethod
    def make(cls, rgb, pre):
        if (rgb.shape != (H,W,3) or rgb.dtype != np.uint8 or pre.shape != (294,518)
                or not np.isfinite(pre).all()):
            raise ValueError("Expected finite E4 518 pre-limit surface and 1080p RGB")
        return cls(rgb, cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), cv.resize(pre,(W,H)))


def ramp(t):
    t = np.clip(t,0,1)
    return t*t*(3-2*t)


def remap(image, x, y, mode=cv.INTER_LINEAR):
    x,y = np.broadcast_arrays(x,y)
    if not x.size:
        return np.empty(x.shape+image.shape[2:],image.dtype)
    return cv.remap(image,x.astype('f'),y.astype('f'),mode,borderMode=cv.BORDER_REPLICATE)


def project(code, x, y, eye):
    """Project a source coordinate into one original 518 eye, in eye pixels."""
    lo,hi = x.astype('f')-96, x.astype('f')+96
    for _ in range(15):
        mid = (lo+hi)*.5
        col = np.clip(mid.astype(int),0,W-2)
        u = col+eye*W
        c = code[y,u]+(mid-col)*(code[y,u+1].astype('f')-code[y,u])
        lower = mid+(c/65535-.5)*192 < x
        lo,hi = np.where(lower,mid,lo),np.where(lower,hi,mid)
    return (lo+hi)*.5


def edges(now, code):
    # Pick isolated depth steps. Use RGB only to locate a nearby colour edge.
    d = now.depth
    diff = d[:,24:]-d[:,:-24]
    mag = np.abs(diff)
    peaks = cv.dilate(mag,np.ones((1,55),'u1'))
    y,x = np.where((mag>.10)&(mag==peaks)&(mag>np.roll(mag,1,axis=1)))
    x += 12
    ok = (x>124)&(x<W-124)&(y>12)&(y<H-13)
    x,y = x[ok],y[ok]
    s = np.sign(d[y,x+12]-d[y,x-12]).astype(int)
    # A sharp step produces an entire flat maximum in the 24px difference.
    # Recenter on the actual half-height crossing before looking at RGB.
    middle = .5*(d[y,x-12]+d[y,x+12])
    z = d[y[:,None],x[:,None]+np.arange(-12,13)]
    x += ((z-middle[:,None])*s[:,None]>=0).argmax(axis=1)-12
    u = np.arange(-8,9)
    window = x[:,None]+u
    blurred = cv.blur(now.rgb,(3,5))
    energy = np.linalg.norm(blurred[y[:,None],window+4].astype('f')-
                            blurred[y[:,None],window-4],axis=-1)
    narrow = np.linalg.norm(blurred[y[:,None],window+2].astype('f')-
                            blurred[y[:,None],window-2],axis=-1)
    idx = ((energy+narrow)*np.exp(-.5*(u/5.5)**2)).argmax(1)
    x = x+u[idx]
    near = d[y,x+20*s]
    far = d[y,x-24*s]
    eye = (s<0).astype(int)  # right-hand foreground reveals in the left eye
    front = project(code,x,y,eye)
    sample = x-s*40
    back = s*(project(code,sample,y,eye)-sample)
    gap = (front-x)*s-back
    valid = ((near-far>.105)&(np.abs(d[y,x-40*s]-far)<.06)&
             (energy[np.arange(len(x)),idx]>17)&(gap>2)&(gap<23))
    valid_ids = np.flatnonzero(valid)
    order = valid_ids[np.argsort((eye[valid]*H+y[valid])*W+front[valid])]
    shared = ((np.diff(y[order])==0)&(np.diff(eye[order])==0)&(np.diff(front[order])<43))
    valid[order[:-1][shared]] = False
    valid[order[1:][shared]] = False
    return {k:v[valid] for k,v in dict(x=x,y=y,s=s,eye=eye,front=front,back=back,
                                        near=near,far=far,gap=gap).items()}


def translation(now, old, x, y, s):
    # Track the visible background, never the foreground or the occluded point.
    a = x[:,None]-s[:,None]*np.array([16,29,42])
    b = np.broadcast_to(y[:,None],a.shape)
    p = np.stack([a,b],-1).astype('f').reshape(-1,1,2)
    opts = dict(winSize=(13,13),maxLevel=2)
    q,ok,err = cv.calcOpticalFlowPyrLK(now.gray,old.gray,p,None,**opts)
    r,back,_ = cv.calcOpticalFlowPyrLK(old.gray,now.gray,q,None,**opts)
    good = ((ok*back>0)&(err<9)&(np.linalg.norm(r-p,axis=2)<.8)).reshape(-1,3)
    flow = (q-p).reshape(-1,3,2)
    agree = good & (np.linalg.norm(flow-flow[:,:1],axis=2)<1.6)
    anchor = good[:,0] & (agree.sum(1)>=2)
    move = np.sum(np.where(agree[...,None],flow,0),axis=1)/np.maximum(agree.sum(1),1)[:,None]
    # An untextured static patch may have no trackable corners. Require direct
    # colour agreement over its entire visible shoulder before using identity.
    xx = x[:,None]-s[:,None]*np.arange(7,32,2)
    yy = y[:,None]
    ref = now.rgb[yy,xx].astype('f')
    same = np.abs(ref-old.rgb[yy,xx]).mean((1,2)) < 3.5
    move[~anchor & same] = 0
    dx,dy = move.T
    motion = (anchor|same)&(np.abs(dx)<60)&(np.abs(dy)<36)&(y+dy>2)&(y+dy<H-3)
    diff = np.abs(ref-remap(old.rgb,xx+dx[:,None],yy+dy[:,None])).mean(2)
    return dx,dy,motion & (diff.mean(1)<7) & (diff.max(1)<20)


def match(now, past, e, confirm):
    x,y,s = e['x'],e['y'],e['s']
    age = np.zeros(len(x),'u1')
    vx,vy = np.zeros((2,len(x)),'f')
    for step,old in enumerate(past,1):
        if confirm and step==len(past):
            break
        sel = np.flatnonzero(age==0)
        if not len(sel):
            break
        dx,dy,ok = translation(now,old,x[sel],y[sel],s[sel])
        # The *whole* projected hidden strip must previously have been visible
        # and at background depth. A single matching boundary pixel won't do.
        t = np.linspace(0,1,16)[None,:]*(e['gap'][sel,None]+9)-6
        u = x[sel,None]+s[sel,None]*t+dx[:,None]
        v = y[sel,None]+dy[:,None]
        z = remap(old.depth,u,v)
        far,near = e['far'][sel],e['near'][sel]
        ok &= (z.max(1)<far+.30*(near-far)) & (z.min(1)>far-.085)
        if confirm:
            # An independent earlier observation of the hidden strip must
            # agree, extrapolating the local background motion one more frame.
            other = past[step]
            a,b = u+dx[:,None]/step,v+dy[:,None]/step
            ok &= (a.min(1)>1)&(a.max(1)<W-2)&(b[:,0]>1)&(b[:,0]<H-2)
            z2 = remap(other.depth,a,b)
            ok &= (z2.max(1)<far+.30*(near-far)) & (z2.min(1)>far-.085)
            delta = np.abs(remap(old.rgb,u,v).astype('f')-remap(other.rgb,a,b)).mean(2)
            ok &= (delta.mean(1)<6)&(delta.max(1)<15)
        age[sel[ok]],vx[sel[ok]],vy[sel[ok]] = step,dx[ok],dy[ok]
    # Suppress isolated rows, taper support at the ends of a contour.
    support = np.zeros((H,W),'u1')
    support[y,x] = age>0
    count = cv.boxFilter(support,cv.CV_16U,(15,11),normalize=False)[y,x]
    confidence = ramp((count.astype('f')-5)/6)*(age>0)
    age[confidence==0] = 0
    return dict(age=age,vx=vx,vy=vy,confidence=confidence)


def feather(weight, row, col):
    # Build a continuous opacity envelope *inside* the accepted rows. A single
    # failed correspondence must not leave full-strength stripes beside it.
    dense = np.zeros((H,2*W),'f')
    dense[row,col] = weight
    limit = weight.copy()
    for dy in range(1,6):
        adjacent = np.minimum(dense[row-dy,col],dense[row+dy,col])
        limit = np.minimum(limit,adjacent+dy/6)
    return limit


def compose(base, code, now, past, e, *, smooth=True):
    """Sparse RGB compositing on the reveal eye, keeping the baseline elsewhere."""
    extend,history = base.copy(),base.copy()
    fields = ('id','row','col','weight','past_weight','inside','sx','sy')
    empty = {k:np.empty(0,'i' if k in fields[:3] else 'f') for k in fields}
    j = np.flatnonzero(e['age'])
    if not len(j):
        return extend,history,empty
    def cols(key):
        return e[key][j,None]
    s = cols('s')
    q = np.rint(cols('front')).astype(int)-s*np.arange(0,42)
    y = np.broadcast_to(cols('y'),q.shape)
    col = q+W*cols('eye')
    ref = q+(code[y,col].astype('f')/65535-.5)*192
    plane = q-s*cols('back')
    dist = (cols('x')-ref)*s
    inside = (plane-cols('x'))*s
    # Keep the foreground and its antialiased core. Fade back to the original
    # at the far side. Never allow a correction across the eye boundary.
    weight = cols('confidence')*ramp((dist-.75)/3)*ramp((40-dist)/14)
    need = ramp((inside+5)/3)
    use = (weight>.001)&(q>=64)&(q<W-64)
    row,col = y[use],col[use]
    if len(np.unique(row*2*W+col))!=len(row):
        raise ValueError("Overlapping assignments in the same eye")
    ids = np.broadcast_to(j[:,None],use.shape)[use]
    u,v = plane[use],row.astype('f')
    sx,sy = u+e['vx'][ids],v+e['vy'][ids]
    if not ((sx>=0)&(sx<W-1)&(sy>=0)&(sy<H-1)).all():
        raise ValueError("History projection escaped the image")
    # The control and the candidate share the exact same geometry and mask.
    # The control can only repeat the last safe background texel.
    safe = e['x'][ids]+e['s'][ids]*np.minimum(inside[use],-3.)
    visible = rgb_samples(now.rgb,u,v)
    repeat = rgb_samples(now.rgb,safe,v)
    restored = repeat.copy()
    for step,old in enumerate(past,1):
        take = (e['age'][ids]==step)&(need[use]>0)
        if take.any():
            restored[take] = rgb_samples(old.rgb,sx[take],sy[take])
    alpha = weight[use]
    if smooth:
        alpha = feather(alpha,row,col)
    alpha = alpha[:,None]
    h = need[use,None]
    for out,patch in ((extend,repeat),(history,restored)):
        color = visible*(1-h)+patch*h
        out[row,col] = np.rint((1-alpha)*base[row,col]+alpha*color).clip(0,255).astype('u1')
    values = (ids,row,col,alpha[:,0],(alpha*h)[:,0],inside[use],sx,sy)
    return extend,history,{k:a.astype(empty[k].dtype) for k,a in zip(fields,values)}


def rgb_samples(rgb, x, y):
    # Sparse bilinear texture lookup. Avoid OpenCV's 32767px remap dimension limit.
    a,b = np.floor(x).astype(int),np.floor(y).astype(int)
    u,v = (x-a)[:,None],(y-b)[:,None]
    return ((1-v)*((1-u)*rgb[b,a]+u*rgb[b,a+1])+
            v*((1-u)*rgb[b+1,a]+u*rgb[b+1,a+1]))


class History:
    def __init__(self, *, smooth=True, confirm=True):
        self.smooth = smooth
        self.confirm = confirm
        self.past = deque(maxlen=AGES)
        self.last = None

    def process(self, now, base, code, index, cut=False):
        if cut or index!=self.last:
            self.past.clear()
        e = edges(now,code)
        e.update(match(now,self.past,e,self.confirm))
        result = compose(base,code,now,self.past,e,smooth=self.smooth)
        self.past.appendleft(now)
        self.last = index+1
        return (*result,e)


def render(baseline, out, spec, *, smooth=True, confirm=True):
    m = metadata(baseline,spec)
    out.mkdir(exist_ok=False,parents=True)
    pipeline = History(smooth=smooth,confirm=confirm)
    entries = []
    for i,(rgb,fps) in enumerate(sbs.frames(m["video"],m["start"],len(m["frames"]))):
        row = m["frames"][i]
        if fps!=m["fps"] or sbs.sha(rgb)!=row["source"]:
            raise ValueError("Source differs from the original stereo capture")
        base,code,pre = load(baseline/f"{i:03}.npz",row)
        ctrl,img,trace,e = pipeline.process(Source.make(rgb,pre),base,code,row["index"],row["cut"])
        records = dict(extend=ctrl,history=img,**trace,**{'edge_'+k:v for k,v in e.items()})
        np.savez(out/f"{i:03}.npz", **records)
        entries.append(dict(index=row["index"],hashes={k:sbs.sha(v) for k,v in records.items()}))
        print(out.name,row["index"],len(e['x']),int((e['age']>0).sum()),len(trace['id']),
              int((trace['past_weight']>0).sum()),flush=True)
    info = dict(baseline=sbs.sha((baseline/'replay.json').read_bytes()),frames=entries,smooth=smooth,confirm=confirm,
                script=sbs.sha(SCRIPT.read_bytes()))
    (out/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')


def read(out, i, manifest):
    with np.load(out/f"{i:03}.npz") as f:
        data = {k:f[k] for k in f.files}
    if {k:sbs.sha(v) for k,v in data.items()}!=manifest['frames'][i]['hashes']:
        raise ValueError("Corrupt history cache")
    edge = {k[5:]:v for k,v in data.items() if k.startswith('edge_')}
    return edge,{k:v for k,v in data.items() if not k.startswith('edge_')}


def verify(baseline, out, spec):
    m = metadata(baseline,spec)
    manifest = json.loads((out/'manifest.json').read_text())
    if (manifest['script']!=sbs.sha(SCRIPT.read_bytes()) or
            manifest['baseline']!=sbs.sha((baseline/'replay.json').read_bytes()) or
            [f['index'] for f in manifest['frames']]!=[r['index'] for r in m['frames']]):
        raise ValueError("Changed renderer or reference")
    return m, manifest


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline",type=Path,help="da2_contour captures, <clip>/518")
    p.add_argument("dest",type=Path)
    p.add_argument("clips",nargs="*")
    p.add_argument("--no-feather",action="store_true",help="Diagnostic control for scanline seams")
    p.add_argument("--single",action="store_true",help="No second observation required")
    args = p.parse_args()
    cv.setNumThreads(2)
    for key in args.clips or clips():
        render(args.baseline/key/"518",args.dest/key,clips()[key],
               smooth=not args.no_feather,confirm=not args.single)
