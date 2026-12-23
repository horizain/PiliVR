"""Offline forward projection + background recovery from original frames only."""
import argparse
from collections import deque
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_history import H, W, Source, clips, load, read, remap, sbs, translation, verify
from da2_p3_capture import OFFSETS, REVISION


def stream(root, maps, key):
    """Verify every arm and return up to four past and three future raw frames."""
    spec = clips()[key]
    base = root/'base'/key/'518'
    m,manifest = verify(base,root/'check'/key,spec)
    info = json.loads((maps/'capture.json').read_text())
    with (root/'check-stats'/key/'ahead.csv').open() as f:
        ahead = list(csv.DictReader(f))
    if (info['revision']!=REVISION or info['baseline']!=manifest['baseline']
            or len(info['frames'])!=len(ahead) or len(ahead)!=spec['count']):
        raise ValueError("Unpaired inputs")
    frames = m["frames"]
    inputs = sbs.frames(m["video"],m["start"],len(frames))
    queue,past = deque(),deque(maxlen=4)
    for i,r in enumerate(frames):
        while len(queue)<4 and i+len(queue)<len(frames):
            j = i+len(queue)
            rgb,fps = next(inputs)
            if sbs.sha(rgb)!=frames[j]["source"] or fps!=m["fps"]:
                raise ValueError("Unpaired source")
            orig,code,pre = load(base/f'{j:03}.npz',frames[j])
            queue.append((Source.make(rgb,pre),orig,code))
        now,orig,code = queue.popleft()
        if r["cut"]:
            past.clear()
        future = []
        for j,item in enumerate(queue,1):
            if frames[i+j]['cut']:
                break
            future.append(item[0])
        ref = info['frames'][i]
        p = maps/f"{i:03}.npz"
        e,t = read(root/'check'/key,i,manifest)
        with np.load(root/'lookcache'/key/f"{i:03}.npz") as f:
            look = f['ahead']
        forward = np.load(root/'projection'/key/f'{i:03}.npy')
        if (any(ref[k]!=r[k] for k in ('source','depth','index'))
                or sbs.sha(p.read_bytes())!=ref['maps'] or sbs.sha(forward)!=ref['rgb']
                or sbs.sha(t['history'])!=ref['p2'] or sbs.sha(look)!=ahead[i]['rgb']
                or int(ahead[i]['frame'])!=r['index']):
            raise ValueError("Stale frame or projection audit")
        with np.load(p) as f:
            planes = {k:f[k] for k in f.files}
        yield i,r,now,code,e,planes,(orig,t['history'],look,forward),list(past),future
        past.appendleft(now)


def donors(now, context, e, u, eligible):
    """Require a second observation of every donor and its local background."""
    shape = u.shape
    color = np.zeros(shape+(3,),'u1')
    age = np.zeros(shape,'u1')
    motion = np.zeros(shape+(2,),'f')
    for step,(a,b) in enumerate(zip(context,context[1:]),1):
        rows = np.flatnonzero(np.any(eligible & (age==0),axis=1))
        if not len(rows):
            break
        dx,dy,ok = translation(now,a,e['x'][rows],e['y'][rows],e['s'][rows])
        if not ok.any():
            continue
        rows = rows[ok]
        dx,dy = dx[ok,None],dy[ok,None]
        # The confirmation frame is one frame farther away. Both observations
        # must be visible background under the same local translation.
        a_x,a_y = u[rows]+dx,e['y'][rows,None]+dy
        b_x,b_y = a_x+dx/step,a_y+dy/step
        valid = eligible[rows] & (age[rows]==0)
        z = e['far'][rows,None]
        lim = z+.30*(e['near'][rows,None]-z)
        for src,x,y in ((a,a_x,a_y),(b,b_x,b_y)):
            valid &= (x>1)&(x<W-2)&(y>1)&(y<H-2)
            depth = remap(src.depth,x,y)
            valid &= (depth<lim)&(depth>z-.085)
        c1,c2 = remap(a.rgb,a_x,a_y),remap(b.rgb,b_x,b_y)
        residual = np.abs(c1.astype('f')-c2).mean(2)
        valid &= (residual<15)&(cv.blur(residual,(5,1))<7)
        # No isolated one-texel acquisitions.
        valid &= cv.boxFilter(valid.astype('u1'),-1,(3,1),normalize=False,
                              borderType=cv.BORDER_CONSTANT)>=2
        j,k = np.where(valid)
        age[rows[j],k] = step
        color[rows[j],k] = c1[j,k]
        motion[rows[j],k,0] = dx[j,0]
        motion[rows[j],k,1] = dy[j,0]
    return age,color,motion


def recover(forward, now, e, planes, past, future):
    # Use actual visibility and the unbounded, comfort-compressed 518
    # displacement. The inverse 518 silhouette is not the forward hole edge.
    x,y,s,eye = (e[k][:,None] for k in ('x','y','s','eye'))
    q = x+s*OFFSETS
    col = q+eye*W
    d = OFFSETS-planes['far'][:,None]
    u = x+s*d
    z,w = planes['depth'],planes['weight']
    gap = (planes['near']-planes['far'])[:,None]
    visible_far = z<e['far'][:,None]+.30*(e['near']-e['far'])[:,None]
    eligible = ((w<.75)&((w==0)|visible_far)&(d>=-2)&(d<gap)&(gap>2)&
                (q>=64)&(q<W-64)&(u>1)&(u<W-2))
    a,ca,ma = donors(now,past,e,u,eligible)
    b,cb,mb = donors(now,future,e,u,eligible)
    both = (a>0)&(b>0)
    conflict = both & (np.abs(ca.astype('f')-cb).mean(2)>12)
    use_past = (a>0)&((b==0)|(a<=b))
    source = np.where(use_past,-a.astype('i1'),b.astype('i1'))
    valid = (source!=0)&~conflict
    j,k = np.where(valid)
    row,column = y[j,0],col[j,k]
    # Overlap between two foreground contours is ambiguous. Drop both.
    _,idx,counts = np.unique(row*2*W+column,return_inverse=True,return_counts=True)
    valid[j[counts[idx]>1],k[counts[idx]>1]] = False
    j,k = np.where(valid)
    row,column = y[j,0],col[j,k]
    support = np.zeros((H,2*W),'u1')
    support[row,column] = 1
    count = cv.boxFilter(support,cv.CV_16U,(5,7),normalize=False)[row,column]
    alpha = np.clip((count.astype('f')-5)/22,0,1)*(1-w[j,k])
    # Taper adjacent rows inside verified support. Never dilate a mask onto
    # a foreground texel. The spatially repaired projection is the fallback.
    opacity = np.zeros_like(support,dtype='f')
    opacity[row,column] = alpha
    for off in (1,2,3):
        neighbor = np.minimum(opacity[row-off,column],opacity[row+off,column])
        alpha = np.minimum(alpha,neighbor+off/4)
    good = alpha>.001
    j,k,row,column,alpha = [t[good] for t in (j,k,row,column,alpha)]
    past_px = use_past[j,k,None]
    motion = np.where(past_px,ma[j,k],mb[j,k])
    rgb = np.where(past_px,ca[j,k],cb[j,k])
    out = forward.copy()
    out[row,column] = np.rint((1-alpha[:,None])*forward[row,column]+alpha[:,None]*rgb).astype('u1')
    trace = dict(row=row.astype('i'),col=column.astype('i'),edge=j.astype('i'),
                 age=source[j,k],both=both[j,k],weight=w[j,k],alpha=alpha,
                 sx=(u[j,k]+motion[:,0]).astype('f'),sy=(row+motion[:,1]).astype('f'))
    counts = dict(holes=int(planes["empty"]),eligible=int(eligible.sum()),
                  conflict=int(conflict.sum()),recovered=len(j),empty_used=int((w[j,k]==0).sum()),
                  older=int(past_px.sum()),later=int((~past_px).sum()),agreed=int(both[j,k].sum()),
                  changed=int(np.any(out[row,column]!=forward[row,column],axis=1).sum()))
    return out,trace,counts


def validate(forward, image, trace, e, past, future):
    y,x,t,idx = (trace[k] for k in ("row","col","age","edge"))
    if (np.any((x//W)!=e["eye"][idx]) or np.any(y!=e["y"][idx]) or
            np.any(trace["weight"]>=.75) or np.any(t==0) or np.any(t>=len(future)) or
            np.any(-t>=len(past)) or np.any(trace['alpha']+trace['weight']>1.0001)):
        raise ValueError("Invalid temporal source, eye or coverage")
    outside = np.ones((H,W*2),'u1')
    outside[y,x] = 0
    if cv.norm(forward,image,cv.NORM_INF,mask=outside):
        raise ValueError("Unverified sample changed")
    return 1-outside


def run(root, maps, dest, key):
    dest.mkdir(exist_ok=False,parents=True)
    logs = []
    for i,r,now,code,e,planes,views,past,future in stream(root,maps,key):
        out,trace,counts = recover(views[-1],now,e,planes,past,future)
        validate(views[-1],out,trace,e,past,future)
        file = dest/f"{i:03}.npz"
        np.savez(file,pixels=out,**trace)
        logs.append(dict(index=r['index'],sha=sbs.sha(file.read_bytes()),rgb=sbs.sha(out),**counts))
    info = dict(script=sbs.sha(Path(__file__).read_bytes()),frames=logs)
    (dest/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(key,{k:sum(r[k] for r in logs) for k in counts},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root","maps","dest"):
        parser.add_argument(field,type=Path)
    parser.add_argument("clips",nargs="*")
    args = parser.parse_args()
    cv.setNumThreads(2)
    for name in args.clips or clips():
        run(args.root,args.maps/name,args.dest/name,name)
