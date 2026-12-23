"""Re-hide real pixels behind a simulated moving occluder; score against originals."""
import argparse
from collections import deque
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_history import H, W, History, NAMES, Source, clips, sbs
from da2_history_eval import Score, audit, csv_file

# The original video is a flat background for this controlled test only.
# Render an opaque near strip, using a smooth 518-like baseline inverse map.
# Keep the foreground projection fixed at the midpoint (7px/eye).
DISP = 14
HALF = 150


def occlude(rgb, center):
    if not HALF+128 < center < W-HALF-128:
        raise ValueError("Keep both test edges inside the stereo image")
    left,right = center-HALF,center+HALF
    front = rgb.copy()
    front[:,left:right] = [202,52,41]
    d = np.full((H,W),.58,"f")
    d[:,left:right] = .80
    now = Source.make(front,cv.resize(d,(518,294),interpolation=cv.INTER_AREA))
    p = np.arange(W)
    signed = np.minimum(p-left+.5,right-p-.5)
    shift = DISP*np.clip((signed+24)/48,0,1)
    sample = np.hstack([np.interp(p,p+side*shift,p) for side in (1,-1)])
    dx = sample-np.tile(p,2)
    code = np.tile(np.rint((dx/192+.5)*65535).astype('uint16'),(H,1))
    xx,yy = np.meshgrid(sample.astype('f'),np.arange(H,dtype='f'))
    base = cv.remap(front,xx,yy,cv.INTER_LINEAR)
    return now,base,code


def known_background(bg, prev, center, direction, views, mask):
    # At the advancing edge these source pixels are currently behind the
    # artificial slab, but visible in the reveal eye with its fixed boundary.
    start = center-HALF if direction==1 else center+HALF-1
    x = start+direction*np.arange(0,6)
    col = x+(W if direction==-1 else 0)
    region = np.s_[16:H-16,col]
    target = bg[16:H-16,x].astype('f')
    rendered = np.stack([v[region] for v in views]).astype('f')
    error = np.abs(rendered-target).mean(-1)
    score = Score()
    used = (mask[region]==2)
    score.add("all_mae",error)
    score.add("used_mae",error,used)
    score.add("used_bad_pct",100.*(error>20),used)
    score.add("used_worse_pct",100.*(error>error[:1]+10),used)
    if prev is not None:
        earlier = prev[16:H-16,x].astype('f')
        moving = np.abs(target-earlier).mean(-1)>20
        stale = 100.*(np.abs(rendered-earlier).mean(-1)+6<error)
        score.add("moving_mae",error,moving)
        score.add("stale_pct",stale,moving)
        score.add("active_stale_pct",stale,moving & used)
    return score


def evaluate(baseline,dest,clip,confirm,ahead=False):
    spec = clips()[clip]
    m = json.loads((baseline/'replay.json').read_text())
    pipe = History(confirm=confirm)
    total,records = Score(),[]
    prev,queue = None,deque()
    # Alternate direction across clips. Both eyes are exercised independently.
    direction = -1 if clip=="road" else 1
    inputs = sbs.frames(m["video"],spec["start"],spec["count"])
    for i in range(spec["count"]):
        while len(queue)<(4 if ahead else 1) and i+len(queue)<spec["count"]:
            j = i+len(queue)
            image,rate = next(inputs)
            center = 960-direction*18*(j-spec["count"]//2)
            queue.append((image,rate,center,*occlude(image,center)))
        bg,fps,center,now,base,code = queue.popleft()
        row = m['frames'][i]
        if fps!=m["fps"] or sbs.sha(bg)!=row["source"]:
            raise ValueError("Unpaired synthetic background")
        cache = list(pipe.past)
        ctrl,img,trace,e = pipe.process(now,base,code,i)
        if ahead:
            from da2_history_lookahead import extra
            future = [it[3] for it in queue]
            other,t,_ = extra(now,future,img,code,e)
            views = (base,img,other)
            mask = np.zeros(base.shape[:2],'u1')
            mask[t['row'],t['col']] = 1+(t['past_weight']>0)
            stats = known_background(bg,queue[0][0] if queue else None,center,-direction,views,mask)
        else:
            views = (base,ctrl,img)
            mask = audit(views,trace,e,cache)
            stats = known_background(bg,prev,center,direction,views,mask)
        total.join(stats)
        for k,r in stats.rows().items():
            records.append(dict(index=row['index'],source=row['source'],variant=k,center=center,**r,
                                 **{f'n_{n}':c for n,c in stats.count.items()}))
        prev = bg
    dest.mkdir(parents=True,exist_ok=True)
    stem = 'ahead-control' if ahead else 'control'
    names = ('518','history','ahead') if ahead else NAMES
    def rename(data):
        return {k.replace("stale","future") if ahead else k:v for k,v in data.items()}
    for r in records:
        r["variant"] = names[NAMES.index(r["variant"])]
    csv_file(dest/(stem+'.csv'),[rename(r) for r in records])
    result = dict(eye="left" if (direction==1)!=ahead else "right",step=-direction*18,confirm=confirm,
                  samples=rename(total.count),results={k:rename(v) for k,v in zip(names,total.rows().values())})
    (dest/(stem+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(clip,result['samples'],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--single",action="store_true")
    p.add_argument("--ahead",action="store_true",help="Evaluate the trailing side against hidden originals")
    args = p.parse_args()
    cv.setNumThreads(2)
    for clip in ("walk","bike","road"):
        evaluate(args.baseline/clip/"518",args.dest/clip,clip,not args.single,args.ahead)
