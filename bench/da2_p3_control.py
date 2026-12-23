"""Hide known moving video behind a foreground strip; audit both reveal eyes."""
import argparse
from collections import deque
import json
from pathlib import Path
import tempfile

import cv2 as cv
import numpy as np

from da2_contour_eval import csv_file
from da2_history import W, H, clips, edges, sbs
from da2_history_control import occlude, HALF, DISP
from da2_history_eval import Score, samples
from da2_p3 import recover, validate
from da2_p3_capture import capture, build, check


def evaluate(fn, root, dest, key):
    spec = clips()[key]
    meta = json.loads((root/'base'/key/'518/replay.json').read_text())
    video = sbs.frames(meta['video'],spec['start'],spec['count'])
    # Uniform background disparity 0; near displacement +/-14 px. Use both
    # edges in the same frame. Avoid two transition texels at either end.
    params = dict(shift=DISP/(.22*W),conv=.08)
    queue,past,older = deque(),deque(maxlen=4),None
    records = []
    names = ('projection','p3')
    total = Score(names)
    for i in range(spec['count']):
        while len(queue)<4 and len(queue)+i<spec["count"]:
            j = len(queue)+i
            frame,rate = next(video)
            if rate!=meta['fps'] or sbs.sha(frame)!=meta['frames'][j]['source']:
                raise ValueError("Control source mismatch")
            center = 960-18*(j-spec['count']//2)
            now,_,code = occlude(frame,center)
            queue.append((frame,center,now,code))
        bg,c,now,code = queue.popleft()
        future = [z[2] for z in queue]
        e = edges(now,code)
        forward,maps = capture(fn,now,params,e)
        out,t,_ = recover(forward,now,e,maps,list(past),future)
        mask = validate(forward,out,t,e,past,future)
        eyes = (forward,out)
        score = Score(names)
        for side,eye,sign,start,adjacent in (('leading',0,1,c-HALF,older),
                ('trailing',1,-1,c+HALF-1,queue[0][0] if queue else None)):
            u = start+sign*np.arange(2,DISP-2)
            y = np.arange(16,H-16)[:,None]
            col = u+W*eye
            truth = bg[y,u].astype('f')
            rendered = samples(eyes,y,col)
            err = np.abs(rendered-truth).mean(-1)
            used = mask[y,col]>0
            score.add(side+'_mae',err)
            score.add(side+'_active_mae',err,used)
            score.add(side+'_active_worse_pct',100.*(err>err[:1]+10),used)
            if adjacent is not None:
                other = adjacent[y,u].astype('f')
                moving = np.abs(truth-other).mean(-1)>20
                ghost = np.abs(rendered-other).mean(-1)+6<err
                score.add(side+'_ghost_pct',100.*ghost,moving)
                score.add(side+'_active_ghost_pct',100.*ghost,used & moving)
            fully_inside = start+sign*np.arange(DISP+3,DISP+16)+eye*W
            if mask[y,fully_inside].any():
                raise ValueError("History leaked into known foreground")
        total.join(score)
        for name,metrics in score.rows().items():
            records.append(dict(index=spec["start"]+i,variant=name,**metrics,
                                **{"n_"+k:v for k,v in score.count.items()}))
        older = bg
        past.appendleft(now)
    dest.mkdir(parents=True,exist_ok=True)
    csv_file(dest/"control.csv",records)
    data = dict(samples=total.count,results=total.rows())
    (dest/"control.json").write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(key,total.count,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream","root","dest"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    cv.setNumThreads(2)
    with tempfile.TemporaryDirectory() as tmp:
        fn = build(args.upstream,Path(tmp),audit=True)
        check(fn)
        for key in ("walk","bike","road"):
            evaluate(fn,args.root,args.dest/key,key)
