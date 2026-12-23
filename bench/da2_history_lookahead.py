"""Offline diagnostic only: allow t+1..3 on boundaries where past-only P2 fell back.

This is a visibility test, not an implementation of iw3 or a video inpaint model.
"""
import argparse
from collections import Counter, deque
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_contour_eval import csv_file
from da2_history import H, W, Source, clips, compose, load, match, read, sbs, verify
from da2_history_eval import Score, compare, tracks


def extra(now, future, base, code, e):
    f = dict(e,**match(now,future,e,True))
    f['age'][e['age']>0] = 0
    if (f['age']>=3).any():
        raise ValueError("Noncausal control exceeded three-frame budget")
    _,view,trace = compose(base,code,now,future,f)
    return view,trace,f


def evaluate(baseline,cache,dest,spec,media=None):
    m,manifest = verify(baseline,cache,spec)
    if not manifest['smooth'] or not manifest['confirm']:
        raise ValueError("Expected causal dual-observation input")
    frames = m['frames']
    if media:
        media.mkdir(exist_ok=False,parents=True)
    inputs = sbs.frames(m['video'],m['start'],len(frames))
    queue,past = deque(),deque(maxlen=6)
    prev = None
    counts,scores = Counter(),Score()
    probe_rows,records = [],[]
    for i,r in enumerate(frames):
        while len(queue)<4 and i+len(queue)<len(frames):
            j = i+len(queue)
            rgb,fps = next(inputs)
            if fps!=m['fps'] or sbs.sha(rgb)!=frames[j]['source']:
                raise ValueError("Input mismatch")
            original,code,pre = load(baseline/f"{j:03}.npz",frames[j])
            queue.append((Source.make(rgb,pre),original,code))
        now,base,code = queue.popleft()
        if r['cut']:
            past.clear()
            prev = None
        future = []
        for k,item in enumerate(queue,1):
            if frames[i+k]['cut']:
                break
            future.append(item[0])
        e,t = read(cache,i,manifest)
        merged,a,f = extra(now,future,t['history'],code,e)
        mask = np.zeros((H,2*W),'u1')
        mask[t['row'],t['col']] = 1
        if mask[a['row'],a['col']].any():
            raise ValueError("Lookahead must not overwrite a confirmed historical sample")
        mask[a['row'],a['col']] = 2
        if len(future)<2 and not np.array_equal(merged,t['history']):
            raise ValueError("Lookahead leaked across the end of a shot")
        if media:
            np.savez(media/f"{i:03}.npz",ahead=merged,**a)
        views = base,t['history'],merged
        stats = compare(now,code,views,e,mask,past,prev)
        scores.join(stats)
        probe_rows.extend(tracks(now.rgb,base,code,views,spec,i,mask))
        data = dict(frame=r["index"],eligible=len(e['x']),causal=int((e['age']>0).sum()),
                    extra=int((f['age']>0).sum()),extra_behind=int((a['inside']>0).sum()),
                    future=len(future),rgb=sbs.sha(merged))
        counts.update({k:data[k] for k in ('eligible','causal','extra','extra_behind')})
        records.append(data)
        past.appendleft(now)
        prev = views,code,mask
    counts["landmarks_changed"] = len({(r['frame'],r['track']) for r in probe_rows if r['changed_pixels']})
    # The shared evaluator returns measures in input order. The second input
    # here is P2, the third its lookahead extension. No proxy from t-5/t-6
    # is used to claim success for newly revealed, formerly invisible regions.
    keep = ("stretch_px","visible_mae","static_delta","trail_pct","trail_mae","new_seam_pct")
    data = dict(script=sbs.sha(Path(__file__).read_bytes()),lookahead_frames=3,
                samples={k:scores.count[k] for k in keep},counts=counts,
                results={arm:{k:row.get(k) for k in keep} for arm,row in
                         zip(("518","history","ahead"),scores.rows().values())})
    dest.mkdir(exist_ok=True,parents=True)
    csv_file(dest/"ahead.csv",records)
    (dest/"ahead.json").write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(cache.name,counts,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline","cache","dest"):
        p.add_argument(key,type=Path)
    p.add_argument("clips",nargs="*")
    p.add_argument("--media",type=Path,help="Save RGB and future support for the review")
    args = p.parse_args()
    cv.setNumThreads(2)
    for key in args.clips or clips():
        evaluate(args.baseline/key/'518',args.cache/key,args.dest/key,clips()[key],
                 args.media/key if args.media else None)
