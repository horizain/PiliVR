"""Observe the actual unencoded stereo RGB, including pixels without a current UV."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_contour_eval import TRACKS, csv_file, rgb_edge
from da2_history import AGES, H, NAMES, Source, W, clips, load, project, read, rgb_samples, sbs, verify


class Score:
    def __init__(self, names=NAMES):
        self.names = names
        self.count = Counter()
        self.sums = {name:Counter() for name in names}

    def add(self, name, v, mask=None):
        if mask is not None:
            v = v[:,mask]
        if len(v)!=len(self.names):
            raise ValueError("Unpaired evaluation")
        v = v.reshape(len(self.names),-1)
        self.count[name] += v.shape[1]
        for k,a in zip(self.names,v):
            self.sums[k][name] += float(a.sum(dtype=np.float64))

    def join(self, other):
        self.count.update(other.count)
        if self.names!=other.names:
            raise ValueError("Mismatched variant order")
        for k in self.names:
            self.sums[k].update(other.sums[k])

    def rows(self):
        return {k:{name:(self.sums[k][name]/n if n else None) for name,n in self.count.items()}
                for k in self.names}


def audit(views, trace, e, history):
    y,x = trace["row"],trace["col"]
    ids = trace["id"]
    influence = trace["past_weight"]>0
    if (not (e["age"]<=len(history)).all() or not (e["age"][ids]>0).all()
            or not (x//W==e["eye"][ids]).all() or not (y==e["y"][ids]).all()
            or not (trace["weight"]<=1).all() or not (trace["past_weight"]<=trace["weight"]).all()):
        raise ValueError("Invalid history provenance")
    # Compare every pixel outside the supported areas against the original.
    mask = np.zeros((H,W*2),'u1')
    mask[y,x] = 1
    mask[y[influence],x[influence]] = 2
    for left,right,threshold in [(0,1,1),(0,2,1),(1,2,2)]:
        if cv.norm(views[left],views[right],cv.NORM_INF,mask=(mask<threshold).astype('u1')):
            raise ValueError("RGB escaped the declared support")
    return mask


def samples(views, y, q):
    return np.stack([v[y,q] for v in views]).astype('f')


def texture_width(score, now, views, e, far):
    # Find two local source patterns in the *rendered* reveal eye. The search
    # has no access to the candidate's UV, flow, or confidence.
    x,y,s = e['x'],e['y'],e['s']
    usable = np.ones(len(x),bool)
    locations = []
    shifts = np.arange(-12,13)
    taps = np.arange(-3,4)
    for distance in (8,22):
        u = x-distance*s
        ref = now.rgb[y[:,None],u[:,None]+taps].astype('f')
        usable &= np.ptp(ref,axis=1).max(1)>=14
        q = u+np.rint(far).astype(int)*s+e['eye']*W
        # Break exact ties in favour of the smallest translation.
        positions = []
        for view in views:
            cost = np.zeros((len(x),len(shifts)),'f')
            for j,t in enumerate(taps):
                patch = view[y[:,None],q[:,None]+shifts+t]
                cost += np.abs(patch-ref[:,j,None,:]).sum(-1)
            positions.append(q+shifts[(cost+.001*np.abs(shifts)).argmin(1)])
        locations.append(np.stack(positions))
    error = np.abs((locations[0]-locations[1])*s-14)
    score.add("stretch_px",error,usable)
    score.add("active_stretch_px",error,usable & (e['age']>0))


def compare(now, code, views, e, mask, past, previous, *, names=NAMES):
    score = Score(names)
    x,y,s,eye = (e[k] for k in ("x","y","s","eye"))
    # Estimate a rigid background shift 52px inside, separately from the
    # renderer (40px). Compare only the disoccluding eye on that boundary.
    ref = x-s*52
    far = s*(project(code,ref,y,eye)-ref)
    stable = np.abs(now.depth[y,ref]-e["far"])<.055
    texture_width(score,now,views,e,far)
    u = x[:,None]-s[:,None]*np.arange(6,25)
    yy = np.broadcast_to(y[:,None],u.shape)
    q = u+s[:,None]*np.rint(far[:,None]).astype(int)+eye[:,None]*W
    src = q-eye[:,None]*W-s[:,None]*far[:,None]
    truth = rgb_samples(now.rgb,src.ravel(),yy.ravel()).reshape(u.shape+(3,))
    shown = samples(views,yy,q)
    err = np.abs(shown-truth).mean(-1)
    limit = e["far"]+.30*(e["near"]-e["far"])
    visible = stable[:,None] & (now.depth[yy,u]<limit[:,None])
    score.add("visible_mae",err,visible)
    score.add("active_visible_mae",err,visible & (e["age"][:,None]>0))
    if past:
        old = past[0]
        old_bg = old.depth[yy,u]<limit[:,None]
        delta = np.abs(old.rgb[yy,u].astype('f')-now.rgb[yy,u]).mean(-1)
        # Static source, stable background projection. Check actual colour
        # changes, including frames where a correction switches off.
        old_views,old_code,old_mask = previous
        prev_far = s*(project(old_code,ref,y,eye)-ref)
        fixed = visible & old_bg & (delta<4) & (np.abs(prev_far-far)[:,None]<1.)
        flicker = np.abs(shown-samples(old_views,yy,q)).mean(-1)
        score.add("static_delta",flicker,fixed)
        score.add("active_static_delta",flicker,fixed & ((mask[yy,q]>0)|(old_mask[yy,q]>0)))
        # Receding silhouette: is the rendered pixel closer to last frame's
        # occluder than to today's newly visible surface?
        was_near = old.depth[yy,u]>(e["near"]-.30*(e["near"]-e["far"]))[:,None]
        exposed = visible & was_near & (delta>24)
        old_err = np.abs(shown-old.rgb[yy,u]).mean(-1)
        score.add("trail_pct",100.*(old_err+6<err),exposed)
        score.add("trail_mae",err,exposed)
        score.add("trail_changed_pct",100.*np.any(shown!=shown[:1],axis=-1),exposed)
    if len(past)>=AGES+2:
        # Hold out two older frames excluded from rendering. Only use them on
        # stationary patches where both depths, colours and collars agree.
        first,second = past[AGES],past[AGES+1]
        collar = x[:,None]-s[:,None]*np.arange(9,29,2)
        valid = stable.copy()
        for old in (first,second):
            residual = np.abs(now.rgb[y[:,None],collar].astype('f')-old.rgb[y[:,None],collar])
            valid &= (residual.mean((1,2))<7)&(residual.mean(2).max(1)<19)
        z = np.arange(1,24)
        u = x[:,None]+s[:,None]*z
        yy = np.broadcast_to(y[:,None],u.shape)
        q = u+eye[:,None]*W+s[:,None]*np.rint(far[:,None]).astype(int)
        hidden = valid[:,None] & ((e['front'][:,None]-(q-eye[:,None]*W))*s[:,None]>2)
        targets = []
        for old in (first,second):
            hidden &= old.depth[yy,u]<limit[:,None]
            a = q-eye[:,None]*W-s[:,None]*far[:,None]
            targets.append(rgb_samples(old.rgb,a.ravel(),yy.ravel()).reshape(a.shape+(3,)))
        hidden &= np.abs(targets[0]-targets[1]).mean(2)<6
        proxy = .5*(targets[0]+targets[1])
        err = np.abs(samples(views,yy,q)-proxy).mean(-1)
        score.add("hidden_mae",err,hidden)
        used = hidden & (mask[yy,q]==2)
        score.add("used_hidden_mae",err,used)
        score.add("used_hidden_bad_pct",100.*(err>20),used)
        score.add("used_hidden_worse_pct",100.*(err>err[:1]+10),used)
    # A new vertical seam can appear where support varies between scanlines.
    a,b = np.where(mask>0)
    pair = np.unique(np.r_[a*2*W+b,(a-1)*2*W+b])
    a,b = np.divmod(pair,2*W)
    jump = np.abs(samples(views,a,b)-samples(views,a+1,b)).mean(-1)
    score.add("new_seam_pct",100.*(jump>jump[:1]+16),None)
    return score


def tracks(rgb,base,code,views,spec,i,mask):
    rows = []
    for track in spec["tracks"]:
        mark = rgb_edge(rgb,track,i)
        if mark is None:
            continue
        x,y,s = mark
        for j in (0,1):
            frac = (code[y,j*W:(j+1)*W].astype('f')/65535-.5)*192
            center = round(np.interp(x,np.arange(W)+frac,np.arange(W)))+W*j
            sl = np.s_[y-3:y+4,center-24:center+25]
            rows.append(dict(frame=spec['start']+i,track=track['name'],eye=j,src_x=x,src_y=y,
                             history_pixels=int((mask[sl]==2).sum()),
                             changed_pixels=int((cv.absdiff(views[2][sl],base[sl]).max(2)>0).sum())))
    return rows


def evaluate(baseline, cache, dest, spec):
    m,manifest = verify(baseline,cache,spec)
    past = deque(maxlen=AGES+2)
    previous = None
    scores,counts,probes = Score(), Counter(), []
    records = []
    for i,(rgb,rate) in enumerate(sbs.frames(m['video'],m['start'],spec["count"])):
        ref = m['frames'][i]
        if ref['cut']:
            past.clear()
            previous = None
        if rate!=m['fps'] or sbs.sha(rgb)!=ref['source']:
            raise ValueError("Unpaired input")
        base,code,pre = load(baseline/f"{i:03}.npz",ref)
        now = Source.make(rgb,pre)
        e,t = read(cache,i,manifest)
        if manifest['confirm'] and np.any((e["age"]>0)&(e["age"]>=len(past))):
            raise ValueError("Missing confirming frame")
        views = (base,t['extend'],t['history'])
        mask = audit(views,t,e,past)
        stats = compare(now,code,views,e,mask,past,previous)
        probes.extend(tracks(rgb,base,code,views,spec,i,mask))
        age = e['age']
        y,x = t['row'],t['col']
        delta = np.abs(views[2][y,x].astype(int)-base[y,x]).max(1)
        used = t['past_weight']>0
        data = dict(frames=1,rows=len(age),accepted=int((age>0).sum()),
                    left=int(((age>0)&(e["eye"]==0)).sum()),right=int(((age>0)&(e["eye"]==1)).sum()),
                    fallback_frames=int(not used.any()),support=len(x),past_px=int(used.sum()),
                    behind_px=int((used & (t['inside']>0)).sum()),changed_px=int((delta>0).sum()),
                    history_effect_px=int((np.abs(views[2][y,x].astype(int)-views[1][y,x]).max(1)>0).sum()),
                    **{f'age{k}':int((age==k).sum()) for k in range(1,AGES+1)})
        for name,metrics in stats.rows().items():
            records.append(dict(frame=ref["index"],variant=name,source=ref['source'],depth=ref['depth'],
                                rgb=sbs.sha(views[NAMES.index(name)]),**data,**metrics,
                                **{f'n_{k}':n for k,n in stats.count.items()}))
        counts.update(data)
        scores.join(stats)
        past.appendleft(now)
        previous = (views,code,mask)
    def hit(key):
        return len({(r['frame'],r['track']) for r in probes if r[key]})
    counts.update(probes=len(probes)//2,probes_changed=hit('changed_pixels'),
                  probes_history=hit('history_pixels'))
    info = dict(source=Path(m['video']).name,context=m['context'],stereo=m['stereo'],
                smooth=manifest['smooth'],confirm=manifest['confirm'],
                baseline=manifest['baseline'],script=manifest['script'],eval=sbs.sha(Path(__file__).read_bytes()),
                tracks=sbs.sha(TRACKS.read_bytes()),start=m['start'],fps=m['fps'],
                counts=counts,samples=scores.count,results=scores.rows())
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'summary.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    csv_file(dest/'frames.csv',records)
    if probes:
        csv_file(dest/'probes.csv',probes)
    print(cache.name,counts,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline","cache","dest"):
        p.add_argument(arg,type=Path)
    p.add_argument("clips",nargs="*")
    args = p.parse_args()
    cv.setNumThreads(2)
    specs = clips()
    for key in args.clips or specs:
        evaluate(args.baseline/key/'518',args.cache/key,args.dest/key,specs[key])
