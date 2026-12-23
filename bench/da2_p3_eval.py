"""Paired real-video observations on identical, unencoded left and right RGB."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path

import cv2 as cv
import numpy as np

import da2_p3
from da2_contour_eval import csv_file, rgb_edge
from da2_history import H, W, clips, project, rgb_samples, sbs
from da2_history_eval import Score, compare, samples
from da2_projection_probe import profile

NAMES = ("518","history","ahead","projection","p3")


def frames(root, work, key, *, anchor=False):
    folder = work/'out'/key
    manifest = json.loads((folder/'manifest.json').read_text())
    if manifest['script']!=sbs.sha(Path(da2_p3.__file__).read_bytes()):
        raise ValueError("Stale recovery")
    if anchor:
        registration = json.loads((work/'anchor'/key/'manifest.json').read_text())
        if registration["script"]!=sbs.sha(Path(__file__).with_name('da2_p3_anchor.py').read_bytes()):
            raise ValueError("Stale edge registration")
    for i,r,now,code,e,maps,views,past,future in da2_p3.stream(root,work/'maps'/key,key):
        path = folder/f"{i:03}.npz"
        row = manifest["frames"][i]
        if sbs.sha(path.read_bytes())!=row['sha'] or r['index']!=row["index"]:
            raise ValueError("Corrupt recovery")
        with np.load(path) as data:
            img = data['pixels']
            trace = {k:data[k] for k in data.files if k!='pixels'}
        mask = da2_p3.validate(views[-1],img,trace,e,past,future)
        if sbs.sha(img)!=row["rgb"]:
            raise ValueError("RGB digest mismatch")
        batch = (*views,img)
        if anchor:
            aligned = np.load(work/'anchor'/key/f"{i:03}.npy")
            check = registration['frames'][i]
            if (sbs.sha(aligned)!=check["rgb"] or check["source"]!=row["rgb"]
                    or check["frame"]!=r['index'] or check["step"]<.5):
                raise ValueError("Mismatched registration")
            batch += (aligned,)
        yield i,r,now,code,e,batch,mask,trace,row


def color_edges(now, code, views, x, y, s):
    """Rendered boundaries, using a common source RGB axis and paired validity."""
    grid = np.arange(-20,21)
    def line(image,center):
        q = np.rint(center).astype(int)[:,None]+s[:,None]*grid
        return sum(image[(y+d)[:,None],q].astype('f') for d in range(-3,4))/7
    source = line(now.rgb,x)
    axis = source[:,-5:].mean(1)-source[:,:5].mean(1)
    length = np.linalg.norm(axis,axis=1)
    good = length>=24
    axis /= np.maximum(length,1)[:,None]
    widths,centers = [],[]
    for eye in (0,1):
        ref = np.rint(project(code,x,y,eye))+eye*W
        for view in views:
            curve = (line(view,ref)*axis[:,None]).sum(-1)
            far,near = np.median(curve[:,:7],axis=1),np.median(curve[:,-7:],axis=1)
            good &= near-far>=16
            val = (curve-far[:,None])/np.maximum(1,near-far)[:,None]
            mono = (np.maximum.accumulate(val,axis=1)+np.minimum.accumulate(val[:,::-1],axis=1)[:,::-1])*.5
            good &= (mono[:,0]<=.2)&(mono[:,-1]>=.8)
            def cross(t):
                i = np.clip((mono<=t).sum(1),1,len(grid)-1)
                k = np.arange(len(i))
                a,b = mono[k,i-1],mono[k,i]
                return grid[i-1]+np.clip((t-a)/np.maximum(1.e-6,b-a),0,1)
            widths.append(cross(.8)-cross(.2))
            centers.append(ref-eye*W+s*cross(.5))
    l,r = np.split(np.stack(centers),2)
    return good,np.maximum(*np.split(np.stack(widths),2)),l-r


def automated(now, code, views, e, previous, score):
    # Sample candidate contours before deciding whether any arm has a donor.
    x,y,s = (e[k][e['y']%6==0] for k in ("x","y","s"))
    if not len(x):
        return
    good,width,disp = color_edges(now,code,views,x,y,s)
    score.add("rgb_width",width,good)
    score.add("edge_disparity",np.abs(disp),good)
    if previous is None:
        return
    old,ref,outputs = previous
    p = np.stack([x,y],axis=1).astype('f').reshape(-1,1,2)
    opt = dict(winSize=(21,21),maxLevel=3)
    q,a,err = cv.calcOpticalFlowPyrLK(now.gray,old.gray,p,None,**opt)
    back,b,_ = cv.calcOpticalFlowPyrLK(old.gray,now.gray,q,None,**opt)
    px,py = np.rint(q[:,0]).astype(int).T
    ok = good & (a[:,0]*b[:,0]>0)&(err[:,0]<15)&(np.linalg.norm(p-back,axis=2)[:,0]<.75)
    ok &= (px>125)&(px<W-126)&(py>8)&(py<H-9)
    k = np.flatnonzero(ok)
    if not len(k):
        return
    valid,_,last = color_edges(old,ref,outputs,px[k],py[k],s[k])
    valid &= old.depth[py[k],px[k]+20*s[k]]-old.depth[py[k],px[k]-24*s[k]]>.10
    score.add("rgb_jump",np.abs(disp[:,k]-last),valid)


def hidden(score, now, code, views, t, idx, refs, label):
    # Use only frames outside both donor windows. Evaluate truly modified gaps
    # on slowly changing background with independent RGB and depth evidence.
    if len(refs)!=2 or not len(t['edge']):
        return
    k = t['edge']
    x,y,s = (idx[f][k] for f in ('x','y','s'))
    ref = x-s*52
    far = project(code,ref,y,idx['eye'][k])-ref
    u = t['col']%W-far
    test = ((u-x)*s>=1)&(t['weight']==0)&(np.abs(now.depth[y,ref]-idx['far'][k])<.055)
    limit = idx['far'][k]+.3*(idx['near'][k]-idx['far'][k])
    targets = []
    collar = x[:,None]-s[:,None]*np.arange(9,29,2)
    for other in refs:
        test &= other.depth[y,np.rint(u).astype(int)]<limit
        residual = np.abs(now.rgb[y[:,None],collar].astype('f')-other.rgb[y[:,None],collar]).mean(-1)
        test &= (residual.mean(1)<7)&(residual.max(1)<19)
        targets.append(rgb_samples(other.rgb,u,y))
    test &= np.abs(targets[0]-targets[1]).mean(1)<6
    err = np.abs(samples(views,y,t["col"])-.5*(targets[0]+targets[1])).mean(-1)
    score.add(label+"_gap",err,test)
    score.add(label+"_worse_pct",100.*(err>err[3:4]+10),test)


def evaluate(root, work, dest, key, *, anchor=False):
    spec = clips()[key]
    names = NAMES+("anchor",) if anchor else NAMES
    scores,counts = Score(names),Counter()
    records,probes = [],[]
    past,queue = deque(maxlen=6),deque()
    prev,latest = None,{}
    source = frames(root,work,key,anchor=anchor)
    for i in range(spec['count']):
        while len(queue)<6 and i+len(queue)<spec['count']:
            queue.append(next(source))
        _,row,now,code,e,views,mask,t,info = queue.popleft()
        if row["cut"]:
            past.clear()
            prev,latest = None,{}
        earlier = (past[4],past[5]) if len(past)==6 else ()
        later = (queue[3][2],queue[4][2]) if len(queue)==5 and not any(v[1]['cut'] for v in queue) else ()
        metrics = compare(now,code,views,e,mask,past,prev,names=names)
        automated(now,code,views,e,None if prev is None else (past[0],prev[1],prev[0]),metrics)
        hidden(metrics,now,code,views,t,e,earlier,'earlier')
        hidden(metrics,now,code,views,t,e,later,'later')
        y,x = t["row"],t["col"]
        a,b = np.divmod(np.unique(np.r_[y*2*W+x,(y-1)*2*W+x]),2*W)
        jump = np.abs(samples(views,a,b)-samples(views,a+1,b)).mean(-1)
        metrics.add("seam_vs_projection_pct",100.*(jump>jump[3:4]+16))
        for track in spec['tracks']:
            edge = rgb_edge(now.rgb,track,i)
            if edge is None:
                continue
            paired = profile(now.rgb,views,code,edge)
            if paired is None:
                continue
            for name,(width,disp) in zip(names,paired,strict=True):
                pair = (name,track["name"])
                last,offset = latest.get(pair,(-2,None))
                probes.append(dict(index=row['index'],track=track['name'],variant=name,width=width,
                                   disparity=disp,jump=abs(disp-offset) if i==last+1 else None))
                latest[pair] = i,disp
        detail = {k:v for k,v in info.items() if k not in ('index','rgb','sha')}
        counts.update(detail)
        for (name,r),view in zip(metrics.rows().items(),views,strict=True):
            records.append(dict(index=row["index"],variant=name,rgb=sbs.sha(view),
                                input=row["input"],depth=row["depth"],source=row["source"],**detail,
                                **r,**{'n_'+k:v for k,v in metrics.count.items()}))
        scores.join(metrics)
        past.appendleft(now)
        prev = views,code,mask
    results = scores.rows()
    for name,r in results.items():
        selected = [p for p in probes if p['variant']==name]
        jumps = [p['jump'] for p in selected if p['jump'] is not None]
        r.update(manual_n=len(selected),manual_pairs=len(jumps),
                 manual_width=float(np.median([p['width'] for p in selected])) if selected else None,
                 manual_jump=float(np.mean(jumps)) if jumps else None)
    # Validate all common samples against the prior projection experiment.
    original = json.loads((root/'projection'/key/'projection.json').read_text())
    for name in ('518','history','projection'):
        for metric in ('stretch_px','static_delta','trail_pct','visible_mae','hidden_mae'):
            if original['results'][name][metric]!=results[name].get(metric):
                raise ValueError(f"Changed reference {key} {name} {metric}")
    meta = json.loads((work/'maps'/key/'capture.json').read_text())
    methods = {p.name:sbs.sha(p.read_bytes()) for p in Path(__file__).parent.glob("da2_p3*.py")
               if p.stem in ('da2_p3','da2_p3_eval','da2_p3_capture')}
    if anchor:
        path = Path(__file__).with_name('da2_p3_anchor.py')
        methods[path.name] = sbs.sha(path.read_bytes())
    report = dict(context=meta["context"],projection=meta["revision"],baseline=meta["baseline"],
                  scripts=methods,start=spec['start'],frames=spec['count'],counts=counts,
                  samples=scores.count,results=results)
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    csv_file(dest/'frames.csv',records)
    if probes:
        csv_file(dest/'profiles.csv',probes)
    print(key,'verified',len(records),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('root','work','dest'):
        p.add_argument(field,type=Path)
    p.add_argument("clips",nargs="*")
    p.add_argument("--anchor",action="store_true")
    args = p.parse_args()
    cv.setNumThreads(2)
    for key in args.clips or clips():
        evaluate(args.root,args.work,args.dest/key,key,anchor=args.anchor)
