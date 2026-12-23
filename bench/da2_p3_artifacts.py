"""Count isolated colour spikes near common silhouette bands before encoding."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_contour_eval import csv_file
from da2_contour_review import label
from da2_history import W, clips, project
from da2_p3_capture import OFFSETS
from da2_p3_eval import NAMES, frames

# Cases noted during visual review, not used for deciding which pixels to repair.
DETAIL = dict(walk=(44,1,726,648),bike=(12,0,700,226),road=(59,0,1416,650))
ARMS = (*NAMES,"anchor")


def flags(view,y,x):
    c = view[y,x].astype('i2')
    def odd(a,b):
        return (np.abs(a-b).sum(1)<24)&(np.abs(2*c-a-b).sum(1)>96)
    horizontal = odd(view[y,x-1].astype('i2'),view[y,x+1].astype('i2'))
    vertical = odd(view[y-1,x].astype('i2'),view[y+1,x].astype('i2'))
    return horizontal,vertical


def classify(view,e,weights,mask):
    # Each output site counts once, even at overlapping silhouette bands.
    q = e["eye"][:,None]*W+e["x"][:,None]+e["s"][:,None]*OFFSETS
    pos,k = np.unique(e["y"][:,None]*2*W+q,return_index=True)
    y,x = np.divmod(pos,2*W)
    w = weights.ravel()[k]
    bad = np.logical_or(*flags(view,y,x))
    return dict(band_n=len(w),spikes=int(bad.sum()),
                empty=int((bad&(w==0)).sum()),partial=int((bad&(w>0)&(w<.75)).sum()),
                covered=int((bad&(w>=.75)).sum()),temporal=int((bad&(mask[y,x]>0)).sum()))


def draw(board,key,views):
    row = list(DETAIL).index(key)
    index,eye,x,y = DETAIL[key]
    offset = 65+row*261
    label(board,f"{key.upper()}   {index:03}    /    {'left' if eye==0 else 'right'} eye",18,offset,.58,(148,184,207))
    for j,k in enumerate((0,1,3,4)):
        q = eye*W+x
        patch = views[k][y-55:y+55,q-90:q+90]
        a = 18+369*j
        board[offset+9:offset+229,a:a+360] = cv.resize(patch,(360,220),interpolation=cv.INTER_NEAREST)


def main(root,work,dest):
    board = np.full((850,1503,3),(13,21,34),'u1')
    for j,title in enumerate(("E4 518","P2  /  history","Forward only","P3  /  bidirectional")):
        label(board,title,18+j*369,31,.69,(93,225,195) if j==3 else (233,240,247))
    for key in clips():
        report,breakdown = [],[]
        for i,r,now,code,e,views,mask,t,info in frames(root,work,key,anchor=True):
            if key in DETAIL and r['index']==DETAIL[key][0]:
                draw(board,key,views)
            bands = []
            for eye in (0,1):
                q = np.rint(project(code,e['x'],e['y'],eye)).astype(int)
                bands.append((e['y']*2*W+eye*W+q)[:,None]+np.arange(-32,33))
            y,x = np.divmod(np.unique(np.vstack(bands)),2*W)
            with np.load(work/'maps'/key/f"{i:03}.npz") as maps:
                for name,v in zip(ARMS[3:5],views[3:5]):
                    counts = classify(v,e,maps["weight"],mask)
                    breakdown.append(dict(frame=r['index'],variant=name,**counts))
            for name,v in zip(ARMS,views,strict=True):
                h,b = flags(v,y,x)
                report.append(dict(frame=r['index'],variant=name,n=len(x),horizontal=int(h.sum()),
                                   vertical=int(b.sum()),either=int((h|b).sum())))
        folder = dest/key
        folder.mkdir(exist_ok=True,parents=True)
        csv_file(folder/'spikes.csv',report)
        csv_file(folder/'coverage.csv',breakdown)
        result = {}
        for name in ARMS:
            rows = [v for v in report if v['variant']==name]
            n = sum(v['n'] for v in rows)
            result[name] = dict(n=n,**{k:1000*sum(v[k] for v in rows)/n
                                         for k in ('horizontal','vertical','either')})
        (folder/'spikes.json').write_text(json.dumps(result,indent=2)+'\n')
        print(key,*[round(v['either'],3) for v in result.values()],flush=True)
    if not cv.imwrite(str(dest/'detail.png'),board[:,:,::-1]):
        raise IOError("Failed to export comparison detail")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root","work","dest"):
        parser.add_argument(field,type=Path)
    args = parser.parse_args()
    cv.setNumThreads(2)
    main(args.root,args.work,args.dest)
