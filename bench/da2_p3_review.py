"""Frame-locked filmstrips, full stereo exports, and a standalone P3 viewer."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_history import W,H,clips,sbs
from da2_history_review import CW, CH, SIZE, LABELS, crop, film, movie, sheet
from da2_p3_eval import frames

# Constant across all arms and frames. Revisit the hand and the road pillar.
CROPS = dict(walk=(656,695,1),bike=(757,226,0),road=(1380,650,0),
             cross=(356,389,1),**{"pass":(1006,232,1)})


def export(root, work, dest, key):
    x,y,eye = CROPS[key]
    folder = dest/key
    folder.mkdir(exist_ok=True,parents=True)
    n = clips()[key]["count"]
    counts = []
    peak = -1
    with ExitStack() as stack:
        def encode(name,full=False):
            return stack.enter_context(movie(dest/f"{key}-{name}.mp4",
                                             (2*W,H) if full else SIZE,25 if full else 5,n))
        videos = {k:encode(k+"-sbs",True) for k in ("518","p2","p3")}
        compare = encode("compare")
        isolate = encode("isolate")
        for i,r,now,code,e,views,mask,t,info in frames(root,work,key,anchor=True):
            for fn,v in zip(videos.values(),(views[0],views[1],views[4])):
                fn(v)
            tiles = [crop(v,x,y) for v in views]
            col = t['col']%W-x+CW//2
            row = t['row']-y+CH//2
            valid = (col>=0)&(col<CW)&(row>=0)&(row<CH)
            overlay = np.zeros((2*CH,CW,4),'u1')
            for old,color in ((True,(229,215,68,195)),(False,(51,159,250,195))):
                active = valid&((t["age"]<0)==old)
                overlay[row[active]+CH*(t["col"][active]//W),col[active]] = color
            counts.append([int((valid&(t['age']<0)).sum()),int((valid&(t['age']>0)).sum())])
            sheet(folder/f"{i:03}.webp",tiles,overlay)
            image = film([tiles[0],tiles[1],tiles[4]],["E4 518","P2  /  history","P3  /  bidirectional"],
                         key,r['index'],eye)
            compare(image)
            isolate(film(tiles[3:],["Forward only","P3  /  bidirectional","P3  /  edge registration"],
                          key,r['index'],eye))
            if sum(counts[-1])>peak:
                peak = sum(counts[-1])
                if not cv.imwrite(str(dest/f"{key}-compare.png"),image[:,:,::-1]):
                    raise IOError("Failed to write poster")
    (folder/'crop.json').write_text(json.dumps(dict(x=x,y=y,eye=eye,counts=counts))+'\n')
    print(key,n,'verified',peak,flush=True)


def index(work,dest):
    data = {}
    for key,spec in clips().items():
        report = json.loads((work/'reports'/key/'summary.json').read_text())
        with (dest/key/'crop.json').open() as f:
            support = json.load(f)
        for i in range(spec['count']):
            if not (dest/key/f'{i:03}.webp').is_file():
                raise ValueError("Missing synchronized crop")
        for suffix in ('compare','isolate','518-sbs','p2-sbs','p3-sbs'):
            if not (dest/f"{key}-{suffix}.mp4").is_file():
                raise ValueError(f"Missing {key}-{suffix}")
        data[key] = dict(**support,label=LABELS[key],start=spec['start'],stats=report['results'],
                         n=report['samples'],totals=report['counts'])
    html = Path(__file__).with_name('da2_p3_view.html').read_text()
    (dest/"index.html").write_text(html.replace("/*REPORT*/{}",json.dumps(data,allow_nan=False)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","work","dest"):
        p.add_argument(name,type=Path)
    p.add_argument("clips",nargs="*")
    p.add_argument("--index-only",action="store_true")
    args = p.parse_args()
    cv.setNumThreads(2)
    if args.index_only:
        index(args.work,args.dest)
    else:
        for key in args.clips or clips():
            export(args.root,args.work,args.dest,key)
