"""Lossless synchronized stereo crops and small slow-motion comparison films."""
import argparse
import csv
from contextlib import ExitStack
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_contour_review import label, movie
from da2_history import H, W, clips, load, read, sbs, verify

CW,CH = 480,216
SIZE = (1584,820)
LABELS = {"walk":"多人交错","bike":"骑车人穿行","road":"多车遮挡",
          "pass":"人物与自行车交叉","cross":"反向骑行与远景"}


def focus(cache, n):
    # Select by amount of support, never by improvement or the measured errors.
    heat = np.zeros((H,W*2),'f')
    for i in range(n):
        with np.load(cache/f"{i:03}.npz") as data:
            heat[data["row"],data["col"]] += data["past_weight"]
    eye = int(heat[:,W:].sum()>heat[:,:W].sum())
    heat = heat[:,eye*W:(eye+1)*W]
    if heat.max()==0:
        return 0,W//2,H//2
    mass = cv.boxFilter(heat,-1,(CW//2,CH//2),normalize=False,borderType=cv.BORDER_CONSTANT)
    mass[:CH//2] = mass[-CH//2:] = 0
    mass[:,:CW//2] = mass[:,-CW//2:] = 0
    y,x = np.unravel_index(np.argmax(mass),mass.shape)
    return eye,int(x),int(y)


def crop(image,x,y):
    return np.vstack([image[y-CH//2:y+CH//2,x+j*W-CW//2:x+j*W+CW//2] for j in (0,1)])


def zoom(frame,eye):
    tile = frame[eye*CH+CH//4:eye*CH+3*CH//4,CW//4:3*CW//4]
    return cv.resize(tile,(CW,CH),interpolation=cv.INTER_NEAREST)


def sheet(path,tiles,overlay):
    data = np.hstack([cv.cvtColor(t,cv.COLOR_RGB2BGRA) for t in tiles]+[overlay])
    if not cv.imwrite(str(path),data,[cv.IMWRITE_WEBP_QUALITY,101]):
        raise IOError(path)
    # Alpha-zero pixel colours can be discarded by lossless WebP.
    decoded = cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if (decoded is None or decoded.shape!=data.shape or
            not np.array_equal(decoded[:,:,3],data[:,:,3]) or
            cv.norm(decoded,data,cv.NORM_INF,mask=data[:,:,3])!=0):
        raise ValueError(f"Review frames must decode losslessly: {path}")


def film(tiles, names, key, index, eye):
    frame = np.full((SIZE[1],SIZE[0],3),(13,21,34),'u1')
    label(frame,f"{key.upper()}    /    frame {index:03}    /    5x slow",16,28,.62,(96,220,196))
    for i,title in enumerate(("Left","Right","2x left" if not eye else "2x right")):
        label(frame,title,14,180+i*(CH+8),.65)
    for j,(tile,title) in enumerate(zip(tiles,names)):
        x = 100+j*(CW+10)
        label(frame,title,x,65,.72,(96,220,196) if "P2" in title else (226,236,246))
        for k,image in enumerate((tile[:CH],tile[CH:],zoom(tile,eye))):
            y = 84+k*(CH+8)
            frame[y:y+CH,x:x+CW] = image
    label(frame,"PiliVR    /    E4 518 W8A16    /    1920 x 1080 per eye    /    same crop and depth input",
          100,793,.6,(161,183,204))
    return frame


def export(base,cache,dest,spec,key,projection=None):
    m,manifest = verify(base,cache,spec)
    if not manifest['smooth'] or not manifest['confirm']:
        raise ValueError("Use the protected two-observation candidate")
    n = spec['count']
    eye,cx,cy = focus(cache,n)
    overview = json.loads((projection/"projection.json").read_text()) if projection else None
    frames = dest/key
    frames.mkdir(exist_ok=True,parents=True)
    best,peak,selected = None,-1,0
    counts = []
    with ExitStack() as stack:
        def encode(suffix,size=SIZE,fps=5):
            return stack.enter_context(movie(dest/f"{key}-{suffix}.mp4",size,fps,n))
        summary = encode("compare")
        probe = encode("projection") if overview else None
        full = [encode(tag+"-sbs",(W*2,H),m["fps"]) for tag in ("518","history")]
        for i,r in enumerate(m["frames"]):
            original = load(base/f"{i:03}.npz",r)[0]
            _,t = read(cache,i,manifest)
            full[0](original)
            full[1](t["history"])
            tiles = [crop(image,cx,cy) for image in (original,t["extend"],t["history"])]
            overlay,count = mask_tile(t,cx,cy)
            image = film(tiles,["E4 518","Current texture","P2  /  history"],key,r["index"],eye)
            summary(image)
            if count>peak:
                best,peak,selected = image,count,i
            counts.append(count)
            if overview:
                other = np.load(projection/f"{i:03}.npy")
                if sbs.sha(other)!=overview["hashes"][i]:
                    raise ValueError("Projection control changed")
                tiles.append(crop(other,cx,cy))
                probe(film([tiles[0],tiles[2],tiles[3]],
                           ["E4 518","P2  /  history","ParallaxRT  /  projection"],key,r["index"],eye))
            sheet(frames/f"{i:03}.webp",tiles,overlay)
    if not cv.imwrite(str(dest/f"{key}-compare.png"),best[:,:,::-1]):
        raise IOError("Cannot write preview")
    info = dict(label=LABELS[key],eye=eye,cx=cx,cy=cy,focus=selected,crop=counts,projection=bool(projection))
    (frames/"view.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    print(key,cx,cy,eye,selected,peak,flush=True)


def export_ahead(base, cache, extra, reports, dest, spec, key):
    m,manifest = verify(base,cache,spec)
    n = spec['count']
    eye,cx,cy = focus(extra,n)
    if key=="walk":
        # Keep the original P0/P1 test area, including the trailing arm.
        eye,cx,cy = 1,656,695
    with (reports/'ahead.csv').open() as src:
        hashes = [r["rgb"] for r in csv.DictReader(src)]
    folder = dest/(key+"-ahead")
    folder.mkdir(parents=True,exist_ok=True)
    counts = []
    with movie(dest/f"{key}-ahead.mp4",SIZE,5,n) as write:
        for i,r in enumerate(m["frames"]):
            base_rgb = load(base/f"{i:03}.npz",r)[0]
            _,t = read(cache,i,manifest)
            with np.load(extra/f"{i:03}.npz") as fields:
                new = fields['ahead']
                if sbs.sha(new)!=hashes[i]:
                    raise ValueError("Lookahead RGB changed")
                tiles = [crop(image,cx,cy) for image in (base_rgb,t["history"],new)]
                overlay,count = mask_tile(fields,cx,cy)
            counts.append(count)
            write(film(tiles,["E4 518","P2  /  history","P2 + lookahead"],key,r["index"],eye))
            sheet(folder/f"{i:03}.webp",tiles,overlay)
    info = dict(eye=eye,cx=cx,cy=cy,focus=int(np.argmax(counts)),crop=counts)
    (folder/"view.json").write_text(json.dumps(info,indent=2)+'\n')
    print(key,"lookahead",cx,cy,eye,info['focus'],max(counts),flush=True)


def mask_tile(t,cx,cy):
    overlay = np.zeros((2*CH,CW,4),'u1')
    x = t['col']%W-cx+CW//2
    y = t['row']-cy+CH//2
    valid = (x>=0)&(x<CW)&(y>=0)&(y<CH)
    rows = y[valid]+(t['col'][valid]//W)*CH
    overlay[rows,x[valid]] = (228,200,45,142)
    active = t["past_weight"][valid]>0
    overlay[rows[active],x[valid][active]] = (62,155,255,208)
    return overlay,int(active.sum())


def index(dest,reports,projection,keys):
    data = {}
    for key in keys:
        meta = json.loads((dest/key/'view.json').read_text())
        m = json.loads((reports/key/'summary.json').read_text())
        n = m["counts"]["frames"]
        assets = ["compare.mp4","compare.png","518-sbs.mp4","history-sbs.mp4"]
        if meta["projection"]:
            assets.append("projection.mp4")
            meta["probe"] = json.loads((projection/key/"projection.json").read_text())["results"]
        if (dest/(key+"-ahead")/"view.json").exists():
            assets.append("ahead.mp4")
            meta["ahead"] = json.loads((dest/(key+"-ahead")/"view.json").read_text())
            meta["ahead"].update(json.loads((reports/key/"ahead.json").read_text()))
            if any(not (dest/(key+"-ahead")/f"{i:03}.webp").is_file() for i in range(n)):
                raise ValueError("Missing lookahead frames")
        paths = [dest/(key+"-"+s) for s in assets]+[dest/key/f"{i:03}.webp" for i in range(n)]
        if any(not f.is_file() for f in paths) or len(meta["crop"])!=n:
            raise ValueError("Missing media for "+key)
        data[key] = dict(**meta,start=m['start'],stats=m["results"],counts=m["counts"],n=m["samples"])
    template = Path(__file__).with_name('da2_history_view.html').read_text()
    page = template.replace('/*REPORT*/{}',json.dumps(data,ensure_ascii=False,allow_nan=False))
    (dest/"index.html").write_text(page)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline","cache","dest"):
        p.add_argument(field,type=Path)
    p.add_argument("clips",nargs="*")
    p.add_argument("--projection",type=Path,help="Optional matched projection control directory")
    p.add_argument("--ahead",nargs=2,type=Path,metavar=("MEDIA","REPORTS"))
    p.add_argument("--index-only",type=Path,metavar="REPORTS")
    args = p.parse_args()
    cv.setNumThreads(2)
    keys = args.clips or list(clips())
    if args.index_only:
        index(args.dest,args.index_only,args.projection,keys)
    elif args.ahead:
        for key in keys:
            export_ahead(args.baseline/key/'518',args.cache/key,args.ahead[0]/key,
                         args.ahead[1]/key,args.dest,clips()[key],key)
    else:
        for key in keys:
            extra = args.projection/key if args.projection else None
            export(args.baseline/key/'518',args.cache/key,args.dest,clips()[key],key,extra)
