"""Export 1080p-per-eye videos and frame-synchronous diagnostic crops."""
import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import tempfile

import cv2 as cv
import imageio_ffmpeg
import numpy as np

from da2_contour_eval import TRACKS, X, load, manifests, sbs

# Same source-pixel crop for every variant in a clip. No crop stabilization.
CROPS = {"walk":(656,695), "bike":(770,500), "road":(1380,690)}
TITLES = {"518":"E4 518", "448":"E4 448", "stable":"448 + 960  /  temporal"}
W,H = 560,208
SIZE = (1840,988)


@contextmanager
def movie(path,size,fps,count):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp)/"video.mp4"
        pipe = imageio_ffmpeg.write_frames(str(target),size,fps=fps,codec="libx264",
                                         quality=None,macro_block_size=1,
                                         output_params=["-preset","veryfast","-threads","2",
                                                        "-crf","13","-movflags","+faststart"])
        pipe.send(None)
        try:
            yield lambda frame: pipe.send(np.ascontiguousarray(frame))
        finally:
            pipe.close()
        sbs.decode_check(target,count,size[0]//2,size[1],fps)
        target.replace(path)


def label(image, text, x, y, scale=.65, color=(213,228,246)):
    cv.putText(image,text,(x,y),cv.FONT_HERSHEY_SIMPLEX,scale,color,1,cv.LINE_AA)


def column(frame, data, j, x, y):
    pixels, code, before = data
    xx,yy = np.arange(x,x+W), np.arange(y,y+H)
    h,w = before.shape
    grid = np.meshgrid(((xx+.5)*w/1920-.5).astype('f'),((yy+.5)*h/1080-.5).astype('f'))
    pre = cv.remap(before,*grid,cv.INTER_LINEAR)
    # Same scale for all frames/columns. The second row is measured using
    # BOTH audited inverse maps, after slope limiting and comfort compression.
    post = np.zeros((H,W),'f')
    for eye in (0,1):
        for r,k in enumerate(yy):
            dx = (code[k,eye*1920:(eye+1)*1920].astype('f')/65535-.5)*192
            post[r] += (1-2*eye)*(np.interp(xx,X+dx,X)-xx)
    for k,arr in enumerate(((pre-.5)*2,(post+12)/56)):
        gray = (np.clip(arr,0,1)*255).astype('u1')
        frame[82+k*218:82+k*218+H, j:j+W] = gray[...,None]
    for eye in (0,1):
        pos = x+eye*1920
        t = 82+(eye+2)*218
        frame[t:t+H,j:j+W] = pixels[y:y+H,pos:pos+W]
    return post


def export(root, dest, clip, *, layers=False):
    spec = json.loads(TRACKS.read_text())[clip]
    if layers:
        from da2_layers import verify
        meta = verify(root/clip,spec)
        titles = {"518":"E4 518  /  reference","split":"Foreground priority","assisted":"With RGB landmarks"}
        src = sbs.frames(meta["518"]["video"],spec["start"],spec["count"])
    else:
        meta = manifests(root/clip,spec)
        titles = TITLES
    n = spec["count"]
    cx,cy = CROPS[clip]
    dest.mkdir(exist_ok=True,parents=True)
    with ExitStack() as stack:
        preview = stack.enter_context(movie(dest/f"{clip}-compare.mp4",SIZE,5,n))
        full = {k:stack.enter_context(movie(dest/f"{clip}-{k}-sbs.mp4",(3840,1080),meta[k]["fps"],n))
                for k in ("518","split" if layers else "stable")}
        for i in range(n):
            image = np.full((SIZE[1],SIZE[0],3),(13,21,34),'u1')
            label(image,f"{clip.upper()}     {spec['start']+i:03}    /   5x slow",18,27,.6,(96,220,196))
            label(image,"Same crop  /  1:1 pixels",1555,27,.6)
            for k,title in enumerate(("RGB / diff" if layers else "Pre-limit","Stereo","Left eye","Right eye")):
                label(image,title,10,184+218*k,.67)
            label(image,"red: nearer" if layers else "surface",10,207,.55,(134,157,182))
            label(image,"-12..44 px",10,425,.53,(134,157,182))
            if layers:
                rgb,_ = next(src)
                if sbs.sha(rgb)!=meta["518"]["frames"][i]["source"]:
                    raise ValueError("Frame mismatch in overlay")
                tile = rgb[cy-H//2:cy+H//2,cx-W//2:cx+W//2]
            for j,(key,title) in enumerate(titles.items()):
                data = load(root/clip/key/f"{i:03}.npz",meta[key]["frames"][i])
                if key in full:
                    full[key](data[0])
                col = 130+570*j
                label(image,title,col,65,.8,(96,220,196) if key in ("stable","split") else (238,243,249))
                post = column(image,data,col,cx-W//2,cy-H//2)
                if layers:
                    if key=="518":
                        ref=post
                    diff=post-ref
                    alpha=.8*np.clip(np.abs(diff)/16,0,1)[...,None]
                    tone=np.where((diff>0)[...,None],(255,78,48),(30,192,252))
                    image[82:82+H,col:col+W] = (1-alpha)*tile+alpha*tone
            label(image,"PiliVR   /   E4 W8A16     +     GLES stereo     /     1920 x 1080 per eye",130,975,.55)
            preview(image)
            if i==n//2 and not cv.imwrite(str(dest/f"{clip}-compare.png"),image[:,:,::-1]):
                raise OSError("Cannot write preview")
    print(clip,n,"frames verified",flush=True)


def index(dest, reports, *, layers=False):
    data = {}
    variant = "split" if layers else "stable"
    for key in CROPS:
        for suffix in ("compare.mp4","compare.png","518-sbs.mp4",variant+"-sbs.mp4"):
            if not (dest/f"{key}-{suffix}").is_file():
                raise ValueError(f"Missing {key}-{suffix}")
        stats = json.loads((reports/key/"summary.json").read_text())
        if layers:
            sides = json.loads((reports/key/"sides.json").read_text())
            for name,row in stats["results"].items():
                row.update(sides[name])
        data[key] = {k:stats[k] for k in ("start","results")}
    page = Path(__file__).with_name("da2_contour_view.html").read_text(encoding="utf-8")
    (dest/"index.html").write_text(page.replace("/*REPORT*/{}",json.dumps(data,allow_nan=False)),
                                   encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("clips",nargs="*")
    p.add_argument("--layers",action="store_true",help="Export da2_layers.py comparisons")
    p.add_argument("--index-only",type=Path,metavar="REPORTS",
                   help="Build the offline viewer from completed exports and evaluation results")
    args = p.parse_args()
    cv.setNumThreads(2)
    if args.index_only:
        index(args.dest,args.index_only,layers=args.layers)
    else:
        for key in args.clips or CROPS:
            export(args.cache,args.dest,key,layers=args.layers)
