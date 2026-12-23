"""Re-run the frozen CPU projection and record visibility, without changing RGB."""
import argparse
import json
from pathlib import Path
import tempfile

import cv2 as cv
import numpy as np

from da2_history import H, W, Source, clips, load, read, sbs, verify
from da2_projection_probe import REVISION, build, check, render

OFFSETS = np.arange(-18,31)


def capture(fn, now, row, e):
    data = np.full((5,H,W),np.nan,'f')
    fn.capture(data.ctypes.data)
    rgb = render(fn,now.rgb,now.depth,row["shift"],row["conv"])
    if not np.isfinite(data).all() or data[:2].min()<0:
        raise ValueError("Missing projection maps")
    x,y,s,eye = (e[k][:,None] for k in ("x","y","s","eye"))
    # Positive s means foreground on the right, so the left eye sees a gap.
    q = x+s*OFFSETS
    shift = data[4]*.5
    far = np.median(shift[y,x-s*np.arange(22,37)],axis=1)
    near = np.median(shift[y,x+s*np.arange(16,25)],axis=1)
    return rgb,dict(weight=data[eye,y,q],depth=data[eye+2,y,q],far=far,near=near,
                    empty=np.array((data[:2,:,64:-64]==0).sum()))


def audit_clip(fn, root, dest, key):
    spec = clips()[key]
    base = root/'base'/key/'518'
    cache = root/'check'/key
    m,p2 = verify(base,cache,spec)
    if not p2['smooth'] or not p2['confirm']:
        raise ValueError('Expected the dual-observation P2 control')
    ref = json.loads((root/'projection'/key/'projection.json').read_text())
    if ref['revision']!=REVISION or ref['context']!=m['context']:
        raise ValueError("Unpaired stereo reference")
    dest.mkdir(exist_ok=False,parents=True)
    records = []
    for i,(rgb,rate) in enumerate(sbs.frames(m['video'],m['start'],spec['count'])):
        r = m['frames'][i]
        if rate!=m['fps'] or sbs.sha(rgb)!=r['source']:
            raise ValueError("Source changed")
        _,_,pre = load(base/f"{i:03}.npz",r)
        e,_ = read(cache,i,p2)
        frame,planes = capture(fn,Source.make(rgb,pre),r,e)
        if sbs.sha(frame)!=ref["hashes"][i]:
            raise ValueError("Instrumented projection changed the original")
        path = dest/f'{i:03}.npz'
        np.savez(path,**planes)
        records.append(dict(index=r['index'],source=r['source'],depth=r['depth'],rgb=ref["hashes"][i],
                            maps=sbs.sha(path.read_bytes()),p2=p2['frames'][i]['hashes']['history']))
    info = dict(revision=REVISION,context=m['context'],baseline=p2['baseline'],frames=records,
                probe=sbs.sha(Path(__file__).with_name("da2_projection_probe.py").read_bytes()),
                script=sbs.sha(Path(__file__).read_bytes()))
    (dest/'capture.json').write_text(json.dumps(info,indent=2)+'\n')
    print(key,len(records),'identical projections',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("upstream","root","dest"):
        p.add_argument(arg,type=Path)
    p.add_argument("clips",nargs="*")
    args = p.parse_args()
    cv.setNumThreads(2)
    with tempfile.TemporaryDirectory() as tmp:
        fn = build(args.upstream,Path(tmp),audit=True)
        check(fn)
        for key in args.clips or clips():
            audit_clip(fn,args.root,args.dest/key,key)
