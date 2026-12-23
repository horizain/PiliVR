"""Compare source-aligned silhouettes and actual binocular motion before video encoding."""
import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_contour import MODES, sbs

TRACKS = Path(__file__).with_name("da2_contour_tracks.json")
RADIUS = 48
U = np.arange(-RADIUS, RADIUS+1, dtype="f")
X = np.arange(1920, dtype="f")


def manifests(root, spec):
    data = {n: json.loads((root/n/"replay.json").read_text()) for n in MODES}
    for name, m in data.items():
        w, _ = MODES[name]
        if (m["variant"] != name or m["context"] != sbs.E4_HASHES[w] or m["width"] != w
                or len(m["frames"]) != spec["count"] or m["start"] != spec["start"]):
            raise ValueError(f"Wrong E4 clip for {name}")
        if any(m[k] != data["518"][k] for k in ("fps","renderer","stereo","probe")):
            raise ValueError("Different cadence, renderer, shader or contour implementation")
        for i, row in enumerate(m["frames"]):
            if row["index"] != m["start"]+i or row["source"] != data["518"]["frames"][i]["source"]:
                raise ValueError(f"Unpaired source frame {i}")
            if w == 448 and any(row[k] != data["448"]["frames"][i][k]
                                for k in ("input","depth","shift","conv","cut")):
                raise ValueError(f"Unpaired 448 inference or normalization on frame {i}")
            if row["fold_pairs"] or row["extreme_pairs"] or row["nonlocal_rgb"]:
                raise ValueError(f"Invalid stereo warp {name} frame {i}")
            if name == "stable" and (i == 0 or row["cut"]):
                if row["rgb"] != data["guided"]["frames"][i]["rgb"]:
                    raise ValueError("Contour history leaked across reset")
    return data


def load(path, row):
    with np.load(path) as buf:
        pixels, code, before = buf["pixels"], buf["code"], buf["before"]
    if [sbs.sha(x) for x in (pixels,code,before)] != [row[k] for k in ("rgb","code","before")]:
        raise ValueError(f"Capture checksum mismatch {path}")
    return pixels, code, before


def crossings(profile, grid, minimum):
    """20%-80% width and half-height. Require positive far-to-near contrast."""
    a, b = np.median(profile[:7]), np.median(profile[-7:])
    amp = float(b-a)
    if amp < minimum:
        return None
    # Midpoint of increasing envelopes handles small fluctuations without
    # forcing a single large gradient (which would favour the guided branch).
    v = (profile-a)/amp
    mono = .5*(np.maximum.accumulate(v)+np.minimum.accumulate(v[::-1])[::-1])
    if mono[0] > .2 or mono[-1] < .8:
        return None
    left, mid, right = np.interp([.2,.5,.8], mono, grid)
    return float(right-left), float(mid), amp


def rgb_edge(rgb, track, i):
    """Snap the approximate, RGB-only annotation within a bounded search."""
    x, y = track["x"][i], track["y"]
    if x is None:
        return None
    line = rgb[y-3:y+4,x-30:x+31].mean(0)
    at = np.arange(-12,13)
    energy = np.linalg.norm(line[at+35]-line[at+25],axis=1)
    peak = np.argmax(energy * np.exp(-.5*(at/9)**2))
    if energy[peak] < 12:
        return None
    # Subpixel centroid in a neighbourhood of the peak.
    window = np.abs(at-at[peak]) <= 3
    center = x + np.average(at[window],weights=energy[window])
    return float(center), y, 1 if track["near"]=="right" else -1


def rgb_width(image, x, y, sign):
    """Project the local colour transition onto its own two endpoint colours."""
    line = image[y-3:y+4].mean(0)
    q = x+sign*np.arange(-16,17)
    color = np.stack([np.interp(q,X,c) for c in line.T],axis=1)
    axis = color[-5:].mean(0)-color[:5].mean(0)
    length = np.linalg.norm(axis)
    if length >= 24:
        c = crossings(color @ (axis/length), np.arange(-16,17), 16)
        if c is not None:
            return c[0]
    return None


def silhouette(data, edge):
    """Look up both rendered views at the same source coordinates."""
    pixels, code, before = data
    x,y,sign = edge
    before_h, before_w = before.shape
    grid = x + sign*U
    xx = (grid+.5)*before_w/1920-.5
    yy = (np.arange(y-3,y+4)+.5)*before_h/1080-.5
    raw = cv.remap(before, *np.meshgrid(xx.astype('f'),yy.astype('f')),cv.INTER_LINEAR).mean(0)
    result = {}
    def add(tag, profile, minimum):
        p = crossings(profile, U, minimum)
        if p is not None:
            width,mid,amp = p
            result.update({tag+"_width":width, tag+"_offset":sign*mid, tag+"_amp":amp})
    add("pre",raw,.025)
    projected = []
    for j, tag in enumerate(("left","right")):
        sl = slice(1920*j,1920*(j+1))
        dx = (code[y,sl].astype('f')/65535-.5)*192
        # The audit stores output-to-source. Invert it per eye first; subtraction
        # at a common output column would compare different scene points.
        out = np.interp(grid, X+dx, X)
        projected.append(out)
        width = rgb_width(pixels[:,sl],out[RADIUS],y,sign)
        if width is not None:
            result[tag+"_rgb"] = width
    # Nearer points move right in the left view, left in the right view.
    disp = projected[0]-projected[1]
    add("sbs",disp,3.)
    result["center_px"] = float(disp[RADIUS])
    return result


def correspondences(prev, now):
    """Independent RGB tracks, no predicted depth or candidate in point selection."""
    points = cv.goodFeaturesToTrack(prev, 1800, .004, 7, blockSize=7)
    if points is None:
        return np.empty((2,0,2),'f')
    options = dict(winSize=(21,21),maxLevel=3)
    dst, a, err = cv.calcOpticalFlowPyrLK(prev,now,points,None,**options)
    back, b, _ = cv.calcOpticalFlowPyrLK(now,prev,dst,None,**options)
    valid = (a[:,0]*b[:,0] > 0) & (err[:,0]<15)
    valid &= np.linalg.norm(back[:,0]-points[:,0],axis=1)<.75
    for v in (points,dst):
        valid &= (v[:,0,0]>100)&(v[:,0,0]<1820)&(v[:,0,1]>12)&(v[:,0,1]<1068)
    return np.stack([points[valid,0],dst[valid,0]])


def parallax(code, pts):
    # Bilinear row interpolation and a binary search for the output pixel.
    # The largest encodable per-eye shift is 96 pixels. All probes are interior.
    x,y = pts.T
    row = y.astype(int)
    frac = y-row
    def at(j):
        lo,hi = x-96,x+96
        for _ in range(16):
            mid = (lo+hi)*.5
            k = mid.astype(int)
            part = mid-k
            idx = k+j*1920
            def sample(r):
                return (1-part)*code[r,idx]+part*code[r,idx+1]
            off = ((sample(row)*(1-frac)+sample(row+1)*frac)/65535-.5)*192
            too_far = mid+off>x
            lo,hi = np.where(too_far,lo,mid),np.where(too_far,mid,hi)
        return (lo+hi)*.5
    return at(0)-at(1)


def csv_file(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(profiles, flows, data):
    """Only score matched points, including matched endpoints of temporal pairs."""
    matched = {}
    for row in profiles:
        matched.setdefault((row["frame"],row["track"]),{})[row["variant"]] = row
    result = {}
    for name, meta in data.items():
        frames = meta["frames"]
        stats = dict(frames=len(frames),rgb_probes=len(matched),
                     span_px=float(np.median([r["span_px"] for r in frames])),
                     visible_pairs=sum(r["visible_pairs"] for r in frames))
        for k in ("fold_pairs","extreme_pairs","nonlocal_rgb"):
            stats[k] = sum(r[k] for r in frames)
        for tag in ("pre","sbs"):
            key = tag+"_width"
            good = {k:v[name] for k,v in matched.items() if all(key in p for p in v.values())}
            stats[tag+"_valid"] = sum(key in v[name] for v in matched.values())
            stats[tag+"_paired"] = len(good)
            for prop in ("width","offset","amp"):
                k = tag+"_"+prop
                stats[k] = float(np.median([abs(v[k]) for v in good.values()])) if good else None
            delta = []
            for (i,t),r in good.items():
                if (i-1,t) not in good or any(m["frames"][i-m["start"]]["cut"] for m in data.values()):
                    continue
                k = tag+"_offset"
                delta.append(abs(r[k]-good[i-1,t][k]))
            stats[tag+"_pairs"] = len(delta)
            stats[tag+"_jitter"] = float(np.mean(delta)) if delta else None
            stats[tag+"_p90"] = float(np.percentile(delta,90)) if delta else None
        color = [v[name] for v in matched.values()
                 if all("left_rgb" in p and "right_rgb" in p for p in v.values())]
        stats["rgb_paired"] = len(color)
        for eye in ("left","right"):
            k = eye+"_rgb"
            stats[k] = float(np.median([v[k] for v in color])) if color else None
        stats["worst_rgb"] = float(np.median([max(v["left_rgb"],v["right_rgb"]) for v in color])) if color else None
        source = [v for v in color if v["source_rgb"] is not None]
        stats["source_paired"] = len(source)
        stats["source_rgb"] = float(np.median([v["source_rgb"] for v in source])) if source else None
        stats["rgb_excess"] = float(np.median([max(v["left_rgb"],v["right_rgb"])-v["source_rgb"]
                                              for v in source])) if source else None
        tracks, moving = flows[name]
        stats["lk_n"] = len(tracks)
        stats["lk_mean"] = float(np.mean(tracks)) if tracks else None
        stats["lk_p95"] = float(np.percentile(tracks,95)) if tracks else None
        stats["moving_n"] = len(moving)
        stats["moving_mean"] = float(np.mean(moving)) if moving else None
        stats["moving_p95"] = float(np.percentile(moving,95)) if moving else None
        result[name] = stats
    return result


def evaluate(root, spec, dest, *, verified=None):
    data = manifests(root,spec) if verified is None else verified
    ref = data["518"]
    flows = {n:([],[]) for n in data}
    profiles, checks = [],[]
    old = {}
    for i,(rgb,rate) in enumerate(sbs.frames(Path(ref["video"]),ref["start"],len(ref["frames"]))):
        if rate != ref["fps"] or sbs.sha(rgb) != ref["frames"][i]["source"]:
            raise ValueError("The annotated source has changed")
        points = {t["name"]:rgb_edge(rgb,t,i) for t in spec["tracks"]}
        widths = {t:rgb_width(rgb,*edge) for t,edge in points.items() if edge is not None}
        gray = cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
        pair = i>0 and not any(m["frames"][i]["cut"] for m in data.values())
        if pair:
            p,q = correspondences(prev,gray)
            moving = np.linalg.norm(p-q,axis=1) >= 4
        for name,m in data.items():
            row = m["frames"][i]
            capture = load(root/name/f"{i:03}.npz",row)
            for track, edge in points.items():
                if edge is not None:
                    profiles.append(dict(frame=row["index"],track=track,variant=name,x=edge[0],y=edge[1],
                                         source_rgb=widths[track], **silhouette(capture,edge)))
            check = dict(variant=name,**{k:v for k,v in row.items() if k not in ("crop","worst")})
            if pair and len(p):
                change = np.abs(parallax(old[name],p)-parallax(capture[1],q))
                flows[name][0].extend(change)
                flows[name][1].extend(change[moving])
                check.update(lk_n=len(p),lk_mean=float(np.mean(change)),lk_p95=float(np.percentile(change,95)),
                             moving_n=int(moving.sum()),moving_mean=float(np.mean(change[moving])) if moving.any() else None)
            checks.append(check)
            old[name] = capture[1]
        prev = gray
    stats = summarize(profiles,flows,data)
    dest.mkdir(parents=True,exist_ok=True)
    csv_file(dest/"profiles.csv",profiles)
    csv_file(dest/"frames.csv",checks)
    info = {k:ref[k] for k in ("fps","start","stereo","probe","renderer")}
    info["source_file"] = Path(ref["video"]).name
    info["graphs"] = {n:{k:data[n][k] for k in ("context","model")} for n in ("448","518") if n in data}
    if "layers" in ref:
        info["layers"] = ref["layers"]
    info["tracks"] = sbs.sha(TRACKS.read_bytes())
    info["results"] = stats
    (dest/"summary.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    for name, row in stats.items():
        print(root.name,name,*[round(row[k],3) if row[k] is not None else "-"
              for k in ("pre_width","sbs_width","sbs_offset","sbs_jitter","worst_rgb","lk_mean")],
              flush=True)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("reports",type=Path)
    parser.add_argument("clips",nargs="*")
    args = parser.parse_args()
    cv.setNumThreads(2)
    specs = json.loads(TRACKS.read_text())
    print("clip variant pre_width sbs_width abs_offset jitter worst_rgb lk_mean")
    for clip in args.clips or specs:
        evaluate(args.cache/clip,specs[clip],args.reports/clip)
