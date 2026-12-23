#!/usr/bin/env python3
"""Compare matched da2_depth_stages base/candidate metrics; diagnostics only."""
import argparse, csv, json
from pathlib import Path
import numpy as np

SUMMARY = ("context", "stereo", "probe", "fps", "frames", "script_sha256", "tracks_sha256")
HASHES = ("source", "input", "depth", "before")
TRACK_FIELDS = ("preset_x", "x", "y", "near", "edge_valid", "source_rgb", "raw_width",
                "raw_offset", "raw_amp", "pre_width", "pre_offset", "pre_amp")
ACC_KEYS = ("n", "support", "stationary", "w", "u_px", "a_px", "u_norm", "a_norm", "sw", "su_px", "sa_px", "su_norm", "sa_norm")
TEMPORAL_FIELDS = ["key"] + [f"{arm}_{m}" for arm in ("base", "cand") for m in (
    "n", "support", "stationary", "sbs_aligned_px", "sbs_unaligned_px", "sbs_aligned_pct", "sbs_unaligned_pct",
    "stationary_sbs_aligned_px", "stationary_sbs_unaligned_px", "stationary_sbs_aligned_pct", "stationary_sbs_unaligned_pct")]
CONTOUR_FIELDS = (
    "key base_count cand_count base_sbs_width cand_sbs_width base_sbs_abs_offset cand_sbs_abs_offset base_sbs_amp cand_sbs_amp "
    "base_sbs_offset_change cand_sbs_offset_change base_change_pairs cand_change_pairs base_rgb_count cand_rgb_count "
    "base_source_rgb cand_source_rgb base_wider_rgb cand_wider_rgb base_narrower_rgb cand_narrower_rgb wider_improved").split()

def fail(msg): raise SystemExit(msg)
def rows_of(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))
def num(s):
    if s is None or s == "": return None
    v = float(s)
    return v if np.isfinite(v) else None
def integer(s): v = num(s); return None if v is None else int(v)
def truth(s): return str(s).strip().lower() in ("true", "1")
def mean(vals):
    vals = [v for v in vals if v is not None]; return float(np.mean(vals)) if vals else None
def ratio(a, b): return a / b if b else None
def write_csv(path, fields, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n"); w.writeheader(); w.writerows(rows)

def check_summary(sb, sc, key):
    if any(k not in sb or k not in sc or sb[k] != sc[k] for k in SUMMARY): fail(f"{key}: summary mismatch")
    fb, fc = sb.get("frame_hashes"), sc.get("frame_hashes")
    if not isinstance(fb, list) or not isinstance(fc, list) or len(fb) != sb["frames"] or len(fc) != sb["frames"]: fail(f"{key}: frame hash count mismatch")
    for i, (a, b) in enumerate(zip(fb, fc)):
        if any(k not in a or k not in b or a[k] != b[k] for k in HASHES): fail(f"{key}: frame hash mismatch {i}")
def check_pairs(bp, cp, key):
    if len(bp) != len(cp): fail(f"{key}: pair row count mismatch")
    for i, (a, b) in enumerate(zip(bp, cp)):
        if any(a.get(k) != b.get(k) for k in ("prev_frame", "frame", "correspondences", "support", "stationary", "status")): fail(f"{key}: pair mismatch {i}")
def index_tracks(rows, key):
    out = {(integer(r.get("frame")), r.get("track")): r for r in rows}
    if len(out) != len(rows): fail(f"{key}: duplicate track row")
    return out
def check_tracks(bt, ct, key):
    b, c = index_tracks(bt, key), index_tracks(ct, key)
    if b.keys() != c.keys() or any(b[i].get(k) != c[i].get(k) for i in b for k in TRACK_FIELDS):
        fail(f"{key}: track rows differ or mismatch")

def new_acc(): return {k: 0 for k in ACC_KEYS}
def add_row(acc, r):
    if r.get("status") != "ok": return
    support, rng = integer(r.get("support")), num(r.get("sbs_range"))
    un, al = num(r.get("sbs_unaligned_mean")), num(r.get("sbs_aligned_mean"))
    if not support or support <= 0 or rng is None or un is None or al is None: return
    acc["n"] += 1; acc["support"] += support; acc["w"] += support
    acc["u_px"] += support * un * rng; acc["a_px"] += support * al * rng
    acc["u_norm"] += support * un; acc["a_norm"] += support * al
    stat = integer(r.get("stationary"))
    su, sa = num(r.get("stationary_sbs_unaligned_mean")), num(r.get("stationary_sbs_aligned_mean"))
    if stat and stat > 0 and su is not None and sa is not None:
        acc["stationary"] += stat; acc["sw"] += stat
        acc["su_px"] += stat * su * rng; acc["sa_px"] += stat * sa * rng
        acc["su_norm"] += stat * su; acc["sa_norm"] += stat * sa
def add_acc(dst, src):
    for k in dst: dst[k] += src[k]
def temporal_row(label, base, cand):
    out = {"key": label}
    for prefix, a in (("base", base), ("cand", cand)):
        out[prefix + "_n"], out[prefix + "_support"], out[prefix + "_stationary"] = a["n"], a["support"], a["stationary"]
        for name, w, px, x in (("sbs_aligned", "w", "a_px", "a_norm"), ("sbs_unaligned", "w", "u_px", "u_norm"),
                               ("stationary_sbs_aligned", "sw", "sa_px", "sa_norm"), ("stationary_sbs_unaligned", "sw", "su_px", "su_norm")):
            out[f"{prefix}_{name}_px"] = ratio(a[px], a[w])
            out[f"{prefix}_{name}_pct"] = None if not a[w] else 100.0 * a[x] / a[w]
    return out

def paired_tracks(bt, ct, key):
    b, c = index_tracks(bt, key), index_tracks(ct, key)
    return {i: (b[i], c[i]) for i in sorted(b) if truth(b[i].get("common_valid")) and truth(c[i].get("common_valid"))}
def pair_set(rows): return {(integer(r.get("prev_frame")), integer(r.get("frame"))) for r in rows}
def field_values(rows, side, field, transform=None):
    idx = 0 if side == "b" else 1
    out = [num(p[idx].get(field)) for p in rows]
    return [transform(v) if transform else v for v in out if v is not None]
def contour_stats(groups):
    rows, changes = [], {"b": [], "c": []}
    for paired, pairs in groups:
        rows.extend(paired.values())
        tracks = {}
        for (f, t), bc in paired.items(): tracks.setdefault(t, []).append((f, bc))
        for t in sorted(tracks):
            items = sorted(tracks[t], key=lambda x: x[0])
            for (pf, (pb, pc)), (f, (b, c)) in zip(items, items[1:]):
                if f != pf + 1 or (pf, f) not in pairs: continue
                for side, prev, cur in (("b", pb, b), ("c", pc, c)):
                    pv, cv = num(prev.get("sbs_offset")), num(cur.get("sbs_offset"))
                    if pv is not None and cv is not None: changes[side].append(abs(cv - pv))
    rgb = [tuple(num(p.get(k)) for p in (b, c) for k in ("source_rgb", "left_rgb", "right_rgb")) for b, c in rows]
    rgb = [v for v in rgb if None not in v]
    wide = lambda p: max(p[1], p[2]); narrow = lambda p: min(p[1], p[2])
    br, cr = [p[:3] for p in rgb], [p[3:] for p in rgb]
    out = {"base_count": len(rows), "cand_count": len(rows),
           "base_change_pairs": len(changes["b"]), "cand_change_pairs": len(changes["c"]),
           "wider_improved": sum(abs(wide(cp) - cp[0]) < abs(wide(bp) - bp[0]) for bp, cp in zip(br, cr))}
    for prefix, side, rg in (("base", "b", br), ("cand", "c", cr)):
        out[prefix + "_sbs_offset_change"] = mean(changes[side])
        out[prefix + "_rgb_count"] = len(rgb)
        out[prefix + "_source_rgb"] = mean([p[0] for p in rg])
        out[prefix + "_wider_rgb"] = mean([wide(p) for p in rg])
        out[prefix + "_narrower_rgb"] = mean([narrow(p) for p in rg])
        for name, field, fn in (("width", "sbs_width", None), ("abs_offset", "sbs_offset", abs), ("amp", "sbs_amp", None)):
            out[prefix + "_sbs_" + name] = mean(field_values(rows, side, field, fn))
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_metrics", type=Path); parser.add_argument("cand_metrics", type=Path)
    parser.add_argument("out", type=Path); parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    temporal, contours, groups = [], [], {}
    total = {"base": new_acc(), "cand": new_acc()}
    for key in args.keys:
        bdir, cdir = args.base_metrics / key, args.cand_metrics / key
        sb, sc = (json.loads((d / "summary.json").read_text()) for d in (bdir, cdir))
        check_summary(sb, sc, key)
        bp, cp = rows_of(bdir / "pairs.csv"), rows_of(cdir / "pairs.csv")
        check_pairs(bp, cp, key)
        accs = {"base": new_acc(), "cand": new_acc()}
        for side, rows in (("base", bp), ("cand", cp)):
            for row in rows: add_row(accs[side], row)
            add_acc(total[side], accs[side])
        temporal.append(temporal_row(key, accs["base"], accs["cand"]))
        btp, ctp = bdir / "tracks.csv", cdir / "tracks.csv"
        if btp.exists() != ctp.exists(): fail(f"{key}: tracks.csv missing on one side")
        if btp.exists():
            bt, ct = rows_of(btp), rows_of(ctp); check_tracks(bt, ct, key)
            groups[key] = (paired_tracks(bt, ct, key), pair_set(bp))
            contours.append({"key": key, **contour_stats([groups[key]])})
    temporal.append(temporal_row("total", total["base"], total["cand"]))
    if "bike" in groups and "walk" in groups:
        contours.append({"key": "person", **contour_stats([groups["bike"], groups["walk"]])})
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "temporal.csv", TEMPORAL_FIELDS, temporal)
    write_csv(args.out / "contours.csv", CONTOUR_FIELDS, contours)

if __name__ == "__main__":
    try: main()
    except (OSError, ValueError, KeyError) as exc: raise SystemExit(f"error: {exc}")
