"""Independent safety and geometry audit of paired 518 background replays."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from da2_contour_eval import load, sbs
from da2_history import H, W, Source, edges, project

ARMS = ("518", "spatial", "temporal")
PAIR = ("index", "source", "input", "depth", "before", "shift", "conv", "cut")
OFFSETS = np.array([16, 0, -10, -18, -30, -58], dtype="f")
SCALE = 192.0 / 65535.0
BORDER = 80
OUTSIDE = ((np.arange(2 * W) % W <= BORDER) |
           (np.arange(2 * W) % W >= W - BORDER))


def original_meta(folder):
    meta = json.loads((folder / "replay.json").read_text())
    if (meta.get("width") != 518 or meta.get("variant") != "518"
            or meta.get("context") != sbs.E4_HASHES[518]
            or not isinstance(meta.get("frames"), list) or not meta["frames"]
            or "fps" not in meta or "start" not in meta or "video" not in meta):
        raise ValueError("Invalid original E4 518 replay")
    for i, row in enumerate(meta["frames"]):
        if row.get("index") != meta["start"] + i or not isinstance(row.get("cut"), bool):
            raise ValueError("Invalid original replay frame metadata")
    return meta


def arm_meta(ref, arm, name):
    if arm.get("variant") != "518":
        raise ValueError(f"Arm {name} did not preserve the 518 variant")
    for key, value in ref.items():
        if key in ("frames", "background"):
            continue
        if key not in arm or arm[key] != value:
            raise ValueError(f"Unpaired {name} metadata: {key}")
    bg = arm.get("background")
    if not isinstance(bg, dict) or bg.get("variant") != name:
        raise ValueError(f"Missing background variant {name}")
    prov = bg.get("provenance")
    if not isinstance(prov, dict) or not prov:
        raise ValueError(f"Missing background provenance {name}")
    if len(arm.get("frames", [])) != len(ref["frames"]):
        raise ValueError(f"Unpaired {name} frame count")
    for i, (a, b) in enumerate(zip(ref["frames"], arm["frames"], strict=True)):
        if any(b.get(k) != a.get(k) for k in PAIR):
            raise ValueError(f"Unpaired {name} frame {i}")
    return prov


def paired_provenance(p1, p2):
    common = set(p1) & set(p2)
    if not common:
        raise ValueError("Arm provenance has no common fields")
    for key in common:
        if key.lower() not in ("variant", "arm", "name") and p1[key] != p2[key]:
            raise ValueError(f"Unpaired arm provenance: {key}")


def load_arm(folder, i, row, before, name):
    _, code, arm_before = load(folder / f"{i:03}.npz", row)
    if code.shape != (H, 2 * W) or code.dtype != np.uint16:
        raise ValueError(f"Invalid {name} code map on frame {i}")
    if (arm_before.shape != before.shape or arm_before.dtype != before.dtype
            or not np.array_equal(arm_before, before)):
        raise ValueError(f"Changed before surface in {name} frame {i}")
    return code


class Acc:
    def __init__(self):
        self.frames = 0
        self.edges = 0
        self.bg_edges = 0
        self.fg_sum = self.edge_sum = self.par_sum = 0.0
        self.fg_n = self.edge_n = self.par_n = 0
        self.ex_sum = {d: 0.0 for d in (10, 18, 30)}
        self.ex_n = {d: 0 for d in (10, 18, 30)}
        self.changed = 0
        self.total = 0
        self.max_delta = 0.0
        self.vertical = []
        self.v_over = 0
        self.ts_pixels = 0
        self.ts_sum = 0.0
        self.ts_max = 0.0
        self.ts_changed = 0

    def merge(self, other):
        self.frames += other.frames
        self.edges += other.edges
        self.bg_edges += other.bg_edges
        self.fg_sum += other.fg_sum
        self.fg_n += other.fg_n
        self.edge_sum += other.edge_sum
        self.edge_n += other.edge_n
        self.par_sum += other.par_sum
        self.par_n += other.par_n
        for d in (10, 18, 30):
            self.ex_sum[d] += other.ex_sum[d]
            self.ex_n[d] += other.ex_n[d]
        self.changed += other.changed
        self.total += other.total
        self.max_delta = max(self.max_delta, other.max_delta)
        self.vertical.extend(other.vertical)
        self.v_over += other.v_over
        self.ts_pixels += other.ts_pixels
        self.ts_sum += other.ts_sum
        self.ts_max = max(self.ts_max, other.ts_max)
        self.ts_changed += other.ts_changed


def ratio(a, b):
    return float(a / b) if b else 0.0


def row(key, arm, acc):
    v = np.concatenate(acc.vertical) if acc.vertical else np.empty(0)
    return dict(
        key=key, arm=arm, frames=acc.frames, edges=acc.edges, bg_edges=acc.bg_edges,
        fg_change_px=ratio(acc.fg_sum, acc.fg_n),
        edge_change_px=ratio(acc.edge_sum, acc.edge_n),
        parallax_contrast_px=ratio(acc.par_sum, acc.par_n),
        reveal_excess_10_px=ratio(acc.ex_sum[10], acc.ex_n[10]),
        reveal_excess_18_px=ratio(acc.ex_sum[18], acc.ex_n[18]),
        reveal_excess_30_px=ratio(acc.ex_sum[30], acc.ex_n[30]),
        changed_pixels=acc.changed,
        changed_fraction=ratio(acc.changed, acc.total),
        temporal_vs_spatial_pixels=acc.ts_pixels,
        temporal_vs_spatial_fraction=ratio(acc.ts_pixels, acc.total),
        temporal_vs_spatial_of_changed=ratio(acc.ts_pixels, acc.ts_changed),
        temporal_vs_spatial_mean_px=ratio(acc.ts_sum, acc.ts_pixels),
        temporal_vs_spatial_max_px=acc.ts_max,
        max_delta_from_base_px=acc.max_delta,
        vertical_p99_px=float(np.percentile(v, 99)) if len(v) else 0.0,
        vertical_over_1px=acc.v_over,
    )


def audit_key(base, out, key):
    base_dir = base / key / "518"
    ref = original_meta(base_dir)
    arm_dirs = {name: out / name / key / "518" for name in ARMS[1:]}
    arm_manifests = {name: json.loads((folder / "replay.json").read_text())
                     for name, folder in arm_dirs.items()}
    arm_meta_ref = {name: arm_meta(ref, arm_manifests[name], name)
                    for name in ARMS[1:]}
    paired_provenance(arm_meta_ref["spatial"], arm_meta_ref["temporal"])
    method = arm_meta_ref["temporal"].get("method", "position")
    base_sha = sbs.sha((base_dir / "replay.json").read_bytes())
    for name, prov in arm_meta_ref.items():
        if prov.get("baseline") != base_sha:
            raise ValueError(f"Unpaired {name} provenance baseline")
    accs = {arm: Acc() for arm in ARMS}
    seen = 0
    for i, (rgb, rate) in enumerate(sbs.frames(Path(ref["video"]), ref["start"],
                                               len(ref["frames"]))):
        row_ref = ref["frames"][i]
        if rate != ref["fps"] or sbs.sha(rgb) != row_ref["source"]:
            raise ValueError(f"Original source mismatch {key} frame {i}")
        _, base_code, before = load(base_dir / f"{i:03}.npz", row_ref)
        if base_code.shape != (H, 2 * W) or base_code.dtype != np.uint16:
            raise ValueError(f"Invalid original code map {key} frame {i}")
        now = Source.make(rgb, before)
        e = edges(now, base_code)
        codes = {"518": base_code}
        changed = {}
        for name in ARMS[1:]:
            code = load_arm(arm_dirs[name], i, arm_manifests[name]["frames"][i],
                            before, name)
            codes[name] = code
            ch = code != base_code
            if ch[:, OUTSIDE].any():
                raise ValueError(f"Touch outside allowed eye border in {name} {key} frame {i}")
            changed[name] = ch
        if i == 0 or row_ref["cut"]:
            if method in ("motion", "continuity"):
                if not np.array_equal(codes["temporal"], base_code):
                    raise ValueError(f"Temporal differs from original on reset frame {key} {i}")
            elif not np.array_equal(codes["spatial"], codes["temporal"]):
                raise ValueError(f"Spatial and temporal differ on reset frame {key} {i}")

        ts = codes["temporal"].astype(np.int32) - codes["spatial"].astype(np.int32)
        ts_mask = ts != 0
        ts_pixels = int(ts_mask.sum())
        if ts_pixels:
            ts_vals = np.abs(ts[ts_mask]).astype(np.float64) * SCALE
            ts_sum, ts_max = float(ts_vals.sum()), float(ts_vals.max())
        else:
            ts_sum = ts_max = 0.0
        ts_changed = int(changed["temporal"].sum())

        n = len(e["x"])
        projs = {}
        if n:
            x, y, s = e["x"], e["y"], e["s"]
            pos = x[:, None] + s[:, None] * OFFSETS[None, :]
            yy = np.broadcast_to(y[:, None], pos.shape)
            for arm in ARMS:
                arr = np.empty((n, len(OFFSETS), 2), dtype=np.float64)
                for eye in (0, 1):
                    arr[:, :, eye] = project(codes[arm], pos, yy, eye)
                projs[arm] = arr
            remote = (x - s * 58).astype(int)
            d10 = (x - s * 10).astype(int)
            far, near = e["far"], e["near"]
            bg_ok = ((np.abs(far - now.depth[y, remote]) < 0.05) &
                     (now.depth[y, d10] < far + 0.30 * (near - far)))

        base_proj = projs.get("518")
        for arm in ARMS:
            acc = accs[arm]
            acc.frames += 1
            acc.edges += n
            acc.total += H * 2 * W
            acc.ts_pixels += ts_pixels
            acc.ts_sum += ts_sum
            acc.ts_max = max(acc.ts_max, ts_max)
            acc.ts_changed += ts_changed
            if arm != "518":
                di = codes[arm].astype(np.int32) - base_code.astype(np.int32)
                nch = int(changed[arm].sum())
                acc.changed += nch
                if nch:
                    acc.max_delta = max(acc.max_delta,
                                        float(np.abs(di).max()) * SCALE)
                    touch = changed[arm][:-1] | changed[arm][1:]
                    if touch.any():
                        vd = np.abs(di[1:] - di[:-1])[touch].astype(np.float64) * SCALE
                        acc.vertical.append(vd)
                        acc.v_over += int((vd > 1.0).sum())
            if n:
                p = projs[arm]
                fg = np.abs(p[:, 0, :] - base_proj[:, 0, :])
                edge = np.abs(p[:, 1, :] - base_proj[:, 1, :])
                acc.fg_sum += float(fg.sum())
                acc.fg_n += fg.size
                acc.edge_sum += float(edge.sum())
                acc.edge_n += edge.size
                if bg_ok.any():
                    par = (p[:, 0, 0] - p[:, 0, 1]) - (p[:, 3, 0] - p[:, 3, 1])
                    acc.par_sum += float(par[bg_ok].sum())
                    acc.par_n += int(bg_ok.sum())
                    reveal = np.where(e["eye"][:, None] == 0,
                                      p[:, :, 0], p[:, :, 1])
                    disp = reveal - pos
                    excess = np.abs(disp[:, [2, 3, 4]] - disp[:, [5]])
                    ex = excess[bg_ok]
                    for j, d in enumerate((10, 18, 30)):
                        acc.ex_sum[d] += float(ex[:, j].sum())
                        acc.ex_n[d] += ex.shape[0]
                    acc.bg_edges += int(bg_ok.sum())
        seen += 1
    if seen != len(ref["frames"]):
        raise ValueError(f"Unexpected source frame count for {key}")
    return accs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    per_key = {key: audit_key(args.base, args.out, key) for key in args.keys}
    pooled = {arm: Acc() for arm in ARMS}
    for accs in per_key.values():
        for arm in ARMS:
            pooled[arm].merge(accs[arm])
    rows = [row(key, arm, per_key[key][arm])
            for key in args.keys for arm in ARMS]
    rows.extend(row("pooled", arm, pooled[arm]) for arm in ARMS)
    args.report.mkdir(parents=True, exist_ok=True)
    with (args.report / "audit.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
