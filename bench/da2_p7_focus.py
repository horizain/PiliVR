"""Validate P7 clip changes and measure local texture effects against E4 518."""
import argparse, json
from pathlib import Path

import cv2 as cv
import numpy as np

import da2_p7_eval as p7e
from da2_p7_eval import H, W, p6e

TITLES = ("E4 518", "P7", "|P7-518| *4", "full binary mask")


def _texture(now, code, e, orig, p7):
    x, y, s, eye = (e[k] for k in ("x", "y", "s", "eye"))
    if not len(x):
        return None
    ref = x - s * 52
    far = s * (p6e.project(code, ref, y, eye) - ref)
    stable = np.abs(now.depth[y, ref] - e["far"]) < .055
    u = x[:, None] - s[:, None] * np.arange(6, 25)
    yy = np.broadcast_to(y[:, None], u.shape)
    q = u + s[:, None] * np.rint(far[:, None]).astype(int) + eye[:, None] * W
    src = q - eye[:, None] * W - s[:, None] * far[:, None]
    truth = p6e.rgb_samples(now.rgb, src.ravel(), yy.ravel()).reshape(u.shape + (3,))
    err = np.abs(np.stack([orig[yy, q], p7[yy, q]]).astype('f') - truth).mean(-1)
    limit = e["far"] + .30 * (e["near"] - e["far"])
    visible = stable[:, None] & (now.depth[yy, u] < limit[:, None])
    patch = now.rgb[yy[:, :, None], u[:, :, None] + np.arange(-3, 4)].astype('f')
    return err, visible, visible & (np.ptp(patch, axis=2).max(-1) >= 14), yy, q


def _tiles(orig, p7, mask, eye, x, y):
    diff = cv.absdiff(p7, orig)
    d4 = np.minimum(diff.astype('u2') * 4, 255).astype('u1')
    m3 = np.repeat((mask.astype('u1') * 255)[:, :, None], 3, axis=2)
    return [p7e.patch(v, eye, x, y).copy() for v in (orig, p7, d4, m3)]


def focus(base, pilot, key):
    cv.setNumThreads(1)
    from da2_p7 import Renderer

    base, pilot = Path(base), Path(pilot)
    m = p6e._manifest(base, key)
    count, renderer = len(m["frames"]), Renderer()
    refs = p7e._mesh_report(pilot, key, m, count)
    records, T = [], dict(changed=0, max_diff=0, diff_sum=0.0, changed_max=0,
                          samples=0, textured=0, base=0.0, p7=0.0,
                          tbase=0.0, tp7=0.0, improved=0, equal=0, worse=0)
    best, peak, first = -1, None, None
    for i, (rgb, rate) in enumerate(p7e.sbs.frames(m["video"], m["start"], count)):
        frame, orig, code, pre = p6e._read_frame(base / key / "518", m, i, rgb, rate)
        idx, orig_sha = frame["index"], p7e._sha(orig)
        ref = refs.get((idx, "p7"))
        if (ref is None or any(ref.get(k) != frame[k]
                               for k in ("source", "input", "depth"))):
            raise ValueError("Unpaired P7 report frame")
        try:
            reported = int(ref["mask_px"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid P7 mask count") from exc
        if reported < 0:
            raise ValueError("Invalid P7 mask count")
        row = dict(index=int(idx), changed=0, max_rgb_diff=0, mean_rgb_diff=0.0,
                   samples=0, textured_samples=0, baseline_mae=None, p7_mae=None,
                   baseline_textured_mae=None, p7_textured_mae=None,
                   improved=0, equal=0, worse=0)
        if reported == 0:
            if orig_sha != ref.get("rgb"):
                raise ValueError("Unchanged P7 hash mismatch")
            if first is None:
                first = (int(idx), orig.copy())
        else:
            now = p7e.Source.make(rgb, pre)
            e = p7e.edges(now, code)
            p7, mask, _ = renderer.render(now, code, e, orig, [], bool(frame["cut"]))
            p6e.check_image(p7)
            if p7e._sha(p7) != ref.get("rgb"):
                raise ValueError("Changed P7 hash mismatch")
            changed = np.any(p7 != orig, axis=2)
            if (not isinstance(mask, np.ndarray)
                    or not np.array_equal(mask, changed.astype('u1'))
                    or int(changed.sum()) != reported):
                raise ValueError("P7 mask mismatch")
            diff, nch = cv.absdiff(p7, orig), int(changed.sum())
            maxd = int(diff.max())
            row.update(changed=nch, max_rgb_diff=maxd,
                       mean_rgb_diff=round(float(diff[changed].astype('f').mean()), 6))
            T["changed"] += nch; T["changed_max"] = max(T["changed_max"], nch)
            T["max_diff"] = max(T["max_diff"], maxd)
            T["diff_sum"] += float(diff[changed].sum())
            tex = _texture(now, code, e, orig, p7)
            if tex is not None:
                err, visible, textured, yy, q = tex
                sel, tsel = visible & changed[yy, q], textured & changed[yy, q]
                b, n = err[0][sel], err[1][sel]
                if b.size:
                    imp, eq = int((n < b).sum()), int((n == b).sum())
                    wor = int((n > b).sum())
                    row.update(samples=int(b.size), baseline_mae=round(float(b.mean()), 6),
                               p7_mae=round(float(n.mean()), 6),
                               improved=imp, equal=eq, worse=wor)
                    T["samples"] += b.size; T["base"] += float(b.sum()); T["p7"] += float(n.sum())
                    T["improved"] += imp; T["equal"] += eq; T["worse"] += wor
                bt, nt = err[0][tsel], err[1][tsel]
                if bt.size:
                    row.update(textured_samples=int(bt.size),
                               baseline_textured_mae=round(float(bt.mean()), 6),
                               p7_textured_mae=round(float(nt.mean()), 6))
                    T["textured"] += bt.size; T["tbase"] += float(bt.sum()); T["tp7"] += float(nt.sum())
            if maxd > best:
                best = maxd
                r, c = divmod(int(diff.max(-1).argmax()), 2 * W)
                pe, px = c // W, c % W
                peak = (int(idx), pe, int(px), r, maxd, _tiles(orig, p7, changed, pe, px, r))
        records.append(row)

    reports = pilot / "reports" / key
    reports.mkdir(parents=True, exist_ok=True)
    p7e.csv_file(reports / "focus.csv", records)
    n_s, n_t = T["samples"], T["textured"]
    info = dict(frames=count, samples=n_s, textured_samples=n_t,
                baseline_mae=round(T["base"] / n_s, 6) if n_s else None,
                p7_mae=round(T["p7"] / n_s, 6) if n_s else None,
                baseline_textured_mae=round(T["tbase"] / n_t, 6) if n_t else None,
                p7_textured_mae=round(T["tp7"] / n_t, 6) if n_t else None,
                improved=T["improved"], equal=T["equal"], worse=T["worse"],
                changed_pixels=int(T["changed"]), changed_pixels_max=int(T["changed_max"]),
                max_rgb_diff=int(T["max_diff"]),
                mean_rgb_diff=(round(T["diff_sum"] / (3 * T["changed"]), 6)
                               if T["changed"] else 0.0))
    review = pilot / "review"
    review.mkdir(parents=True, exist_ok=True)
    ex, ey = W // 2, H // 2
    if peak is None:
        idx0, orig = first
        tiles = _tiles(orig, orig, np.zeros(orig.shape[:2], 'u1'), 0, ex, ey)
        headline = f"{key.upper()} frame {idx0:03} / left eye x {ex} y {ey} / no changes in clip"
        info["peak"] = dict(frame=idx0, eye=0, x=ex, y=ey, max_rgb_diff=0, no_changes=True)
    else:
        idxp, pe, px, py, dmax, tiles = peak
        headline = (f"{key.upper()} frame {idxp:03} / {'left' if pe == 0 else 'right'} eye"
                    f" x {px} y {py} / max |P7-518| {dmax}")
        info["peak"] = dict(frame=idxp, eye=pe, x=px, y=py, max_rgb_diff=dmax, no_changes=False)
    p7e.write_png(review / f"{key}-p7-peak.png", p7e.board(TITLES, headline, tiles))
    (reports / "focus.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(key, "focus", count, "frames", n_s, "samples", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    cv.setNumThreads(1)
    for key in args.keys:
        focus(args.base, args.pilot, key)


if __name__ == "__main__":
    main()
