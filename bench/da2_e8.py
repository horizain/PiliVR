"""Replay the E4 baseline and optional E8 motion on frozen E4 and FP32 depth.

Usage: python bench/da2_e8.py /path/to/eval_data --output e8.json
Requires the e6/test, e6/reg and e7 splits. OpenCV flow is a proxy for QCOM.
No timing or motion accuracy on the target device is inferred from this test.
"""
import argparse
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from da2_e7 import compile_gles, compile_replay, load_clip, digest, TIERS, save
from da2_replay import WITH_VOLUME, compare

LUMA = (960, 536)
BLOCKS = (120, 67)


def proxy_flow(rgb):
    gray = [cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGBA2GRAY), LUMA) for x in rgb]
    result = np.zeros((len(gray)-1, 2, *BLOCKS[::-1], 4), np.float32)
    for i, (a, b) in enumerate(zip(gray, gray[1:])):
        for k, (src, dst) in enumerate(((a, b), (b, a))):
            vec = cv2.calcOpticalFlowFarneback(src, dst, None, .5, 4, 17, 3, 5, 1.1, 0)
            result[i, k, ..., :2] = cv2.resize(vec, BLOCKS, interpolation=cv2.INTER_AREA)
    return result


def correspondences(maps, w, h):
    """Return back-projected coordinates and a fixed evaluation mask for all models."""
    grid = np.indices((h, w), dtype='f')[::-1].transpose(1, 2, 0)
    for a, b in maps:
        rev = cv2.resize(b[..., :2], (w, h))
        xy = grid + rev * np.float32([w/LUMA[0], h/LUMA[1]])
        fwd = cv2.remap(cv2.resize(a[..., :2], (w, h)), xy, None, cv2.INTER_LINEAR)
        valid = ((xy >= 0) & (xy <= [w-1, h-1])).all(axis=2)
        valid &= np.linalg.norm(fwd+rev, axis=2) < 2
        valid &= np.linalg.norm(xy-grid, axis=2) >= .6
        yield xy, valid


def metrics(candidate, reference, pairs):
    result = compare(candidate, reference)
    def residual(seq, i, xy):
        return seq[i+1] - cv2.remap(seq[i], xy, None, cv2.INTER_LINEAR)
    err, change = [], []
    for i, (xy, valid) in enumerate(pairs):
        motion = residual(candidate, i, xy)[valid]
        change.append(np.abs(motion))
        err.append(np.abs(motion-residual(reference, i, xy)[valid]))
    pixels = sum(x.size for x in change)
    result['moving_pixels'] = pixels
    result['warped_error'] = float(np.concatenate(err).mean()) if pixels else None
    result['warped_change'] = float(np.concatenate(change).mean()) if pixels else None
    return result


def normalize(fn, depth, rgba):
    n, h, w = depth.shape
    norm, filtered, disp = (np.empty_like(depth) for _ in range(3))
    states = np.empty((n, 4), 'f')
    fn(*(a.ctypes.data for a in (depth, rgba, norm, filtered, disp)), w, h, n,
       4 | WITH_VOLUME, states.ctypes.data)
    return norm, states


def render(fn, depth, rgba, states, flow=None, unfiltered=False):
    n, h, w = depth.shape
    out = np.full_like(depth, np.nan)
    assert states.shape in ((n, 3), (n, 4)) and states.dtype == np.float32 and states.flags.c_contiguous
    mode = (2 if unfiltered else 0) | (WITH_VOLUME if states.shape[1] == 4 else 0)
    args = [x.ctypes.data for x in (depth, rgba, states, out)] + [w, h, n, mode]
    if len(fn.argtypes) == 9:
        if flow is not None:
            assert flow.shape == (n-1, 2, *BLOCKS[::-1], 4)
            assert flow.flags.c_contiguous and flow.dtype == np.float32
        args.append(None if flow is None else flow.ctypes.data)
    code = fn(*args)
    if code or not np.isfinite(out).all():
        raise RuntimeError(f'GLES status {code}, check output')
    return out


def sanity(fn, baseline):
    # Known sideways pan with high-frequency luma and a slowly varying surface.
    h, w, dx = 72, 128, 3
    y, x = np.indices((h, w))
    lum = (95 + 39*np.sin(x*1.1) + 12*np.cos(y*.5)).astype('u1')
    gray = np.stack([lum, np.roll(lum, dx, axis=1)])
    rgba = np.repeat(gray[..., None], 4, axis=3)
    rgba[..., 3] = 255
    d = .5 + .23*np.sin(.06*x) + .07*np.sin(.15*y)
    depth = np.stack([d, np.roll(d, dx, axis=1)+.016*np.cos(.35*y)]).astype('f')
    state = np.array([[1,.08,0],[1,.08,0]],'f')
    flow = np.zeros((1, 2, *BLOCKS[::-1], 4), 'f')
    flow[0, 0, ..., 0] = dx*LUMA[0]/w
    flow[0, 1, ..., 0] = -dx*LUMA[0]/w
    control = render(baseline, depth, rgba, state)
    # Current diagnostics add a fourth column. Zero gain must preserve the
    # three-column replay and a flat frame must invalidate both histories.
    shaped = np.zeros((2, 4), 'f')
    shaped[:, :3] = state
    np.testing.assert_allclose(render(fn, depth, rgba, shaped), control, rtol=0, atol=2e-5)
    shaped[0] = [0, 0, 1, 0]
    recovered = render(fn, depth, rgba, shaped, flow)
    np.testing.assert_array_equal(recovered[0], 0.)
    np.testing.assert_allclose(recovered[1:], render(fn, depth[1:], rgba[1:], shaped[1:]),
                               rtol=0, atol=2e-5)
    np.testing.assert_allclose(render(fn, depth, rgba, state), control, rtol=0, atol=2e-5)
    np.testing.assert_allclose(render(fn, depth, rgba, state, np.zeros_like(flow)),
                               control, rtol=0, atol=2e-5)
    # A newly uncovered surface must not borrow depth from the old layer.
    revealed = depth.copy()
    # Use disjoint layers even after the global affine correction.
    revealed[0] = .85
    revealed[1] = .15
    np.testing.assert_allclose(render(fn, revealed, rgba, state, flow),
                               render(baseline, revealed, rgba, state), rtol=0, atol=2e-5)
    for invalid in (0, np.nan, np.inf, 200):
        bad = flow.copy()
        bad[0, 1, ..., 0] = invalid
        np.testing.assert_allclose(render(fn, depth, rgba, state, bad), control, rtol=0, atol=2e-5)
    bad = flow.copy()
    bad[0, 0] = bad[0, 1]
    np.testing.assert_allclose(render(fn, depth, rgba, state, bad), control, rtol=0, atol=2e-5)
    moved = render(fn, depth, rgba, state, flow)
    def error(disp):
        return float(np.abs(disp[1, :, 18:-15]-disp[0, :, 15:-18]).mean())
    a, b = error(control), error(moved)
    if not b < a:
        raise RuntimeError(f'Synthetic pan did not improve {a} -> {b}')
    state[1, 2] = 1
    np.testing.assert_allclose(render(fn, depth, rgba, state, flow),
                               render(baseline, depth, rgba, state), rtol=0, atol=2e-5)
    return dict(pan_e4=a, pan_e8=b)


def score(root, tmp):
    cv2.setNumThreads(1)
    cpu = compile_replay(tmp, diagnostics=True)
    baseline, renderer = compile_gles(tmp)
    fn, _ = compile_gles(tmp, motion=True)
    checks = sanity(fn, baseline)
    print('GPU tests', checks, flush=True)
    results = []
    for split in ('e6/test', 'e6/reg', 'e7'):
        for w, h in TIERS.items():
            if split == 'e7' and w != 518:
                continue
            folder = root/split/str(w)
            rows = json.loads((folder/'frames.json').read_text())
            paths = [folder/Path(f).name for f in (folder/'inputs.txt').read_text().splitlines()]
            graph = f'da2_{w}_a16'
            if len(paths) != len(rows) or not (folder/graph/'done').is_file():
                raise ValueError(f'Incomplete {folder}')
            for path, row in zip(paths, rows):
                if digest(path.read_bytes()) != row['sha256']:
                    raise ValueError(f'Changed input {path}')
            for clip in dict.fromkeys(r['clip'] for r in rows):
                rgba, maps = load_clip(folder, w, h, clip, rows, paths, [graph])
                flow = proxy_flow(rgba)
                pairs = list(correspondences(flow, w, h))
                fp, fs = normalize(cpu, maps['fp32'], rgba)
                norm, states = normalize(cpu, maps['a16'], rgba)
                ref = render(baseline, fp, rgba, fs, unfiltered=True)
                e4_raw = render(baseline, norm, rgba, states, unfiltered=True)
                e4 = render(baseline, norm, rgba, states)
                e8 = render(fn, norm, rgba, states, flow)
                np.testing.assert_array_equal(e4[0], e8[0])
                record = dict(split=split, width=w, clip=clip, frames=len(rgba),
                              fp32=metrics(ref, ref, pairs), raw=metrics(e4_raw, ref, pairs),
                              e4=metrics(e4, ref, pairs),
                              e8=metrics(e8, ref, pairs))
                results.append(record)
                print(w, clip, record['e4']['warped_error'], record['e8']['warped_error'], flush=True)
    return dict(renderer=renderer, cv2=cv2.__version__, tests=checks, results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    opts = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        save(opts.output, score(opts.root, Path(tmp)))
