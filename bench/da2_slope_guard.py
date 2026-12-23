"""Fast GLES guard for stock vs shoulder/balanced 518 slope stages on verified caches."""
import argparse, csv, importlib.util, json, math, tempfile
from pathlib import Path
import numpy as np
import da2_contour_eval as ev, da2_sbs as sbs, da2_slope_shoulder as shoulder, da2_slope_verify as verify

WIDTH, NAME, HEIGHT = 518, "518", sbs.TIERS[518]
PROV = ("source", "input", "depth", "rgb", "code", "before", "surface_sha", "stock_sha",
        "stock_verified", "script_sha256", "slope_h", "slope_v")
FRAME_FIELDS = ("key", "arm", "frame", "seq", "shift", "dx", "dy", "max_dx", "max_dy", "surface_p5",
                "surface_p95", "surface_range", "room_error", "border_error", "finite", "surface_changed", *PROV)
TRACK_FIELDS = ("key", "arm", "frame", "seq", "track", "preset_x", "x", "y", "near", "edge_valid",
                "source_rgb", "raw_width", "raw_offset", "raw_amp", "limited_width", "limited_offset",
                "limited_amp", "sbs_width", "sbs_offset", "sbs_amp", "left_rgb", "right_rgb", *PROV)

def number(value, what, integer=False):
    try: result = float(value)
    except (TypeError, ValueError) as exc: raise ValueError(f"Invalid {what}: {value!r}") from exc
    if not math.isfinite(result) or (integer and int(result) != result): raise ValueError(f"Invalid {what}: {value!r}")
    return int(result) if integer else result

def truth(value): return str(value).strip().lower() in ("true", "1", "yes")

def shaders(patch=shoulder.patch_header):
    text = (sbs.NATIVE / "disparity_gpu.h").read_text(encoding="utf-8")
    patched = patch(text)
    stock = [shoulder.shader_source(text, axis) for axis in ("h", "v")]
    cand = [shoulder.shader_source(patched, axis) for axis in ("h", "v")]
    if stock[0] != cand[0]: raise ValueError("Slope patch changed H shader")
    if stock[1] == cand[1]: raise ValueError("Slope patch did not change V shader")
    h, v = stock[0].encode(), cand[1].encode()
    return h, stock[1].encode(), v, {"h": sbs.sha(h), "v": sbs.sha(v)}

def load_meta(root, key):
    path = root / key / NAME / "replay.json"
    if not path.is_file(): raise ValueError(f"Missing replay cache manifest: {path}")
    meta = json.loads(path.read_text(encoding="utf-8"))
    frames = meta.get("frames") if isinstance(meta, dict) else None
    if (not isinstance(meta, dict) or meta.get("width") != WIDTH or not isinstance(frames, list) or not frames
            or type(meta.get("start")) is not int or meta["start"] < 0):
        raise ValueError(f"Expected E4 518 replay cache: {path}")
    return meta

def validate_row(row, i, start, label):
    if (not isinstance(row, dict) or type(row.get("index")) is not int or row["index"] != start + i
            or any(not isinstance(row.get(k), str) or not row[k] for k in ("source", "input", "depth", "before", "rgb", "code"))
            or any(isinstance(row.get(k), bool) or not isinstance(row.get(k), (int, float)) or not math.isfinite(row[k]) for k in ("shift", "conv"))
            or row["shift"] <= 0 or not isinstance(row.get("cut"), bool)):
        raise ValueError(f"Invalid replay frame {label}:{i}")

def validate_arrays(capture, label):
    p, c, b = capture
    if (p.shape != (1080, 3840, 3) or p.dtype != np.uint8 or c.shape != (1080, 3840) or c.dtype != np.uint16
            or b.shape != (HEIGHT, WIDTH) or b.dtype != np.float32 or not np.isfinite(b).all()):
        raise ValueError(f"Invalid replay arrays for {label}")

def load_checks(dirs, keys):
    frames, tracks = {}, {}
    for directory in dirs:
        if not directory.is_dir(): raise ValueError(f"Missing checks directory: {directory}")
        for name, target in (("frames.csv", frames), ("tracks.csv", tracks)):
            path = directory / name
            if not path.is_file():
                if name == "tracks.csv": continue
                raise ValueError(f"Missing checks {name}: {path}")
            with path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    key = row.get("key")
                    if not isinstance(key, str) or not key: raise ValueError(f"Missing string key in {path}")
                    if row.get("arm") != "base" or key not in keys: continue
                    if name == "frames.csv":
                        frame = number(row.get("frame"), f"frame in {path}", True)
                        frames.setdefault((key, frame), []).append(row)
                        continue
                    if not truth(row.get("edge_valid")): continue
                    near = (row.get("near") or "").strip().lower() if isinstance(row.get("near"), str) else ""
                    if near not in ("left", "right"): raise ValueError(f"Invalid near side in {path}")
                    frame = number(row.get("frame"), f"frame in {path}", True)
                    track = row.get("track")
                    if not isinstance(track, str) or not track: raise ValueError(f"Missing track name in {path}")
                    x, y = number(row.get("x"), f"track x in {path}"), number(row.get("y"), f"track y in {path}", True)
                    index = (key, frame, track)
                    old = target.get(index)
                    if old is not None and (number(old.get("x"), "track x") != x or number(old.get("y"), "track y", True) != y or old["near"] != near):
                        raise ValueError(f"Conflicting base track {index}")
                    target[index] = dict(row, near=near)
    return frames, tracks

def check_surface(rows, key, frame, base_row, i):
    if not rows: raise ValueError(f"Missing base check row for {key}:{frame}")
    expected = set()
    for row in rows:
        pairs = (("source", base_row["source"]), ("input", base_row["input"]), ("depth", base_row["depth"]),
                 ("prelimit_sha", base_row["before"]), ("rgb", base_row["rgb"]), ("code", base_row["code"]))
        if any(row.get(name) != value for name, value in pairs): raise ValueError(f"Mismatched check field for {key}:{frame}")
        if row.get("seq") not in (None, "") and number(row["seq"], f"seq for {key}:{frame}", True) != i:
            raise ValueError(f"Mismatched check seq for {key}:{frame}")
        sha = row.get("surface_sha")
        if not isinstance(sha, str) or not sha: raise ValueError(f"Missing check surface_sha for {key}:{frame}")
        expected.add(sha)
    if len(expected) != 1: raise ValueError(f"Conflicting check surface_sha for {key}:{frame}")
    return expected.pop()

def prov_fields(row, surface_sha, stock_sha, script_sha, shader_shas):
    return dict(source=row["source"], input=row["input"], depth=row["depth"], rgb=row["rgb"], code=row["code"],
                before=row["before"], surface_sha=surface_sha, stock_sha=stock_sha, stock_verified=True,
                script_sha256=script_sha, slope_h=shader_shas["h"], slope_v=shader_shas["v"])

def track_row(arm, key, i, frame, ref, edge, result, prov):
    return dict(key=key, arm=arm, frame=frame, seq=i, track=ref["track"], preset_x=ref.get("preset_x", ""),
                x=edge[0], y=edge[1], near=ref["near"], edge_valid=True, source_rgb=ref.get("source_rgb", ""),
                raw_width=ref.get("raw_width", ""), raw_offset=ref.get("raw_offset", ""), raw_amp=ref.get("raw_amp", ""),
                limited_width=result.get("pre_width"), limited_offset=result.get("pre_offset"),
                limited_amp=result.get("pre_amp"), sbs_width=result.get("sbs_width"),
                sbs_offset=result.get("sbs_offset"), sbs_amp=result.get("sbs_amp"),
                left_rgb=result.get("left_rgb"), right_rgb=result.get("right_rgb"), **prov)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path); parser.add_argument("cand", type=Path)
    parser.add_argument("checks", type=str); parser.add_argument("out", type=Path)
    parser.add_argument("keys", nargs="+")
    parser.add_argument("--balanced", action="store_true",
                        help="guard the balanced slope variant instead of shoulder")
    args = parser.parse_args()
    if len(set(args.keys)) != len(args.keys) or any(not k or "/" in k or "\\" in k for k in args.keys):
        raise ValueError("Invalid or duplicate key names")
    dirs = [Path(item.strip()) for item in args.checks.split(",") if item.strip()]
    if not dirs: raise ValueError("No checks directories supplied")
    check_frames, check_tracks = load_checks(dirs, set(args.keys))
    script_sha = sbs.sha(Path(__file__).read_bytes())
    patch, variant = shoulder.patch_header, "shoulder"
    if args.balanced:
        import da2_slope_balanced as balanced
        patch, variant = balanced.patch_header, "balanced"
    hsrc, stock_vsrc, cand_vsrc, shader_shas = shaders(patch)
    stock_shader_shas = {"h": shader_shas["h"], "v": sbs.sha(stock_vsrc)}

    frame_rows, track_rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        path = sbs.PLAYER / "tests" / "da2_slope_test.py"
        spec = importlib.util.spec_from_file_location("da2_slope_test_guard", path)
        if spec is None or spec.loader is None: raise RuntimeError(f"Cannot load {path}")
        slope_test = importlib.util.module_from_spec(spec); spec.loader.exec_module(slope_test)
        runner = slope_test.SlopeTest(); runner.gl = slope_test.build(Path(tmp))
        for key in args.keys:
            base_meta, cand_meta = load_meta(args.base, key), load_meta(args.cand, key)
            if len(base_meta["frames"]) != len(cand_meta["frames"]): raise ValueError(f"Mismatched frame count for {key}")
            verify.validate_pair(base_meta, cand_meta, key)
            slope = cand_meta.get("slope")
            if not isinstance(slope, dict) or slope.get("variant") != variant or slope.get("shaders") != shader_shas:
                raise ValueError(f"Invalid {variant} slope metadata for {key}")
            refs = {}
            for (ref_key, ref_frame, _), ref in check_tracks.items():
                if ref_key == key: refs.setdefault(ref_frame, []).append(ref)
            for items in refs.values(): items.sort(key=lambda row: row["track"])
            valid = {row.get("index") for row in base_meta["frames"]}
            if any(frame not in valid for frame in refs): raise ValueError(f"Track reference frame missing in {key}")
            key_tracks = 0
            for i, (rb, rc) in enumerate(zip(base_meta["frames"], cand_meta["frames"], strict=True)):
                validate_row(rb, i, base_meta["start"], f"base/{key}")
                validate_row(rc, i, cand_meta["start"], f"cand/{key}")
                for name in ("index", "source", "input", "depth", "before"):
                    if rb[name] != rc[name]: raise ValueError(f"Unpaired cache field {name} in {key}:{i}")
                if float(rb["shift"]) != float(rc["shift"]) or float(rb["conv"]) != float(rc["conv"]) or rb["cut"] != rc["cut"]:
                    raise ValueError(f"Unpaired cache metadata in {key}:{i}")
                bc = ev.load(args.base / key / NAME / f"{i:03}.npz", rb)
                cc = ev.load(args.cand / key / NAME / f"{i:03}.npz", rc)
                validate_arrays(bc, f"base/{key}:{i}"); validate_arrays(cc, f"cand/{key}:{i}")
                bpix, bcode, bbefore = bc; cpix, ccode, cbefore = cc
                if not np.array_equal(bbefore, cbefore): raise ValueError(f"Paired before surface differs in {key}:{i}")
                expected = check_surface(check_frames.get((key, rb["index"])), key, rb["index"], rb, i)
                shift = float(rb["shift"]); dx, dy = verify.limits(shift)
                runner.hsrc, runner.vsrc = hsrc, stock_vsrc
                _, _, stock = runner.gpu(bbefore, dx, dy)
                stock_metrics = verify.measure(stock, shift); stock_sha = sbs.sha(stock)
                if stock_sha != expected:
                    raise ValueError(f"Stock GPU surface hash mismatch {key}:{rb['index']}: {stock_sha} != {expected}")
                runner.hsrc, runner.vsrc = hsrc, cand_vsrc
                _, _, cand = runner.gpu(cbefore, dx, dy)
                cand_metrics = verify.measure(cand, shift); cand_sha = sbs.sha(cand)
                common = dict(key=key, frame=rb["index"], seq=i, shift=shift)
                bp = prov_fields(rb, stock_sha, stock_sha, script_sha, stock_shader_shas)
                cp = prov_fields(rc, cand_sha, stock_sha, script_sha, shader_shas)
                frame_rows += [dict(arm="base", **common, **stock_metrics, surface_changed=stock_sha != rb["before"], **bp),
                               dict(arm="cand", **common, **cand_metrics, surface_changed=cand_sha != rb["before"], **cp)]
                for ref in refs.get(rb["index"], []):
                    x = number(ref.get("x"), f"track x for {key}:{rb['index']}")
                    y = number(ref.get("y"), f"track y for {key}:{rb['index']}", True)
                    edge = (x, y, -1 if ref["near"] == "left" else 1)
                    for arm, pixels, code, surface, prov in (("base", bpix, bcode, stock, bp), ("cand", cpix, ccode, cand, cp)):
                        result = ev.silhouette((pixels, code, surface), edge)
                        if any(isinstance(v, float) and not np.isfinite(v) for v in result.values()):
                            raise ValueError(f"Nonfinite silhouette in {key}:{rb['index']}")
                        track_rows.append(track_row(arm, key, i, rb["index"], ref, edge, result, prov)); key_tracks += 1
            print(key, len(base_meta["frames"]), "frames", key_tracks, "track rows", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    verify.write_csv(args.out / "frames.csv", FRAME_FIELDS, frame_rows)
    verify.write_csv(args.out / "tracks.csv", TRACK_FIELDS, track_rows)
    print(len(frame_rows), "frame rows", len(track_rows), "track rows", flush=True)

if __name__ == "__main__":
    main()
