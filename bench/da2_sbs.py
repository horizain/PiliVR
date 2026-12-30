"""Render a continuous 16:9 SDR clip through E4 and the player GLES pipeline."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import cv2 as cv
import numpy as np

from da2_qnn import TIERS, check_context, save

PLAYER = Path(__file__).resolve().parents[1] / "player"
NATIVE = PLAYER / "native"
sys.path.insert(0, str(PLAYER))
from model_assets import E4_HASHES


def sha(data):
    return hashlib.sha256(data).hexdigest()


def section(text, start, end):
    offset = text.index(start)
    return text[offset:text.index(end, offset)]


def shader(text, name):
    src = section(text, name+'=program(R"glsl(', ')glsl"').split('R"glsl(', 1)[1]
    token = "// PILI_PROJECTED_LAYERS"
    if token in src:
        shared = (NATIVE / "projected_layers.h").read_text()
        layers = section(shared, 'kProjectedLayers[]=R"glsl(', ')glsl"').split('R"glsl(', 1)[1]
        src = src.replace(token, layers, 1)
    return src


def build(tmp, *, layers=False):
    os.environ.setdefault("EGL_PLATFORM", "surfaceless")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    common = (NATIVE / "common.h").read_text()
    video = (NATIVE / "video.h").read_text()
    gpu = (NATIVE / "disparity_gpu.h").read_text()
    (tmp / "disparity_gpu.h").write_text(gpu.replace('#include "common.h"', ''))
    # Keep the projector beside the host-adapted GPU header. Otherwise its
    # quoted include loads the Android header again from the native tree.
    (tmp / "stereo_projector.h").write_text((NATIVE / "stereo_projector.h").read_text())
    # Use exactly the app's full-screen triangle, sampler state and shaders.
    code = section(common, "inline void glcheck(", "struct Env {")
    code += section(common, "inline GLuint program(", '#include "panel_geometry.h"')
    for name in ("reduce2d", "stereo2d", "intermediate"):
        code += f'const char* {name}Src=R"glsl({shader(video,name)})glsl";\n'
    # Run a separate diagnostic pass after the untouched app shader.
    fs = shader(video,"stereo2d")
    audit = fs.replace("color=vec4(outRgb,1.);", """
    float strain=abs(dFdx(finalX)/max(dFdx(uv.x),1.e-6)-1.);
    float code=floor(clamp(.5+10.*(finalX-uv.x),0.,1.)*65535.+.5);
    color=vec4(strain,floor(code/256.)/255.,mod(code,256.)/255.,edgeMask);
    """)
    if "color=vec4(strain" not in audit:
        raise RuntimeError("Update stereo audit shader anchors")
    # The player returns the unwarped movie early on missing/flat depth.
    # Emit zero strain and the 16-bit center code for that diagnostic path.
    if "color=vec4(texture(movie,p).rgb,1.);" not in audit:
        raise RuntimeError("Update flat-frame audit shader anchor")
    audit = audit.replace("color=vec4(texture(movie,p).rgb,1.);",
                          "color=vec4(0.,128./255.,0.,1.);")
    code += f'const char* auditSrc=R"glsl({audit})glsl";\n'
    (tmp / "generated.h").write_text(code)
    # Host lacks Android external image producers. Only change the overlay
    # sampler target. GL blend state and both viewports are shared with Android.
    overlay_src = (NATIVE/"caption_gl.h").read_text()
    overlay_src = overlay_src.replace('#include "common.h"', "")
    overlay_src = overlay_src.replace("#extension GL_OES_EGL_image_external_essl3 : require", "")
    overlay_src = overlay_src.replace("samplerExternalOES","sampler2D").replace("GL_TEXTURE_EXTERNAL_OES","GL_TEXTURE_2D")
    (tmp/"caption_gl.h").write_text(overlay_src)
    lib = tmp / "sbs.so"
    source = "Da2Layers.cpp" if layers else "Da2Sbs.cpp"
    subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-I", str(tmp),
                    "-I", str(NATIVE), str(PLAYER / "tests" / source), "-o", str(lib),
                    "-lEGL", "-lGLESv2"], check=True)
    gl = ct.CDLL(str(lib))
    gl.renderer.restype = ct.c_char_p
    gl.reduceRgb.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
    gl.startReplay.argtypes = [ct.c_int]*4
    gl.protectText.argtypes = [ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p]
    gl.renderFrame.argtypes = [ct.c_void_p]*8
    gl.checkEyes.argtypes = []
    gl.checkLumaHistory.argtypes = [ct.c_int, ct.c_int]
    gl.checkMidpoint.argtypes = []
    gl.stopReplay.restype = None
    if not gl.renderer():
        raise RuntimeError("GLES 3.1 context unavailable")
    return gl


def frames(path, start, count):
    cap = cv.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {path}")
        fps = cap.get(cv.CAP_PROP_FPS)
        if not 0 < fps <= 240:
            raise ValueError("Invalid source fps")
        for _ in range(start):
            if not cap.grab():
                raise EOFError("Start past end of video")
        for _ in range(count):
            ok, bgr = cap.read()
            if not ok:
                raise EOFError("Insufficient video frames")
            h, w = bgr.shape[:2]
            if w*9 != h*16:
                raise ValueError("Only uncropped 16:9 video is supported")
            if (w,h) != (1920,1080):
                bgr = cv.resize(bgr, (1920,1080), interpolation=cv.INTER_LINEAR)
            yield cv.cvtColor(bgr, cv.COLOR_BGR2RGB), fps
    finally:
        cap.release()


def prepare(args, gl):
    dest = args.work.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    w, h = args.width, TIERS[args.width]
    inputs, rows = [], []
    for i, (rgb, fps) in enumerate(frames(args.video, args.start, args.count)):
        small = np.empty((h, w, 3), 'u1')
        if gl.reduceRgb(rgb.ctypes.data, small.ctypes.data, w, h):
            raise RuntimeError("GLES reduction failed")
        box = np.zeros(4,"i")
        if args.protect_captions:
            gl.protectText(small.ctypes.data,w,h,box.ctypes.data)
        path = dest / f"{i:05}.raw"
        small.tofile(path)
        inputs.append(str(path))
        rows.append(dict(index=args.start+i, source=sha(rgb), input=sha(small), box=box.tolist()))
    (dest / "inputs.txt").write_text("\n".join(inputs)+"\n")
    graph = f"da2_{w}_a16"
    model = args.e4.resolve() / graph
    check_context(model / "context.json", graph, w, h)
    ctx = sha((model / (graph + "_htp_v69.bin")).read_bytes())
    if ctx != E4_HASHES[w]:
        raise ValueError("E4 context hash mismatch")
    lib = model / f"libs/x86_64-linux-clang/lib{graph}.so"
    backend = Path(os.environ["QNN_SDK_ROOT"]) / "lib/x86_64-linux-clang/libQnnHtp.so"
    cmd = ["qnn-net-run", "--backend", str(backend), "--model", str(lib),
           "--config_file", "backend.json", "--input_list", str(dest/"inputs.txt"),
           "--use_native_input_files", "--output_dir", str(dest/"qnn")]
    (dest / "command.sh").write_text("cd "+shlex.quote(str(model))+"\n"+shlex.join(cmd)+"\n")
    save(dest / "frames.json", dict(video=str(args.video.resolve()), fps=fps, width=w,
         start=args.start, frames=rows, context=ctx, model=sha(lib.read_bytes())))
    print("E4 x86 HTP", graph, len(rows), "frames", flush=True)
    with (dest / "run.log").open("w") as log:
        subprocess.run(cmd, cwd=model, stdout=log, stderr=subprocess.STDOUT, check=True)
    for i, row in enumerate(rows):
        raw = (dest / f"qnn/Result_{i}/depth_map.raw").read_bytes()
        if len(raw) != 4*w*h or not np.isfinite(np.frombuffer(raw,"<f4")).all():
            raise ValueError(f"Invalid QNN output at {i}")
        row["depth"] = sha(raw)
    save(dest / "frames.json", json.loads((dest/"frames.json").read_text()) | {"frames":rows})


def measure(audit, frame, rgb, crop_path):
    """One row per frame. Analyze adjacent pixels within each eye, never across the seam."""
    h, full_w = audit.shape[:2]
    w = full_w // 2
    data = audit.reshape(h, 2, w, 4)
    strain = data[...,0]
    code = data[...,1].astype("i")*256 + data[...,2]
    # 16-bit encoding of signed UV offsets in [-.05,.05]. Error <= .003 px at 1920.
    dx = np.diff(code, axis=2)*(w/655350.) + 1.
    visible = (data[...,3][:,:,:-1] == 255) & (data[...,3][:,:,1:] == 255)
    folds = (dx < -.005) & visible
    severe = ((dx < .5) | (dx > 2.)) & visible
    # Highest concentration of horizontal distortion in an interior window, separate from borders.
    heat = strain.max(axis=1).copy()
    heat[:, :w//24] = heat[:, -w//24:] = 0
    _, peak, _, (x,y) = cv.minMaxLoc(cv.boxFilter(heat, cv.CV_32F, (64,64)))
    x = int(np.clip(x,160,w-160))
    y = int(np.clip(y,108,h-108))
    if crop_path:
        src = cv.resize(rgb, (w,h)) if w != 1920 else rgb
        tiles = [src,frame[:,:w],frame[:,w:],cv.applyColorMap(heat,cv.COLORMAP_INFERNO)[:,:,::-1]]
        strip = np.hstack([im[y-108:y+108,x-160:x+160] for im in tiles])
        if not cv.imwrite(str(crop_path), strip[:,:,::-1]):
            raise OSError(crop_path)
    yy, eye, xx = map(int,np.unravel_index(np.argmin(np.where(visible,dx,10)), dx.shape))
    if crop_path:
        cx,cy = int(np.clip(xx,160,w-160)), int(np.clip(yy,108,h-108))
        strip = np.hstack([im[cy-108:cy+108,cx-160:cx+160] for im in tiles])
        if not cv.imwrite(str(crop_path.with_suffix(".edge.png")),strip[:,:,::-1]):
            raise OSError(crop_path)
    inner = folds[:, :, w//20:-w//20]
    return dict(worst=[eye,xx,yy], inner_fold_pairs=int(inner.sum()), fold_pairs=int(folds.sum()), extreme_pairs=int(severe.sum()),
                visible_pairs=int(visible.sum()), strain_over_10pct=int((strain>=26).sum()),
                peak_strain=float(peak/255), crop=[x,y], min_dx=float(dx[visible].min()),
                max_dx=float(dx[visible].max()))


def decode_check(path, n, w, h, fps):
    cap = cv.VideoCapture(str(path))
    try:
        if abs(cap.get(cv.CAP_PROP_FPS)-fps) > .01:
            raise ValueError("Incorrect output cadence")
        for i in range(n):
            ok, img = cap.read()
            if not ok or img.shape != (h,2*w,3):
                raise ValueError(f"Invalid output at {i}")
        if cap.grab():
            raise ValueError("Extra output frames")
    finally:
        cap.release()


def render(args, gl):
    import imageio_ffmpeg
    info = json.loads((args.work/"frames.json").read_text())
    w, W = info["width"], args.eye
    h, H = TIERS[w], W*9//16
    records = info["frames"]
    if info["context"] != E4_HASHES[w] or not records or not all("depth" in row for row in records):
        raise ValueError("Missing completed E4 inference")
    dest = args.output
    if dest.suffix.lower() != ".mp4" or dest.resolve() == Path(info["video"]).resolve():
        raise ValueError("Choose a separate MP4 output file")
    if dest.with_suffix(".json").resolve() == (args.work/"frames.json").resolve():
        raise ValueError("Output sidecar would overwrite the inference manifest")
    dest.parent.mkdir(parents=True, exist_ok=True)
    crops = dest.with_suffix(".crops")
    if args.audit:
        crops.mkdir(exist_ok=True)
    if args.dump_rgb:
        args.dump_rgb.mkdir(exist_ok=True,parents=True)
    target = np.empty((H,2*W,4), 'u1')
    audit = np.empty_like(target) if args.audit else None
    values = np.empty(3, 'f')
    results = []
    if args.srt:
        from sbs_subtitles import Subtitles
        subs = Subtitles(args.srt,args.font)
    fps = info["fps"]
    source = frames(Path(info["video"]), info["start"], len(records))
    if gl.checkEyes() or gl.startReplay(w,h,W,args.audit):
        raise RuntimeError("GLES setup failed")
    try:
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            temp = Path(tmp) / "video.mp4"
            cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v","error","-f","rawvideo","-pix_fmt","rgb24",
                   "-s",f"{2*W}x{H}","-r",str(fps),"-i","pipe:0","-c:v","libx264","-threads","3",
                   "-preset","veryfast","-crf","14","-pix_fmt","yuv420p","-movflags","+faststart",str(temp)]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
                for i, (rgb, rate) in enumerate(source):
                    row = records[i]
                    small = np.fromfile(args.work/f"{i:05}.raw","u1").reshape(h,w,3)
                    raw = np.fromfile(args.work/f"qnn/Result_{i}/depth_map.raw","<f4").reshape(h,w)
                    if (rate != fps or row["index"] != i+info["start"] or row["source"] != sha(rgb)
                        or row["input"] != sha(small) or row["depth"] != sha(raw)):
                        raise ValueError(f"Frame {i} has mismatched RGB, input or depth")
                    box = np.array(row.get("box",[0]*4),dtype="i")
                    if box.shape != (4,) or (box.any() and not (0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h)):
                        raise ValueError("Invalid subtitle bounds")
                    layer = subs.at(round(row["index"]*1000/fps)) if args.srt else None
                    if gl.renderFrame(rgb.ctypes.data, small.ctypes.data, raw.ctypes.data, target.ctypes.data,
                                      audit.ctypes.data if args.audit else None, values.ctypes.data, box.ctypes.data,
                                      layer.ctypes.data if layer is not None else None):
                        raise RuntimeError(f"Render failed {i}")
                    frame = np.ascontiguousarray(target[::-1,:,:3])
                    if args.dump_rgb:
                        frame.tofile(args.dump_rgb/f"{i:05}.rgb")
                    result = dict(index=row["index"], rgb=sha(frame), shift=float(values[0]),
                                  conv=float(values[1]), cut=bool(values[2]),box=box.tolist(),
                                  soft=layer is not None)
                    if box.any():
                        l,t,r,b = (box*np.array([W/w,H/h,W/w,H/h])).astype(int)
                        left,right = frame[t:b,l:r],frame[t:b,W+l:W+r]
                        result["patch_lr_mae"] = float(cv.absdiff(left,right).mean())
                    if args.audit:
                        result.update(measure(audit[::-1], frame, rgb, crops/f"{i:05}.png"))
                    results.append(result)
                    proc.stdin.write(frame.tobytes())
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("ffmpeg failed")
            decode_check(temp,len(records),W,H,fps)
            temp.replace(dest)
    finally:
        gl.stopReplay()
    save(dest.with_suffix(".json"), dict(renderer=gl.renderer().decode(),eye=W,fps=fps,
         graph=info["context"],shader=sha(shader((NATIVE/"video.h").read_text(),"stereo2d").encode()),
         frames=results))
    print(dest, len(results), "frames", 2*W, H, fps, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("infer")
    p.add_argument("video", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--e4", type=Path, required=True)
    p.add_argument("--width", type=int, choices=[448,518], default=518)
    p.add_argument("--protect-captions",action="store_true")
    p.add_argument("--count", type=int, default=25)
    p.add_argument("--start", type=int, default=0)
    p = sub.add_parser("render")
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--dump-rgb",type=Path, help="Optional pre-encode, top-row-first raw SBS RGB directory")
    p.add_argument("--srt",type=Path, help="UTF-8 SubRip cues in original video time")
    p.add_argument("--font",type=Path,help="Font with the required glyphs for --srt")
    p.add_argument("--eye", type=int, choices=[960,1280,1920,2400], default=1920)
    p.add_argument("--audit", action="store_true", help="Write per-frame warp metrics and worst-distortion crops")
    sub.add_parser("test")
    args = parser.parse_args()
    cv.setNumThreads(2)
    with tempfile.TemporaryDirectory() as tmp:
        gl = build(Path(tmp))
        if args.action == "infer":
            if args.start < 0 or args.count < 1:
                parser.error("Choose nonnegative start and positive count")
            prepare(args, gl)
        elif args.action == "render":
            render(args, gl)
        else:
            if gl.checkEyes():
                raise RuntimeError("Stereo orientation failed")
            print("PASS eye order, vertical orientation, zero disparity, known depth", gl.renderer())


if __name__ == "__main__":
    main()
