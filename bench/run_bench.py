"""Deploy and run a single-device PICO benchmark. No APK or power-setting changes."""
import argparse
import datetime as dt
import json
from pathlib import Path
import re
import subprocess
import numpy as np
from export_models import ROOT, CACHE, POC, SIZES, dims

ADB = ROOT / ".tools/platform-tools/adb.exe"
REMOTE = "/data/local/tmp/pilivr_depth_bench_1"
RAW = ROOT / "results"
MODELS = [f"{family}_{w}" for family in SIZES for w,_ in SIZES[family]]

def adb(*args, limit=240, check=True):
    return subprocess.run([ADB, "-d", *args], capture_output=True, text=True, encoding="utf8",
                          errors="replace", check=check, timeout=limit)

def shell(cmd, **kwargs):
    return adb("shell", cmd, **kwargs)

def setup():
    m = shell("getprop ro.product.model").stdout.strip()
    if m != "A9210":
        raise RuntimeError(f"Expected one USB Pico A9210, found {m}")
    shell(f"mkdir -p {REMOTE}")
    RAW.mkdir(exist_ok=True)

def push(src, name=None):
    assert Path(src).is_file(), src
    dest = name or Path(src).name
    assert re.fullmatch(r"[A-Za-z0-9_.-]+",dest) and dest not in (".","..")
    adb("push","--sync",str(src),f"{REMOTE}/{dest}")

def deploy_runtime():
    setup()
    for src in [ROOT/".tools/ort/jni/arm64-v8a/libonnxruntime.so",
                ROOT/".tools/ncnn-20261020-android-vulkan-shared/arm64-v8a/lib/libncnn.so"]:
        push(src)

def deploy():
    deploy_runtime()
    for src in [CACHE/"depthbench",CACHE/"one.rgb",CACHE/"tum.rgb"]:
        push(src)
    shell(f"chmod 755 {REMOTE}/depthbench")

def state():
    r = shell("dumpsys power | grep mWakefulness=; dumpsys battery | grep -E 'level:|temperature:|USB powered:'; "
              "dumpsys thermalservice | grep -E 'Thermal Status|mName=GPU[0-9]|mName=CPU[0-9]' | head -15").stdout
    def value(pattern, default=None):
        m = re.search(pattern,r)
        return m.group(1) if m else default
    def peak(kind):
        v = [float(n) for n in re.findall(r"mValue=([0-9.]+), mType=\d+, mName="+kind+r"\d+",r)]
        return max(v) if v else None
    return dict(time=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                wake=value(r"mWakefulness=(\w+)"),battery=int(value(r"level: (\d+)", "-1")),
                plugged=value(r"USB powered: (\w+)"), thermal=int(value(r"Thermal Status: (\d+)", "-1")),
                max_cpu_c=peak("CPU"),max_gpu_c=peak("GPU"))

def device_model(model,backend):
    if backend in ("ort","xnn","nnapi"):
        family=model.split("_")[0]
        if family=="da2":
            push(POC/"depth_anything_v2_small.onnx","da2.onnx")
        elif family=="da3":
            push(POC/"da3/model.onnx","da3.onnx")
            push(POC/"da3/model.onnx_data")
        else:
            raise ValueError("No ONNX export for ZipDepth")
        return family
    for ext in (".ncnn.param",".ncnn.bin"):
        push(CACHE/(model+ext))
    return model

def identify(model, backend, threads, tag):
    assert model in MODELS and backend in ("vk","cpu","cpu32","vk32","vkmix","ort","nnapi","xnn")
    assert re.fullmatch("[a-zA-Z0-9_-]+",tag)
    return f"{model}_{backend}_t{threads}_{tag}"

def run(model,backend="vk",threads=2,frames=240,warmup=12,rate=0,dump=True,tag="tum",wake=False):
    w,h = dims(model)
    name = identify(model,backend,threads,tag)
    print("Running",name,flush=True)
    m = device_model(model,backend)
    if wake and state()["wake"] != "Awake":
        shell("input keyevent KEYCODE_WAKEUP")
    before = state()
    if before["thermal"] >= 3 or 0 <= before["battery"] < 12:
        raise RuntimeError(f"Device too warm or battery too low for next run {before}")
    cmd = (f"cd {REMOTE} && LD_LIBRARY_PATH=. ./depthbench {backend} {m} {w} {h} {threads} "
           f"tum.rgb 640 360 {warmup} {frames} {'depth.f32' if dump else '-'} {rate}")
    r = shell(cmd,limit=max(240,frames+60),check=False)
    after = state()
    if r.returncode or "i,frame,start_ms" not in r.stdout:
        raise RuntimeError(f"{name} failed {r.returncode}: {r.stderr[-1300:]} {r.stdout[-200:]}")
    csv = RAW/(name+".csv")
    csv.write_text(r.stdout)
    t = np.genfromtxt(csv,delimiter=",",names=True)
    t = t[t["i"]>=0]
    assert len(t)==frames and np.array_equal(t["i"],np.arange(frames))
    latency=t["finish_ms"]-t["start_ms"]
    if dump:
        dst=CACHE/(name+".f32")
        adb("pull",REMOTE+"/depth.f32",str(dst))
        assert dst.stat().st_size==w*h*frames*4
    def p(v):
        return [round(float(n),3) for n in np.percentile(v,[50,95,99])]
    meta=dict(key=name,model=model,backend=backend,w=w,h=h,threads=threads,frames=frames,warmup=warmup,
              rate=rate,dump=dump,before=before,after=after,runtime=r.stderr.strip().splitlines(),
              prep_ms=p(t["prep_ms"]),inference_ms=p(t["infer_ms"]),ready_ms=p(latency),
              achieved_hz=round(1000*frames/t["finish_ms"][-1],3),
              over_33ms=int(np.sum(latency>1000/30)),over_66ms=int(np.sum(latency>1000/15)))
    (RAW/(name+".json")).write_text(json.dumps(meta,indent=2))
    print("ready p50/95/99",meta["ready_ms"],"Hz",meta["achieved_hz"],"wake",before["wake"],after["wake"],
          "temp",after["max_gpu_c"],flush=True)
    return meta

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("models",nargs="+",choices=MODELS)
    p.add_argument("--backend",default="vk",choices=["vk","cpu","cpu32","vk32","vkmix","ort","nnapi","xnn"])
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--frames",type=int,default=240)
    p.add_argument("--warmup",type=int,default=12)
    p.add_argument("--rate",type=float,default=0)
    p.add_argument("--tag",default="tum")
    p.add_argument("--no-dump",action="store_true")
    p.add_argument("--wake",action="store_true",help="request wakeup before each run, no power settings changed")
    args=p.parse_args()
    deploy()
    for key in args.models:
        run(key,args.backend,args.threads,args.frames,args.warmup,args.rate,not args.no_dump,args.tag,args.wake)
