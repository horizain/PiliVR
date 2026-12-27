"""Collect one PICO test case or the two-film matrix with the already installed APK.

This tool never installs an APK, changes a device setting or accepts a dialog.
--status only reads a single snapshot of the running player's counters.
For all other cases run without the headset on. Keep USB connected until finished.
"""
from argparse import ArgumentParser
from prepare import sha256
import json
import math
import re
import zipfile
import time
from install import adb, PACKAGE, MAIN, ROOT
from model_assets import E4_TILE_HASHES
from verify import APK, BUILD, EYES, MOVIES, RUN, device, need, sample_key

TEST_APK=BUILD/"test.apk"

def packaged_widths(apk):
    with zipfile.ZipFile(apk) as z:
        return (320,384,512) if "assets/zip.bin" in z.namelist() else (448,518)

PLANS=("demo","display","files","preview","eyeorder","ipd","picker","resume","installed")

def asleep():
    return "mWakefulness=Asleep" in adb("shell","dumpsys power | grep mWakefulness=")

def checked_apk(apk):
    need(adb("shell","getprop","ro.product.model")=="A9210","Expected one A9210 on USB")
    with apk.open("rb") as f:sha=sha256(f)
    device(sha)
    RUN.mkdir(exist_ok=True,parents=True)

def logs(since):
    raw=adb("logcat","-v","time","-d","-T",since,"-s","PiliXR:I","PiliPlayer:I","PxrMetric:I",
            "MediaCodec:I","AndroidRuntime:E","libc:F","APxrRuntime:I")
    lines=[]
    for line in raw.splitlines():
        if line.startswith("---") or any(x in line for x in ("content://","/storage/","/sdcard/","http://","https://","Cookie","qrcode_key")):continue
        if "PxrMetric" in line and ("Pkg="+PACKAGE+",") not in line:continue
        if "APxrRuntime" in line and PACKAGE+",PxrPerformanceParams" not in line:continue
        if "MediaCodec" in line and "setting surface generation" not in line:continue
        if "AndroidRuntime" in line and "FATAL EXCEPTION" not in line:continue
        if "/libc" in line and "Fatal signal" not in line:continue
        lines.append(line)
    return "\n".join(lines)+"\n"

def status(package=PACKAGE):
    """No launching, frame capture, user identifiers or login response data."""
    pid=adb("shell","pidof "+package+" || true").split()
    if not pid:
        print("Player not running")
        return
    need(len(pid)==1 and pid[0].isdigit(),"expected one player process")
    raw=adb("logcat","-d","--pid="+pid[0],"-v","time","-s","PiliXR:I","PiliPlayer:I","PxrMetric:I")
    auth=[]
    counters={}
    av1_stream=None
    for row in raw.splitlines():
        m=re.match(r"\S+ (\S+) I/(PiliXR|PiliPlayer|PxrMetric)\s*\(\s*\d+\): (.*)",row)
        if not m:continue
        t,tag,msg=m.groups()
        if tag=="PxrMetric":
            fields=msg.split(",")
            if "Pkg="+package not in fields:continue
            parts=[field for field in fields if re.fullmatch(
                r"FPS=\d+/\d+|(?:FrmLate|VsyncDelay|LayerCnt)=\d+|(?:FrmGpu|FrmCpu|ATWGPU|MTP|FrmTime)=\d+(?:\.\d+)?ms",field)]
            if parts:counters["METRIC"]=t+" METRIC "+" ".join(parts)
            continue
        if re.fullmatch(r"AUTH stage=[A-Z_]{2,24} code=-?\d{1,10}",msg):
            auth.append(t+" "+msg)
            continue
        if msg.startswith("DISPLAY "):
            if re.fullmatch(r"DISPLAY preset=(?:1920 playbackHz=72|2400 playbackHz=90) saved=(?:true|false)",msg):
                counters["DISPLAY"]=t+" "+msg
            elif msg.startswith("DISPLAY saved "):
                counters.pop("DISPLAY",None)
            continue
        if not msg.startswith(("AV1 stream=","VIDEO stream=","CADENCE stream=","MOTION stream=","ECO requested=","DASH stream=","TRACK stream=","LOCAL stream=","DELIVERY samples=","XR focused=","WINDOW film=",
                               "DEPTH rendered=","HUD hidden","STATS stream=","IME inline","FOCUS ")):continue
        # Only print allowlisted counts, switches, durations and dimensions.
        keys=set("stream mode level frames skipped fps avg max infer inferred ncnn mot dispHostMs pts misses waits prefetched asyncDepth submitted replaced dropped failed reused flat expired warped maxAgeMs trackFps signalFps graphMs scale eye samples omitted latchToEndAvg p95 focused display newVideo HUD menu rate film resize width distance rendered view source paused lost shown played focus requested".split())
        keys.update(("qn","size","acceptedDepthFps","exact","inputPts","leadUs","latchFps","outputFps","presentFps","software","decoderError","started","latched","video"))
        if msg.startswith("MOTION stream="):
            keys.update(("src","mid","predicted","pairs","cuts","unpaired","maxReady","maxGapMs","windowMs"))
            keys.update(("oneTick","twoTicks","threePlus","fourPlus","repeatedSpan","withXrGap"))
        if msg.startswith("ECO requested="):keys.update(("active","periodNs"))
        if msg.startswith("CADENCE stream="):keys.add("eco")
        parts=[s for s in msg.split() if s.split("=")[0] in keys and
               re.fullmatch(r"\w+=(?:true|false|[0-9.]+(?:x\d+)?)",s)]
        label=msg.split()[0]
        stream=next((s for s in parts if s.startswith("stream=")),None)
        if stream and stream!=av1_stream:
            counters.pop("AV1",None)
            av1_stream=None
        if label=="AV1":
            parts.extend(s for s in msg.split() if re.fullmatch(
                r"decoder=(?:c2|OMX)\.[A-Za-z0-9_.-]{1,72}\.decoder(?:\.low_latency)?|hardware=(?:true|false)|firstFrameUs=\d+",s))
            if any(s.startswith("shown=") for s in parts):av1_stream=stream
        if label=="STATS" and av1_stream and av1_stream==stream:
            # VLC supplies audio only. Its zero video counts are unrelated to
            # MediaCodec output, which is reported on the AV1 line.
            parts=[s for s in parts if not s.startswith(("video=","shown=","lost="))]
        value=" ".join(parts)
        if label=="FOCUS" and msg in ("FOCUS true","FOCUS false"):value=msg.split()[1]
        if value:counters[label]=t+" "+label+" "+value
    for line in auth[-12:]+list(counters.values()):print(line)

def timing_summary(text,width):
    """Exclude startup before the first complete video window. Keep GPU submission
    times separate from QNN CPU-side calls and real video frame cadence."""
    calls=[]
    windows=[]
    host_stages=("processMs","dispHostMs","captureMs","postMs","slotMs")
    htp_stages=("accelMs","npuMs","waitMs","hostRpcMs","dspRpcMs","vtcmMs","powerMs")
    shared=[]
    stages={name:[] for name in (*host_stages,*htp_stages,"dispGpuMs","flowGpuMs","midGpuMs","stereoGpuMs")}
    lines=text.splitlines()
    for i,line in enumerate(lines):
        if "VIDEO stream=" in line:
            fields=dict(re.findall(r"(\w+)=([\d.]+)",line))
            if int(fields.get("mode",-1))==width:
                windows.append((i,fields))
    if len(windows)<2:
        raise ValueError("Missing steady-state video windows at requested resolution")
    # Keep the stage samples aligned with the complete windows used for fps.
    for line in lines[windows[0][0]+1:windows[-1][0]]:
        sample=re.search(r"QNN_TIMING width=(\d+) packMs=([\d.]+) executeMs=([\d.]+) totalMs=([\d.]+)",line)
        if sample and int(sample[1])==width:
            calls.append(tuple(map(float,sample.groups()[1:])))
            io=re.search(r"\bshared=([01])\b",line)
            if io:shared.append(int(io[1]))
        if "HTP_PROFILE " in line:
            fields=dict(re.findall(r"(\w+)=([\d.]+)",line))
            if int(fields.get("width",-1))==width:
                for name in htp_stages:
                    # Negative fields mean the backend did not expose the event.
                    if name in fields:stages[name].append(float(fields[name]))
        if "GPU_TIMING " in line:
            gpu=re.search(r"GPU_TIMING width=(\d+) stage=(disp|flow|mid|stereo) gpuMs=([\d.]+)",line)
            if gpu and int(gpu[1])==width:
                stages[gpu[2]+"GpuMs"].append(float(gpu[3]))
        if "PIPE_TIMING " in line:
            fields=dict(re.findall(r"(\w+)=([\d.]+)",line))
            if int(fields.get("width",-1))==width:
                for name in host_stages:
                    if name in fields:stages[name].append(float(fields[name]))
    result={"width":width,"windows":len(windows)-1,"qnn_samples":len(calls)}
    if shared:
        result["io_samples"]={"shared":sum(shared),"raw":len(shared)-sum(shared)}
    stages.update(zip(("packMs","executeMs","totalMs"),zip(*calls)))
    result["stage_samples"]={name:len(series) for name,series in stages.items()}
    for name,series in stages.items():
        if not series:continue
        ordered=sorted(series)
        result[name]={f"p{q}":ordered[math.ceil(len(ordered)*q/100)-1] for q in (50,95)}
    result["over_30fps_budget"]={name:sum(value>1000/30 for value in stages[name])
                                  for name in ("executeMs","processMs") if stages.get(name)}
    stable=[row for _,row in windows[1:]]
    if any(row.get("asyncDepth")!="1" and int(row["inferred"])!=int(row["frames"]) for row in stable):
        raise ValueError("Expected one inference per frame with interpolation off")
    if all(row.get("asyncDepth")=="1" for row in stable):
        result["depth"]={key:sum(int(row[key]) for row in stable)
                         for key in ("submitted","replaced","dropped","inferred","failed","reused","expired","flat","warped","exact")
                         if all(key in row for row in stable)}
        result["depth"]["maxAgeMs"]=max(float(row.get("maxAgeMs",0)) for row in stable)
    result["window_fps"]=[float(row["fps"]) for row in stable]
    result["skipped"]=sum(int(row["skipped"]) for row in stable)
    for name in ("misses","waits","prefetched"):
        if all(name in row for row in stable):result[name]=sum(int(row[name]) for row in stable)
    for name in ("trackFps","signalFps","acceptedDepthFps"):
        if all(name in row for row in stable):result[name]=[float(row[name]) for row in stable]
    return result

def run(name,plan,slot=-1,eye=2400,width=518,variant=None):
    production=plan=="installed"
    resume=name=="resume"
    if variant:
        name=f"{variant}-{name}-{width}" if slot<0 or resume else f"{variant}-{name}"
    need(asleep(),"Headset in use. Leaving the running activity alone.")
    if not production:adb("shell","am","force-stop",PACKAGE)
    since=adb("shell","date '+%m-%d %H:%M:%S.%3N'")
    print(name,since,flush=True)
    (RUN/(name+".time")).write_text(since,encoding="ascii")
    cmd=["shell","am","start","-n",MAIN]
    if production:
        cmd+=["-a","android.intent.action.MAIN","-c","android.intent.category.LAUNCHER"]
    else:
        cmd+=["--ez","testMuted","true","--es","testPlan",plan,"--ei","testWidth",str(width),"--ei","testEye",str(eye)]
        if variant:cmd+=["--ez","interpolation","false"]
        if variant and variant.startswith("518-"):cmd+=["--ez","fromStart","true"]
        if slot>=0:cmd+=["--ei","testSlot",str(slot)]
        else:cmd+=["--ez","demo","true"]
    for cycle in range(2 if resume else 1):
        if cycle:need(asleep(),"Headset did not return to sleep between resume checks")
        adb("shell","input keyevent KEYCODE_WAKEUP")
        if not cycle:adb(*cmd)
        until=time.monotonic()+10.85
        while True:
            text=logs(since)
            (RUN/(name+".log")).write_text(text,encoding="utf8")
            need(not re.search(r"E/Pili|FATAL EXCEPTION|Fatal signal|EYE-SET rejected=",text),name+" runtime failure")
            if time.monotonic()>=until:break
            time.sleep(.85)
    if production:
        need("FOCUS true" in text and "film=0 ui=1 projection=1 panel=8" in text,"no focused home page")
    else:need("FOCUS true" in text and "PRESENT left+right" in text,name+" no focused stereo playback")
    for key in (" RATE active="," VIDEO stream="," XR focused=1"," DELIVERY samples="):
        latest=[line for line in text.splitlines() if key in line]
        if latest:print(latest[-1],flush=True)
    if not production and asleep():
        adb("shell","am","force-stop",PACKAGE)
    if variant and plan=="sustain" and not resume:
        summary=timing_summary(text,width)
        need(summary["qnn_samples"]>0,"No QNN timings for this tier")
        summary["variant"]=variant
        (RUN/(name+".json")).write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
        print(summary)

def main():
    parser=ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--status",action="store_true",help="read current anonymized player counters once")
    parser.add_argument("--side-by-side",action="store_true",help="read --status from the independent Mac package")
    group.add_argument("--case",choices=PLANS)
    group.add_argument("--e4-trial",choices=["raw","shared",*E4_TILE_HASHES],
                       help="Check the matching installed --test APK and run the fixed demo without UI gestures")
    group.add_argument("--matrix",action="store_true",help="All packaged tiers on the first two pinned films")
    group.add_argument("--film",choices=MOVIES,help="one sample using --eye and --zip")
    parser.add_argument("--eye",choices=EYES,type=int,default=2400)
    parser.add_argument("--depth","--zip",type=int,default=None)
    parser.add_argument("--variant",choices=["mp","e4","e7","e8"],
                        help="Check installed DA2-<variant>-stageB.apk and disable interpolation during the test")
    args=parser.parse_args()
    if args.status:
        status(PACKAGE+".mac" if args.side_by_side else PACKAGE)
        return
    if args.side_by_side:
        parser.error("--side-by-side is available with --status")
    production=args.case=="installed"
    if args.variant and (production or args.e4_trial):
        parser.error("--variant cannot be combined with installed or --e4-trial")
    apk=APK if production else TEST_APK
    if args.e4_trial:
        apk=BUILD/f"PiliVR-518-{args.e4_trial}-30fps-test.apk"
    elif args.variant:
        apk=BUILD/f"DA2-{args.variant}-stageB.apk"
    widths=packaged_widths(apk)
    if args.depth is None:
        args.depth=widths[-1]
    if args.depth not in widths:
        parser.error(f"Choose a depth tier packaged in this APK: {widths}")
    checked_apk(apk)
    if args.e4_trial:
        # The "demo" test plan drives the UI and switches tiers mid-window.
        run("30fps","sustain",eye=args.eye,width=args.depth,variant="518-"+args.e4_trial)
        return
    if args.case:
        name=args.case
        plan={"eyeorder":"guide","resume":"sustain"}.get(name,name)
        run(name,plan,slot=0 if name in ("files","resume") else -1,
            eye=2880 if name in ("preview","resume") else 2400,width=args.depth,variant=args.variant)
        return
    profiles=[(m,e,w) for m in MOVIES for e in EYES for w in widths] if args.matrix else [(args.film,args.eye,args.depth)]
    for m,e,w in profiles:
        run(sample_key(m,e,w),"sustain",slot=MOVIES.index(m),eye=e,width=w,variant=args.variant)

if __name__=="__main__":main()
