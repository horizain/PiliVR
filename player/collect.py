"""Collect one PICO test case or the two-film matrix with the already installed APK.

This tool never installs an APK, changes a device setting or accepts a dialog.
--status only reads a single snapshot of the running player's counters.
For all other cases run without the headset on. Keep USB connected until finished.
"""
from argparse import ArgumentParser
import hashlib
import re
import time
from install import adb, PACKAGE, MAIN, ROOT
from verify import APK, BUILD, EYES, MOVIES, RUN, WIDTHS, device, need, sample_key

TEST_APK=BUILD/"test.apk"
PLANS=("demo","display","files","preview","eyeorder","ipd","picker","resume","installed")

def asleep():
    return "mWakefulness=Asleep" in adb("shell","dumpsys power | grep mWakefulness=")

def checked_apk(production):
    need(adb("shell","getprop","ro.product.model")=="A9210","Expected one A9210 on USB")
    apk=APK if production else TEST_APK
    with apk.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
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

def status():
    """No launching, frame capture, user identifiers or login response data."""
    pid=adb("shell","pidof "+PACKAGE+" || true").split()
    if not pid:
        print("Player not running")
        return
    need(len(pid)==1 and pid[0].isdigit(),"expected one player process")
    raw=adb("logcat","-d","--pid="+pid[0],"-v","time","-s","PiliXR:I","PiliPlayer:I")
    auth=[]
    counters={}
    for row in raw.splitlines():
        m=re.match(r"\S+ (\S+) I/Pili(?:XR|Player)\s*\(\s*\d+\): (.*)",row)
        if not m:continue
        t,msg=m.groups()
        if re.fullmatch(r"AUTH stage=[A-Z_]{2,24} code=-?\d{1,10}",msg):
            auth.append(t+" "+msg)
            continue
        if not msg.startswith(("VIDEO stream=","DELIVERY samples=","XR focused=","WINDOW film=",
                               "DEPTH rendered=","HUD hidden","STATS stream=","IME inline","FOCUS ")):continue
        # Only print allowlisted counts, switches, durations and dimensions.
        keys=set("stream mode level frames skipped fps avg max infer eye samples omitted latchToEndAvg p95 focused display newVideo HUD menu rate film resize width distance rendered view source paused lost shown played focus requested".split())
        parts=[s for s in msg.split() if s.split("=")[0] in keys and
               re.fullmatch(r"\w+=(?:true|false|[0-9.]+(?:x\d+)?)",s)]
        label=msg.split()[0]
        value=" ".join(parts)
        if label=="FOCUS" and msg in ("FOCUS true","FOCUS false"):value=msg.split()[1]
        if value:counters[label]=t+" "+label+" "+value
    for line in auth[-12:]+list(counters.values()):print(line)

def run(name,plan,slot=-1,eye=2400,width=320):
    production=plan=="installed"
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
        if slot>=0:cmd+=["--ei","testSlot",str(slot)]
        else:cmd+=["--ez","demo","true"]
    for cycle in range(2 if name=="resume" else 1):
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
        need("FOCUS true" in text and "film=0 ui=1 projection=1 panel=6" in text,"no focused home page")
    else:need("FOCUS true" in text and "PRESENT left+right" in text,name+" no focused stereo playback")
    for key in (" RATE active="," VIDEO stream="," XR focused=1"," DELIVERY samples="):
        latest=[line for line in text.splitlines() if key in line]
        if latest:print(latest[-1],flush=True)
    if not production and asleep():
        adb("shell","am","force-stop",PACKAGE)

def main():
    parser=ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--status",action="store_true",help="read current anonymized player counters once")
    group.add_argument("--case",choices=PLANS)
    group.add_argument("--matrix",action="store_true",help="18 samples on the first two pinned films")
    group.add_argument("--film",choices=MOVIES,help="one sample using --eye and --zip")
    parser.add_argument("--eye",choices=EYES,type=int,default=2400)
    parser.add_argument("--zip",choices=WIDTHS,type=int,default=512)
    args=parser.parse_args()
    if args.status:
        status()
        return
    checked_apk(args.case=="installed")
    if args.case:
        name=args.case
        plan={"eyeorder":"guide","resume":"sustain"}.get(name,name)
        run(name,plan,slot=0 if name in ("files","resume") else -1,
            eye=2880 if name in ("preview","resume") else 2400,width=384 if name=="display" else 320)
        return
    profiles=[(m,e,w) for m in MOVIES for e in EYES for w in WIDTHS] if args.matrix else [(args.film,args.eye,args.zip)]
    for m,e,w in profiles:
        run(sample_key(m,e,w),"sustain",slot=MOVIES.index(m),eye=e,width=w)

if __name__=="__main__":main()
