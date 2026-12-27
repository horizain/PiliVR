"""Validate the APK, a target installation (optional), and the saved headset traces."""
from pathlib import Path
from argparse import ArgumentParser
from prepare import MAC, exe, sha256
import hashlib
import json
import re
import subprocess
import tempfile
import zipfile

from build import APK, BT, JAVA, ROOT, BUILD, WIDTHS, XR, certificate
from install import adb, PACKAGE
from model_assets import validate_zip, validate_e4

RESULTS=ROOT/"checks"/"v051"
RUN=BUILD/"v051"
MOVIES=("avc","hevc")
EYES=(1920,2400,2880)

def need(ok,detail):
    if not ok: raise RuntimeError(detail)

def screen_logic():
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as d:
        subprocess.run([JAVA/exe("javac"),"-encoding","UTF-8","-d",d,
                        ROOT/"java/ScreenSettings.java",ROOT/"tests/ScreenSettingsTest.java",
                        ROOT/"java/VideoLayout.java",ROOT/"tests/VideoLayoutTest.java",
                        ROOT/"java/PlaybackTiming.java",ROOT/"tests/PlaybackTimingTest.java",
                        ROOT/"java/Av1Clock.java",ROOT/"java/Av1Sample.java",ROOT/"tests/Av1ClockTest.java"],check=True)
        subprocess.run([JAVA/exe("java"),"-cp",d,"dev.pilivr.zipplayer.ScreenSettingsTest"],check=True)
        subprocess.run([JAVA/exe("java"),"-cp",d,"dev.pilivr.zipplayer.VideoLayoutTest"],check=True)
        subprocess.run([JAVA/exe("java"),"-cp",d,"dev.pilivr.zipplayer.PlaybackTimingTest"],check=True)
        subprocess.run([JAVA/exe("java"),"-cp",d,"dev.pilivr.zipplayer.Av1ClockTest"],check=True)

def package(path=None):
    if path is None:path=APK
    subprocess.run([JAVA/exe("java"),"-jar",BT/"lib/apksigner.jar","verify",path],check=True)
    subprocess.run([BT/exe("zipalign"),"-c","-P","16","4",path],check=True)
    with zipfile.ZipFile(path) as z:
        need(not z.testzip(),"corrupt ZIP entry")
        legacy="assets/zip.bin" in z.namelist()
        for entry in ("assets/demo.mp4","assets/dusk-lake.png",
                      "lib/arm64-v8a/libpilivr.so","lib/arm64-v8a/libopenxr_loader.so",
                      "lib/arm64-v8a/libvlc.so","classes.dex","AndroidManifest.xml"):
            need(z.getinfo(entry).file_size>0,entry)
        if legacy:
            need(z.getinfo("lib/arm64-v8a/libncnn.so").file_size>0,"lib/arm64-v8a/libncnn.so")
        need(z.getinfo("assets/demo.mp4").compress_type==zipfile.ZIP_STORED,"asset must support openFd")
        if legacy:
            need(len({z.read(f"assets/zip_{w}.param") for w in WIDTHS})==len(WIDTHS),"duplicate input graphs")
        else:
            for lib in ("libQnnHtp","libQnnHtpV69Stub","libQnnHtpV69Skel","libQnnHtpV69CalculatorStub","libCalculator_skel","libQnnSystem"):
                need(z.getinfo(f"lib/arm64-v8a/{lib}.so").file_size>0,lib)
        native=z.read("lib/arm64-v8a/libpilivr.so")
        dex=z.read("classes.dex")
        need(b"PAUSED_SAMPLE" not in native and b"MainActivity_testAim" not in native,"diagnostic build")
        need(not any(s in dex for s in (b"testMuted",b"testWidth",b"testSlot",b"testPlan",b"testEye",b"testProof",b"testBvid",b"testInspection",b"testStrength",b"testQuality",b"testLogin")),"test playback controls present")
        need(all(s in native for s in (b"xrRequestDisplayRefreshRateFB",b"xrGetDisplayRefreshRateFB",
             b"LAYERS count=",b"EYE-SET render=",b"latchToEndAvg=",b"MainActivity_screen")),"missing runtime controls")
        need(all(s in dex for s in (b"screenWidth",b"screenDistance",b"onDisplay")),"missing display preferences")
        # OpenXR owns the refresh rate in current builds. Older APKs used Android window hints.
        xr_rate = (b"XR_FB_display_refresh_rate" in native and b"xrEnumerateDisplayRefreshRatesFB" in native
                   and b"rateTenths" in dex)
        window_rate = b"preferredDisplayModeId" in dex and b"preferredRefreshRate" in dex
        need(xr_rate or (legacy and window_rate),"missing display refresh controls")
        need(b"pui.settings.action.IPD_SETTINGS" in dex and b"STATS stream=" in dex,"missing IPD or playback telemetry")
        need(all(s in dex for s in (b"AndroidPortal;",b"Portal;",b"Pages;",b"BiliHttp;",b"QRCodeWriter;",
             b"network-caching",b"/x/web-interface/popular",b"/x/player/wbi/playurl",
             b"dev/pilivr/zipplayer/SearchInput;",b"dev/pilivr/zipplayer/CoverDecoder;")),"missing browsing or networking code")
        need(b"dev/pilivr/zipplayer/SearchActivity;" not in dex,"external search activity still included")
        need(all(s not in dex for s in (b"dev/pilivr/zipplayer/Fixture;",b"dev/pilivr/zipplayer/DeskHost;",
            b"dev/pilivr/zipplayer/NetworkTest;",b"dev/pilivr/zipplayer/LoginFlowTest;",
            b"PILI_TEST=fictional",b"example.invalid/test-main")),"desktop fixtures present in APK")
        need("assets/notices/Apache-2.0.txt" in z.namelist(),"missing dependency notices")
        model=validate_zip(z) if legacy else validate_e4(z)
        if not legacy:
            need(all(s in native for s in (b"da2_r1_518",b"state_in",b"state_out",
                 b"image_rgb_u8",b"depth_map")),"missing recurrent 518 graph or tensor names")
        need(b"/input/aim/pose" in native and b"/input/squeeze/click" in native,"missing pointing controls")
        need(all(s in native for s in (b"MainActivity_inspectDepth", b"DEPTH rendered=",b"LAKE format=",
            b"lensAt", b"lightPoint", b"SOURCES confirm=",b"/input/thumbstick/click",b"left/input/menu/click",
            b"WINDOW film=")),"missing HUD, depth, environment or controller support")
        need(all(s in dex for s in (b"dev/pilivr/zipplayer/Cinema;",b"dev/pilivr/zipplayer/FirstParty;",
            b"AUTH stage=",b"VERIFY_RETRY",b"NO_API_SCOPE",b"windowWidthMm", b"windowMm",
            b"account.bilibili.com", b"passport.bilibili.com", b"dusk-lake.png")),"missing app features")
        need([n for n in z.namelist() if n.endswith((".mkv",".mp4"))]==["assets/demo.mp4"],"unexpected film")
    result=subprocess.check_output([BT/exe("aapt"),"dump","permissions",path],text=True,encoding="utf8")
    manifest=subprocess.check_output([BT/exe("aapt"),"dump","badging",path],text=True,encoding="utf8",errors="replace")
    need("versionCode='6' versionName='0.5.1'" in manifest and f"name='{PACKAGE}'" in manifest,"APK version")
    need(set(re.findall(r"uses-permission: name='([^']+)'",result))==
         {"android.permission.INTERNET","org.khronos.openxr.permission.OPENXR","org.khronos.openxr.permission.OPENXR_SYSTEM"},"check APK permissions")
    signed=certificate(path)
    older=BUILD/"before-v051"/APK.name
    if older.is_file():need(signed==certificate(older),"signing certificate has changed")
    with path.open("rb") as f: sha=sha256(f)
    return {"version":"0.5.1","bytes":path.stat().st_size,"sha256":sha,"signer_sha256":signed,("zip_model" if legacy else "da2_model"):model}

def installed(sha):
    path=adb("shell","pm","path",PACKAGE).removeprefix("package:")
    need(re.fullmatch(r"/data/app/[\w+=./~-]+/base.apk",path),"expected one installed base.apk")
    need(adb("shell","sha256sum",path).split()[0]==sha,"installed APK differs from desktop")

def device(sha):
    installed(sha)
    perms=adb("shell","dumpsys","activity","permissions")
    count=len(re.findall(rf"targetPkg={re.escape(PACKAGE)}(?=\s|$)[^\n]*\n[^\n]*persisted=0x1\b",perms))
    need(count>=2,"the two pinned video grants are missing")
    print("Installed APK matches, persistent read grants:",count)

def read(key):
    return (RESULTS/(key+".log")).read_text(encoding="utf8")

def sample_key(codec,eye,width):
    return f"{codec}-{eye}-{width}"

def export_logs(names=None):
    RESULTS.mkdir(exist_ok=True,parents=True)
    keys=("files","demo","display","preview","eyeorder","picker","ipd","resume","installed",
          *(sample_key(m,e,w) for m in MOVIES for e in EYES for w in WIDTHS))
    for name in (keys if names is None else names):
        traces=(RUN/(name+".log")).read_text(encoding="utf-8-sig")
        need(not re.search("E/Pili|FATAL EXCEPTION|Fatal signal|EYE-SET rejected=",traces),f"{name}: runtime error")
        # Keep our telemetry, the selected decoder and this package's compositor counters.
        keep=[]
        for line in traces.splitlines():
            fields=re.match(r"\S+ (\S+) [IWE]/(PiliXR|PiliPlayer|MediaCodec|PxrMetric|APxrRuntime)\s*\(\s*\d+\): (.*)",line)
            if not fields:continue
            t,tag,msg=fields.groups()
            if tag=="MediaCodec" and "setting surface generation" not in msg:continue
            if tag=="APxrRuntime":
                if PACKAGE+",PxrPerformanceParams" not in msg:continue
                msg=msg[msg.index("PxrPerformanceParams"):]
            if tag=="PxrMetric":
                if ("Pkg="+PACKAGE+",") not in msg:continue
                msg="METRIC "+" ".join(x for x in msg.split(",") if x.startswith(
                    ("FPS=","MTP=","FrmLate=","FrmTime=","LayerCnt=","ATWGPU=")))
            if msg.startswith(("XR GL ","video GL ")):continue
            if "EYES OpenXR spacing=" in msg:msg="EYES OpenXR spacing available"
            if any(x in msg for x in ("content://","/sdcard/","/storage/","https://","http://","qrcode_key","Cookie")):continue
            keep.append(t+" "+msg)
        (RESULTS/(name+".log")).write_text("\n".join(keep)+"\n",encoding="utf-8")

def check_targets(text,eye):
    limit=int(re.search(r"LIMIT eye=(\d+)",text).group(1))
    p=min(eye,limit)
    fmt=f"render={eye}x{eye} projection={p}x{p} film={eye}x{eye*9//16} ui={eye}x{eye*5//12}"
    need("EYE-SET "+fmt in text,f"missing render set {eye}")
    need(re.search(fr"PRESENT left\+right [^\n]+ eye={eye}x{eye*9//16}\b",text),f"missing stereo output {eye}")
    return p

def rate_seen(text,require90=False):
    active=[float(h) for h in re.findall(r"RATE active=([\d.]+) source=OpenXR",text)]
    need(active and "RATE Android window=90.0" in text,"missing requested or active display rate")
    if require90:need(abs(active[-1]-90)<.25,"runtime below 90 Hz")
    return active[-1]

def video_windows(text,width,eye):
    # Keep pre-interpolation traces and both versions of the host timing label.
    return re.findall(fr"VIDEO stream=1 mode={width} level=2 frames=(\d+) (?:inferred=\d+ )?"
                      r"skipped=(\d+) fps=([\d.]+) avg=([\d.]+) max=([\d.]+) infer=([\d.]+) "
                      r"(?:ncnn=[\d.]+ mot=[\d.]+ disp(?:Host)?Ms=[\d.]+ )?"
                      fr"pts=\d+ eye={eye}x{eye*9//16}",text)

def playback(slot,eye,width,require90=False):
    m=MOVIES[slot]
    key=sample_key(m,eye,width)
    h=read(key)
    projection=check_targets(h,eye)
    rate=rate_seen(h,require90)
    need(f"OPEN stream=1 slot={slot} resume=300000" in h,f"{key}: wrong source or start")
    need(f"c2.qti.{m}.decoder" in h,f"{key}: hardware decoder")
    lake=re.search(r"LAKE format=\d+ faces=(\d+)",h)
    sky=int(lake[1]) if lake else 0
    for count,ui in ((4+sky,1),(3+sky,0)):
        need(f"LAYERS count={count} film=2 ui={ui} projection=1" in h,f"{key}: OpenXR layer count {count}")
        if not sky:need(f"LayerCnt={count}" in h,f"{key}: compositor layer count {count}")
    rows=video_windows(h,width,eye)
    # First video window contains file opening and initial seek. First XR window
    # includes model warmup. The two clocks are independent.
    stable=rows[1:]
    need(len(stable)>=2,f"{key}: missing steady video intervals")
    frames=sum(int(r[0]) for r in stable)
    def mean(data,i):
        return round(sum(int(r[0])*float(r[i]) for r in data)/sum(int(r[0]) for r in data),3)
    skips=sum(int(r[1]) for r in stable)
    xr=re.findall(r"XR focused=1 display=([\d.]+) newVideo=([\d.]+) stereoViews=2 HUD=0 menu=0",h)
    delivery=re.findall(r"DELIVERY samples=(\d+) omitted=(\d+) latchToEndAvg=([\d.]+) p95=([\d.]+) max=([\d.]+)",h)[1:]
    lost=[int(n) for n in re.findall(r"STATS stream=1 .*shown=[1-9]\d* lost=(\d+)",h)]
    # The PICO runtime may split a panoramic layer internally.
    metric=re.findall(r"METRIC FPS=(\d+)/(\d+) MTP=([\d.]+)ms FrmLate=(\d+) .*LayerCnt="+
                      (r"[1-9]\d*" if sky else "3"),h)
    need(xr and delivery and metric and lost and frames>120,f"{key}: recording incomplete")
    display,movie=map(float,xr[-1])
    need(abs(display-rate)<=2 and abs(movie-(25-slot))<=.75 and abs(int(metric[-1][1])-rate)<1,
         f"{key}: XR timing mismatch {display} / {rate}, film {movie}")
    return {"source":m,"eye":eye,"projection":projection,"zip":width,
            "frames":frames,"windows":len(stable),"worker_mean_ms":mean(stable,3),
            "worker_max_ms":max(float(r[4]) for r in stable),"inference_and_post_mean_ms":mean(stable,5),
            "callback_skips":skips,"vlc_lost_max":max(lost),
            "xr_omitted":sum(int(r[1]) for r in delivery),
            "latch_to_xr_end_mean_ms":mean(delivery,2),
            "latch_to_xr_end_worst_window_p95_ms":max(float(r[3]) for r in delivery),
            "last_xr_video_fps":movie,"last_xr_display_fps":display,"display_hz":rate,
            "last_compositor_fps":int(metric[-1][0]),
            "compositor_late_per_second": [int(r[3]) for r in metric],
            "opening_window_max_ms":float(rows[0][4])}

def login_followup():
    # A second 0.5.1 package kept the same client but changed native stereo.
    # Associate the observation with the tested APK, never merge its frame timings.
    if not (RESULTS/"login-followup.log").is_file():return None
    from datetime import datetime
    package_info=json.loads((RESULTS/"package-stereo.json").read_text(encoding="utf8"))
    need(package_info["installed_match"] and package_info["same_classes_as_baseline"],"unchecked login build")
    with zipfile.ZipFile(APK) as z:
        need(hashlib.sha256(z.read("classes.dex")).hexdigest()==package_info["classes_sha256"],"login client changed")
    names=set("QR_READY QR_FAILED PHONE_SCANNED EXPIRED POLL_FAILED NO_HEADERS DOMAIN_REJECTED NO_API_SCOPE "
              "PHONE_CONFIRMED VERIFY_RETRY VERIFY_FAILED SIGNED_IN RESTORED RESTORE_FAILED MEMORY_ONLY".split())
    confirmed=None
    delays=[]
    for line in read("login-followup").splitlines():
        m=re.fullmatch(r"(\d{2}:\d{2}:\d{2}\.\d{3}) AUTH stage=([A-Z_]+) code=(-?\d{1,10})",line)
        need(m and m[2] in names,"unexpected field in login observation")
        timestamp=datetime.strptime(m[1],"%H:%M:%S.%f")
        if m[2] in {"QR_READY","EXPIRED"}:confirmed=None
        if m[2]=="PHONE_CONFIRMED" and m[3]=="0":confirmed=timestamp
        if m[2]=="SIGNED_IN" and m[3]=="0" and confirmed is not None:
            delays.append(round((timestamp-confirmed).total_seconds()*1000)%86400000)
            confirmed=None
    return {"apk_sha256":package_info["apk"]["sha256"],"confirmed_to_signed_in_ms":delays}

def current_traces(require90=False,full=False):
    installed=read("installed")
    rate=rate_seen(installed,require90)
    need("FOCUS true" in installed and "READY focused=true" in installed,"production app not focused")
    need("SOURCES confirm=2 back=2 menu=1 click=2 trigger=2 move=2 aim=2 grip=2" in installed,"controller pairs")
    size=re.search(r"EYE-SET render=(\d+)x\1 projection=(\d+)x\2 film=(\d+)x(\d+) ui=(\d+)x(\d+)",installed)
    need(size and int(size[1]) in EYES,"bad eye allocation")
    w=int(size[1])
    need(tuple(map(int,size.groups()[2:]))==(w,w*9//16,w,w*5//12),"wrong layer dimensions")
    sky=re.search(r"LAKE format=(\d+) faces=(\d+) source=(\d+)x(\d+)",installed)
    need(sky and f"LAYERS count={int(sky[2])+2} film=0 ui=1 projection=1 panel=8" in installed,"no panorama with home")
    qnn=re.findall(r"ZipDepth (448x252|518x294) QNN-HTP-V69 ready (\d+) ms",installed)
    if qnn:
        need({s for s,_ in qnn}=={"448x252","518x294"},"missing depth models")
        boot=qnn
        widths=(448,518)
    else:
        boot=re.findall(r"ZipDepth (\d+x\d+) Vulkan ready (\d+) ms",installed)
        need([s[0] for s in boot]==["320x192","384x224","512x288"],"missing depth models")
        widths=tuple(WIDTHS)
    interp=re.findall(r"INTERPOLATE active=(\d+) requested=(\d+) capability=(\d+)",installed)
    need(interp and all(int(a)<=int(r) and int(a)<=int(c) for a,r,c in interp),"missing or inconsistent interpolation state")
    home=[float(n) for n in re.findall(r"XR focused=1 display=([\d.]+) newVideo=0.0 stereoViews=2 HUD=1 menu=1",installed)][1:11]
    need(home and any(abs(h-rate)<2 for h in home),"missing steady home observations")
    records=[(s,e,w) for s in range(len(MOVIES)) for e in EYES for w in widths]
    have=[(s,e,w) for s,e,w in records if (RESULTS/(sample_key(MOVIES[s],e,w)+".log")).exists()]
    if full:need(len(have)==len(records),"18 playback runs required")
    followup=login_followup()
    return {"scope":"installed app and available recordings","active_hz":rate,"eye":w,
            "home_fps_after_first_window":home,"sky_format":int(sky[1]),
            "gpu_warmup_ms":{s:int(ms) for s,ms in boot},
            "interpolation":{"active":int(interp[-1][0]),"requested":int(interp[-1][1]),"capability":int(interp[-1][2])},
            "confirmed_account_event":"AUTH stage=SIGNED_IN code=0" in installed or bool(followup and followup["confirmed_to_signed_in_ms"]),
            "login_followup":followup,
            "restored_account_event":"AUTH stage=RESTORED code=0" in installed,
            "playback_windows":[playback(s,e,d,require90) for s,e,d in have],
            "matrix_captured":len(have),"matrix_total":len(records)}

def traces(require90=False,full=False):
    if RESULTS.name=="v051":return current_traces(require90,full)
    d=read("demo");installed=read("installed");display=read("display")
    extra=["files","picker","ipd","resume",*(sample_key(m,e,w) for m in MOVIES for e in EYES for w in WIDTHS)]
    missing=[name for name in extra if not (RESULTS/(name+".log")).is_file()]
    if full:need(not missing,"missing captures: "+", ".join(missing))
    if "picker" not in missing:need("PICKER returned result=0" in read("picker"),"selection cancellation was not recorded")
    if "ipd" not in missing:
        ipd=read("ipd")
        need("panel=3 target=102" in ipd and "IPD_SETTINGS launched" in ipd,"system IPD page did not launch")
    need("INPUT xrSyncActions=0" in d and "trigger=2 move=2 aim=2 grip=2" in d,"missing OpenXR inputs")
    need("POINT hand=1 panel=2 target=1004" in d and "CALIBRATION open" in d,"no calibration menu hit")
    need("panel=3 target=104" in d and "panel=3 target=106" in d and "CALIBRATION saved scale=" in d,
         "missing calibration adjustment or save")
    need("panel=1 target=100" in d and "SEEK 6000" in d and "panel=1 target=512" in d,"missing seek or 512 hit")
    need("LAYERS count=3 film=0 ui=2 projection=1 panel=3" in read("eyeorder"),"stereo guide")
    need("LAYERS count=4 film=2 ui=1 projection=1 panel=5" in read("preview"),"display page")
    for eye in EYES:check_targets(display,eye)
    for panel,target in ((1,110),(5,2880),(5,112),(5,114),(5,116),(5,117),(5,106),(2,1005),(5,1920),(5,115)):
        need(f"panel={panel} target={target} " in display,f"missing panel {panel} hit {target}")
    need("DISPLAY saved eye=2880 width=60 distance=37" in display and
         "SCREEN eye=2400 width=5.2 distance=3.1" in display and
         "DISPLAY cancelled eye=2880 width=60 distance=37" in display and
         "DISPLAY saved eye=1920 width=58 distance=37" in display,"save, reset, cancel or joystick")
    sizes=re.findall(r"PRESENT left\+right stream=1 .*mode=384 .*pts=(\d+) eye=(\d+)x",display)
    need(any({v for u,v in sizes if t==u}==set(map(str,EYES)) for t,_ in sizes),"same-frame size change")
    if "resume" not in missing:
        resume=read("resume")
        need(resume.count("FOCUS true")>=2 and "FOCUS false" in resume and
         resume.count("PLAYING stream=1")>=2 and resume.count("OPEN stream=")==1,
         "wake did not resume the original stream")
    h=read("files") if "files" not in missing else ""
    slots=re.findall(r"OPEN stream=(\d+) slot=(\d+) resume=(\d+)",h)
    if "files" not in missing:need([s[1] for s in slots]==list("010"),"missing file changes")
    for s,slot,position in slots:
        need("PRESENT left+right stream="+s+" " in h,"no stereo frame for stream "+s)
        need(re.search("STATS stream="+s+r" .*played=[1-9]\d* .*shown=[1-9]\d+",h),"missing A/V for stream "+s)
    samples=[playback(slot,e,w,require90) for slot in range(len(MOVIES)) for e in EYES for w in WIDTHS
             if sample_key(MOVIES[slot],e,w) not in missing]
    rows=re.findall(r"PAUSED_SAMPLE mode=(\d+) level=(\d+) pts=(\d+) lrDiff=(\d+) leftSum=(\d+)",d)
    need(len(rows)==5 and len({r[2] for r in rows})==1,"paused comparison did not use one frame")
    need([r[:2] for r in rows]==[("384","2"),("512","2"),("320","2"),("320","0"),("320","2")],
         "incorrect mode switch")
    need(rows[3][3]=="0" and all(int(r[3])>0 for r in rows[:3]) and
         len({r[3] for r in rows[:3]})==3 and rows[2]==rows[4],"incorrect stereo comparison")
    warmups=re.findall(r"ZipDepth (\d+x\d+) Vulkan ready (\d+) ms",installed)
    need([key for key,ms in warmups]==["320x192","384x224","512x288"],"missing model warmup")
    active=rate_seen(installed,require90)
    if RESULTS.name=="v040":
        need("LAYERS count=2 film=0 ui=1 projection=1 panel=6" in installed,"missing production home panel")
        found=re.search(r"EYE-SET render=(\d+)x",installed)
        need(found and int(found[1]) in EYES,"missing production resolution")
        check_targets(installed,int(found[1]))
        return {"scope":"v040 home and recorded player cases","not_recorded":missing,
                "installed_rate_hz":active,"installed_eye":int(found[1]),"movie_windows":samples,
                "gpu_warmup_ms":{key:int(ms) for key,ms in warmups}}
    need("OPEN stream=1 slot=0" in installed and "size=1920x1080" in installed
         and "PRESENT left+right stream=1" in installed and "STATS stream=1" in installed,
         "missing production first frame or stats")
    need(f"/{round(active)} MTP=" in installed and "LayerCnt=4" in installed and "LayerCnt=3" in installed,
         "production compositor counters")
    check_targets(installed,2400)
    stable=re.findall(r"XR focused=1 display=([\d.]+) newVideo=([\d.]+) stereoViews=2 HUD=0",installed)
    need(stable and abs(float(stable[-1][0])-active)<2,"installed app cadence")
    return {"scope":"captured cases" if missing else "full matrix","not_recorded":missing,
            "opens_in_switching_test":len(slots) if slots else None,"installed_rate_hz":active,
            "installed_xr_fps":float(stable[-1][0]),"installed_film_fps":float(stable[-1][1]),
            "installed_zip":int(re.search(r"PRESENT left\+right .*mode=(\d+)",installed).group(1)),
            "installed_eye":2400,"movie_windows":samples,
            "paused_lr_rgb_abs_sum":[{"width":int(r[0]),"level":int(r[1]),"difference":int(r[3])} for r in rows],
            "gpu_warmup_ms":{key:int(ms) for key,ms in warmups},
            "controller_pose":"OpenXR controls bound. Deterministic test rays and joystick commands exercised the controls.",
            "calibration":"per-eye OpenXR quads, adjustment and save"}

if __name__=="__main__":
    parser=ArgumentParser()
    target_check=parser.add_mutually_exclusive_group()
    target_check.add_argument("--installed",action="store_true",help="compare the installed APK with this build, without requiring local movies")
    target_check.add_argument("--device",action="store_true",help="check the current A9210 package and both read grants")
    parser.add_argument("--stereo",action="store_true",help="also verify the separate stereo build and target it for --device")
    parser.add_argument("--record",action="store_true",help="refresh checks from the local device test logs")
    parser.add_argument("--require-90",action="store_true",help="also require 90 Hz in installed and playback logs")
    parser.add_argument("--full",action="store_true",help="require all 18 playback and additional interaction captures")
    parser.add_argument("--legacy",action="store_true",help="check archived v030 traces separately, read-only")
    parser.add_argument("--pc",action="store_true",help="also run offline page, input and C++ geometry tests")
    parser.add_argument("--side-by-side",action="store_true")
    opt=parser.parse_args()
    if opt.side_by_side:
        APK=BUILD/"PiliVR-3D-mac.apk"
        PACKAGE+=".mac"
    screen_logic()
    report=package()
    result={"apk":report}
    target=report
    if opt.stereo:
        path=BUILD/"PiliVR-3D-stereo.apk"
        target=package(path)
        need(report["signer_sha256"]==target["signer_sha256"],"stereo signing certificate mismatch")
        with zipfile.ZipFile(APK) as base,zipfile.ZipFile(path) as stereo:
            need(base.read("classes.dex")==stereo.read("classes.dex"),"stereo login client differs from baseline")
        result["stereo_apk"]=target
    if opt.installed:
        installed(target["sha256"])
        result["installed_package"]=PACKAGE
    if opt.device:device(target["sha256"])
    if opt.record:
        names=[p.stem for p in RUN.glob("*.log") if p.stem in {"installed",*(sample_key(m,e,w) for m in MOVIES for e in EYES for w in WIDTHS)}]
        if names:export_logs(names)
    if opt.pc:
        from preview import launch
        launch("test")
        if MAC:
            binary=BUILD/"PanelGeometryTest"
            # Apple clang 17 loses the left stick on the unrolled two-hand
            # replay. Keep the host loop intact, leaving Android flags alone.
            subprocess.run(["clang++","-std=c++17","-O2","-fno-unroll-loops","-I",XR/"prefab/modules/headers/include",
                            ROOT/"tests/PanelGeometryTest.cpp","-o",binary],check=True,cwd=ROOT)
            subprocess.run([binary,BUILD/"targets-v050.txt"],check=True,cwd=ROOT)
            for test in ("RefreshRateTest","MotionPacerTest","SpaceDepthTest","ImmersiveGeometryTest","AsyncDepthTest"):
                binary=BUILD/test
                subprocess.run(["clang++","-std=c++17","-O2","-I",ROOT/"native",
                                ROOT/"tests"/(test+".cpp"),"-o",binary],check=True,cwd=ROOT)
                args=["--quick"] if test=="AsyncDepthTest" else []
                subprocess.run([binary,*args],check=True,cwd=ROOT)
        else:
            subprocess.run([ROOT/"tests"/"geometry.cmd"],check=True,cwd=ROOT)
        result["desktop"]="page state, account fixtures, source selection and native ray projection passed"
    if opt.record or opt.full or opt.require_90:
        result["headset_tests"]=traces(opt.require_90,opt.full)
    else:
        result["headset_tests"]="not run by this invocation"
    if opt.legacy:
        current=RESULTS
        RESULTS=ROOT/"checks"/"v030"
        result["archived_v030_only"]=traces()
        RESULTS=current
    if opt.record:
        (RESULTS/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result,indent=2))
