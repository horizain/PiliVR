"""Install the local APK and optionally open specific MediaStore video items over ADB."""
import argparse
from pathlib import Path
import re
import shutil
import os
import subprocess

ROOT=Path(__file__).resolve().parent
ADB=ROOT.parent/"bench/.tools/platform-tools/adb.exe"
if os.name!="nt" or not ADB.is_file():
    ADB=shutil.which("adb") or "adb"
SERIAL=os.environ.get("ANDROID_SERIAL")
PACKAGE="dev.pilivr.zipplayer"
MAIN=PACKAGE+"/.MainActivity"
MEDIA="content://media/external/video/media"

def adb(*args):
    # A model-bearing APK can take several minutes over wireless ADB.
    timeout=1200 if args and args[0]=="install" else 180
    r=subprocess.run([ADB,*(["-s",SERIAL] if SERIAL else ["-d"]),*args],capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=timeout)
    if r.returncode or "Exception occurred" in r.stdout or "Error:" in r.stdout:
        raise RuntimeError(r.stdout+r.stderr)
    return r.stdout.strip()

def find_movies():
    q="content query --uri "+MEDIA+" --projection _id:_display_name:relative_path --where \"relative_path='Movies/'\""
    data=adb("shell",q)
    return [(int(i),name) for i,name in re.findall(r"_id=(\d+), _display_name=(.*?), relative_path=Movies/",data)]

def match(entries,prefix):
    ids=[i for i,n in entries if n.casefold().startswith(prefix.casefold())]
    if not prefix or len(ids)!=1:
        raise ValueError(f"Expected exactly one video in Movies/ matching {prefix!r}, found {len(ids)}")
    return ids[0]

def play(video_id,from_start=False):
    if not str(video_id).isdecimal():raise ValueError("expected a MediaStore row number")
    uri=MEDIA+"/"+str(video_id)
    args=["shell","am","start","-n",MAIN,"-a","android.intent.action.VIEW","-d",uri,
          "-t","video/*","--grant-read-uri-permission","--grant-persistable-uri-permission"]
    if from_start:args+=["--ez","fromStart","true"]
    print(adb(*args))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--open",action="append",default=[],metavar="MOVIES_FILENAME_PREFIX",
                        help="pin one matching video in Movies/; repeat to open more, last one stays selected")
    parser.add_argument("--skip-install",action="store_true")
    parser.add_argument("--start",action="store_true",help="launch the player if no --open is given")
    parser.add_argument("--from-start",action="store_true",help="ignore saved position of selected video")
    parser.add_argument("--serial",default=SERIAL,help="ADB serial or IP:port")
    parser.add_argument("--side-by-side",action="store_true")
    parser.add_argument("--remember-wifi",action="store_true",
                        help="enable classic ADB on this trusted Wi-Fi and restore during future USB installs")
    args=parser.parse_args()
    SERIAL=args.serial
    apk=ROOT/"PiliVR-3D.apk"
    if args.side_by_side:
        MAIN=PACKAGE+".mac/"+PACKAGE+".MainActivity"
        apk=ROOT/"build/PiliVR-3D-mac.apk"
    if adb("shell","getprop","ro.product.model")!="A9210":
        raise RuntimeError("Expected one PICO 4 Ultra (A9210)")
    if args.remember_wifi or not args.skip_install:
        from adb_wifi import enable
        try:
            enable(ADB,SERIAL,args.remember_wifi)
        except (OSError,RuntimeError,ValueError,subprocess.TimeoutExpired) as error:
            if args.remember_wifi:raise
            print(f"Wi-Fi ADB unavailable. Continuing over the selected transport. {error}")
    entries=find_movies() if args.open else []
    ids=[match(entries,p) for p in args.open]
    if not args.skip_install:
        print(adb("install","-r",apk))
    for i in ids:
        play(i,args.from_start)
    if args.start and not ids:
        print(adb("shell","am","start","-n",MAIN,"-a","android.intent.action.MAIN",
                  "-c","android.intent.category.LAUNCHER"))
