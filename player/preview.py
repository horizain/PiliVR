"""Host-side checks for the Kotlin code compiled into the OpenXR player. No headset needed."""
import argparse
import subprocess
import sys
from prepare import exe
from build import ROOT, JAVA, BUILD, DESKTOP_LIBS, kotlin, cp, demo

def compile_ui(force=False):
    sources = sorted((ROOT/"kotlin"/"shared").glob("*.kt"))+sorted((ROOT/"desktop").glob("*.kt"))
    classes = BUILD/"desktop"
    done = classes/".finished"
    if force or not done.exists() or done.stat().st_mtime < max(f.stat().st_mtime for f in [*sources,*DESKTOP_LIBS,ROOT/"build.py"]):
        classes.mkdir(parents=True,exist_ok=True)
        done.unlink(missing_ok=True)
        kotlin(classes,sources,desktop=True)
        done.touch()
    return classes

def launch(mode,force=False):
    classes=compile_ui(force)
    frame=BUILD/"demo-thumbnail.png"
    if mode in ("guest","run","shots","cinema") and not frame.is_file():
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-ss","5","-i",demo(),
                        "-frames:v","1","-f","image2","-update","1","-y",frame],check=True)
    if mode in ("decode","ocean"):
        subprocess.run([sys.executable,ROOT/"desktop/prepare_vlc.py"],check=True)
    subprocess.run([JAVA/exe("java"),"-Dfile.encoding=UTF-8","-Dsun.stdout.encoding=UTF-8",
        "-Djava.awt.headless="+str(mode!="run").lower(),"-cp",cp(classes,*DESKTOP_LIBS),
        "dev.pilivr.zipplayer."+{"cinema":"CinemaGallery","test":"PortalTest","network":"NetworkTest","shots":"Gallery",
        "run":"Desktop","guest":"GuestGallery","decode":"DecoderTest","ocean":"DecoderTest"}[mode],
        *([sys.executable,mode] if mode in ("decode","ocean") else [str(ROOT/"checks"/"v050")])],check=True,cwd=ROOT)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["cinema","test","network","shots","run","guest","decode","ocean"],nargs="?",default="run")
    parser.add_argument("--force",action="store_true")
    opts=parser.parse_args()
    launch(opts.mode,opts.force)
