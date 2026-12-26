"""Exercise MediaCodec on synthetic media in a temporary VM, without launching the player."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import imageio_ffmpeg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build import BT, BUILD, JAVA, JAR, ROOT, exe
from install import adb


def fixture(path, codec, audio, depth=8):
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i",
           "testsrc2=size=1280x720:rate=30:duration=8"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-c:a", "aac"]
    if codec == "av1":
        cmd += ["-c:v", "libsvtav1", "-preset", "11", "-svtav1-params", "log-level=0"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "ultrafast"]
    subprocess.run([*cmd, "-t", "8" if codec == "av1" else "1", "-g", "60", "-crf", "38",
                    "-pix_fmt", "yuv420p10le" if depth == 10 else "yuv420p", path], check=True)


def run(tmp):
    classes = tmp / "classes"
    classes.mkdir()
    subprocess.run([JAVA/exe("javac"), "-encoding", "UTF-8", "--release", "8", "-classpath", JAR,
                    "-d", classes, ROOT/"java/Av1Clock.java", ROOT/"java/Av1Sample.java", ROOT/"java/Av1Video.java",
                    ROOT/"tests/Av1DeviceTest.java"], check=True)
    jar = tmp / "test.jar"
    subprocess.run([JAVA/exe("java"), "-cp", BT/"lib/d8.jar", "com.android.tools.r8.D8",
                    "--min-api", "29", "--lib", JAR, "--output", jar, *classes.rglob("*.class")], check=True)
    fixture(tmp/"avc.mp4", "avc", True)
    fixture(tmp/"av1.mp4", "av1", True)
    fixture(tmp/"av1.mkv", "av1", False, 10)
    if adb("shell", "getprop", "ro.product.model") != "A9210":
        raise RuntimeError("Expected PICO 4 Ultra")
    dest = adb("shell", "mktemp -d /data/local/tmp/pilivr-av1-XXXXXXXX")
    if not re.fullmatch(r"/data/local/tmp/pilivr-av1-[A-Za-z0-9]+", dest):
        raise RuntimeError("Unexpected test directory")
    files = ["test.jar", "avc.mp4", "av1.mp4", "av1.mkv"]
    remote = [dest+"/"+name for name in files]
    try:
        adb("push", *(tmp/name for name in files), dest+"/")
        adb("shell", "chmod", "0444", remote[0])
        print(adb("shell", "CLASSPATH="+remote[0], "app_process", "/system/bin",
                  "dev.pilivr.zipplayer.Av1DeviceTest", *remote[1:]))
    finally:
        adb("shell", "rm", "-f", *remote)
        adb("shell", "rmdir", dest)


if __name__ == "__main__":
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as directory:
        run(Path(directory))
