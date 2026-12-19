"""Restore missing benchmark inputs and prebuilt Windows/Android tools on demand."""
import argparse
import hashlib
import subprocess
import tarfile
import zipfile

from export_models import ROOT,CACHE,ZIP,ZIPSHA
from prepare_clips import prepare
from run_video import CLIPS
from hd_quality import SCENES
import imageio_ffmpeg

TOOLS=ROOT/".tools"
DROID="https://dl.google.com/android/repository/"
ARCH="android-ndk-r29/toolchains/llvm/prebuilt/windows-x86_64"
HASHES={
    "ncnn-shared.zip":"1b01048590564bae1c3d2d2a2b37ff101d50ad86c2cd2dc862bce7087905444d",
    "ort.aar":"04a4617a9c797cf49225595e45b5546081cb34c86ac817581141577d3b7dbfe2",
    "pnnx.zip":"e4f91348a399a0060a6e7dd323d40427e1cbdcab67469cf1904b5d09b23606c5",
    "zipdepth.zip":"eef29e962d294ed3e00459451272d8540f2abad24f6667cf760291f118a8f5bf",
    "rgbd_dataset_freiburg1_desk.tgz":"e983d6830916e66dc4a46a71368046b149b283de87769690e7aa4e0b9483530c",
    "rgbd_dataset_freiburg3_walking_xyz.tgz":"1459e9488ac0e61a2ec80dfbc35cfb77942f6d8eabded1c8d26a70be650d0e1d",
    "pedestrian_area.y4m":"3c873b4ba671e6652b36ea2a9c81464d0054d0d30bb895cbcf94d6163689be98",
    "rush_hour.y4m":"30f6bcd6a3f1ba94300418331365a55a024ba648e89319f8bce24610c29f39c7",
    "sunflower.y4m":"70d1c91e485fbc3b2c1d78aba863c45488ef17803ab0c2a2ead372e9d500bccc",
}

def download(url,dest,partial=False):
    if not dest.exists():
        print("Downloading",dest.name,flush=True)
        temp=dest.with_name(dest.name+".tmp")
        args=["curl.exe","-fsSL","--retry","2","--connect-timeout","25","--max-time","900"]
        if partial:
            args+=["--range","0-317262000"]
        subprocess.run([*args,url,"-o",str(temp)],check=True)
        if partial and temp.stat().st_size>317262001:
            with temp.open("r+b") as f: f.truncate(317262001)
        temp.replace(dest)
    if dest.name in HASHES:
        with dest.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=HASHES[dest.name]:
                raise RuntimeError(f"unexpected file content: {dest}")
    return dest

def unpack(url,name,root,sentinel,subdir="",include=None):
    if (root/sentinel).is_file(): return
    path=download(url,root/name)
    with zipfile.ZipFile(path) as z:
        for member in z.infolist():
            if include is None or include(member.filename):
                z.extract(member,root/subdir)
    if not (root/sentinel).is_file(): raise RuntimeError(f"incomplete archive {name}")

def tools():
    unpack(DROID+"platform-tools-latest-windows.zip","platform-tools-windows.zip",TOOLS,"platform-tools/adb.exe")
    unpack(DROID+"android-ndk-r29-windows.zip","android-ndk-r29-windows.zip",TOOLS,ARCH+"/bin/clang++.exe",
           include=lambda n:n.startswith(tuple(ARCH+"/"+i for i in
           ["bin/","lib/","sysroot/usr/include/","sysroot/usr/lib/aarch64-linux-android/"])) or n.endswith("/source.properties"))
    rel="ncnn-20261020-android-vulkan-shared"
    unpack(f"https://github.com/Tencent/ncnn/releases/download/20261020/{rel}.zip","ncnn-shared.zip",
           TOOLS,rel+"/arm64-v8a/lib/libncnn.so",include=lambda n:"/arm64-v8a/" in n)
    unpack("https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.22.0/onnxruntime-android-1.22.0.aar",
           "ort.aar",TOOLS,"ort/jni/arm64-v8a/libonnxruntime.so","ort",lambda n:n.startswith(("headers/","jni/arm64-v8a/")))
    unpack("https://github.com/pnnx/pnnx/releases/download/20261020/pnnx-20261020-windows.zip",
           "pnnx.zip",TOOLS,"pnnx-20261020-windows/pnnx.exe")

def video():
    for clip in CLIPS:
        mp4=CACHE/(clip+".mp4")
        if mp4.is_file(): continue
        y4m=download(f"https://media.xiph.org/video/derf/y4m/{clip}_1080p25.y4m",CACHE/(clip+".y4m"),True)
        tmp=CACHE/(clip+"-new.mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-y","-nostdin","-v","error","-i",str(y4m),
            "-frames:v","100","-c:v","libx264","-crf","16","-preset","veryfast","-pix_fmt","yuv420p",
            "-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709","-bf","0","-g","25",
            "-movflags","+faststart",str(tmp)],check=True)
        tmp.replace(mp4)

def rgbd():
    if all((CACHE/f).exists() for f in ["tum_gt.npy","tum.rgb","frames.json","one.rgb"]): return
    for seq in ("freiburg1_desk","freiburg3_walking_xyz"):
        path=f"rgbd_dataset_{seq}"
        if not (CACHE/path/"depth.txt").exists():
            archive=download(f"https://webshare.cvg.cit.tum.de/g/rgbd/dataset/{seq.split('_')[0]}/{path}.tgz",
                             CACHE/(path+".tgz"))
            with tarfile.open(archive) as f: f.extractall(CACHE,filter="data")
    prepare()

def middlebury():
    for scene in SCENES:
        for file in ("im0.png","disp0.pfm"):
            download(f"https://vision.middlebury.edu/stereo/data/scenes2014/datasets/{scene}-perfect/{file}",
                     CACHE/f"{scene}-{file}")

def zipdepth():
    unpack(f"https://codeload.github.com/fabiotosi92/ZipDepth/zip/{ZIPSHA}","zipdepth.zip",CACHE,
           ZIP.name+"/checkpoints/zipdepth_base_npu.pth")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("targets",nargs="*",default=["tools","zipdepth","video","rgbd","middlebury"])
    TOOLS.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    for target in p.parse_args().targets:
        {"tools":tools,"video":video,"rgbd":rgbd,"middlebury":middlebury,"zipdepth":zipdepth}[target]()
