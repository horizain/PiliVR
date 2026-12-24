"""Reproducible local debug APK. DA2 R3 Response 1234 518 and E4 448 by default. Use --model for the legacy build."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile
import zipfile
import os
import shutil
from prepare import MODULES,module_path
from model_assets import e4_context,e4_trial_context,E4_TILE_HASHES

ROOT=Path(__file__).resolve().parent
BENCH=ROOT.parent/"bench"
CACHE=BENCH/".cache"
MODEL_VARIANT="stock"
T=ROOT/".tools"
BT=T/"bt/android-15"
JAVA=T/"jdk/jdk-17.0.21.1+2/bin"
JAR=T/"sdk/android-35/android.jar"
NDK=BENCH/".tools/android-ndk-r29/toolchains/llvm/prebuilt/windows-x86_64/bin"
NCNN=BENCH/".tools/ncnn-20261020-android-vulkan-shared/arm64-v8a"
QAIRT=ROOT.parent.parent/"qairt/2.53.0.261127"
XR=T/"xr"
VLC=T/"vlc"
BUILD=ROOT/"build"
APK=ROOT/"PiliVR-3D.apk"
TEST=False
RAW_ONLY=False
TRIAL=None
# Keep a16 asset names for both widths. Only the default 518 graph is recurrent.
DA2="a16"
E7=False
E8=False
DA2_DIR=BENCH/".cache"/"da2"
WIDTHS=(320,384,512)
KLIB={dep.split(":")[1]:module_path(dep) for dep,_ in MODULES}
APP_LIBS=[KLIB["kotlin-stdlib"],KLIB["core"],KLIB["annotations"]]
DESKTOP_LIBS=[*APP_LIBS,KLIB["android-json"]]

def cp(*files):
    return os.pathsep.join(map(str,files))

def kotlin(classes,sources,desktop=False):
    compiler=[file for name,file in KLIB.items() if name not in ("core","android-json")]
    platform=["-classpath",cp(*DESKTOP_LIBS)] if desktop else [
        "-no-jdk","-classpath",cp(JAR,VLC/"classes.jar",*APP_LIBS)]
    run(JAVA/"java.exe","-Xmx1700m","-Dfile.encoding=UTF-8","-cp",cp(*compiler),
        "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler","-no-stdlib","-no-reflect",
        "-jvm-target","1.8",*platform,"-d",classes,*sources)

def run(*cmd):
    subprocess.run(list(map(str,cmd)),check=True,cwd=ROOT)

def native():
    out=BUILD/"libpilivr.so"
    run(NDK/"clang++.exe","--target=aarch64-linux-android29","-std=c++17","-O3",
        "-DPILI_TEST="+str(int(TEST)),
        *(["-DPILI_QNN_RAW_ONLY=1"] if RAW_ONLY else []),
        *(["-DPILI_DA2_E8=1"] if E8 else []),
        *(["-DPILI_DA2_E7=1"] if E7 else []),
        *(["-DPILI_DA2_R1=1"] if DA2=="a16" and TRIAL not in E4_TILE_HASHES else []),
        *(['-DPILI_DA2_VARIANT="'+DA2+'"'] if DA2 else []),
        "-Wall","-Wextra","-Wno-missing-field-initializers","-fvisibility=hidden",
        "-fPIC","-shared","-static-libstdc++","-Wl,--exclude-libs,ALL",
        "-ffunction-sections","-fdata-sections","-Wl,--gc-sections","-Wl,--no-undefined",
        "-Wl,-z,max-page-size=16384","-Wl,-soname,libpilivr.so",
        *(["-I"+str(NCNN/"include/ncnn"),"-L"+str(NCNN/"lib")] if not DA2 else []),
        "-I"+str(QAIRT/"include/QNN"),
        "-I"+str(XR/"prefab/modules/headers/include"),"-L"+str(XR/"jni/arm64-v8a"),
        ROOT/"native/player.cpp",*(["-lncnn"] if not DA2 else []),
        "-lopenxr_loader","-landroid","-llog","-ldl","-lEGL","-lGLESv3","-ljnigraphics","-o",out)
    run(NDK/"llvm-strip.exe","--strip-unneeded",out)
    return out

def javac(tmp):
    classes=tmp/"classes"
    classes.mkdir()
    flags=tmp/"Flags.java"
    flags.write_text("package dev.pilivr.zipplayer; final class Flags { static final boolean TEST="+str(TEST).lower()+"; static final boolean STAGE_A="+str(bool(DA2)).lower()+"; }")
    # Kotlin sees Java source signatures. The Java compiler then consumes the generated classes.
    kotlin(classes,[*sorted((ROOT/"kotlin").rglob("*.kt")),*sorted((ROOT/"java").glob("*.java")),flags])
    run(JAVA/"javac.exe","-J-Duser.language=en","-encoding","UTF-8","-source","8","-target","8",
        "-bootclasspath",str(BT/"core-lambda-stubs.jar")+os.pathsep+str(JAR),
        "-classpath",cp(classes,VLC/"classes.jar",*APP_LIBS),"-d",classes,flags,*sorted((ROOT/"java").glob("*.java")))
    appjar=tmp/"app.jar"
    with zipfile.ZipFile(appjar,"w") as jar:
        for file in classes.rglob("*.class"):
            jar.write(file,file.relative_to(classes).as_posix())
    run(JAVA/"java.exe","-cp",BT/"lib/d8.jar","com.android.tools.r8.D8",
        "--min-api","29","--lib",JAR,"--output",tmp,appjar,VLC/"classes.jar",*APP_LIBS)
    return tmp/"classes.dex"

def demo():
    if TRIAL:
        path=BUILD/"PiliVR-1080p30.mp4"
        if not path.is_file():
            import imageio_ffmpeg
            src=BUILD/"demo-clock.mp4"
            if not src.is_file():
                raise FileNotFoundError("Build the regular E4 demo first")
            with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
                out=Path(tmp)/path.name
                run(imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-stream_loop","2","-i",src,
                    "-f","lavfi","-i","anullsrc=r=48000:cl=stereo","-map","0:v:0","-map","1:a:0",
                    "-vf","settb=1/30,setpts=N","-r","30","-fps_mode","cfr","-t","30",
                    "-c:v","libx264","-preset","veryfast","-crf","18","-maxrate","25M","-bufsize","30M",
                    "-g","60","-pix_fmt","yuv420p","-c:a","aac","-b:a","48k","-movflags","+faststart",out)
                out.replace(path)
        return path
    demo=BUILD/"demo-clock.mp4"
    if demo.exists():
        return demo
    import imageio_ffmpeg
    if not demo.exists():
        names=["pedestrian_area","sunflower","rush_hour"]
        (BUILD/"concat.txt").write_text("".join(f"file '../../bench/.cache/{c}.mp4'\n" for c in names),encoding="ascii")
        # Keep the source frames untouched. A silent clock track makes the time bar progress
        # even on VLC's Android fd-with-offset backend with opaque video-only streams.
        run(imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-y","-f","concat","-safe","0",
            "-i",BUILD/"concat.txt","-f","lavfi","-i","anullsrc=r=48000:cl=stereo",
            "-t","12","-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","aac","-b:a","48k",
            "-movflags","+faststart",BUILD/"demo-new.mp4")
        (BUILD/"demo-new.mp4").replace(demo)
    return demo

def sign(unsigned,tmp):
    key=T/"pilivr-local.keystore"
    if not key.exists():
        run(JAVA/"keytool.exe","-genkeypair","-keystore",key,"-storepass","android","-keypass","android",
            "-alias","androiddebugkey","-keyalg","RSA","-keysize","2048","-validity","10000",
            "-dname","CN=Android Debug,O=PiliVR Local,C=CN")
    aligned=tmp/"aligned.apk"
    run(BT/"zipalign.exe","-f","-P","16","4",unsigned,aligned)
    apksigner=(JAVA/"java.exe","-jar",BT/"lib/apksigner.jar")
    final=tmp/"signed.apk"
    run(*apksigner,"sign","--ks",key,"--ks-pass","pass:android","--key-pass","pass:android",
        "--v4-signing-enabled","false","--out",final,aligned)
    run(*apksigner,"verify","--verbose",final)
    run(BT/"zipalign.exe","-c","-P","16","4",final)
    final.replace(APK)
    print(APK,round(APK.stat().st_size/1048576,1),"MiB",flush=True)

def build(tmp):
    so=native()
    dex=javac(tmp)
    resources=tmp/"res.zip"
    unsigned=tmp/"app.apk"
    run(BT/"aapt2.exe","compile","--dir",ROOT/"res","-o",resources)
    run(BT/"aapt2.exe","link","-I",JAR,"--manifest",ROOT/"AndroidManifest.xml",resources,"-o",unsigned)
    with zipfile.ZipFile(unsigned,"a",zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        z.write(dex,"classes.dex")
        qnn_libs=[
            QAIRT/"lib/aarch64-android/libQnnHtp.so",
            QAIRT/"lib/aarch64-android/libQnnHtpV69Stub.so",
            QAIRT/"lib/aarch64-android/libQnnHtpV69CalculatorStub.so",
            QAIRT/"lib/aarch64-android/libQnnSystem.so",
            QAIRT/"lib/hexagon-v69/unsigned/libQnnHtpV69Skel.so",
            QAIRT/"lib/hexagon-v69/unsigned/libCalculator_skel.so",
        ]
        libs=[so,*([NCNN/"lib/libncnn.so"] if not DA2 else []),XR/"jni/arm64-v8a/libopenxr_loader.so",
              *sorted((VLC/"jni/arm64-v8a").glob("*.so")),*qnn_libs]
        for lib in libs:
            z.write(lib,"lib/arm64-v8a/"+lib.name)
        if DA2:
            for w in (448,518):
                graph=f"da2_{w}_{DA2}"
                if TRIAL in E4_TILE_HASHES and w==518:
                    binary=e4_trial_context(TRIAL)
                else:
                    binary=e4_context(w) if DA2=="a16" else DA2_DIR/graph/f"{graph}_htp_v69.bin"
                z.write(binary,"assets/qnn/"+binary.name,zipfile.ZIP_STORED)
        else:
            weights=[CACHE/f"zip_{w}.ncnn.bin" for w in WIDTHS]
            expected = {
                "stock":"1a1c48efa6a4f19523fa7ac395ef2c2b6c40483fe1f069ea812af77bdc6d3237",
                "edge01":"2987bc2943f08e6c786eebbcf4c2ae675ffcbb25bba9474bf894e8f18abfa393",
                "dance160":"fcfca803d6b3eaad1501e81a7d2555523fdefed2acd55c94c80163b1d8cf3f86",
                "final_temporal":"42a572651b6a3c3f3466c36760471728fcf7223999796b0a5222b6e4a87942d9",
            }[MODEL_VARIANT]
            if any(hashlib.sha256(f.read_bytes()).hexdigest()!=expected for f in weights):
                raise ValueError(f"Unexpected {MODEL_VARIANT} ZipDepth weights")
            if len({hashlib.sha256(f.read_bytes()).digest() for f in weights})!=1:
                raise ValueError("All ZipDepth input graphs must share identical weights")
            z.write(weights[0],"assets/zip.bin",zipfile.ZIP_STORED)
            z.writestr("assets/zip_model.txt",MODEL_VARIANT+"\n")
            for w in WIDTHS:
                z.write(CACHE/f"zip_{w}.ncnn.param",f"assets/zip_{w}.param",zipfile.ZIP_STORED)
            for qf in sorted((ROOT/"assets/qnn").glob("*.bin")):
                z.write(qf,"assets/qnn/"+qf.name,zipfile.ZIP_STORED)
        z.write(demo(),"assets/demo.mp4",zipfile.ZIP_STORED)
        z.write(ROOT/"assets/dusk-lake.png","assets/dusk-lake.png",zipfile.ZIP_STORED)
        for f in (ROOT/"notices").glob("*.txt"):
            z.write(f,"assets/notices/"+f.name)
    sign(unsigned,tmp)

if __name__=="__main__":
    BUILD.mkdir(exist_ok=True)
    args=argparse.ArgumentParser()
    args.add_argument("--native",action="store_true")
    args.add_argument("--qnn-raw",action="store_true",help="Disable RPC buffer registration for A/B tests")
    args.add_argument("--java",action="store_true")
    args.add_argument("--test",action="store_true",help="separate build for on-headset playback checks")
    variants=args.add_mutually_exclusive_group()
    variants.add_argument("--e4-trial",choices=["raw","shared",*E4_TILE_HASHES],
                          help="Isolated 30 fps demo with pinned E4 448 and selected 518 context")
    variants.add_argument("--da2", choices=["e4","u8","mp","qat","a16","e5","e6","e7","e8"], help="Default a16 contexts: E4 448 and R3 Response 1234 518 (e7 uses E6 weights, e8 adds motion)")
    variants.add_argument("--model",choices=["stock","edge01","dance160","final_temporal"],help="Opt into the legacy model set")
    opts=args.parse_args()
    TRIAL=opts.e4_trial
    if TRIAL and opts.qnn_raw:
        args.error("--e4-trial already specifies the I/O path")
    RAW_ONLY=opts.qnn_raw or TRIAL=="raw"
    if opts.test:
        TEST=True
        APK=BUILD/"test.apk"
    if TRIAL:
        suffix="-test" if TEST else ""
        APK=BUILD/f"PiliVR-518-{TRIAL}-30fps{suffix}.apk"
    E8=opts.da2=="e8"
    E7=opts.da2=="e7"
    if opts.model:
        DA2=None
        MODEL_VARIANT=opts.model
    elif opts.da2:
        DA2={"e4":"a16","e7":"e6","e8":"a16"}.get(opts.da2,opts.da2)
    if MODEL_VARIANT=="edge01":
        CACHE=BENCH/"experiments/edge01/assets"
    elif MODEL_VARIANT=="dance160":
        CACHE=BENCH/".cache"
    elif MODEL_VARIANT=="final_temporal":
        CACHE=BENCH/"experiments/pilivr_final_temporal_v1/assets"
    with tempfile.TemporaryDirectory(dir=BUILD) as d:
        if opts.native: native()
        elif opts.java: javac(Path(d))
        else:
            build(Path(d))
            if TEST and DA2 and not TRIAL:
                label="e8" if E8 else "e7" if E7 else "e4" if DA2=="a16" else DA2
                shutil.copyfile(APK,BUILD/f"DA2-{label}-stageB.apk")

