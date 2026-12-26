"""Download only the pinned local Android / OpenXR / VLC build tools."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import sys
import platform
import tempfile
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / ".tools"
MAVEN = "https://repo.maven.apache.org/maven2/"
GOOGLE = "https://dl.google.com/android/repository/"


MAC = sys.platform == "darwin"
MAC_JAVA = TOOLS / "amazon-corretto-17.jdk/Contents/Home/bin"
MAC_NDK = TOOLS / "android-ndk-r29/toolchains/llvm/prebuilt/darwin-x86_64/bin"
MAC_QAIRT = TOOLS / "qairt/2.53.0.261127"

def exe(name):
    return name if MAC else name + ".exe"

def download(name, url, checksum, *options):
    target = TOOLS / name
    pending = target.with_suffix(target.suffix + ".tmp")
    source = target if target.is_file() else pending
    if source == pending:
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "30",
                        *options, url, "-o", pending], check=True)
    with source.open("rb") as stream:
        if sha256(stream) != checksum:
            raise ValueError("Unexpected SHA-256 for " + name)
    if source == pending:
        pending.replace(target)
    return target

def prepare_mac():
    if platform.machine() != "arm64":
        raise RuntimeError("The bundled Mac JDK requires Apple Silicon")
    # Native extraction preserves executable bits and NDK symlinks.
    if not (MAC_JAVA / "javac").is_file():
        jdk = download("java.tar.gz", "https://corretto.aws/downloads/resources/17.0.21.1.2/amazon-corretto-17.0.21.1.2-macosx-aarch64.tar.gz",
                       "111f743800958e4b013f46a53c7f86dd43a0815a0ca8407a52ed699d2d855b60")
        subprocess.run(["tar", "-xzf", jdk, "-C", TOOLS], check=True)
    for name, dest, sentinel, checksum in [
        ("build-tools_r35_macosx.zip", TOOLS/"bt", TOOLS/"bt/android-15/zipalign",
         "530cdbd1ec315e1477624d7ed2f0f2962108d69f36eddba5894cef9ea2cedb48"),
        ("android-ndk-r29-darwin.zip", TOOLS, MAC_NDK/"clang++",
         "ce5e4b100ec5fe5be4eb3edcb2c02528824ff9cda3860f5304619be6c3da34d3"),
    ]:
        if not sentinel.is_file():
            archive = download(name, GOOGLE+name, checksum)
            subprocess.run(["unzip", "-qo", archive, "-d", dest], check=True)
    prepare_qairt()

def prepare_qairt():
    # Pinned ranges of the 3 GB Community SDK: QNN headers, Android and DSP
    # libraries, then the ZIP directory. Reassemble in a temporary sparse file.
    url = ("https://softwarecenter.qualcomm.com/api/download/software/sdks/"
           "Qualcomm_AI_Runtime_Community/All/2.53.0.261127/v2.53.0.261127.zip")
    ranges = {
        "373800754-374438400": "ec1e98262ffde4b1f80026a6c8095f0272da97a46053c911dd81825a9f044e25",
        "460948779-462991200": "1aaec7290775ad7273539eb3ce8a29582dbcebb80b5f7bb752159564b3507c54",
        "502679755-503054200": "5ab796acf02fb3b339f5b911c69a736da78509114691ad65d64f831e7a1775cc",
        "515464340-517034800": "d5621cc48cd1de0bb6e87bcefb6a2c7327b0824f79e74191e076482610d127f3",
        "1948482767-1948485400": "cf6e6fbdaaabf675d7de8bf96aac639d95cbaba87d902321f48cb86ffca77ea2",
        "1964586933-1969155500": "50978c8919fa3edd5aad6ee3904e80483e33ed2d5904102ca1269c3d569d793b",
        "3116799471-3122799470": "bbfd714e2e6ba5b9ed7d6e1bcd5ff79695c17d28857f6ddeea4fb43d5de49750",
    }
    with tempfile.TemporaryFile(dir=TOOLS) as archive:
        for span, checksum in ranges.items():
            part = download(span+".part", url, checksum, "-r", span)
            archive.seek(int(span.split("-")[0]))
            archive.write(part.read_bytes())
        with zipfile.ZipFile(archive) as sdk:
            prefix = MAC_QAIRT.relative_to(TOOLS).as_posix() + "/"
            for info in sdk.infolist():
                relative = info.filename.removeprefix(prefix)
                if relative.startswith("include/QNN/") or relative in QNN_LIBS:
                    sdk.extract(info, TOOLS)

QNN_LIBS = (
    "lib/aarch64-android/libQnnHtp.so",
    "lib/aarch64-android/libQnnHtpV69Stub.so",
    "lib/aarch64-android/libQnnHtpV69CalculatorStub.so",
    "lib/aarch64-android/libQnnSystem.so",
    "lib/hexagon-v69/unsigned/libQnnHtpV69Skel.so",
    "lib/hexagon-v69/unsigned/libCalculator_skel.so",
)

ARCHIVES = [
    ("jdk", "jdk.zip", "https://github.com/adoptium/temurin17-binaries/releases/download/jdk-17.0.21.1%2B2/OpenJDK17U-jdk_x64_windows_hotspot_17.0.21.1_2.zip",
     "eafba0944f777abdc74d5aad16049c9b5a1275b6ce99e2939ba9f7f3e6f08c87", "jdk-17.0.21.1+2/bin/javac.exe"),
    ("bt", "bt.zip", GOOGLE+"build-tools_r35_windows.zip",
     "5753c679a1b90bcf6fbc9945a2ce39dfb9e74f1df0831a1e1866ae5b594326f0", "android-15/aapt2.exe"),
    ("sdk", "sdk.zip", GOOGLE+"platform-35_r02.zip",
     "0988cacad01b38a18a47bac14a0695f246bc76c1b06c0eeb8eb0dc825ab0c8e0", "android-35/android.jar"),
    ("xr", "loader.aar", MAVEN+"org/khronos/openxr/openxr_loader_for_android/1.1.57/openxr_loader_for_android-1.1.57.aar",
     "2ff2bc6f9b117a0230a66043a31fd03a37347e851ea2f778a3f60f8608f1db84", "jni/arm64-v8a/libopenxr_loader.so"),
    ("vlc", "vlc.aar", MAVEN+"org/videolan/android/libvlc-all/3.7.8/libvlc-all-3.7.8.aar",
     "ee3392ee90b8dc36bee683191aed1c77a250e8329b8688630d05f8f9486ed726", "jni/arm64-v8a/libvlc.so"),
]

# Compiler, standard library, QR encoder and a desktop-only Android JSON API.
MODULES = [
    ("org.jetbrains.kotlin:kotlin-compiler-embeddable:2.0.21", "9fa8cdd1de0dccffe154c997d423ec6b5f53cd6d9177e3a77a9b0de03fb1bc81"),
    ("org.jetbrains.kotlin:kotlin-stdlib:2.0.21", "f31cc53f105a7e48c093683bbd5437561d1233920513774b470805641bedbc09"),
    ("org.jetbrains.kotlin:kotlin-script-runtime:2.0.21", "9c111f8d08ade455566272d561921adc2b2cb6b7a4ccee38d9829c5e3a1ca6a3"),
    ("org.jetbrains.kotlin:kotlin-reflect:1.6.10", "3277ac102ae17aad10a55abec75ff5696c8d109790396434b496e75087854203"),
    ("org.jetbrains.kotlin:kotlin-daemon-embeddable:2.0.21", "b1a0a73c5022f8dd05a638c6b76b2bd7361818a1f3860ff2644133b1dd2bdb03"),
    ("org.jetbrains.intellij.deps:trove4j:1.0.20200330", "c5fd725bffab51846bf3c77db1383c60aaaebfe1b7fe2f00d23fe1b7df0a439d"),
    ("org.jetbrains.kotlinx:kotlinx-coroutines-core-jvm:1.8.0", "9860906a1937490bf5f3b06d2f0e10ef451e65b95b269f22daf68a3d1f5065c5"),
    ("org.jetbrains:annotations:13.0", "ace2a10dc8e2d5fd34925ecac03e4988b2c0f851650c94b8cef49ba1bd111478"),
    ("com.google.zxing:core:3.5.3", "8d8064c1636fdaef7189dd9055c7d59950a8940a12f2293956446ec3c109fd82"),
    ("com.vaadin.external.google:android-json:0.0.20131108.vaadin1", "dfb7bae2f404cfe0b72b4d23944698cb716b7665171812a0a4d0f5926c0fac79"),
]

def sha256(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()

def module_path(dep):
    group, name, version = dep.split(":")
    return TOOLS / "kotlin" / f"{name}-{version}.jar"

def module(item):
    dep, checksum = item
    group, name, version = dep.split(":")
    target = module_path(dep)
    target.parent.mkdir(exist_ok=True)
    pending = target.with_suffix(".download")
    if not target.is_file():
        link = MAVEN + group.replace(".", "/") + f"/{name}/{version}/{target.name}"
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "240", link, "-o", pending], check=True)
    source = target if target.is_file() else pending
    with source.open("rb") as f:
        if sha256(f) != checksum:
            raise ValueError("unexpected Maven hash for " + dep)
    if source != target:
        pending.replace(target)

def fetch(item):
    folder, name, url, sha, sentinel = item
    if (TOOLS / folder / sentinel).is_file():
        return
    target = TOOLS / name
    if not target.is_file():
        temp = TOOLS / (name + ".tmp")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "30", url, "-o", temp], check=True)
        digest = hashlib.sha256(temp.read_bytes()).hexdigest()
        if digest != sha:
            temp.unlink(missing_ok=True)
            raise ValueError("unexpected archive hash for " + name)
        temp.replace(target)
    with target.open("rb") as f:
        if sha256(f) != sha:
            raise ValueError("unexpected archive hash for " + name)
    with zipfile.ZipFile(target) as z:
        for info in z.infolist():
            if folder == "vlc" and not info.filename.startswith(("classes.jar", "jni/arm64-v8a/")):
                continue
            z.extract(info, TOOLS / folder)
    if not (TOOLS / folder / sentinel).is_file():
        raise FileNotFoundError(sentinel)

def import_demo(apk):
    with zipfile.ZipFile(apk) as source:
        data = source.read("assets/demo.mp4")
    if hashlib.sha256(data).hexdigest() != "95783a59ef33d946c6e384c9a9e219e9c917cd78ae593da9d6ba652b8d3ca52e":
        raise ValueError("Unexpected demo clip in " + str(apk))
    dest = ROOT / "build/demo-clock.mp4"
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(data)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-apk", type=Path, help="Reuse the verified demo from an existing PiliVR APK")
    args = parser.parse_args()
    if args.demo_apk:
        import_demo(args.demo_apk)
    TOOLS.mkdir(exist_ok=True)
    if MAC:
        prepare_mac()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, ARCHIVES[2:] if MAC else ARCHIVES))
        list(pool.map(module, MODULES))
    print("Player dependencies ready.")
