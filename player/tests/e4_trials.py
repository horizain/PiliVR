"""Verify an entire set of 518 A/B APKs offline. Never installs or launches an APK."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build import BUILD, BT, JAVA
from model_assets import E4_HASHES, E4_TILE_HASHES

NATIVE = "lib/arm64-v8a/libpilivr.so"
DEMO = "assets/demo.mp4"
TENSORS = {w: f"assets/qnn/da2_{w}_a16_htp_v69.bin" for w in E4_HASHES}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(path, plan, test):
    sign = subprocess.check_output([JAVA/"java.exe", "-jar", BT/"lib/apksigner.jar", "verify",
                                    "--verbose", "--print-certs", path], text=True)
    if "Verified using v3 scheme (APK Signature Scheme v3): true" not in sign:
        raise ValueError(f"Expected v3 signature on {path}")
    cert = re.search(r"certificate SHA-256 digest: ([0-9a-f]{64})", sign).group(1)
    subprocess.run([BT/"zipalign.exe", "-c", "-P", "16", "4", path], check=True)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if sorted(k for k in names if k.startswith("assets/qnn/")) != sorted(TENSORS.values()):
            raise ValueError(f"Unexpected set of contexts in {path}")
        if any(z.getinfo(k).compress_type != zipfile.ZIP_STORED for k in (DEMO, *TENSORS.values())):
            raise ValueError(f"Compressed demo or context in {path}")
        hashes = {k: sha(z.read(k)) for k in names if not k.startswith("META-INF/")}
        if hashes[TENSORS[448]] != E4_HASHES[448] or hashes[TENSORS[518]] != E4_TILE_HASHES.get(plan, E4_HASHES[518]):
            raise ValueError(f"Wrong model in {path}")
        native = z.read(NATIVE)
        if ((b"rpcmem_alloc" in native) != (plan != "raw") or (b"HTP_PROFILE" in native) != test
                or b"htpIoInfo" not in native or b"htpTimes" not in native):
            raise ValueError(f"Wrong native runtime in {path}")
        if hashes[DEMO] != sha((BUILD/"PiliVR-1080p30.mp4").read_bytes()):
            raise ValueError(f"Wrong demo in {path}")
    summary = dict(sha256=sha(path.read_bytes()), native=hashes[NATIVE], dex=hashes["classes.dex"],
                   demo=hashes[DEMO], contexts={w: hashes[k] for w, k in TENSORS.items()})
    return hashes, cert, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Check diagnostic builds instead")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    suffix = "-test" if args.test else ""
    records = {}
    for plan in ("shared", "raw", *E4_TILE_HASHES):
        path = BUILD/f"PiliVR-518-{plan}-30fps{suffix}.apk"
        files, cert, records[path.name] = check(path, plan, args.test)
        if plan == "shared":
            base, signer = files, cert
            continue
        changed = {k for k in files.keys() | base.keys() if files.get(k) != base.get(k)}
        if cert != signer or changed != {NATIVE if plan == "raw" else TENSORS[518]}:
            raise ValueError(f"Unexpected signing or payload differences for {plan}: {changed}")
    if args.report:
        args.report.write_text(json.dumps(records, indent=2)+"\n", encoding="utf8", newline="\n")
    print("4 APKs verified. Same signer, 16 KB alignment, controlled payload differences.")


if __name__ == "__main__":
    main()
