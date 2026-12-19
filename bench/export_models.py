"""Prepare fixed-resolution models from the project's ONNX files and the upstream checkpoint."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
POC = ROOT.parents[1] / "poc"
PNNX = ROOT / ".tools" / "pnnx-20261020-windows" / "pnnx.exe"
ZIPSHA = "91f3fd21e131641f51e8d35736d1958350180e3a"
ZIP = CACHE / ("ZipDepth-" + ZIPSHA)
SIZES = {
    "zip": [(256,160), (320,192), (384,224), (448,256), (512,288)],
    "da2": [(252,140), (322,182), (448,252)],
    "da3": [(252,140), (322,182), (448,252)],
}

def dims(name):
    family, width = name.split("_")
    w = int(width)
    return w, dict(SIZES[family])[w]

def convert(name, force=False):
    family = name.split("_")[0]
    w,h = dims(name)
    if family == "da3":
        raise ValueError("Use the unmodified DA3 ONNX file with ORT")
    param = CACHE / f"{name}.ncnn.param"
    weights = CACHE / f"{name}.ncnn.bin"
    if not force and param.exists() and weights.exists() and weights.stat().st_size > 1_000_000:
        return
    if family == "zip":
        model = CACHE / f"{name}.pt"
        # Trace the original, fused model. The upstream ONNX script substitutes
        # average pooling for learned global context. We need the learned operator.
        subprocess.run([sys.executable, ZIP/"scripts/export.py", "--ckpt",
                        ZIP/"checkpoints/zipdepth_base_npu.pth", "--npu", "--format", "torchscript",
                        "--height", str(h), "--width", str(w), "--output", model], check=True,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="4"))
    else:
        model = CACHE / f"{name}.onnx"
        shutil.copyfile(POC/"depth_anything_v2_small.onnx", model)
    log = CACHE / f"{name}_pnnx.log"
    with log.open("wb") as f:
        subprocess.run([PNNX, model.name, f"inputshape=[1,3,{h},{w}]", "fp16=1"],
                       cwd=CACHE, stdout=f, stderr=subprocess.STDOUT, check=True)
    if not (param.exists() and weights.exists() and "out0" in param.read_text()):
        raise RuntimeError(f"conversion failed, see {log}")
    print(name, weights.stat().st_size, "bytes", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=[f"{f}_{w}" for f in ("zip","da2") for w,_ in SIZES[f]])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for key in args.models:
        convert(key, args.force)
