"""Build two isolated 518 experiments from the E4 QAIRT 2.53 model library sources."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from da2_qnn import check_context, save

GRAPH = "da2_518_a16"
BIN = GRAPH + "_htp_v69.bin"
TARGET = "x86_64-linux-clang"
VARIANTS = ("heads2", "query128")
# Pin generated declarations and graph order, excluding converter paths/comments.
SOURCE_HASH = "f154aaf5f7d09dd7ffe3b913484eb9fecb95b812561f7e22d16663c0b8e1e430"
WEIGHTS_HASH = "653ca1c6fa3da839ef8b0c33f4c5097d149f204a0cbebb36b0e1561fda3c0932"
BASE = Path(__file__).resolve().parents[1] / "player/assets/qnn/e4" / BIN


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def context_stats(model):
    """Read compiler allocation sizes, never interpret them as traffic or timing."""
    check_context(model / "context.json", GRAPH, 518, 294)
    info = json.loads((model / "context.json").read_text())["info"]
    graph, = info["graphs"]
    a = graph["info"]["graphBlobInfo"]["info"]
    b = graph["info"]["graphBlobInfoV2"]
    if (info["socModel"], a["vtcmSize"], a["optimizationLevel"]) != (53, 4, 3):
        raise ValueError("Unexpected E4 target or optimizer settings")
    return dict(sdk=info["buildId"], soc_model=info["socModel"], vtcm_mb=a["vtcmSize"],
                O=a["optimizationLevel"], context_bytes=(model / BIN).stat().st_size,
                spillFillBufferSize=a["spillFillBufferSize"], opDataSize=b["opDataSize"],
                constSize=b["constSize"], ioTensorSize=b["ioTensorSize"],
                ddrTensorSize=b["ddrTensorSize"], isSafeShareIO=b["isSafeShareIO"])


def tile_source(src, variant):
    # Reuse the generated QNN descriptors (including exact float scale literals)
    # and MatMul/Softmax parameters. No calibration of individual slices.
    header = '#include "QnnOpDef.h"'
    if (variant not in VARIANTS or header not in src or
            hashlib.sha256(src[src.index(header):].encode()).hexdigest() != SOURCE_HASH):
        raise ValueError("Expected the exact QAIRT 2.53 E4 518 graph and a known tile plan")
    helper = Path(__file__).with_suffix(".hpp").read_text()
    src = src.replace('extern "C" {', helper + '\nextern "C" {', 1)
    heads = "true" if variant == "heads2" else "false"
    for layer in range(12):
        prefix = f"_model_backbone_encoder_layer_{layer}_attention_"
        a, b, c = names = [prefix + n for n in ("MatMul", "Softmax", "MatMul_1")]
        calls = [f"  VALIDATE(addNode_{n}({GRAPH}), err);" for n in names]
        old = "\n".join(calls)
        if src.count(old) != 1:
            raise ValueError(f"Non-consecutive QK, Softmax and AV at block {layer}")
        src = src.replace(old, calls[0])
        decls = []
        for n in names:
            start = src.index(f"static ModelError_t addNode_{n}(")
            stop = src.index("\n}", start) + 2
            body = src[start:stop]
            decls.append(body[body.index("  Qnn_Param_t "):body.index("  VALIDATE(")])
            if n == a:
                begin = start
        replacement = f"""static ModelError_t addNode_{a}(QnnModel& model){{
{''.join(decls)}
  return e4::attention(model, {heads}, inputs_{a}[0], inputs_{a}[1], inputs_{c}[1],
                       outputs_{a}[0], outputs_{b}[0], outputs_{c}[0],
                       params_{a}, params_{b}, params_{c});
}}"""
        src = src[:begin] + replacement + src[stop:]
    return src


def build(base, work, variant):
    if digest(base / BIN) != digest(BASE) or digest(base / f"{GRAPH}.bin") != WEIGHTS_HASH:
        raise ValueError("Expected the pinned E4 518 context")
    src = tile_source((base / f"{GRAPH}.cpp").read_text(), variant)
    dest = work / variant / GRAPH
    dest.mkdir(parents=True, exist_ok=False)
    (dest / f"{GRAPH}.cpp").write_text(src)
    shutil.copyfile(base / f"{GRAPH}.bin", dest / f"{GRAPH}.bin")
    shutil.copyfile(base / "htp.json", dest / "htp.json")
    lib = Path(os.environ["QNN_SDK_ROOT"]) / "lib" / TARGET
    save(dest / "backend.json", {"backend_extensions": {
        "shared_library_path": str(lib / "libQnnHtpNetRunExtensions.so"),
        "config_file_path": str(dest / "htp.json")}})

    def run(*cmd):
        print(*cmd, flush=True)
        subprocess.run(cmd, cwd=dest, check=True)

    run("qnn-model-lib-generator", "-c", f"{GRAPH}.cpp", "-b", f"{GRAPH}.bin",
        "-o", "libs", "-t", TARGET)
    run("qnn-context-binary-generator", "--backend", lib / "libQnnHtp.so",
        "--model", f"libs/{TARGET}/lib{GRAPH}.so", "--config_file", "backend.json",
        "--output_dir", ".", "--binary_file", BIN[:-4])
    run("qnn-context-binary-utility", "--context_binary", BIN, "--json_file", "context.json")
    save(dest / "experiment.json", dict(plan=variant, layers=12, tokens=778,
         library_sha256=digest(dest / "libs" / TARGET / f"lib{GRAPH}.so"),
         allocation=context_stats(dest), original_allocation=context_stats(base),
         weights_sha256=digest(dest / f"{GRAPH}.bin"), baseline_sha256=digest(BASE),
         context_sha256=digest(dest / BIN), htp=json.loads((dest / "htp.json").read_text())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="da2_518_a16 folder from da2_qnn.py")
    parser.add_argument("work", type=Path, help="New output root, separate from production assets")
    parser.add_argument("variant", choices=VARIANTS)
    args = parser.parse_args()
    build(args.base.resolve(), args.work.resolve(), args.variant)
