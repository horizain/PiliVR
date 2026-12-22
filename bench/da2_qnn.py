"""Build a single Stage A variant for both DA2 tiers on Linux (QAIRT 2.53)."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx import TensorProto

INPUT = "image_rgb_u8"
TIERS = {448: 252, 518: 294}
IDENTITY = dict(bitwidth=8, dtype="int", is_symmetric="False", min=0.0,
                max=255.0, scale=1.0, offset=0)


# On QAIRT 2.53 x86 HTP, a UINT8 -> FLOAT Cast followed by Quantize
# reduced every nonzero RGB value to 1. Keep the ONNX graph in FP32.
CUSTOM_IO = """- IOName: image_rgb_u8
  Layout:
    Model: NCHW
    Custom: NHWC
  Datatype: uint8
  QuantParam:
    Type: QNN_DEFINITION_DEFINED
    Scale: 1.0
    Offset: 0
- IOName: depth_map
  Layout:
    Model: NCHW
    Custom: NHWC
  Datatype: float32
"""


def check_model(model, w, h):
    g = model.graph
    for tensors, name, shape in [(g.input, INPUT, [1, 3, h, w]),
                                 (g.output, "depth_map", [1, 1, h, w])]:
        t, = tensors
        if t.name != name or [d.dim_value for d in t.type.tensor_type.shape.dim] != shape:
            raise ValueError(f"Unexpected {name} shape or name: {t}")
        if t.type.tensor_type.elem_type != TensorProto.FLOAT:
            raise ValueError(f"Expected Colab FLOAT tensor: {name}")
    onnx.checker.check_model(model)


def check_context(path, graph, w, h):
    entry, = json.loads(path.read_text())["info"]["graphs"]
    meta = entry["info"]
    src, = meta["graphInputs"]
    dst, = meta["graphOutputs"]
    src, dst = src["info"], dst["info"]
    q = src["quantizeParams"]
    if (meta["graphName"] != graph or src["name"] != INPUT
            or src["dimensions"] != [1, h, w, 3]
            or src["dataType"] != "QNN_DATATYPE_UFIXED_POINT_8"
            or q["quantizationEncoding"] != "QNN_QUANTIZATION_ENCODING_SCALE_OFFSET"
            or q["scaleOffset"] != {"scale": 1.0, "offset": 0}
            or dst["name"] != "depth_map" or dst["dimensions"] != [1, h, w, 1]
            or dst["dataType"] != "QNN_DATATYPE_FLOAT_32"):
        raise ValueError(f"Unexpected QNN graph or I/O encoding in {path}")


def calibration(root, dest, w, h):
    tag = f"{w}x{h}"
    files, floats = [], []
    for line in (root / f"input_list_{tag}.txt").read_text().splitlines():
        if not line.strip():
            continue
        # Resolve Colab paths locally and keep the same order in both lists.
        src = root / f"raw_u8_{tag}" / Path(line.strip()).name
        if src.suffix != ".raw" or src.stat().st_size != 3*h*w:
            raise ValueError(f"Invalid NCHW uint8 input: {src}")
        out = dest / src.name
        pixels = np.fromfile(src, np.uint8).reshape(3, h, w).transpose(1, 2, 0)
        # Calibration uses NHWC float32 in [0,255]. Only runtime uses native bytes.
        pixels.tofile(out)
        pixels.astype("<f4").tofile(out.with_suffix(".f32"))
        floats.append(str(out.with_suffix(".f32")))
        files.append(str(out))
    if not files or len(set(files)) != len(files):
        raise ValueError("Missing or duplicate calibration samples")
    (dest / "calib.txt").write_text("\n".join(floats) + "\n")
    (dest / "inputs.txt").write_text("\n".join(files) + "\n")


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


# All plans retain the E3 decoder and native RGB8 input contract.
EARLY_BLOCKS = 2
PLANS = ("stem", "early", "residual", "attention", "balanced")


# E6 plans are incremental to E5 balanced. Use zero-based ONNX block IDs.
BANDS = {"Add": (3, 4, 5, 9), "Add_1": (2, 3, 4, 5, 8, 9),
         "attention/Softmax": (11,)}
E6_PLANS = {
    "pair": {"Add_1": (3, 9)},
    "relay": {"Add": range(3, 12), "Add_1": range(2, 12),
              "mlp/activation_fn/Mul_1": (2, 8),
              "attention/MatMul": range(7, 12), "attention/Softmax": range(7, 12)},
    "span": BANDS,   # min-max, for a direct comparison with bands
    "bands": BANDS,  # E5 percentile policy
    "skip": {"Add": range(3, 11), "Add_1": range(2, 11)},
}


def isolate_attention_scale(model, first_low):
    """Avoid sharing the A16 Q/K multiplier with the remaining A8 blocks."""
    nodes = model.graph.node
    by_output = {t: n for n in nodes for t in n.output}
    pairs = []
    for i in range(12):
        for op in ("Mul", "Mul_1"):
            name = f"/model/backbone/encoder/layer.{i}/attention/{op}_output_0"
            node = by_output[name]
            if node.op_type != "Mul" or len(node.input) != 2:
                raise ValueError(f"Unexpected attention multiplication: {name}")
            pairs.append(node)
    shared, = {n.input[1] for n in pairs}
    scale = by_output[shared]
    if scale.op_type != "Constant" or len(scale.output) != 1:
        raise ValueError("Expected one shared attention Constant")
    extra = copy.deepcopy(scale)
    extra.name = scale.name + "_a8"
    extra.output[0] = shared + "_a8"
    if extra.output[0] in by_output:
        raise ValueError("Duplicate attention scale output")
    for n in pairs[2*first_low:]:
        n.input[1] = extra.output[0]
    nodes.insert(next(i for i, n in enumerate(nodes) if shared in n.output) + 1, extra)
    onnx.checker.check_model(model)


def vit_a16(model, plan):
    """Find real ONNX outputs, including unnamed FC/Split tensors inside a block."""
    if plan in E6_PLANS:
        names = set(vit_a16(model, "balanced"))
        outputs = {t for node in model.graph.node for t in node.output}
        for suffix, blocks in E6_PLANS[plan].items():
            for i in blocks:
                names.add(f"/model/backbone/encoder/layer.{i}/{suffix}_output_0")
        if not names <= outputs:
            raise ValueError(f"Missing E6 targets: {names - outputs}")
        return sorted(names)
    if plan not in PLANS:
        raise ValueError(plan)
    names = {"/model/backbone/embeddings/Add_output_0"}
    nodes = list(model.graph.node)
    producers = {t: i for i, n in enumerate(nodes) for t in n.output}
    for i in range(12):
        base = f"/model/backbone/encoder/layer.{i}/"
        start = producers[base + "norm1/LayerNormalization_output_0"]
        end = producers[base + "Add_1_output_0"]
        if start >= end:
            raise ValueError(f"Unexpected ViT block order: {i}")
        if plan == "stem" and i == 0:
            names.add(base + "norm1/LayerNormalization_output_0")
        if plan in ("early", "balanced") and i < EARLY_BLOCKS:
            names.update(t for n in nodes[start:end+1] if n.op_type != "Constant"
                         for t in n.output if t)
        if plan == "attention" and i < 4:
            stop = producers[base + "Add_output_0"]
            names.update(t for n in nodes[start:stop+1] if n.op_type != "Constant"
                         for t in n.output if t)
        if plan == "residual":
            names.update(base + suffix + "_output_0" for suffix in (
                "layer_scale1/Mul", "layer_scale2/Mul", "Add", "Add_1",
                "norm1/LayerNormalization", "norm2/LayerNormalization"))
    if not names <= producers.keys():
        raise ValueError(f"Missing precision targets: {names - producers.keys()}")
    return sorted(names)


def build(root, dest, w, mode, per_channel=False, percentile=None, plan=None):
    h = TIERS[w]
    tag = f"{w}x{h}"
    graph = f"da2_{w}_{mode}"
    directory = dest / graph
    plans = {"e5": PLANS, "e6": E6_PLANS}
    if mode in plans and plan not in plans[mode]:
        raise ValueError(f"Expected a {mode} precision plan")
    if mode not in plans and plan is not None:
        raise ValueError("Precision plans apply to E5 and E6 only")
    if plan in ("span", "pair") and percentile is not None:
        raise ValueError("This plan uses min-max activation calibration")
    if mode in plans and (directory / "plan.json").exists():
        previous = json.loads((directory / "plan.json").read_text())
        if previous["plan"] != plan:
            raise ValueError("Use a separate destination directory for each precision plan")
    directory.mkdir(parents=True, exist_ok=True)
    suffix = "qat_full_train" if mode == "qat" else "fused"
    source = root / "onnx" / f"da2_vits_{tag}_{suffix}_fp32.onnx"
    model = onnx.load(source)
    check_model(model, w, h)
    (directory / "io.yaml").write_text(CUSTOM_IO)
    calibration(root / "calib_data", directory, w, h)
    if mode in plans:
        if plan == "balanced" or mode == "e6":
            isolate_attention_scale(model, EARLY_BLOCKS)
            source = directory / "split_scale.onnx"
            onnx.save(model, source)
        per_channel = True
        if plan not in ("span", "pair") and percentile is None:
            percentile = 99.99
    options = []
    if per_channel:
        options.append("--use_per_channel_quantization")
    if percentile is not None:
        options.extend(["--act_quantizer_calibration", "percentile",
                        "--percentile_calibration_value", str(percentile)])
    if mode in ("mp", "e5", "e6"):
        overrides = json.loads((root / "qnn_configs" / f"quantization_overrides_{tag}.json").read_text())
        acts = overrides["activation_encodings"]
        for node in model.graph.node:
            if node.op_type == "Constant":
                for name in node.output:
                    acts.pop(name, None)
        if mode in plans:
            targets = vit_a16(model, plan)
            for name in targets:
                acts[name] = [{"bitwidth": 16, "dtype": "int"}]
            save(directory / "plan.json", dict(plan=plan, targets=targets,
                                               percentile=percentile, per_channel=True))
        acts[INPUT] = [IDENTITY]
        save(directory / "override.json", overrides)
        options.extend(["--quantization_overrides", "override.json"])
    save(directory / "htp.json", {
        "graphs": [{"graph_names": [graph], "vtcm_mb": 4, "O": 3}],
        "devices": [{"soc_model": 53, "dsp_arch": "v69",
                     "cores": [{"core_id": 0, "perf_profile": "burst"}]}]})
    lib = Path(os.environ["QNN_SDK_ROOT"]) / "lib/x86_64-linux-clang"
    save(directory / "backend.json", {"backend_extensions": {
        "shared_library_path": str(lib / "libQnnHtpNetRunExtensions.so"),
        "config_file_path": str(directory / "htp.json")}})

    def run(*args):
        print(graph, *args, flush=True)
        subprocess.run(args, cwd=directory, check=True)

    run("qnn-onnx-converter", "--input_network", source, "--custom_io", "io.yaml",
        "--act_bitwidth", "16" if mode == "a16" else "8", "--weights_bitwidth", "8", "--bias_bitwidth", "32",
        "--input_list", "calib.txt", *options, "--output_path", f"{graph}.cpp")
    run("qnn-model-lib-generator", "-c", f"{graph}.cpp", "-b", f"{graph}.bin",
        "-o", "libs", "-t", "x86_64-linux-clang")
    binary = f"{graph}_htp_v69"
    run("qnn-context-binary-generator", "--backend", lib / "libQnnHtp.so",
        "--model", f"libs/x86_64-linux-clang/lib{graph}.so", "--config_file", "backend.json",
        "--output_dir", ".", "--binary_file", binary)
    run("qnn-context-binary-utility", "--context_binary", f"{binary}.bin",
        "--json_file", "context.json")
    check_context(directory / "context.json", graph, w, h)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--mode", choices=("u8", "mp", "qat", "a16", "e5", "e6"), default="u8")
    parser.add_argument("--width", choices=TIERS, type=int)
    parser.add_argument("--per-channel", action="store_true")
    parser.add_argument("--percentile", type=float, help="Activation calibration percentile, e.g. 99.99")
    parser.add_argument("--plan", choices=(*PLANS, *E6_PLANS), help="E5 or E6 precision plan")
    args = parser.parse_args()
    for width in [args.width] if args.width else TIERS:
        build(args.root.resolve(), args.dest.resolve(), width, args.mode,
              args.per_channel, args.percentile, args.plan)
