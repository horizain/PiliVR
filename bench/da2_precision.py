"""Inspect QAIRT 2.53 converted DA2 graphs. These are cost proxies, not device timings."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from da2_qnn import E6_PLANS, TIERS, check_context, save

U8, U16 = 0x0408, 0x0416
EXPECTED = {"Conv2d": 31, "TransposeConv2d": 2, "FullyConnected": 48, "LayerNorm": 28,
            "MatMul": 24, "Softmax": 12}


def inspect(directory):
    name = directory.name
    width = int(name.split("_")[1])
    check_context(directory / "context.json", name, width, TIERS[width])
    meta = json.loads((directory / "context.json").read_text())["info"]
    info = meta["graphs"][0]["info"]
    graph = json.loads((directory / f"{name}_net.json").read_text())["graph"]
    tensors = graph["tensors"]
    blocks = Counter()
    wide = Counter()
    matmul_types = Counter()
    conv = wide_conv = 0
    macs = wide_macs = conversion_elements = 0
    for node in graph["nodes"].values():
        op = node["type"]
        blocks[op] += 1
        output = tensors[node["output_names"][0]]
        size = math.prod(output["dims"])
        dtype = output["data_type"]
        if op in EXPECTED:
            if dtype not in (U8, U16):
                raise ValueError(f"Unexpected {op} output type {dtype}")
            wide[op] += int(dtype == U16)
        if op in ("FullyConnected", "MatMul"):
            # DA2 ViT only. FC and both attention products contract the last
            # axis of the left operand. Count by actual activation input type.
            left = tensors[node["input_names"][0]]
            if op == "MatMul":
                right = tensors[node["input_names"][1]]
                matmul_types[f'{left["data_type"]:#x} x {right["data_type"]:#x}'] += 1
            if left["data_type"] not in (U8, U16):
                raise ValueError(f"Unexpected {op} left operand")
            cost = size * left["dims"][-1]
            macs += cost
            if left["data_type"] == U16:
                wide_macs += cost
        if op in ("Conv2d", "TransposeConv2d"):
            # QAIRT HWIO, groups=1. For these two non-overlapping upsamplers
            # every spatial input position fans out to an entire kernel.
            src, kernel = (tensors[key] for key in node["input_names"][:2])
            if (list(node["scalar_params"]["group"].values()) != [1]
                    or src["data_type"] not in (U8, U16)):
                raise ValueError(f"Unexpected {op} input or group count")
            grid = output if op == "Conv2d" else src
            cost = math.prod(grid["dims"][:-1]) * math.prod(kernel["dims"])
            conv += cost
            if src["data_type"] == U16:
                wide_conv += cost
        if op == "Convert":
            conversion_elements += size
    if any(blocks[op] != n for op, n in EXPECTED.items()):
        raise ValueError(f"Unexpected DA2 graph structure: {blocks}")
    plan_path = directory / "plan.json"
    if name.endswith("_e6") and not plan_path.exists():
        raise ValueError(f"Missing plan for {name}")
    target_types = {}
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        for key in plan["targets"]:
            # Reshapes, GeLU and projection names may be fused or eliminated.
            t = tensors.get(re.sub('[^a-zA-Z0-9_]', '_', key))
            target_types[key] = t["data_type"] if t else None
        if name.endswith("_e6"):
            # Check both the requested overrides and the corresponding QNN tensors.
            extra = {f"/model/backbone/encoder/layer.{i}/{suffix}_output_0"
                     for suffix, ids in E6_PLANS[plan["plan"]].items() for i in ids}
            missing = {key for key, dtype in target_types.items() if dtype is None}
            if (len(target_types) != 75 + len(extra) or len(missing) != 8
                    or any("/mlp/activation_fn/" not in key for key in missing)
                    or any(target_types.get(key) != U16 for key in extra)
                    or any(dtype not in (None, U16) for dtype in target_types.values())
                    or wide["Conv2d"] != 31):
                raise ValueError(f"Converted graph differs from E6 plan in {directory}")
        if plan["plan"] == "balanced":
            eliminated = {key for key, dtype in target_types.items() if dtype is None}
            if (len(target_types) != 75 or len(eliminated) != 8
                    or any("/mlp/activation_fn/" not in key for key in eliminated)
                    or any(t not in (None, U16) for t in target_types.values())
                    or wide["FullyConnected"] != 8 or wide["MatMul"] != 4
                    or wide["Conv2d"] != 31 or 6 * wide_macs != macs
                    or blocks["Convert"] > 14):
                raise ValueError("Unexpected E5 balanced precision or conversion overhead")
    return dict(graph=name, matmul_types=dict(matmul_types), context_bytes=meta["contextBlobSize"],
                spill_bytes=info["graphBlobInfo"]["info"]["spillFillBufferSize"],
                operations=dict(blocks), outputs_u16=dict(wide), vit_macs=macs,
                vit_u16_macs=wide_macs, vit_u16_fraction=wide_macs / macs,
                conv_macs=conv, conv_u16_macs=wide_conv,
                core_u16_fraction=(wide_macs + wide_conv) / (macs + conv),
                convert_count=blocks["Convert"], convert_elements=conversion_elements,
                targets=target_types)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = inspect(args.directory)
    save(args.directory / "precision.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("targets", "operations")}))
