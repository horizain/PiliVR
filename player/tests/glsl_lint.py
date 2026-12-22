#!/usr/bin/env python3
"""Extract and compile-validate all inline GLSL ES 3.00 / 3.10 shaders in player/native/ using glslangValidator."""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = ROOT / "native"

SHADER_RE = re.compile(r'R"glsl\((.*?)\)glsl"', re.S)


def infer_stage(source: str) -> str:
    if "local_size_x" in source or "gl_GlobalInvocationID" in source:
        return "comp"
    if "gl_Position" in source:
        return "vert"
    return "frag"


def main() -> int:
    validator = shutil.which("glslangValidator")
    if not validator:
        print("ERROR: glslangValidator not found in PATH", file=sys.stderr)
        return 2

    files = sorted(NATIVE_DIR.glob("*.h")) + sorted(NATIVE_DIR.glob("*.cpp"))
    total = 0
    failed = 0

    with tempfile.TemporaryDirectory(prefix="pilivr_glsl_") as tmpdir:
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace")
            matches = list(SHADER_RE.finditer(text))
            for idx, m in enumerate(matches):
                src = m.group(1)
                if "#version" not in src:
                    continue
                variants = [("", src)]
                if "#ifdef DA2_FLOW" in src:
                    variants.append(("_flow", src.replace("#version 310 es", "#version 310 es\n#define DA2_FLOW 1", 1)))
                for variant, src in variants:
                    total += 1
                    line_no = text.count("\n", 0, m.start()) + 1
                    stage = infer_stage(src)
                    out_file = Path(tmpdir) / f"{path.stem}_{idx}_L{line_no}{variant}.{stage}"
                    out_file.write_text(src, encoding="utf-8")

                    # Pure OpenGL ES front-end validation (no SPIR-V flags).
                    proc = subprocess.run(
                        [validator, str(out_file)],
                        capture_output=True,
                        text=True,
                    )
                    if proc.returncode != 0:
                        failed += 1
                        print(f"FAIL {path.name}:L{line_no}{variant} ({stage}):")
                        if proc.stdout.strip():
                            print(proc.stdout.strip())
                        if proc.stderr.strip():
                            print(proc.stderr.strip())
                    else:
                        print(f"PASS {path.name}:L{line_no}{variant} ({stage}, {len(src)} bytes)")

    print(f"\nGLSL Validation Summary: {total - failed}/{total} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
