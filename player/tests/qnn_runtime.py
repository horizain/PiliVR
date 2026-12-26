"""Compile and run QnnDepth against a mock QNN driver on Linux, without Android."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PLAYER = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", nargs=2, type=Path, metavar=("EVAL_DATA", "WALK"))
    args = parser.parse_args()
    sdk = Path(os.environ["QNN_SDK_ROOT"])
    files = []
    if args.cache:
        sys.path.insert(0, str(PLAYER.parent / "bench"))
        from da2_attention_eval import samples
        for _, rgb, depth, *_ in samples(*args.cache):
            files.extend((rgb, depth))

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # The host stubs are declared in QnnRuntimeTest.cpp.
        (root / "android").mkdir()
        for name in ("asset_manager.h", "log.h"):
            (root / "android" / name).touch()
        exe = root / "runtime"
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-no-pie",
                        "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                        "-I", root, "-I", PLAYER / "native", "-I", sdk / "include/QNN",
                        PLAYER / "tests/QnnRuntimeTest.cpp", "-pthread", "-ldl", "-o", exe], check=True)
        subprocess.run([exe], input="".join(f"{p}\n" for p in files), text=True, check=True,
                       timeout=None if files else 30)


if __name__ == "__main__":
    main()
