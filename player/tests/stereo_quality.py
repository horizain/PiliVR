#!/usr/bin/env python3
"""Build and run the host stereo checks against the current checkout."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import glsl_lint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="limit the eye renderer to invariants and border cases")
    mode.add_argument("--quality", action="store_true", help="require the original 518 capture and run every check")
    parser.add_argument("--hybrid-518", action="store_true", help="test the continuous 518 video path")
    parser.add_argument("--strict-geometry", action="store_true",
                        help="require exact legacy layer positions in 518 quality tests")
    args = parser.parse_args()
    root = glsl_lint.ROOT
    capture = os.getenv("PILIVR_XRAY_DIR")
    if args.quality and not capture:
        parser.error("--quality requires PILIVR_XRAY_DIR")
    if capture and not args.quick:
        for suffix in ("smooth.bin", "raw.bin", "src.rgba", "bggeom.bin", "bgcol.rgba"):
            file = Path(capture) / ("xray_real_" + suffix)
            if not file.is_file():
                parser.error(f"missing capture file {file}")

    # Test the motion audit on synthetic controls. Real headset logs and
    # uncompressed eye crops are checked separately with stereo_motion.py.
    subprocess.run([sys.executable, root / "tests" / "stereo_motion_test.py"], check=True)
    subprocess.run([sys.executable, root / "tests" / "stereo_replay_test.py"], check=True)
    if glsl_lint.main():
        return 1
    with tempfile.TemporaryDirectory(prefix="pilivr_stereo_") as tmp:
        flags, env = glsl_lint.egl_setup(Path(tmp), glsl_lint.angle_directory())
        if capture:
            env["PILIVR_XRAY_DIR"] = str(Path(capture).resolve())
        else:
            env.pop("PILIVR_XRAY_DIR", None)
        cxx = os.getenv("CXX", "c++")
        for name in ("StageBQualityTest", "SpaceDepthTest", "CommercialDepthAuditTest",
                     "CaptionFilterTest", "RefreshRateTest",
                     "DepthCadenceTest", "StereoPlaybackTraceTest", "CameraSchedulingTest", "StereoJbuTest"):
            print(f"Building {name}", flush=True)
            exe = Path(tmp) / name
            gpu = name in ("DepthCadenceTest", "StereoJbuTest")
            command = [cxx, "-std=c++17", "-O2", "-pthread", "-I", root / "native",
                       root / "tests" / (name + ".cpp"), "-o", exe]
            if args.hybrid_518 and name in ("StereoJbuTest", "CaptionFilterTest"):
                command.append("-DPILI_HYBRID_518=1")
            subprocess.run(command + (flags if gpu else []), check=True)
            run = [exe]
            if name == "StereoJbuTest":
                run.append(root / "native" / "video.h")
                if args.quick:
                    run.append("--invariants")
                elif args.quality:
                    run.append("--quality")
            subprocess.run(run, cwd=root.parent, env=env, check=True)
            if name == "StereoJbuTest":
                if args.quality and args.hybrid_518 and not args.strict_geometry:
                    # The device matrix is the visual gate. Report the old
                    # layer geometry targets separately from lost contours.
                    subprocess.run([exe, root / "native" / "video.h", "--camera-surface"],
                                   cwd=root.parent, env=env, check=True)
                    continue
                camera_mode = "--camera-accept" if args.quality else "--camera-unit"
                subprocess.run([exe, root / "native" / "video.h", camera_mode],
                               cwd=root.parent, env=env, check=True)
                if args.quality and args.hybrid_518:
                    subprocess.run([exe, root / "native" / "video.h", "--camera-hd"],
                                   cwd=root.parent, env=env, check=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as failure:
        sys.exit(f"{failure.cmd[0]} failed with status {failure.returncode}")
