#!/usr/bin/env python3
"""Compile-validate the player's inline GLSL ES shaders and the sparse background benchmark."""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = ROOT / "native"
sys.path.insert(0, str(ROOT.parent / "bench"))
from da2_background_draw import sparse_fragment

SHADER_RE = re.compile(r'R"glsl\((.*?)\)glsl"', re.S)

MESA_HELPER_CPP = r'''
#define EGL_EGLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
    setenv("EGL_PLATFORM", "surfaceless", 1);
    setenv("LIBGL_ALWAYS_SOFTWARE", "1", 1);

    EGLDisplay dpy = EGL_NO_DISPLAY;
    if (eglGetPlatformDisplay) {
        dpy = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
    }
    if (dpy == EGL_NO_DISPLAY) dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (dpy == EGL_NO_DISPLAY) {
        fprintf(stderr, "eglGetDisplay failed\n");
        return 99;
    }

    EGLint major = 0, minor = 0;
    if (!eglInitialize(dpy, &major, &minor)) {
        fprintf(stderr, "eglInitialize failed: 0x%x\n", eglGetError());
        return 99;
    }
    if (!eglBindAPI(EGL_OPENGL_ES_API)) {
        fprintf(stderr, "eglBindAPI failed: 0x%x\n", eglGetError());
        return 99;
    }

    const EGLint cfgAttrs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_NONE
    };
    EGLConfig cfg = nullptr;
    EGLint numCfg = 0;
    if (!eglChooseConfig(dpy, cfgAttrs, &cfg, 1, &numCfg) || numCfg == 0) {
        const EGLint fallbackAttrs[] = {
            EGL_SURFACE_TYPE, 0,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
            EGL_NONE
        };
        if (!eglChooseConfig(dpy, fallbackAttrs, &cfg, 1, &numCfg) || numCfg == 0) {
            fprintf(stderr, "eglChooseConfig failed: 0x%x\n", eglGetError());
            return 99;
        }
    }

    const EGLint ctxAttrs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3,
        EGL_CONTEXT_MINOR_VERSION, 1,
        EGL_NONE
    };
    EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctxAttrs);
    if (ctx == EGL_NO_CONTEXT || !eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
        fprintf(stderr, "GLES 3.1 context creation failed: 0x%x\n", eglGetError());
        return 99;
    }

    fprintf(stderr, "GL_VERSION: %s\n", glGetString(GL_VERSION));

    int failures = 0;
    int idx = 0;
    for (int i = 1; i + 1 < argc; i += 2, ++idx) {
        std::string stage = argv[i];
        std::string path = argv[i + 1];
        std::ifstream in(path);
        std::ostringstream ss;
        ss << in.rdbuf();
        std::string src = ss.str();

        GLenum type = GL_FRAGMENT_SHADER;
        if (stage == "vert") type = GL_VERTEX_SHADER;
        else if (stage == "comp") type = GL_COMPUTE_SHADER;

        GLuint sh = glCreateShader(type);
        const char* csrc = src.c_str();
        glShaderSource(sh, 1, &csrc, nullptr);
        glCompileShader(sh);

        GLint ok = GL_FALSE;
        glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);

        GLint logLen = 0;
        glGetShaderiv(sh, GL_INFO_LOG_LENGTH, &logLen);
        std::string log;
        if (logLen > 0) {
            log.resize(logLen);
            glGetShaderInfoLog(sh, logLen, nullptr, &log[0]);
            while (!log.empty() && (log.back() == '\0' || log.back() == '\n')) log.pop_back();
        }
        glDeleteShader(sh);

        if (ok == GL_TRUE) {
            printf("===SHADER %d PASS===\n", idx);
        } else {
            ++failures;
            printf("===SHADER %d FAIL===\n%s\n", idx, log.c_str());
        }
    }
    fflush(stdout);
    return failures > 0 ? 1 : 0;
}
'''


def infer_stage(source: str) -> str:
    if "local_size_x" in source or "gl_GlobalInvocationID" in source:
        return "comp"
    if "gl_Position" in source:
        return "vert"
    return "frag"


def shader_literal(file_name: str, name: str) -> str:
    source = (NATIVE_DIR / file_name).read_text(encoding="utf-8")
    marker = re.search(rf'\b{name}(?:\[\])?\s*=\s*(?:program\()?R"glsl\(', source)
    return source[marker.end():source.index(')glsl"', marker.end())]


def collect_variants():
    files = sorted(NATIVE_DIR.glob("*.h")) + sorted(NATIVE_DIR.glob("*.cpp"))
    layers = shader_literal("projected_layers.h", "kProjectedLayers")
    replacements = {
        "// PILI_PROJECTED_LAYERS": layers,
        "// PILI_HORIZONTAL_CLIFF": layers[layers.index("bool horizontalCliff("):
                                            layers.index("// END HORIZONTAL CLIFF")],
        "// PILI_GUIDE_TRACK": shader_literal("motion_surface.h", "kGuideTrack"),
        "// PILI PROJECTION MATH": shader_literal("stereo_projector.h", "projectionMath"),
    }
    jobs = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for idx, m in enumerate(SHADER_RE.finditer(text)):
            src = m.group(1)
            if path.name == "projected_bg_cache.h":
                if "#version" in src:
                    continue
                src = shader_literal(path.name, "kHeader") + src
            if "#version" not in src:
                continue
            projected = "// PILI_PROJECTED_LAYERS" in src
            for marker, code in replacements.items():
                src = src.replace(marker, code)
            variants = [("", src)]
            def define(name, source=src):
                version, body = source.split("\n", 1)
                return f"{version}\n#define {name} 1\n{body}"
            if "// PILI EDGE ASSIST" in src:
                snippet = shader_literal("camera_visibility.h", "edgeResolve")
                variants.append(("_hybrid_518", src.replace("// PILI EDGE ASSIST", snippet)))
                variants.append(("_hybrid_surface", src.replace(
                    "// PILI EDGE ASSIST", "#define PILI_SURFACE_ONLY 1\n" + snippet)))
            if "#ifdef CAMERA_MATERIAL_ONLY" in src:
                material = define("CAMERA_MATERIAL_ONLY")
                variants.append(("_camera_material", material))
                if "#ifdef CONTINUOUS_MATERIAL" in src:
                    variants.append(("_continuous_material", define("CONTINUOUS_MATERIAL", material)))
            if "#ifdef DA2_FLOW" in src:
                variants.append(("_flow", define("DA2_FLOW")))
            if "PILI_GUIDED_EYES" in src:
                variants.append(("_guided", define("PILI_GUIDED_EYES")))
            if "#ifdef STORE_IMG" in src:
                variants.append(("_store_img", define("STORE_IMG")))
            if "#ifdef PILI_INTERVAL_64" in src:
                variants.append(("_interval_64", define("PILI_INTERVAL_64")))
            if "#ifdef PILI_DONOR_CLASSIFY" in src:
                variants.append(("_donor_classify", define("PILI_DONOR_CLASSIFY")))
                variants.append(("_donor_search", define("PILI_DONOR_SEARCH")))
            if projected:
                start = src.index("float eyeReachAt(")
                end = src.index("// BEGIN HORIZONTAL CLIFF", start)
                lean = src[:start] + src[end:]
                variants.append(("_eyes", define("PILI_PROJECTED_EYES", lean)))
                sharp = define("PILI_SHARPENED_BASE", lean)
                variants.append(("_eyes_sharpened", define("PILI_PROJECTED_EYES", sharp)))
                reveal = define("PILI_PROJECTED_REVEAL")
                variants.append(("_reveal", reveal))
                donor = define("PILI_DONOR_ONLY_REVEAL", reveal).replace("#version 300 es", "#version 310 es", 1)
                variants.append(("_reveal_donor", donor))
            line_no = text.count("\n", 0, m.start()) + 1
            for variant, vsrc in variants:
                stage = infer_stage(vsrc)
                label = f"{path.name}:L{line_no}{variant} ({stage}, {len(vsrc)} bytes)"
                filename = f"{path.stem}_{idx}_L{line_no}{variant}.{stage}"
                jobs.append((label, stage, filename, vsrc))
    stereo = shader_literal("video.h", "stereo2d").replace("// PILI_PROJECTED_LAYERS", layers, 1)
    sparse = sparse_fragment(stereo)
    jobs.append((f"da2_background_draw.py (frag, {len(sparse)} bytes)", "frag",
                 "da2_background_draw.frag", sparse))
    return jobs


def run_glslang(validator: str, jobs, tmpdir: Path):
    failed = 0
    for label, stage, filename, src in jobs:
        out_file = tmpdir / filename
        out_file.write_text(src, encoding="utf-8")
        proc = subprocess.run([validator, str(out_file)], capture_output=True, text=True)
        if proc.returncode != 0:
            failed += 1
            print(f"FAIL {label}:")
            if proc.stdout.strip():
                print(proc.stdout.strip())
            if proc.stderr.strip():
                print(proc.stderr.strip())
        else:
            print(f"PASS {label}")
    return len(jobs), failed


def angle_directory():
    if sys.platform == "darwin":
        angle = Path("/Applications/Visual Studio Code.app/Contents/Frameworks/"
                     "Electron Framework.framework/Versions/A/Libraries")
        if (angle / "libEGL.dylib").is_file():
            return angle
    return None


def egl_setup(tmpdir: Path, angle: Path = None):
    """Use the same headers and software renderer for lint and stereo replays."""
    flags = []
    if angle:
        headers = ROOT / ".tools/android-ndk-r29/toolchains/llvm/prebuilt/darwin-x86_64/sysroot/usr/include"
        include_dir = tmpdir / "egl-headers"
        include_dir.mkdir()
        for name in ("EGL", "GLES2", "GLES3", "KHR"):
            (include_dir / name).symlink_to(headers / name, target_is_directory=True)
        flags = ["-DEGL_NO_PLATFORM_SPECIFIC_TYPES", "-I", str(include_dir), "-L", str(angle), f"-Wl,-rpath,{angle}"]
    env = os.environ.copy()
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    env["EGL_PLATFORM"] = "surfaceless"
    if angle:
        env["ANGLE_DEFAULT_PLATFORM"] = "swiftshader"
        env["VK_ICD_FILENAMES"] = str(angle / "vk_swiftshader_icd.json")
        # The Electron dylibs use ./libEGL.dylib and ./libGLESv2.dylib
        # install names, even when the test binary has an absolute rpath.
        env["DYLD_LIBRARY_PATH"] = str(angle)
    return flags + ["-lEGL", "-lGLESv2"], env


def run_egl(jobs, tmpdir: Path, angle: Path = None):
    cpp_path = tmpdir / "mesa_shader_check.cpp"
    exe_path = tmpdir / "mesa_shader_check"
    cpp_path.write_text(MESA_HELPER_CPP, encoding="utf-8")

    gxx = shutil.which("g++")
    if not gxx:
        print("ERROR: neither glslangValidator nor g++ found on PATH", file=sys.stderr)
        return None

    flags, env = egl_setup(tmpdir, angle)
    build = subprocess.run(
        [gxx, "-O2", "-std=c++17", str(cpp_path), "-o", str(exe_path), *flags],
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        print("ERROR: failed to build EGL shader helper:", file=sys.stderr)
        if build.stderr.strip():
            print(build.stderr.strip(), file=sys.stderr)
        return None

    results = []
    chunk_size = 100
    for start in range(0, len(jobs), chunk_size):
        chunk = jobs[start:start + chunk_size]
        paths = []
        args = [str(exe_path)]
        for k, (_label, stage, filename, src) in enumerate(chunk):
            fpath = tmpdir / f"batch_{start + k}_{filename}"
            fpath.write_text(src, encoding="utf-8")
            paths.append(fpath)
            args.extend([stage, str(fpath)])

        proc = subprocess.run(args, capture_output=True, text=True, env=env, cwd=angle)
        if proc.returncode == 99:
            print("ERROR: EGL/GLES 3.1 context unavailable:", file=sys.stderr)
            if proc.stderr.strip():
                print(proc.stderr.strip(), file=sys.stderr)
            return None

        blocks = re.findall(r"===SHADER (\d+) (PASS|FAIL)===\n(.*?)(?====SHADER |\Z)", proc.stdout, re.S)
        by_idx = {int(b[0]): (b[1], b[2].strip()) for b in blocks}
        for k, (label, _stage, _filename, _src) in enumerate(chunk):
            status, log = by_idx.get(k, ("FAIL", f"missing helper result (rc={proc.returncode}): {proc.stderr.strip()}"))
            results.append((label, status == "PASS", log))

    failed = 0
    for label, ok, log in results:
        if ok:
            print(f"PASS {label}")
        else:
            failed += 1
            print(f"FAIL {label}:")
            if log:
                print(log)
    return len(results), failed


def main() -> int:
    jobs = collect_variants()
    validator = shutil.which("glslangValidator")

    with tempfile.TemporaryDirectory(prefix="pilivr_glsl_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        if validator:
            backend = "glslangValidator"
            total, failed = run_glslang(validator, jobs, tmpdir)
        else:
            angle = angle_directory()
            backend = "ANGLE GLES 3.1" if angle else "Mesa GLES 3.1"
            res = run_egl(jobs, tmpdir, angle)
            if res is None:
                return 2
            total, failed = res

    print(f"\nBackend: {backend}")
    print(f"GLSL Validation Summary: {total - failed}/{total} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
