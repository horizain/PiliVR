#!/usr/bin/env python3
"""Extract and compile-validate all inline GLSL ES 3.00 / 3.10 shaders in player/native/."""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = ROOT / "native"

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

    fprintf(stderr, "Mesa GL_VERSION: %s\n", glGetString(GL_VERSION));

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


def collect_variants():
    files = sorted(NATIVE_DIR.glob("*.h")) + sorted(NATIVE_DIR.glob("*.cpp"))
    jobs = []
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
            if "#ifdef PILI_GUIDED_EYES" in src:
                variants.append(("_guided", src.replace("#version 300 es", "#version 300 es\n#define PILI_GUIDED_EYES 1", 1)))
            if "#ifdef STORE_IMG" in src:
                variants.append(("_store_img", src.replace("#version 310 es", "#version 310 es\n#define STORE_IMG 1", 1)))
            line_no = text.count("\n", 0, m.start()) + 1
            for variant, vsrc in variants:
                stage = infer_stage(vsrc)
                label = f"{path.name}:L{line_no}{variant} ({stage}, {len(vsrc)} bytes)"
                filename = f"{path.stem}_{idx}_L{line_no}{variant}.{stage}"
                jobs.append((label, stage, filename, vsrc))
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


def run_mesa(jobs, tmpdir: Path):
    cpp_path = tmpdir / "mesa_shader_check.cpp"
    exe_path = tmpdir / "mesa_shader_check"
    cpp_path.write_text(MESA_HELPER_CPP, encoding="utf-8")

    gxx = shutil.which("g++")
    if not gxx:
        print("ERROR: neither glslangValidator nor g++ found on PATH", file=sys.stderr)
        return None

    build = subprocess.run(
        [gxx, "-O2", "-std=c++17", str(cpp_path), "-o", str(exe_path), "-lEGL", "-lGLESv2"],
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        print("ERROR: failed to build Mesa EGL shader helper:", file=sys.stderr)
        if build.stderr.strip():
            print(build.stderr.strip(), file=sys.stderr)
        return None

    env = os.environ.copy()
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    env["EGL_PLATFORM"] = "surfaceless"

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

        proc = subprocess.run(args, capture_output=True, text=True, env=env)
        if proc.returncode == 99:
            print("ERROR: Mesa EGL/GLES 3.1 context unavailable:", file=sys.stderr)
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
            backend = "Mesa GLES 3.1"
            res = run_mesa(jobs, tmpdir)
            if res is None:
                return 2
            total, failed = res

    print(f"\nBackend: {backend}")
    print(f"GLSL Validation Summary: {total - failed}/{total} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
