"""Linux surfaceless GLES 3.1 test for bench/da2_slope.py."""
import ctypes as ct
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
import da2_slope

CPP = r'''
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <cstdio>
#include <cstring>
static EGLDisplay dp; static EGLContext cx;
static int init(){
 if(cx) return 0;
 dp=eglGetDisplay(EGL_DEFAULT_DISPLAY);
 if(dp==EGL_NO_DISPLAY||!eglInitialize(dp,nullptr,nullptr)||!eglBindAPI(EGL_OPENGL_ES_API)) return 1;
 EGLint o[]={EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,EGL_RENDERABLE_TYPE,EGL_OPENGL_ES3_BIT_KHR,EGL_NONE},n=0;
 EGLConfig cf; if(!eglChooseConfig(dp,o,&cf,1,&n)||n!=1) return 2;
 EGLint a[]={EGL_CONTEXT_CLIENT_VERSION,3,EGL_NONE}; cx=eglCreateContext(dp,cf,EGL_NO_CONTEXT,a);
 return (!cx||!eglMakeCurrent(dp,EGL_NO_SURFACE,EGL_NO_SURFACE,cx))?3:0;
}
static GLuint program(const char* s){
 GLuint o=glCreateShader(GL_COMPUTE_SHADER), p=0;
 glShaderSource(o,1,&s,nullptr); glCompileShader(o);
 GLint ok=0; glGetShaderiv(o,GL_COMPILE_STATUS,&ok);
 if(!ok){char b[512]; glGetShaderInfoLog(o,sizeof b,nullptr,b); fprintf(stderr,"shader: %s\n",b); return 0;}
 p=glCreateProgram(); glAttachShader(p,o); glLinkProgram(p); glDeleteShader(o);
 glGetProgramiv(p,GL_LINK_STATUS,&ok);
 if(!ok){char b[512]; glGetProgramInfoLog(p,sizeof b,nullptr,b); fprintf(stderr,"link: %s\n",b); glDeleteProgram(p); return 0;}
 return p;
}
static int step(const char* s,GLuint b0,GLuint b1,int w,int h,float dx,float dy,int groups){
 GLuint p=program(s); if(!p) return -1;
 glUseProgram(p);
 glUniform1i(glGetUniformLocation(p,"uW"),w); glUniform1i(glGetUniformLocation(p,"uH"),h);
 glUniform1f(glGetUniformLocation(p,"uDx"),dx); glUniform1f(glGetUniformLocation(p,"uDy"),dy);
 glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,b0); glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,b1);
 glDispatchCompute(groups,1,1); glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
 GLenum err=glGetError();
 glUseProgram(0); glDeleteProgram(p); return err==GL_NO_ERROR?0:-2;
}
static int read(GLuint b,float* p,size_t n){
 if(!p||!n) return 0;
 glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
 glBindBuffer(GL_SHADER_STORAGE_BUFFER,b);
 void* ptr=glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,GLsizeiptr(n*sizeof(float)),GL_MAP_READ_BIT);
 if(!ptr){glGetError(); glBindBuffer(GL_SHADER_STORAGE_BUFFER,0); return -1;}
 std::memcpy(p,ptr,n*sizeof(float));
 GLboolean ok=glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
 GLenum err=glGetError();
 glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
 return (ok==GL_TRUE&&err==GL_NO_ERROR)?0:-2;
}
extern "C" int da2_slope_run(const char* hs,const char* vs,const float* d,int w,int h,float dx,float dy,float* hu,float* hsu,float* out){
 if(init()) return -1;
 size_t n=(size_t)w*h; GLuint b[2]; glGenBuffers(2,b);
 for(int j=0;j<2;j++){glBindBuffer(GL_SHADER_STORAGE_BUFFER,b[j]); glBufferData(GL_SHADER_STORAGE_BUFFER,n*4,d,GL_STATIC_DRAW);}
 if(step(hs,b[0],b[1],w,h,dx,dy,(h+63)/64)){glDeleteBuffers(2,b); return -2;}
 if(read(b[0],hu,n)||read(b[1],hsu,n)){glDeleteBuffers(2,b); return -4;}
 if(step(vs,b[0],b[1],w,h,dx,dy,(w+63)/64)){glDeleteBuffers(2,b); return -3;}
 if(read(b[1],out,n)){glDeleteBuffers(2,b); return -5;}
 glDeleteBuffers(2,b); return 0;
}
'''


def build(tmp):
    os.environ.setdefault("EGL_PLATFORM", "surfaceless"); os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    src, lib = Path(tmp)/"slope.cpp", Path(tmp)/"slope.so"; src.write_text(CPP)
    subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", str(src),
                    "-o", str(lib), "-lEGL", "-lGLESv2"], check=True)
    dll = ct.CDLL(str(lib)); fn = dll.da2_slope_run
    fn.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_void_p, ct.c_int, ct.c_int,
                   ct.c_float, ct.c_float, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int; return dll


def envelopes(a, d, axis):
    a = np.moveaxis(np.asarray(a, np.float32), axis, -1)
    hi, lo, bh, bl = a.copy(), a.copy(), a.copy(), a.copy()
    for i in range(1, a.shape[-1]):
        hi[..., i] = np.maximum(a[..., i], hi[..., i-1]-d); lo[..., i] = np.minimum(a[..., i], lo[..., i-1]+d)
    for i in range(a.shape[-1]-2, -1, -1):
        bh[..., i] = np.maximum(a[..., i], bh[..., i+1]-d); bl[..., i] = np.minimum(a[..., i], bl[..., i+1]+d)
    return np.moveaxis(np.maximum(hi, bh), -1, axis), np.moveaxis(np.minimum(lo, bl), -1, axis)


def axis_limit(a, d, axis):
    hi, lo = envelopes(a, 2*d, axis); q = .5*(hi+lo); hi, lo = envelopes(q, d, axis)
    return .5*(hi+lo)


def reference(d, dx, dy):
    h = axis_limit(d, dx, 1); v = axis_limit(h, dy, 0); w = d.shape[1]
    x = np.arange(w, dtype=np.float32)[None, :]; room = np.float32(dx)*np.minimum(x, w-1-x)
    return h, np.clip(v, .5-room, .5+room)


def combine(u, l):
    gap = np.maximum(0, u-l); t = np.minimum(gap, .42)
    return l+(gap-t)+t*t*(.5/.42)


def pattern(shape, name, rng):
    h, w = shape; y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    if name == "ramp_h": return np.clip((x-.2*w)/(.6*w), 0, 1).astype(np.float32)
    if name == "ramp_v": return np.clip((y-.2*h)/(.6*h), 0, 1).astype(np.float32)
    if name == "thin":
        a = np.full(shape, .35, np.float32); a[h//2, :] = .95; a[:, w//3] = .05
        return a
    a = rng.random(shape).astype(np.float32)
    if name == "border": a[0, :] = 1.; a[-1, :] = 0.; a[:, 0] = 1.; a[:, -1] = 0.
    return a


class SlopeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.gl = build(cls.tmp.name)
        cls.hsrc = da2_slope.shader_source("h").encode(); cls.vsrc = da2_slope.shader_source("v").encode()

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def gpu(self, data, dx, dy):
        data = np.ascontiguousarray(data, np.float32); h, w = data.shape
        hu, hs, out = (np.empty_like(data) for _ in range(3))
        rc = self.gl.da2_slope_run(self.hsrc, self.vsrc, data.ctypes.data, w, h, dx, dy,
                                   hu.ctypes.data, hs.ctypes.data, out.ctypes.data)
        self.assertEqual(rc, 0, f"GLES run failed: {rc}"); return hu, hs, out

    def check(self, name, d, dx, dy):
        h, w = d.shape; hu, hs, out = self.gpu(d, dx, dy); eh, eo = reference(d, dx, dy); tol = 2e-6
        np.testing.assert_allclose(hu, eh, rtol=0, atol=tol, err_msg=name+" H")
        np.testing.assert_array_equal(hu, hs, err_msg=name+" H buffers differ")
        np.testing.assert_allclose(out, eo, rtol=0, atol=tol, err_msg=name+" V")
        for ax, lim, arr, tag in ((1, dx, hu, "H x"), (1, dx, out, "x"), (0, dy, out, "y")):
            if arr.shape[ax] > 1: self.assertLessEqual(np.abs(np.diff(arr, axis=ax)).max(), lim+tol, name+" "+tag)
        self.assertTrue(hu.min() >= d.min()-tol and hu.max() <= d.max()+tol, name+" H range")
        x = np.arange(w, dtype=np.float32)[None, :]; room = dx*np.minimum(x, w-1-x)
        self.assertTrue(out.min() >= min(float(d.min()), .5)-tol and out.max() <= max(float(d.max()), .5)+tol, name+" range")
        self.assertTrue(np.all((out >= .5-room-tol) & (out <= .5+room+tol)), name+" room")
        return hu, hs, out

    def test_patterns(self):
        rng = np.random.default_rng(20261223)
        cases = [((37, 70), .05, .07, ("ramp_h", "ramp_v", "thin", "noise", "border")),
                 ((65, 64), .04, .06, ("noise", "border")),
                 ((294, 518), .02, .03, ("ramp_h", "thin", "noise", "border"))]
        for shape, dx, dy, names in cases:
            for name in names:
                with self.subTest(shape=shape, pattern=name):
                    self.check(f"{shape} {name}", pattern(shape, name, rng), dx, dy)

    def test_ideal_step(self):
        n, dx, dy, base, near = 129, .04, .04, .5, .95
        yy, xx = np.mgrid[0:n, 0:n]; mid = .5*(base+near)
        for axis in (0, 1):
            d = np.where((yy >= n//2) if axis == 0 else (xx >= n//2), near, base).astype(np.float32)
            with self.subTest(axis=axis):
                hu, hs, out = self.check(f"step{axis}", d, dx, dy)
                step = dy if axis == 0 else dx; line = out[:, n//2] if axis == 0 else out[n//2, :]
                sl = slice(32, 97)
                self.assertAlmostEqual(float(line[n//2-1]), mid-step/2, delta=2e-6)
                self.assertAlmostEqual(float(line[n//2]), mid+step/2, delta=2e-6)
                self.assertTrue(np.all(np.diff(line[sl]) >= -2e-6))
                hi, lo = envelopes(d, step, axis); orig = combine(hi, lo)
                oline = orig[:, n//2] if axis == 0 else orig[n//2, :]
                lo_t, hi_t = base+.2*(near-base), base+.8*(near-base)
                def width20_80(v):
                    idx = np.flatnonzero((v[sl] >= lo_t) & (v[sl] <= hi_t))
                    return int(idx[-1]-idx[0]) if len(idx) else 0
                self.assertLess(width20_80(line), width20_80(oline), "centered step should be narrower")

    def test_identity_when_bounded(self):
        h, w, dx, dy = 37, 70, .02, .04
        x = np.arange(w, dtype=np.float32)[None, :]; y = np.arange(h, dtype=np.float32)[:, None]
        room = dx*np.minimum(x, w-1-x); d = (.5+room*(.4+.2*y/(h-1))).astype(np.float32)
        hu, hs, out = self.check("identity", d, dx, dy)
        for z, tag in ((hu, "H"), (hs, "H surf"), (out, "V")):
            np.testing.assert_allclose(z, d, rtol=0, atol=2e-6, err_msg=tag+" identity")

    def test_stage9_variants(self):
        import da2_slope_balanced as bal
        import da2_slope_shoulder as sh
        def curve(kind, g):
            g = np.asarray(g, np.float64); k = .42; t = np.minimum(g, k); a = t/k
            e = t*t*(.5/k) if kind == "old" else t*a*a*(1-.5*a) if kind == "shoulder" else t*a*a*(2+a*(a-2.5))
            return g-t+e
        gs = np.linspace(0, .5, 501); old = curve("old", gs)
        for kind in ("shoulder", "balanced"):
            c = curve(kind, gs)
            self.assertTrue(np.all(np.diff(c) >= -1e-12), kind+" monotonic")
            self.assertTrue(np.all(np.abs(np.diff(c)) <= np.diff(gs)+1e-12), kind+" nonexpansive")
            self.assertTrue(np.all((c >= -1e-12) & (c <= gs+1e-12)), kind+" bounds")
            np.testing.assert_allclose(c[[0, -1]], old[[0, -1]], rtol=0, atol=1e-12, err_msg=kind+" endpoints")
        self.assertAlmostEqual(float(curve("balanced", .21)), float(curve("old", .21)), delta=1e-12)
        hdr = (Path(__file__).resolve().parents[1] / "native" / "disparity_gpu.h").read_text(encoding="utf-8")
        rng = np.random.default_rng(518); h, w = 41, 56
        yy, xx = np.mgrid[0:h, 0:w]
        step = ((xx >= w//2) | (yy >= h//2)).astype(np.float32)
        d = (.55 + .3*step + .12*rng.random((h, w))).astype(np.float32)
        dx, dy = np.float32(.024), np.float32(.03)
        def combine(u, l, kind):
            gap = np.maximum(np.float32(0), u-l); k = np.float32(.42); t = np.minimum(gap, k); a = t/k
            e = t*a*a*(1-.5*a) if kind == "shoulder" else t*a*a*(2+a*(a-2.5))
            return l+(gap-t)+e
        x = np.arange(w, dtype=np.float32)[None, :]
        room = dx*np.minimum(x, np.float32(w-1)-x)
        hu, hl = envelopes(d, dx, 1)
        vu, vl = envelopes(hu, dy, 0)[0], envelopes(hl, dy, 0)[1]
        for kind in ("shoulder", "balanced"):
            patched = sh.patch_header(hdr) if kind == "shoulder" else bal.patch_header(hdr)
            saved = self.hsrc, self.vsrc
            self.hsrc = sh.shader_source(patched, "h").encode()
            self.vsrc = sh.shader_source(patched, "v").encode()
            try: hu_g, hl_g, out = self.gpu(d, float(dx), float(dy))
            finally: self.hsrc, self.vsrc = saved
            ref = np.clip(combine(vu, vl, kind), np.float32(.5)-room, np.float32(.5)+room)
            self.assertTrue(np.isfinite(out).all() and np.isfinite(hu_g).all() and np.isfinite(hl_g).all(), kind+" finite")
            err = max(float(np.max(np.abs(out-ref))), float(np.max(np.abs(hu_g-hu))), float(np.max(np.abs(hl_g-hl))))
            self.assertLess(err, 2e-6, kind+" error")
            self.assertLessEqual(float(np.abs(np.diff(out, axis=1)).max()), float(dx)+2e-6, kind+" dx")
            self.assertLessEqual(float(np.abs(np.diff(out, axis=0)).max()), float(dy)+2e-6, kind+" dy")
            self.assertLess(float(np.max(np.abs(out[:, [0, -1]] - np.float32(.5)))), 2e-6, kind+" border")
            self.assertTrue(np.all((out >= np.float32(.5)-room-2e-6) & (out <= np.float32(.5)+room+2e-6)), kind+" room")


if __name__ == "__main__":
    unittest.main()
