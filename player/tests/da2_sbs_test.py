"""Linux EGL tests. No Android device, model weights or QNN SDK required."""
from pathlib import Path
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"bench"))
import da2_sbs as sbs
from sbs_subtitles import time_ms


class SbsRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.gl = sbs.build(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_default_build_omits_layer_plan(self):
        self.assertFalse(hasattr(self.gl, "layerPlan"))

    def test_geometry(self):
        self.assertEqual(self.gl.checkEyes(),0)
        for w,h in sbs.TIERS.items():
            frame = np.zeros((1080,1920,3),'u1')
            frame[:540] = (255,7,3)
            frame[540:] = (0,2,251)
            pixels = np.empty((h,w,3),'u1')
            self.assertEqual(self.gl.reduceRgb(frame.ctypes.data,pixels.ctypes.data,w,h),0)
            self.assertTrue((pixels[:h//2]==[255,7,3]).all())
            self.assertTrue((pixels[h//2:]==[0,2,251]).all())

    def test_midpoint_occlusion(self):
        self.assertEqual(self.gl.checkMidpoint(),0)

    def test_luma_history(self):
        for w,h in sbs.TIERS.items():
            with self.subTest(width=w):
                self.assertEqual(self.gl.checkLumaHistory(w,h),0)

    def test_edge_locality(self):
        # A continuous surface must not paint a second, remote colour on
        # either side of the silhouette. Include full-strength step edges
        # and a narrow foreground slat on a textured background.
        for w,h in sbs.TIERS.items():
            with self.subTest(width=w):
                raw=np.zeros((h,w),'f')
                raw[:,w*2//5:w*3//5]=1
                raw[:,w//5:w//5+7]=.85
                small=np.full((h,w,3),(38,90,168),'u1')
                small[raw>0]=(220,110,30)
                rgb=cv.resize(small,(1920,1080),interpolation=cv.INTER_NEAREST)
                rgb[:,::8,1]+=12
                box=np.zeros(4,'i')
                state=np.zeros(3,'f')
                pixels=np.empty((1080,3840,4),'u1')
                audit=np.empty_like(pixels)
                self.assertEqual(self.gl.startReplay(w,h,1920,1),0)
                try:
                    self.assertEqual(self.gl.renderFrame(
                        rgb.ctypes.data,small.ctypes.data,raw.ctypes.data,pixels.ctypes.data,
                        audit.ctypes.data,state.ctypes.data,box.ctypes.data,None),0)
                finally:
                    self.gl.stopReplay()
                a=audit[::-1]
                m=sbs.measure(a,pixels[::-1,:,:3],rgb,None)
                self.assertEqual(m["fold_pairs"],0)
                self.assertEqual(m["extreme_pairs"],0)
                for eye in (0,1):
                    sl=slice(1920*eye,1920*(eye+1))
                    code=a[540,sl,1].astype('i')*256+a[540,sl,2]
                    off=(code/65535-.5)*192
                    src=np.arange(1920)+off
                    # Verify real parallax, including the narrow object.
                    self.assertGreater((1-2*eye)*(off[600]-off[960]),18)
                    self.assertGreater((1-2*eye)*(off[600]-off[398]),2)
                    ref=rgb[540,:,0]
                    out=pixels[539,sl,0].astype('i')
                    # Outside the 5-tap RCAS footprint red must stay local.
                    ix=np.clip(np.rint(src).astype('i'),2,1917)
                    flat=(ref[ix-2]==ref[ix+2]) & (a[540,sl,3]==255)
                    self.assertLessEqual(np.abs(out[flat]-ref[ix[flat]]).max(),2)
                    # Limit the width of background pulled along by the step.
                    edge=(w*2//5)*1920/w
                    skirt=(src>600)&(src<edge-.5)&(np.abs(off-off[600])>1)
                    self.assertLessEqual(int(skirt.sum()),68 if eye==0 else 44)

    def test_protection(self):
        for w,h in sbs.TIERS.items():
            y = h*7//8
            original = np.full((h,w,3),33,'u1')
            image = original.copy()
            text="STATION 04"
            scale=h/430
            (length,height),_=cv.getTextSize(text,cv.FONT_HERSHEY_SIMPLEX,scale,1)
            cv.putText(image,text,((w-length)//2,y+height//2),cv.FONT_HERSHEY_SIMPLEX,
                       scale,(240,)*3,1,cv.LINE_AA)
            box = np.zeros(4,'i')
            self.gl.protectText(image.ctypes.data,w,h,box.ctypes.data)
            self.assertTrue(box[0]<w//2<box[2] and box[1]<=y<box[3])
            np.testing.assert_array_equal(original,image)
            for background in [original, np.full_like(original,243)]:
                image=background.copy()
                self.gl.protectText(image.ctypes.data,w,h,box.ctypes.data)
                self.assertFalse(box.any())
                np.testing.assert_array_equal(background,image)

    def test_overlay_and_audit(self):
        w,h=448,252
        frame=np.full((1080,1920,3),85,'u1')
        frame[:,800:1100]=(132,73,13)
        small=cv.resize(frame,(w,h))
        raw=np.tile(np.linspace(0,1,w,dtype='f'),(h,1))
        layer=np.zeros((1080,1920,4),'u1')
        layer[900:940,820:1080]=(255,235,30,255)
        box=np.zeros(4,'i')
        def draw(audit,subtitle):
            self.assertEqual(self.gl.startReplay(w,h,960,audit),0)
            result=np.empty((540,1920,4),'u1')
            metrics=np.empty_like(result)
            state=np.empty(3,'f')
            try:
                self.assertEqual(self.gl.renderFrame(frame.ctypes.data,small.ctypes.data,raw.ctypes.data,
                    result.ctypes.data,metrics.ctypes.data if audit else None,state.ctypes.data,
                    box.ctypes.data,layer.ctypes.data if subtitle else None),0)
                return result[::-1].copy()
            finally:
                self.gl.stopReplay()
        plain=draw(False,False)
        np.testing.assert_array_equal(plain,draw(True,False))
        soft=draw(False,True)
        np.testing.assert_array_equal(plain[:440],soft[:440])
        for eye in (0,960):
            self.assertTrue((soft[450:470,eye+410:eye+540]==[255,235,30,255]).all())

    def test_overlay2d_state_and_stereo_parity(self):
        self.assertEqual(self.gl.checkOverlay2D(),0)
        self.test_overlay_and_audit()

    def test_stereo_modes_and_uniform_fallback(self):
        self.assertEqual(self.gl.checkStereoModes(),0)
        self.assertEqual(self.gl.checkEyes(),0)
        self.assertEqual(self.gl.checkMidpoint(),0)

    def test_cue_times(self):
        self.assertEqual(time_ms("01:02:03,012"),3723012)
        with self.assertRaises(ValueError):
            time_ms("00:90:22,000")


if __name__=="__main__":
    unittest.main()
