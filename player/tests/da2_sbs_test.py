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

    def test_cue_times(self):
        self.assertEqual(time_ms("01:02:03,012"),3723012)
        with self.assertRaises(ValueError):
            time_ms("00:90:22,000")


if __name__=="__main__":
    unittest.main()
