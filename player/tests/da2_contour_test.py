"""Linux/Mesa tests for the offline E4 contour experiment (no QNN required)."""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"bench"))
from da2_contour import sbs, setup
from da2_contour_eval import crossings, parallax, silhouette


class Metrics(unittest.TestCase):
    def test_ramp(self):
        x = np.arange(-48,49)
        ramp = np.clip(.5+(x-4)/40,0,1)
        np.testing.assert_allclose(crossings(ramp,x,.1),(24.,4.,1.))
        self.assertIsNone(crossings(1-ramp,x,.1))
        self.assertIsNone(crossings(.01*ramp,x,.1))

    def test_inverse_and_sign(self):
        x = np.arange(1920)
        # The two output-to-source maps have different slopes on the ramp.
        offset = np.clip((x-960)*.1,-10,10)
        code = np.rint((np.hstack((-offset,offset))/192+.5)*65535).astype('uint16')
        pts = np.array([[910,12.5],[960,11],[1010,12]],'f')
        actual = parallax(np.tile(code,(32,1)),pts)
        np.testing.assert_allclose(actual,[-10/.99,0,10/.99],atol=.01)


class Shader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.gl = sbs.build(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def play(self, variant, positions, flat=False):
        before = setup(self.gl,variant)
        box,state = np.zeros(4,'i'),np.zeros(3,'f')
        eyes = np.empty((1080,3840,4),'u1')
        audit = np.empty_like(eyes)
        captures = []
        try:
            for x in positions:
                rgb = np.full((1080,1920,3),(50,110,144),'u1')
                rgb[:,x:] = (212,108,47)
                small = cv.resize(rgb,(448,252))
                q = (np.arange(448)+.5)*1920/448-.5
                # A soft depth boundary next to a crisp colour edge.
                d = np.clip(.5+(q-x)/28,0,1)
                if flat:
                    d = np.clip((q-260)/36,0,1)
                raw = np.tile(d,(252,1)).astype('f')
                args = (rgb,small,raw,eyes,audit,state,box)
                self.assertEqual(self.gl.renderFrame(*(v.ctypes.data for v in args),None),0)
                a = audit[::-1]
                code = a[...,1].astype('uint16')*256+a[...,2]
                self.assertTrue(np.isfinite(before).all())
                self.assertTrue((before>=.5).all() and (before<=1).all())
                sample = silhouette((eyes[::-1,:,:3],code,before),(x,540,1))
                captures.append((before.copy(),sample,sbs.sha(eyes)))
                for eye in np.hsplit(code,2):
                    step = 1 + np.diff(eye.astype("i"),axis=1)*(192/65535.)
                    self.assertGreater(step.min(),.5)
                    self.assertLess(step.max(),2.)
        finally:
            self.gl.stopReplay()
        return captures

    def test_support_and_reset(self):
        linear = self.play("linear",[950])[0]
        guided = self.play("guided",[950])[0]
        a,frozen,b = self.play("stable",[950,950,976])
        np.testing.assert_array_equal(a[0],frozen[0])
        again = self.play("stable",[950])[0]
        self.assertLess(guided[1]["pre_width"],linear[1]["pre_width"])
        self.assertEqual(guided[2],a[2])
        self.assertEqual(again[2],a[2])
        self.assertLess(abs(b[1]["pre_offset"]),5)
        self.assertGreater(b[1]["sbs_amp"],10)
        for d,_,_ in self.play("stable",[950,977],flat=True):
            # Moving colour boundary on a flat depth plateau.
            self.assertLess(float(np.ptp(d[100:400,430:540])),1e-5)


if __name__=="__main__":
    unittest.main()
