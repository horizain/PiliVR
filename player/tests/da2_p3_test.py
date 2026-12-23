"""Host-only binocular recovery. No QNN runtime, headset or network required."""
from pathlib import Path
import sys
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"bench"))
from da2_history import H, W, Source
from da2_p3_capture import OFFSETS
from da2_p3 import recover, validate
from da2_p3_anchor import limit


class Recovery(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(2)
        self.bg = np.full((H,W,3),85,'u1')
        self.depth = np.full((H,W),.55,'f')
        self.base = np.full((H,W*2,3),85,'u1')
        self.base[:,810:1110] = (183,57,22)
        self.base[:,W+790:W+1090] = (183,57,22)
        self.base[:,800:810] = 23
        self.base[:,W+1090:W+1100] = 23
        self.old = self.scene(130)
        self.other = self.scene(201)
        self.now = self.scene(80,blocked=True)
        y = np.tile(np.arange(430,470),2)
        self.e = dict(x=np.repeat([800,1099],40),y=y,s=np.repeat([1,-1],40),
                      eye=np.repeat([0,1],40),far=np.full(80,.55),near=np.full(80,.79))
        w = np.ones((80,len(OFFSETS)),'f')
        w[:,(OFFSETS>=0)&(OFFSETS<10)] = 0
        self.planes = dict(far=np.zeros(80),near=np.full(80,10.),weight=w,
                           depth=np.full_like(w,.55),empty=800)

    def scene(self, value, blocked=False):
        rgb,z = self.bg.copy(),self.depth.copy()
        rgb[:,800:1100] = value
        if blocked:
            z[:,800:1100] = .79
        return Source(rgb,cv.cvtColor(rgb,cv.COLOR_RGB2GRAY),z)

    def run_case(self, past, future):
        out,t,counts = recover(self.base,self.now,self.e,self.planes,past,future)
        mask = validate(self.base,out,t,self.e,past,future)
        self.assertEqual(mask.sum(),counts["recovered"])
        return out,t,mask

    def test_both_eyes_and_both_directions(self):
        for a,b,age in (([self.old]*2,[], -1),([],[self.old]*2,1)):
            out,t,mask = self.run_case(a,b)
            self.assertTrue(np.all(t['age']==age))
            for x in (805,W+1095):
                self.assertTrue(mask[450,x])
                np.testing.assert_array_equal(out[450,x],130)
            self.assertFalse(mask[:,810:W+1090].any())
            self.assertFalse(mask[:,W+1100:].any())

    def test_unavailable_uncertain_or_conflicting(self):
        for a,b in (([],[]),([self.old],[self.old]),([self.now]*3,[]),
                    ([self.old,self.other],[]),([self.old]*2,[self.other]*2)):
            out,_,_ = self.run_case(a,b)
            np.testing.assert_array_equal(out,self.base)

    def test_newer_and_older_agree_only_one_sample(self):
        out,t,mask = self.run_case([self.old]*2,[self.old]*2)
        self.assertTrue(t['both'].all())
        self.assertGreater(mask.sum(),0)
        self.assertEqual(len(t['age']),mask.sum())
        np.testing.assert_array_equal(out[450,805],130)

    def test_coverage_and_foreground_preservation(self):
        self.planes['weight'][:,OFFSETS==5] = 1
        self.planes['weight'][:,OFFSETS==6] = .4
        self.planes['depth'][:,OFFSETS==6] = .79
        self.planes['weight'][:,OFFSETS==3] = .5
        out,t,mask = self.run_case([self.old]*2,[])
        self.assertFalse(mask[:,805:807].any())
        self.assertTrue(mask[450,803])
        self.assertLessEqual(out[450,803,0],77)
        broken = out.copy()
        broken[450,820] = 0
        with self.assertRaises(ValueError):
            validate(self.base,broken,t,self.e,[self.old]*2,[])

    def test_conflicting_anchor_envelopes(self):
        dx = np.zeros((5,120),'f')
        dx[2,30:58] = 9
        dx[2,58:90] = -9
        original = dx.copy()
        delta = limit(dx)
        self.assertLessEqual(np.abs(np.diff(delta,axis=1)).max(),.5)
        self.assertFalse(delta[original==0].any())
        self.assertGreater(np.abs(delta).max(),1)


if __name__=="__main__":
    unittest.main()
