import unittest
import numpy as np
import cv2
from llaa.stitching import stitch_exposures, StitchError

class StitchingTests(unittest.TestCase):
    def test_requires_two_or_three_exposures(self):
        with self.assertRaises(StitchError): stitch_exposures([np.zeros((20,20),np.uint8)])
    def test_synthetic_overlapping_pair(self):
        rng=np.random.default_rng(42)
        base=(rng.random((500,700))*255).astype(np.uint8)
        # Add stable structures and create two overlapping vertical crops.
        for i in range(80):
            x=int(rng.integers(10,690)); y=int(rng.integers(10,490))
            cv2.circle(base,(x,y),int(rng.integers(2,8)),int(rng.integers(30,255)),-1)
        a=base[:330,:]; b=base[170:,:]
        pano,meta=stitch_exposures([a,b])
        self.assertGreaterEqual(pano.shape[0],490)
        self.assertGreater(meta['overall_confidence'],0.2)
    def test_bad_image_rejected(self):
        a=np.zeros((200,200),np.uint8)
        with self.assertRaises(StitchError): stitch_exposures([a,a.copy()])

if __name__=='__main__': unittest.main()
