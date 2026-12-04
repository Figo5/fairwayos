import unittest
import cv2
import numpy as np
from ghostcaddie.video.scene_boundary import SceneBoundary


class SceneBoundaryTests(unittest.TestCase):
    def test_color_cut_below_old_gray_threshold_resets(self):
        a=np.full((180,320,3),(20,100,20),np.uint8)
        b=np.full_like(a,(110,100,50))
        detector=SceneBoundary()
        self.assertFalse(detector(a)['cut'])
        result=detector(b)
        self.assertLess(result['thumbnail_mean_absolute_difference'],35)
        self.assertTrue(result['cut'])
        self.assertFalse(detector(b)['cut'])

    def test_camera_pan_with_same_color_distribution_does_not_cut(self):
        image=np.full((180,320,3),(60,125,70),np.uint8)
        cv2.rectangle(image,(80,40),(140,130),(20,55,30),-1)
        detector=SceneBoundary();detector(image)
        moved=cv2.warpAffine(image,np.array([[1.,0.,15.],[0.,1.,0.]]),(320,180),borderMode=cv2.BORDER_WRAP)
        self.assertFalse(detector(moved)['cut'])

    def test_large_change_still_resets(self):
        detector=SceneBoundary();detector(np.zeros((180,320,3),np.uint8))
        self.assertTrue(detector(np.full((180,320,3),220,np.uint8))['cut'])
