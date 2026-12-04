import unittest
import cv2
import numpy as np
from ghostcaddie.video.pose_visibility import broadcast_graphics,covered_joints,torso_appearance


class PoseVisibilityTests(unittest.TestCase):
    def panel(self):
        image=np.full((240,320,3),(60,125,70),np.uint8)
        cv2.rectangle(image,(30,120),(270,215),(170,70,20),-1)
        for y in range(130,205,15):
            for x in range(42,258,25):cv2.rectangle(image,(x,y),(x+5,y+7),(235,235,235),-1)
        return image

    def test_large_text_panel_masks_covered_joints(self):
        image=self.panel();mask=broadcast_graphics(image)
        self.assertGreater(np.count_nonzero(mask),0)
        points={'left_hip':{'point':[100.,150.]},'nose':{'point':[100.,70.]}}
        self.assertEqual(covered_joints(points,[70,45,130,220],mask),['left_hip'])

    def test_blue_shirt_with_small_logo_is_not_a_broadcast_panel(self):
        image=np.full((240,320,3),(60,125,70),np.uint8)
        cv2.rectangle(image,(70,60),(220,195),(170,70,20),-1)
        cv2.rectangle(image,(100,100),(110,108),(235,235,235),-1)
        self.assertEqual(np.count_nonzero(broadcast_graphics(image)),0)

    def test_graphic_edge_clipped_pose_withholds_inferred_lower_joints(self):
        mask=broadcast_graphics(self.panel())
        points={'left_hip':{'point':[100.,110.]},'left_wrist':{'point':[100.,115.]},'nose':{'point':[100.,50.]}}
        self.assertEqual(covered_joints(points,[70,40,130,120],mask),['left_hip','left_wrist'])

    def test_side_on_torso_has_bounded_current_pixel_descriptor(self):
        image=np.full((240,320,3),25,np.uint8)
        points={n:{'point':p} for n,p in {'left_shoulder':[100,70],'right_shoulder':[101,70],
            'left_hip':[100,150],'right_hip':[101,150]}.items()}
        descriptor=torso_appearance(image,points,[65,40,135,220],np.zeros((240,320),np.uint8))
        self.assertIsNotNone(descriptor)
        self.assertAlmostEqual(sum(descriptor),1)
        self.assertEqual(np.argmax(descriptor),12)
