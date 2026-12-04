import unittest
from unittest import mock

import cv2
import numpy as np

from ghostcaddie.video.automatic_shot import detect_cup, track_flag_cup
from ghostcaddie.video.temporal_objects import cup_candidates


def turf():
    return np.full((240, 320, 3), (60, 125, 70), np.uint8)


class CupEvidenceTests(unittest.TestCase):
    def test_broadcast_panel_post_and_base_are_not_a_cup(self):
        frame = turf()
        cv2.rectangle(frame, (160, 40), (290, 180), (80, 45, 20), -1)
        cv2.rectangle(frame, (285, 40), (289, 180), (235, 235, 235), -1)
        cv2.ellipse(frame, (287, 182), (17, 5), 0, 0, 360, (235, 235, 235), -1)
        self.assertIsNone(detect_cup(frame, colors=('yellow', 'white', 'red')))

    def test_sign_top_is_not_a_rim_at_the_shaft_foot(self):
        frame = turf()
        cv2.rectangle(frame, (100, 40), (104, 175), (0, 210, 230), -1)
        cv2.ellipse(frame, (102, 40), (17, 5), 0, 0, 360, (235, 235, 235), -1)
        self.assertIsNone(detect_cup(frame))

    def test_one_sided_fragment_at_shaft_foot_is_withheld(self):
        frame = turf()
        cv2.rectangle(frame, (100, 20), (104, 140), (0, 210, 230), -1)
        cv2.rectangle(frame, (103, 141), (120, 145), (235, 235, 235), -1)
        self.assertIsNone(detect_cup(frame))

    def test_blurred_sign_pole_foot_is_not_a_distinct_cup_rim(self):
        frame = turf()
        cv2.rectangle(frame, (100, 20), (104, 140), (235, 235, 235), -1)
        cv2.ellipse(frame, (102, 141), (6, 2), 0, 0, 360, (180, 180, 180), -1)
        self.assertIsNone(detect_cup(frame, colors=('yellow', 'white', 'red')))

    def test_person_stripe_and_shoe_cannot_publish_a_cup(self):
        frame = turf()
        cv2.rectangle(frame, (100, 20), (104, 140), (235, 235, 235), -1)
        cv2.ellipse(frame, (102, 144), (17, 5), 0, 0, 360, (235, 235, 235), -1)
        self.assertIsNotNone(detect_cup(frame, colors=('yellow', 'white', 'red')))
        self.assertIsNone(detect_cup(frame, colors=('yellow', 'white', 'red'), people=[(75, 10, 125, 149)]))

    def test_solid_pale_marker_and_partial_rim_have_no_center(self):
        for fragment in (False, True):
            frame = turf()
            cv2.ellipse(frame, (100, 160), (15, 5), 0, 0, 360, (235, 235, 235), -1)
            if fragment:
                cv2.rectangle(frame, (84, 153), (104, 167), (60, 125, 70), -1)
            proposals = cup_candidates(frame)
            if not fragment:
                self.assertTrue(proposals)
            self.assertTrue(all(not p['publishable_cup'] for p in proposals))
            self.assertTrue(all(p['cup_evidence'] is None for p in proposals))

    def test_complete_hole_center_comes_from_interior_not_pale_mass(self):
        frame = turf()
        cv2.ellipse(frame, (100, 160), (17, 6), 0, 0, 360, (235, 235, 235), -1)
        cv2.ellipse(frame, (98, 159), (11, 3), 0, 0, 360, (35, 35, 35), -1)
        proposals = cup_candidates(frame)
        self.assertEqual(len(proposals), 1)
        self.assertTrue(proposals[0]['publishable_cup'])
        self.assertAlmostEqual(proposals[0]['point'][0], 98, delta=1.1)
        self.assertAlmostEqual(proposals[0]['point'][1], 159, delta=1.1)
        self.assertEqual(proposals[0]['cup_evidence']['provenance'], 'current_pixels')

    def test_complete_aperture_can_have_only_a_partial_bright_liner(self):
        frame = turf()
        cv2.ellipse(frame, (100,160), (18,6), 0, 0, 360, (35,35,35), -1)
        cv2.ellipse(frame, (103,163), (16,3), 0, 0, 360, (140,115,105), -1)
        cv2.ellipse(frame, (116,162), (3,2), 0, 0, 360, (235,235,235), -1)
        proposals = [p for p in cup_candidates(frame) if p['publishable_cup']]
        self.assertEqual(len(proposals), 1)
        self.assertAlmostEqual(proposals[0]['point'][0],100,delta=3)
        self.assertEqual(proposals[0]['cup_evidence']['geometry'], 'neutral_aperture_with_dark_lip_and_pale_liner')

    def test_shadowed_green_ellipse_with_pale_debris_is_not_an_aperture(self):
        frame = turf()
        cv2.ellipse(frame, (100,160), (18,6), 0, 0, 360, (15,40,18), -1)
        cv2.ellipse(frame, (116,162), (3,2), 0, 0, 360, (235,235,235), -1)
        self.assertTrue(all(not p['publishable_cup'] for p in cup_candidates(frame)))

    def test_dark_bag_with_bright_upper_face_is_not_a_hole(self):
        frame = turf()
        cv2.ellipse(frame, (100,160), (18,6), 0, 0, 360, (35,35,35), -1)
        cv2.ellipse(frame, (100,157), (15,3), 0, 0, 360, (140,115,105), -1)
        cv2.ellipse(frame, (116,157), (3,2), 0, 0, 360, (235,235,235), -1)
        self.assertTrue(all(not p['publishable_cup'] for p in cup_candidates(frame)))

    def test_stripe_joint_above_continuing_shaft_is_not_a_cup(self):
        frame = turf()
        cv2.rectangle(frame, (100,20), (104,100), (235,235,235), -1)
        cv2.ellipse(frame, (102,102), (17,5), 0, 0, 360, (235,235,235), -1)
        cv2.rectangle(frame, (100,140), (104,210), (235,235,235), -1)
        self.assertIsNone(detect_cup(frame,colors=('yellow','white','red')))

    def test_flag_track_reacquires_after_failed_flow(self):
        rows = [{'frame':n,'target':None,'cup_proposal':{'point':[100.,142.],'score':100.,'provenance':'current_pixels'}} for n in range(12)]
        calls = [0]
        def flow(*args):
            calls[0] += 1
            return (None, {'fixture':'failed'}) if calls[0] == 4 else ([100.,142.], {})
        init = []
        with mock.patch('ghostcaddie.video.automatic_shot.track_ground_anchor',side_effect=flow):
            track_flag_cup(rows,rows,init,lambda n:turf(),list(range(12)),0)
        self.assertTrue(all(r['target'] is None for r in rows[:4]))
        self.assertTrue(all(r['target'] is not None for r in rows[4:]))
        self.assertEqual([i['frame'] for i in init], [4])

    def test_hollow_pale_logo_with_turf_inside_is_not_a_dark_hole(self):
        frame = turf()
        cv2.ellipse(frame, (100, 160), (15, 5), 0, 0, 360, (235, 235, 235), 2)
        self.assertTrue(all(not p['publishable_cup'] for p in cup_candidates(frame)))

    def test_flow_never_fills_missing_current_cup_pixels(self):
        rows = []
        for n in range(20):
            point = [101., 142.] if n % 2 else [102., 142.]
            proposal = {'point':point, 'score':100., 'provenance':'current_pixels'} if n not in (8, 9, 10) else None
            rows.append({'frame':n, 'target':None, 'cup_proposal':proposal})
        init = []
        with mock.patch('ghostcaddie.video.automatic_shot.track_ground_anchor', return_value=([100., 142.], {'fixture':'flow_hint'})):
            track_flag_cup(rows, rows, init, lambda n:turf(), list(range(20)), 0)
        for row in rows:
            if row['frame'] in (8, 9, 10):
                self.assertIsNone(row['target'])
            else:
                self.assertEqual(row['target'], row['cup_proposal']['point'])
                self.assertNotEqual(row['target'], [100., 142.])
        self.assertEqual([i['frame'] for i in init], [0, 11])

    def test_scattered_current_cup_hits_do_not_sum_into_a_track(self):
        rows = [{'frame':n, 'target':None, 'cup_proposal':
                 {'point':[100., 142.], 'score':100., 'provenance':'current_pixels'} if n % 3 else None}
                for n in range(20)]
        init = []
        with mock.patch('ghostcaddie.video.automatic_shot.track_ground_anchor', return_value=([100., 142.], {})):
            track_flag_cup(rows, rows, init, lambda n:turf(), list(range(20)), 0)
        self.assertTrue(all(r['target'] is None for r in rows))
        self.assertEqual(init, [])


if __name__ == '__main__':
    unittest.main()
