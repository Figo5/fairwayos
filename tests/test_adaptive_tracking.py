import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2

from ghostcaddie.video.adaptive_tracking import (
    SCHEMA, PlannerClient, RecordedPlanner, TrackingController, rule_plans, validate_plans, survey_signature,
)
from ghostcaddie.video.automatic_shot import detect_cup, observe_video
from tests.test_automatic_shot import green_frame


def scenes():
    return [{'scene_id': 0, 'start_frame': 0, 'end_frame': 29, 'frames': 30,
             'green_fraction_mean': .9, 'images': []},
            {'scene_id': 1, 'start_frame': 30, 'end_frame': 59, 'frames': 30,
             'green_fraction_mean': .2, 'images': []}]


class PlanTests(unittest.TestCase):
    def test_replayed_ai_plan_is_bound_to_images_and_never_claims_live_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'plan.json'
            doc = {'source_sha256': 'a' * 64, 'survey_sha256': survey_signature(scenes()),
                   'provider': 'test recorded AI', 'nonce': 'recorded',
                   'response': {'schema_version': SCHEMA, 'nonce': 'recorded', 'plans': rule_plans(scenes())}}
            path.write_text(json.dumps(doc))
            plans, receipt = RecordedPlanner(path).plan(scenes(), 'a' * 64)
            self.assertEqual(plans, rule_plans(scenes()))
            self.assertFalse(receipt['live_provider_inference'])
            self.assertEqual(receipt['request_count'], 0)
            with self.assertRaises(ValueError): RecordedPlanner(path).plan(scenes(), 'b' * 64)
            changed = scenes(); changed[0]['images'] = [{'frame': 0, 'sha256': 'different'}]
            with self.assertRaises(ValueError): RecordedPlanner(path).plan(changed, 'a' * 64)

    def test_coordinates_unknown_actions_duplicates_and_foreign_nonce_are_rejected(self):
        valid = {'schema_version': SCHEMA, 'nonce': 'bound', 'plans': rule_plans(scenes())}
        self.assertEqual(len(validate_plans(valid, 'bound', [0, 1])), 2)
        for kind in ('coordinates', 'action', 'duplicate', 'missing', 'nonce', 'boolean_id'):
            doc = copy.deepcopy(valid)
            if kind == 'coordinates': doc['plans'][0]['point'] = [1, 2]
            elif kind == 'action': doc['plans'][0]['profile'] = 'publish_ball'
            elif kind == 'duplicate': doc['plans'][1] = doc['plans'][0]
            elif kind == 'missing': doc['plans'].pop()
            elif kind == 'nonce': doc['nonce'] = 'foreign'
            else: doc['plans'][0]['scene_id'] = False
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate_plans(doc, 'bound', [0, 1])

    def test_provider_failure_is_explicit_rule_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            transport = mock.Mock(config={'model': 'deepseek-test', 'provider': 'test'})
            transport.complete.side_effect = RuntimeError('Provider unavailable')
            client = PlannerClient(directory, transport=transport)
            plans, receipt = client.plan(scenes(), 'a' * 64)
            self.assertEqual(plans, rule_plans(scenes()))
            self.assertEqual(receipt['status'], 'provider_failure')
            self.assertFalse(receipt['provides_coordinates'])

    def test_actual_structured_provider_plan_controls_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            transport = mock.Mock(config={'model': 'deepseek-test', 'provider': 'test'})
            def respond(blocks, **kwargs):
                text = blocks[-1]['text']
                nonce = text.split('\nnonce=')[1].split('\n')[0]
                plans = rule_plans(scenes())
                plans[0]['profile'] = 'standard'
                return json.dumps({'schema_version': SCHEMA, 'nonce': nonce, 'plans': plans}), {}
            transport.complete.side_effect = respond
            plans, receipt = PlannerClient(directory, transport=transport).plan(scenes(), 'a' * 64)
            self.assertEqual(receipt['status'], 'completed')
            controller = TrackingController(scenes(), plans, 'a' * 64)
            self.assertFalse(controller.actions(3, 0, active=False, green=True)['ball_sample'])


class ControllerTests(unittest.TestCase):
    def test_scene_and_total_budgets_bound_work_and_cuts_expire_plans(self):
        plans = rule_plans(scenes())
        for plan in plans: plan['profile'] = 'balanced'
        controller = TrackingController(scenes(), plans, 'a' * 64,
                                        max_extra_per_scene=2, max_extra_total=3)
        for frame in range(60):
            controller.actions(frame, frame // 30, active=True, green=True)
        self.assertEqual(controller.summary()['work_budget']['used'], 3)
        self.assertLessEqual(max(controller.used.values()), 2)
        stale = controller.actions(30, 0, active=False, green=True, cut=True)
        self.assertEqual(stale['profile'], 'standard')
        self.assertFalse(stale['force_detail'])
        self.assertEqual(stale['cup_colors'], ('yellow',))

    def test_standard_plan_preserves_the_original_pixel_pipeline(self):
        segment = [dict(scenes()[0], end_frame=11, frames=12)]
        plans = [{'scene_id': 0, 'profile': 'standard', 'cup_colors': 'yellow', 'reason': 'Preserve.'}]
        frames = [(n, green_frame()) for n in range(12)]
        detector = lambda frame: [{'class_id': 32, 'score': .95, 'box': [201, 156, 219, 174]}]
        spec = {'width': 320, 'height': 240, 'frames': 12}
        with tempfile.TemporaryDirectory() as directory:
            outputs = []
            for controller in [None, TrackingController(segment, plans, 'a' * 64)]:
                with mock.patch('ghostcaddie.video.automatic_shot.decoded_frames', return_value=iter(frames)):
                    outputs.append(observe_video('no-seeds.mp4', spec, Path(directory), detector,
                        source_sha256='a' * 64, tracking_controller=controller))
        outputs[1].pop('adaptive_tracking')
        self.assertEqual(outputs[0], outputs[1])

    def test_plan_cannot_cross_sources(self):
        controller = TrackingController(scenes(), rule_plans(scenes()), 'a' * 64)
        with self.assertRaises(ValueError):
            observe_video('other.mp4', {}, Path('/tmp'), lambda frame: [],
                          source_sha256='b' * 64, tracking_controller=controller)


class FlagEvidenceTests(unittest.TestCase):
    def test_additional_colors_still_require_a_visible_rim(self):
        for color in [(220, 220, 220), (0, 0, 220)]:
            frame = green_frame(False)
            cv2.rectangle(frame, (100, 20), (104, 140), color, -1)
            self.assertIsNone(detect_cup(frame, colors=('yellow', 'white', 'red')))
            cv2.ellipse(frame, (102, 144), (17, 5), 0, 0, 360, (215, 215, 215), -1)
            self.assertIsNotNone(detect_cup(frame, colors=('yellow', 'white', 'red')))
            self.assertIsNone(detect_cup(frame))

    def test_competing_flag_rims_are_not_selected_arbitrarily(self):
        frame = green_frame(False)
        for x in [100, 220]:
            cv2.rectangle(frame, (x, 20), (x + 4, 140), (0, 0, 220), -1)
            cv2.ellipse(frame, (x + 2, 144), (17, 5), 0, 0, 360, (215, 215, 215), -1)
        self.assertIsNone(detect_cup(frame, colors=('yellow', 'white', 'red')))


if __name__ == '__main__':
    unittest.main()
