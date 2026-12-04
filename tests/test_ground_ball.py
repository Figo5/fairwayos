import copy
import unittest
from ghostcaddie.video.ground_ball import moving_ground_tracks,confirmed_ground_tracks


def rows(moving=True):
    result=[]
    for n in range(30):
        point=[100.+n*(2 if moving else 0),200.]
        result.append({'frame':n,'scene':0,'view':'ground','body':None,'ball':None,
            'previous_to_current':[[1,0,0],[0,1,0]],'ground_ball_candidates':[{'point':point,'size':[5,5],'area':15}]})
    return result


class GroundBallTests(unittest.TestCase):
    def test_camera_compensation_withholds_stationary_ball(self):
        data=rows()
        for n,r in enumerate(data):r['previous_to_current']=[[1,0,2],[0,1,0]]
        self.assertEqual(moving_ground_tracks(data),[])

    def test_moving_ball_is_separate_from_stationary_ball(self):
        data=rows()
        for r in data:r['ground_ball_candidates'].append({'point':[240.,300.],'size':[5,5],'area':15})
        tracks=moving_ground_tracks(data)
        self.assertEqual(len(tracks),1)
        self.assertEqual(tracks[0][-1][1]['point'],[158.,200.])

    def test_competing_moving_tracks_are_unresolved(self):
        data=rows()
        for n,r in enumerate(data):r['ground_ball_candidates'].append({'point':[240.+n*2,300.],'size':[5,5],'area':15})
        self.assertEqual(moving_ground_tracks(data),[])

    def test_failed_camera_registration_and_cuts_do_not_pool_support(self):
        data=rows();data[10]['previous_to_current']=None
        self.assertEqual(moving_ground_tracks(data),[])
        data=rows()
        for n,r in enumerate(data):r['scene']=n//10
        self.assertEqual(moving_ground_tracks(data),[])

    def test_three_positive_semantics_are_required_and_negative_vetoes(self):
        track=moving_ground_tracks(rows());ds={n:{'classification':'ball','visually_separable':True,
            'separate_from_shoe_or_head':True,'status':'completed'} for n in range(0,30,6)}
        self.assertEqual(len(confirmed_ground_tracks(track,ds)),30)
        ds[6]['classification']='non_ball'
        self.assertEqual(confirmed_ground_tracks(track,ds),[])

    def test_existing_ball_observations_suppress_duplicate_work(self):
        data=rows()
        for r in data:r['ball']={'point':[100.,200.]}
        self.assertEqual(moving_ground_tracks(data),[])

    def test_later_provider_failure_does_not_delete_confirmed_earlier_pixels(self):
        tracks=moving_ground_tracks(rows());ds={n:{'classification':'ball','visually_separable':True,
            'separate_from_shoe_or_head':True,'status':'completed'} for n in range(0,30,6)}
        ds[24]={'status':'provider_failure'}
        self.assertEqual([r['frame'] for r,c in confirmed_ground_tracks(tracks,ds)],list(range(24)))
