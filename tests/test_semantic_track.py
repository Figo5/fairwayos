import copy
import unittest
from ghostcaddie.video.semantic_track import semantic_track


def fixture():
    rows=[]
    for n in range(30):
        c={'point':[100.,210.],'size':[5,4],'body_height':200.,'body_id':1,'semantic_sample':n%6==0}
        rows.append({'frame':n,'body_scene':0,'view':'ground','body':{'track_id':1},
                     'previous_to_current':[[1.,0.,0.],[0.,1.,0.]],'semantic_ball_candidates':[c]})
    decisions={n:{'classification':'ball' if n>=12 else 'uncertain','visually_separable':True,
                  'separate_from_shoe_or_head':True,'status':'completed'} for n in range(0,30,6)}
    return rows,decisions


class SemanticTrackTests(unittest.TestCase):
    def test_confirmed_identity_can_cover_uncertain_current_pixel_matches(self):
        rows,ds=fixture();out=semantic_track(rows,ds)
        self.assertEqual([r['frame'] for r,c in out],list(range(30)))
        self.assertTrue(all(c['point']==rows[r['frame']]['semantic_ball_candidates'][0]['point'] for r,c in out))

    def test_missing_pixels_never_become_observations(self):
        rows,ds=fixture();rows[8]['semantic_ball_candidates']=[]
        self.assertNotIn(8,[r['frame'] for r,c in semantic_track(rows,ds)])

    def test_negative_classification_prevents_retrospective_extension(self):
        rows,ds=fixture();ds[6]['classification']='non_ball'
        out=semantic_track(rows,ds)
        self.assertTrue(out)
        self.assertTrue(all(r['frame']>6 for r,c in out))

    def test_two_positives_and_uncertainty_cannot_identify_a_track(self):
        rows,ds=fixture();ds[24]['classification']='uncertain'
        self.assertEqual(semantic_track(rows,ds),[])

    def test_failed_provider_sample_cannot_be_bridged(self):
        rows,ds=fixture();ds[18]={'status':'provider_failure'}
        self.assertEqual(semantic_track(rows,ds),[])

    def test_scene_or_person_change_cannot_pool_confirmations(self):
        for key in ('body_scene','person'):
            rows,ds=fixture()
            for r in rows[18:]:
                if key=='body_scene':r[key]=1
                else:
                    r['body']['track_id']=2
                    r['semantic_ball_candidates'][0]['body_id']=2
            self.assertEqual(semantic_track(rows,ds),[])

    def test_ambiguous_components_do_not_select_a_rival(self):
        rows,ds=fixture();rows[8]['semantic_ball_candidates'].append(copy.deepcopy(rows[8]['semantic_ball_candidates'][0]))
        self.assertNotIn(8,[r['frame'] for r,c in semantic_track(rows,ds)])

    def test_identity_expires_before_late_unclassified_component(self):
        rows,ds=fixture()
        for n in range(30,90):
            r=copy.deepcopy(rows[-1]);r['frame']=n;r['semantic_ball_candidates'][0]['semantic_sample']=False;rows.append(r)
        self.assertTrue(all(r['frame']<=60 for r,c in semantic_track(rows,ds)))
