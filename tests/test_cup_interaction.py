import copy
import unittest
import numpy as np
from ghostcaddie.video.cup_interaction import interaction_cups


def fixture(frames=60):
    rows=[];chain=[]
    for n in range(frames):
        p={'point':[100.,100.],'size':[18,4],'cup_evidence':{'provenance':'current_pixels'}}
        ball={'point':[145.-n,100.],'size':[4,4]} if n<=44 else None
        r={'frame':n,'scene':0,'target':None,'ball':ball,'previous_to_current':[[1,0,0],[0,1,0]]}
        rows.append(r);chain.append((r,p))
    return rows,chain


class CupInteractionTests(unittest.TestCase):
    def test_registered_aperture_is_identified_from_approach_and_local_disappearance(self):
        rows,chain=fixture(80)
        out=interaction_cups(rows,[chain],lambda n:np.zeros((240,320,3),np.uint8),lambda hsv:[])
        self.assertEqual([r['frame'] for r,p in out],list(range(31))+list(range(45,80)))
        self.assertTrue(all(p['point']==[100.,100.] for r,p in out))

    def test_still_visible_ball_cannot_count_as_disappearance(self):
        rows,chain=fixture()
        out=interaction_cups(rows,[chain],lambda n:np.zeros((240,320,3),np.uint8),lambda hsv:[{'point':[101.,100.]}])
        self.assertEqual(out,[])

    def test_stationary_ball_cannot_identify_a_ground_shadow(self):
        rows,chain=fixture()
        for r in rows:
            if r['ball']:r['ball']['point']=[101.,100.]
        self.assertEqual(interaction_cups(rows,[chain],lambda n:np.zeros((240,320,3),np.uint8),lambda hsv:[]),[])

    def test_cut_cannot_corroborate_disappearance(self):
        rows,chain=fixture();rows[45]['scene_boundary']={'cut':True}
        self.assertEqual(interaction_cups(rows,[chain],lambda n:np.zeros((240,320,3),np.uint8),lambda hsv:[]),[])

    def test_rim_occlusion_can_link_prior_actual_components_without_filling_gap(self):
        rows,chain=fixture(80);before=chain[:30];after=chain[40:]
        out=interaction_cups(rows,[before,after],lambda n:np.zeros((240,320,3),np.uint8),lambda hsv:[])
        self.assertEqual([r['frame'] for r,p in out],list(range(30))+list(range(45,80)))
        self.assertTrue(all(not 30<=r['frame']<40 for r,p in out))

    def test_partial_aperture_contact_uses_both_component_widths_and_withholds_contact_location(self):
        rows,chain=fixture()
        for r,p in chain:
            p['size']=[11,4]
            if r['ball']:
                r['ball']['point'][0]+=6.75;r['ball']['size']=[5,5]
        out=interaction_cups(rows,[chain],lambda n:np.zeros((240,320,3),np.uint8),lambda hsv:[])
        self.assertTrue(out)
        self.assertTrue(all(r['frame']<42 or r['frame']>=45 for r,p in out))
        self.assertTrue(all(p['cup_evidence']['interaction_frame']==44 for r,p in out))

    def test_competing_interaction_explanations_abstain(self):
        rows,chain=fixture();rival=[(r,dict(p,point=[103.,100.])) for r,p in chain]
        self.assertEqual(interaction_cups(rows,[chain,rival],lambda n:np.zeros((240,320,3),np.uint8),lambda hsv:[]),[])
