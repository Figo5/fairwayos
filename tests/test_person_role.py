import copy
import json
import re
import tempfile
from unittest import mock
import numpy as np
from ghostcaddie.video.person_role import apply_role_guard,PrimaryRoleClient


def rows():
    return [{'frame':n,'body_scene':0,'body':{'track_id':1,'acquisition':'trusted_primary_appearance_reacquisition' if n==0 else None},
             'clubhead':{'point':[10,20]},'ball':{'body_track_id':1}} for n in range(9)]


def test_three_current_player_checks_retain_current_track():
    data=rows();ds={n:{'classification':'player','status':'completed'} for n in [0,4,8]}
    assert apply_role_guard(data,ds)==[]
    assert all(r['body'] for r in data)


def test_camera_operator_uncertainty_and_failure_veto_body_bound_layers():
    for verdict in ['camera_operator','uncertain',None]:
        data=rows();ds={n:{'classification':'player','status':'completed'} for n in [0,4,8]}
        ds[4]={'classification':verdict,'status':'completed' if verdict else 'provider_failure'}
        assert apply_role_guard(data,ds)==list(range(9))
        assert all(r['body'] is None and r['clubhead'] is None and r['ball'] is None for r in data)


def test_original_action_track_and_unrelated_ground_ball_are_preserved():
    data=rows();original=copy.deepcopy(data[0]);original['frame']=9;original['body']['track_id']=2
    original['body']['acquisition']=None;data.append(original)
    data[3]['ball']={'context':'moving_ground_ai_semantics'}
    apply_role_guard(data,{})
    assert data[3]['ball']['context']=='moving_ground_ai_semantics'
    assert data[-1]['body']['track_id']==2


def test_actual_role_protocol_requests_json_and_checks_nonce_and_ids():
    data=[]
    for n in range(61):
        data.append({'frame':n,'body_scene':0 if n<40 else 1,'body':{'track_id':1 if n<40 else 2,
            'bbox':[20,10,80,90],'acquisition':'trusted_primary_appearance_reacquisition' if n==40 else None},
            'clubhead':None,'ball':None})
    class Transport:
        config={'model':'deepseek-test'}
        def complete(self,blocks,**kw):
            prompt=blocks[-1]['text'];assert 'JSON' in prompt
            nonce=re.search(r'nonce=([a-f0-9]+)',prompt)[1]
            ids=prompt.split('IDs=')[1].split(',')
            return json.dumps({'schema_version':'primary-visible-role.v1','nonce':nonce,
                'decisions':[{'id':i,'classification':'player','reason':'Visible golf equipment'} for i in ids]}),{}
    with tempfile.TemporaryDirectory() as directory,mock.patch('ghostcaddie.video.automatic_shot.decoded_frames',
            return_value=iter((n,np.zeros((100,100,3),np.uint8)) for n in range(61))):
        result=PrimaryRoleClient(directory,transport=Transport()).verify('source',{'width':100,'height':100},data,'a'*64)
    assert result['removed_frames']==[]
    assert sorted(result['decisions'])==[40,49,58]
    assert result['coordinate_generation'] is False
