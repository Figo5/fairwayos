"""Retrospective identity confirmation on bounded current-pixel tracks."""
import numpy as np


def semantic_track(rows, decisions, *, sample_step=6, analysis_scale=1.):
    """Three nearby positive checks identify a measured component chain.

    Uncertain classifications do not identify a new object. Once identified,
    nearby actual matches may share that identity. A negative/separation failure
    terminates the chain. Missing frames never become observations. Identity
    cannot extend more than six sample intervals from a positive check.
    """
    output=[];chain=[];key=None;prediction=None;last_size=None;last_height=None;last_seen=None

    def finish():
        positives=[r['frame'] for r,c in chain if c.get('semantic_sample') and
                   decisions.get(r['frame'],{}).get('classification')=='ball' and
                   decisions[r['frame']].get('visually_separable') is True and
                   decisions[r['frame']].get('separate_from_shoe_or_head') is True]
        windows=[positives[i:i+3] for i in range(max(0,len(positives)-2))
                 if positives[i+2]-positives[i]<=sample_step*3]
        for row,candidate in chain:
            checks=next((w for w in windows if min(abs(row['frame']-n) for n in w)<=sample_step*6),None)
            if checks:
                output.append((row,dict(candidate,confirmation_frames=checks,
                    identity_confirmation='retrospective_three_semantic_checks',
                    pixel_association='current_components_with_bounded_identity_age')))
        chain.clear()

    for row in rows:
        body=row.get('body')
        next_key=(row.get('body_scene'),row.get('view'),body.get('track_id')) if body else None
        if next_key!=key or (last_seen is not None and row['frame']-last_seen>3):
            finish();prediction=None;last_size=None;last_height=None;last_seen=None;key=next_key
        matrix=row.get('previous_to_current')
        if prediction is not None and matrix is not None:
            matrix=np.asarray(matrix,float)
            prediction=matrix[:,:2]@prediction+matrix[:,2]/analysis_scale
        candidates=row.get('semantic_ball_candidates',[])
        candidate=(candidates[0] if len(candidates)==1 and body and
                   body.get('track_id') is not None and row.get('body_scene') is not None else None)
        if candidate and candidate.get('body_id')!=body.get('track_id'):
            candidate=None
        if candidate and candidate.get('semantic_sample'):
            decision=decisions.get(row['frame'],{})
            if (decision.get('classification')=='non_ball' or
                    decision.get('visually_separable') is False or
                    decision.get('separate_from_shoe_or_head') is False):
                finish();prediction=None;last_size=None;last_height=None;last_seen=None
                continue
            if decision.get('status') not in ('completed','cached'):
                finish();prediction=None;last_size=None;last_height=None;last_seen=None
                continue
        if candidate:
            size=max(candidate['size'])
            if prediction is not None and (np.linalg.norm(np.asarray(candidate['point'])-prediction)>max(4,size*.7)
                    or abs(size-last_size)>max(2,last_size*.25)
                    or not .95<=candidate['body_height']/last_height<=1.05):
                finish();prediction=None
            chain.append((row,candidate))
            prediction=np.asarray(candidate['point'],float)
            last_size=size;last_height=candidate['body_height'];last_seen=row['frame']
    finish()
    return output
