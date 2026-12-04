"""Registered moving golf-ball proposals on turf, awaiting classification."""
import cv2
import numpy as np
from .cup_evidence import turf_surround


def ground_components(frame, components, people=(), target=None):
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV);result=[]
    for candidate in components(hsv):
        x,y=map(round,candidate['point']);w,h=candidate['size']
        if not(3<=min(w,h)<=max(w,h)<=18 and .7<=w/h<=1.5 and candidate['area']<=200):continue
        if y<frame.shape[0]*.24:continue
        if any(px0-8<=x<=px1+8 and py0-8<=y<=py1+8 for px0,py0,px1,py1 in people):continue
        if target is not None and np.linalg.norm(np.asarray(candidate['point'])-target)<=12:continue
        turf=turf_surround(hsv,(x-w//2,y-h//2,w,h),pad=14)
        if turf>=.95:result.append(dict(candidate,turf_fraction=turf))
    return result


def moving_ground_tracks(rows):
    active=[];chains=[];previous_scene=None
    for row in rows:
        if row['view']!='ground' or row.get('body') is not None:
            active=[];previous_scene=None;continue
        if row['scene']!=previous_scene:active=[]
        previous_scene=row['scene'];components=row.get('ground_ball_candidates',[]);new=[];used=set()
        matrix=row.get('previous_to_current');matrix=np.asarray(matrix) if matrix is not None else None
        for chain in active:
            before,last=chain[-1]
            if row['frame']!=before['frame']+1:continue
            expected=np.asarray(last['point']);expected=matrix[:,:2]@expected+matrix[:,2] if matrix is not None else expected
            choices=sorted((float(np.linalg.norm(np.asarray(c['point'])-expected)),i)
                           for i,c in enumerate(components) if i not in used)
            if not choices or choices[0][0]>30 or (len(choices)>1 and choices[1][0]-choices[0][0]<3):continue
            i=choices[0][1];c=components[i]
            if not .6<=max(c['size'])/max(last['size'])<=1.7:continue
            chain.append((row,c));used.add(i);new.append(chain)
        for i,c in enumerate(components):
            if i not in used:
                chain=[(row,c)];chains.append(chain);new.append(chain)
        active=new
    eligible=[]
    for chain in chains:
        if len(chain)<18 or sum(r.get('ball') is None for r,c in chain)<len(chain)*.7:continue
        transform=np.eye(3);points=[];valid=True
        for index,(row,c) in enumerate(chain):
            if index:
                matrix=row.get('previous_to_current')
                if matrix is None:valid=False;break
                transform=np.vstack([matrix,[0,0,1]])@transform
            try:point=np.linalg.inv(transform)@np.r_[c['point'],1]
            except np.linalg.LinAlgError:valid=False;break
            points.append(point[:2])
        if not valid:continue
        points=np.asarray(points);path=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
        net=float(np.linalg.norm(points[-1]-points[0]));extent=float(np.linalg.norm(np.ptp(points,axis=0)))
        jitter=float(np.percentile(np.linalg.norm(np.diff(points,n=2,axis=0),axis=1),90))
        if extent<10 or path==0 or net/path<.6 or jitter>4:continue
        eligible.append(chain)
    result=[]
    for chain in eligible:
        frames={r['frame'] for r,c in chain}
        if any(other is not chain and frames & {r['frame'] for r,c in other} for other in eligible):continue
        result.append(chain)
    return result


def confirmed_ground_tracks(tracks,decisions,*,sample_step=6):
    output=[]
    for chain in tracks:
        anchors=[r['frame'] for r,c in chain if r['frame']%sample_step==0]
        if any(decisions.get(n,{}).get('classification')=='non_ball' or
               decisions.get(n,{}).get('visually_separable') is False or
               decisions.get(n,{}).get('separate_from_shoe_or_head') is False for n in anchors):continue
        piece=[]
        def finish():
            positives=[r['frame'] for r,c in piece if r['frame']%sample_step==0 and
                       decisions.get(r['frame'],{}).get('classification')=='ball' and
                       decisions[r['frame']].get('visually_separable') is True and
                       decisions[r['frame']].get('separate_from_shoe_or_head') is True]
            windows=[positives[i:i+3] for i in range(max(0,len(positives)-2)) if positives[i+2]-positives[i]<=sample_step*3]
            for row,c in piece:
                checks=next((w for w in windows if min(abs(row['frame']-n) for n in w)<=sample_step*6),None)
                if checks:output.append((row,dict(c,confirmation_frames=checks)))
            piece.clear()
        for row,c in chain:
            if row['frame']%sample_step==0:
                d=decisions.get(row['frame'],{})
                if (d.get('classification')=='non_ball' or d.get('visually_separable') is False or
                        d.get('separate_from_shoe_or_head') is False or d.get('status') not in ('completed','cached')):
                    finish();continue
            piece.append((row,c))
        finish()
    return output
