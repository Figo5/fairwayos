"""Current dark aperture geometry corroborated by observed ball interaction."""
import cv2
import numpy as np
from .cup_evidence import turf_surround


def dark_apertures(frame, people=()):
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV);gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    contrast=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,9)))
    _,labels,stats,centers=cv2.connectedComponentsWithStats((contrast>=20).astype(np.uint8))
    height,width=gray.shape;result=[]
    for index,(stat,center) in enumerate(zip(stats[1:],centers[1:]),1):
        x,y,w,h,area=map(int,stat)
        if not(6<=w<=45 and 1<=h<=15 and 2<=w/h<=12 and area>=6 and area/(w*h)>=.35
               and height*.24<center[1]<height*.94 and width*.06<center[0]<width*.94):continue
        if any(min(x+w,px1+5)>max(x,px0-5) and min(y+h,py1+8)>max(y,py0-5) for px0,py0,px1,py1 in people):continue
        turf=turf_surround(hsv,(x,y,w,h),pad=max(12,w))
        if turf<.9:continue
        selected=labels[y:y+h,x:x+w]==index
        surrounding=hsv[y-12:y+h+12,x-12:x+w+12,1]
        desaturation=float(np.median(surrounding)-np.median(hsv[y:y+h,x:x+w,1][selected]))
        if desaturation<5:continue
        result.append({'point':center.tolist(),'size':[w,h],'score':float(w),
                       'method':'current_dark_aperture_with_ball_interaction',
                       'cup_evidence':{'point':center.tolist(),'bounds':[x,y,w,h],
                           'geometry':'dark_desaturated_flat_aperture','provenance':'current_pixels',
                           'turf_fraction':turf,'relative_desaturation':desaturation}})
    return result


def interaction_cups(rows,chains,read,components,*,min_support=18):
    """Identify a registered aperture from approach plus local disappearance.

    This is a source-image interaction heuristic, not verified scoring of a
    holed shot. Every published location remains a current aperture component.
    """
    eligible=[]
    for chain in chains:
        by_frame={r['frame']:(r,p) for r,p in chain}
        for row,p in chain:
            n=row['frame'];ball=row.get('ball')
            if ball is None:continue
            # A ball can cover one side of the aperture. Contact depends on
            # both current component widths, not the dark fragment center alone.
            radius=max(6,max(p['size'])*.65,max(ball['size']),
                       (p['size'][0]+ball['size'][0])/2)
            distance=float(np.linalg.norm(np.asarray(ball['point'])-p['point']))
            if distance>radius:continue
            # Registration can establish an interaction during rim occlusion;
            # these hints never become published aperture measurements.
            hint=np.asarray(p['point'],float);distances=[distance]
            for k in range(n-1,max(-1,n-49),-1):
                before=rows[k];matrix=rows[k+1].get('previous_to_current')
                if (before.get('scene')!=row.get('scene') or before.get('ball') is None
                        or matrix is None or rows[k+1].get('scene_boundary',{}).get('cut')):break
                transform=np.vstack([np.asarray(matrix,float),[0,0,1]])
                try:inverse=np.linalg.inv(transform)
                except np.linalg.LinAlgError:break
                hint=inverse[:2,:2]@hint+inverse[:2,2]
                distances.append(float(np.linalg.norm(np.asarray(before['ball']['point'])-hint)))
            distances.reverse()
            if not(len(distances)>=9 and distances[0]-distances[-1]>=6
                   and sum(b<a for a,b in zip(distances,distances[1:]))>=len(distances)*.65):continue
            future=[by_frame.get(k) for k in range(n+1,n+5)]
            if any(a is None for a in future) or any(r.get('ball') is not None for r,q in future):continue
            if any(r.get('scene_boundary',{}).get('cut') for r,q in future):continue
            # A detector miss with a still-visible round component is not entry evidence.
            visible=False
            for r,q in future:
                image=read(r['frame'])
                for c in components(cv2.cvtColor(image,cv2.COLOR_BGR2HSV)):
                    if np.linalg.norm(np.asarray(c['point'])-q['point'])<=radius*1.5:
                        visible=True;break
                if visible:break
            if visible:continue
            # Reacquire earlier actual components across a short occlusion.
            related=[]
            for other in chains:
                last,q=other[-1]
                if other is chain or last['frame']>=n or n-last['frame']>60 or last['scene']!=row['scene']:continue
                projected=np.asarray(q['point'],float);valid=True
                for k in range(last['frame']+1,n+1):
                    m=rows[k].get('previous_to_current')
                    if m is None or rows[k].get('scene_boundary',{}).get('cut'):valid=False;break
                    m=np.asarray(m,float);projected=m[:,:2]@projected+m[:,2]
                if valid and np.linalg.norm(projected-p['point'])<=max(4,p['size'][0]*.5):related.append(other)
            related=related[0] if len(related)==1 else []
            eligible.append((sorted(related+chain,key=lambda a:a[0]['frame']),n));break
    if len(eligible)>1:
        # Competing interaction explanations in an overlapping view abstain.
        accepted=[]
        for chain,n in eligible:
            if not any(other is not chain and abs(m-n)<=12 for other,m in eligible):accepted.append((chain,n))
        eligible=accepted
    output=[]
    for chain,event_frame in eligible:
        run=[]
        def finish():
            if len(run)>=min_support:
                output.extend((r,dict(p,cup_evidence=dict(p['cup_evidence'],
                    identity_evidence='observed_ball_approach_and_local_disappearance',
                    interaction_frame=event_frame,physical_holed_outcome_verified=False))) for r,p in run)
            run.clear()
        for row,p in chain:
            if row.get('target') is not None:finish();continue
            ball=row.get('ball')
            if ball and np.linalg.norm(np.asarray(ball['point'])-p['point']) <= (max(ball['size'])+p['size'][0])/2+3:
                finish();continue  # Contact corroborates identity, not an unobscured center.
            if run:
                before,q=run[-1];matrix=row.get('previous_to_current')
                residual=(np.linalg.norm(np.asarray(p['point'])-(np.asarray(matrix)[:,:2]@q['point']+np.asarray(matrix)[:,2]))
                          if matrix is not None else float('inf'))
                if row['frame']!=before['frame']+1 or residual>2.5:finish()
            run.append((row,p))
        finish()
    return output
