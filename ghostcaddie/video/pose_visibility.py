"""Current image masks keep graphic-covered joints out of pose observations."""
import cv2
import numpy as np


def broadcast_graphics(frame):
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV);height,width=frame.shape[:2]
    blue=cv2.inRange(hsv,np.array([85,80,70]),np.array([130,255,255]))
    joined=cv2.morphologyEx(blue,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    contours,_=cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    mask=np.zeros((height,width),np.uint8)
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        if w<width*.15 or h<height*.08 or w*h<width*height*.008:continue
        polygon=cv2.approxPolyDP(contour,cv2.arcLength(contour,True)*.02,True)
        if not(4<=len(polygon)<=12 and cv2.contourArea(contour)/(w*h)>=.75):continue
        patch=hsv[y:y+h,x:x+w]
        white=((patch[:,:,1]<65)&(patch[:,:,2]>160)).mean()
        if (blue[y:y+h,x:x+w]>0).mean()<.55 or not .02<=white<=.35:continue
        glyph_mask=((patch[:,:,1]<65)&(patch[:,:,2]>160)).astype(np.uint8)
        _,_,stats,_=cv2.connectedComponentsWithStats(glyph_mask)
        glyphs=sum(3<=area and 1<=gw<=w*.2 and 2<=gh<=h*.35 for _,_,gw,gh,area in stats[1:])
        if glyphs<16:continue  # A blue shirt with a small logo is not a panel.
        mask[y:y+h,x:x+w]=255
    return mask


def covered_joints(points,bbox,graphics):
    height,width=graphics.shape
    hidden={n for n,v in points.items() if graphics[min(height-1,round(v['point'][1])),min(width-1,round(v['point'][0]))]>0}
    contours,_=cv2.findContours(graphics,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour);bh=bbox[3]-bbox[1]
        if (abs(bbox[3]-y)<=max(10,bh*.04) and min(bbox[2],x+w)>max(bbox[0],x)):
            hidden.update(n for n in points if n.endswith(('hip','knee','ankle')))
            hidden.update(n for n,v in points.items() if n.endswith('wrist') and v['point'][1]>=y-max(12,bh*.06))
    return sorted(hidden)


def torso_appearance(frame,points,bbox,graphics):
    required=('left_shoulder','right_shoulder')
    if not all(k in points for k in required):return None
    shoulders=[points[k]['point'] for k in required]
    if all(k in points for k in ('left_hip','right_hip')):
        polygon=np.array(shoulders+[points[k]['point'] for k in ('right_hip','left_hip')],np.int32)
    else:
        shoulder_y=float(np.mean([p[1] for p in shoulders]));stop=min(bbox[3],shoulder_y+(bbox[3]-bbox[1])*.3)
        polygon=np.array(shoulders+[[max(p[0] for p in shoulders),stop],[min(p[0] for p in shoulders),stop]],np.int32)
    height,width=frame.shape[:2]
    x,y,w,h=cv2.boundingRect(polygon);margin=max(4,round((bbox[2]-bbox[0])*.15))
    left,top=max(0,x-margin),max(0,y);right,bottom=min(width,x+w+margin),min(height,y+h)
    if right<=left or bottom<=top:return None
    patch=cv2.cvtColor(frame[top:bottom,left:right],cv2.COLOR_BGR2HSV)
    valid=np.zeros(patch.shape[:2],np.uint8)
    hull=cv2.convexHull(polygon-np.array([left,top]));cv2.fillConvexPoly(valid,hull,255)
    valid=cv2.erode(valid,np.ones((3,3),np.uint8))
    if (valid>0).sum()<12:
        p=np.mean(shoulders,axis=0)-[left,top]
        q=np.mean(polygon[2:],axis=0)-[left,top]
        cv2.line(valid,tuple(np.round(p).astype(int)),tuple(np.round(q).astype(int)),255,
                 max(4,round((bbox[2]-bbox[0])*.28)))
    valid[graphics[top:bottom,left:right]>0]=0
    if (valid>0).sum()<12:return None
    chroma=patch[:,:,1].astype(float)*patch[:,:,2]/255
    chromatic=((patch[:,:,1]>=40)&(patch[:,:,2]>=80)&(chroma>=60)&(valid>0)).astype(np.uint8)*255
    neutral=((valid>0)&(chromatic==0)).astype(np.uint8)*255
    hue=cv2.calcHist([patch],[0],chromatic,[12],[0,180]).ravel()
    value=cv2.calcHist([patch],[2],neutral,[4],[0,256]).ravel()
    histogram=np.r_[hue,value];histogram=histogram/max(1,histogram.sum())
    return histogram.tolist()
