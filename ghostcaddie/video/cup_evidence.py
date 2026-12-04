"""Current-pixel cup evidence. Predictions never establish a cup center."""
import cv2
import numpy as np


def turf_surround(hsv, bounds, *, pad):
    x, y, w, h = bounds
    height, width = hsv.shape[:2]
    left, top = max(0, x-pad), max(0, y-pad)
    right, bottom = min(width, x+w+pad), min(height, y+h+pad)
    if left == 0 or top == 0 or right == width or bottom == height:
        return 0.  # A clipped neighborhood cannot establish surrounding turf.
    patch = hsv[top:bottom, left:right]
    green = cv2.inRange(patch, np.array([24, 20, 35]), np.array([95, 230, 230])) > 0
    ring = np.ones(green.shape, bool)
    ring[y-top:y+h-top, x-left:x+w-left] = False
    return float(green[ring].mean())


def flag_rim(hsv, shaft_x, bottom, shaft_width, *, minimum_width_ratio=4, minimum_height=2, striped=False):
    """A compact pale rim extending on both sides of the current shaft foot."""
    height, width = hsv.shape[:2]
    radius = max(20, int(shaft_width*6))
    left, right = max(0, int(shaft_x-radius)), min(width, int(shaft_x+radius+1))
    top = max(0, int(bottom-max(6, 2*shaft_width)))
    stop = min(height, int(bottom+max(10, 2*shaft_width)+1))
    pale = cv2.inRange(hsv[top:stop, left:right], np.array([0, 0, 120]), np.array([179, 65, 255]))
    spans = []
    for yy, line in enumerate(pale):
        # A stripe/corner on one side is not a complete shaft-centered rim.
        for component in np.split(np.flatnonzero(line), np.flatnonzero(np.diff(np.flatnonzero(line)) > 1)+1):
            if not len(component):
                continue
            a, b = int(component[0])+left, int(component[-1])+left
            extension=max(1,shaft_width*.5) if striped else shaft_width
            if shaft_x-a >= extension and b-shaft_x >= extension:
                spans.append((b-a+1, yy+top, a, b))
    if not spans:
        return None
    widest = max(spans)
    w = widest[0]
    band = [s for s in spans if s[0] >= w*.6]
    y0, y1 = min(s[1] for s in band), max(s[1] for s in band)
    h = y1-y0+1
    cx, cy = (widest[2]+widest[3])/2, (y0+y1)/2
    # A blurred pole end can flare by a few pixels. Require a distinct wider
    # rim, rather than calling that anti-aliased foot a hole.
    if not (max(5, shaft_width*minimum_width_ratio) <= w <= min(160, width*.15)
            and minimum_height <= h and 2 <= w/h <= 12
            and abs(cx-shaft_x) <= max(2, shaft_width*(2 if striped else 1))
            and abs(cy-bottom) <= max(6, shaft_width*2)):
        return None
    bounds = (widest[2], y0, w, h)
    turf = turf_surround(hsv, bounds, pad=max(12, w))
    if turf < .85:
        return None
    return {'point': [float(cx), float(cy)], 'size': [w, h],
            'bounds': list(bounds), 'turf_fraction': turf,
            'shaft_width': float(shaft_width),
            'rim_width_ratio':float(w/shaft_width),
            'provenance': 'current_pixels',
            'geometry':'small_rim_at_striped_shaft_foot' if striped else 'bilateral_rim_at_shaft_foot',
            'position_semantics':'visible_rim_component_center'}


def striped_shaft(hsv, shaft_x, bottom, shaft_width):
    """Two narrow colored runs separated by a current neutral shaft stripe."""
    radius=max(3,round(shaft_width*2))
    x=round(shaft_x);top=max(0,bottom-min(350,round(hsv.shape[0]*.5)))
    patch=hsv[top:bottom,max(0,x-radius):min(hsv.shape[1],x+radius+1)]
    if not patch.size:
        return None
    colored=((patch[:,:,0]>=95)&(patch[:,:,0]<=125) | (patch[:,:,0]<=10) | (patch[:,:,0]>=170)) & (patch[:,:,1]>=50) & (patch[:,:,2]>=50)
    widths=colored.sum(axis=1)
    supported=(widths>=1)&(widths<=max(4,shaft_width*2))
    neutral=((patch[:,:,1]<65)&(patch[:,:,2]>=145)).any(axis=1)
    runs=[];start=None
    for n,yes in enumerate(np.r_[supported,False]):
        if yes and start is None:start=n
        if not yes and start is not None:
            if n-start>=8:runs.append((start,n))
            start=None
    for a,b in zip(runs,runs[1:]):
        if b[0]-a[1]>=10 and int(neutral[a[1]:b[0]].sum())>=10:
            return {'colored_runs':[[top+a[0],top+a[1]],[top+b[0],top+b[1]]],
                    'neutral_separation_pixels':int(neutral[a[1]:b[0]].sum()),
                    'provenance':'current_pixels'}
    return None


def enclosed_hole(gray, pale, bounds):
    """Resolve a full interior, never the centroid of a lone pale fragment.

    This intentionally withholds cups whose complete boundary is unresolved.
    A dark shadow beside a pale patch is insufficient: the pale contour must
    enclose the interior, and its center must remain inside that boundary.
    """
    x, y, w, h = bounds
    contours, hierarchy = cv2.findContours(pale[y:y+h, x:x+w], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    choices = []
    for contour, links in zip(contours, hierarchy[0]):
        if links[3] < 0:
            continue
        bx, by, bw, bh = cv2.boundingRect(contour)
        if not (bw >= 8 and bh >= 3 and 2 <= bw/bh <= 12 and cv2.contourArea(contour) >= 12):
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [contour], -1, 1, -1)
        inside = (mask > 0) & (pale[y:y+h, x:x+w] == 0)
        if inside.sum() < 8:
            continue
        # A hollow white logo with grass showing through is still not a hole.
        ring_values = gray[y:y+h, x:x+w][pale[y:y+h, x:x+w] > 0]
        patch = gray[max(0, y-12):y+h+12, max(0, x-12):x+w+12]
        dark = float(np.median(gray[y:y+h, x:x+w][inside]))
        if not len(ring_values) or dark > float(np.median(patch))-20 or dark > float(np.median(ring_values))-35:
            continue
        ys, xs = np.nonzero(inside)
        choices.append({'point': [float(x+xs.mean()), float(y+ys.mean())],
                        'provenance': 'current_pixels', 'geometry': 'enclosed_dark_cup_interior',
                        'interior_bounds': [x+bx, y+by, bw, bh], 'interior_pixels': int(inside.sum())})
    return choices[0] if len(choices) == 1 else None


def aperture_candidates(hsv, gray, people=()):
    """A complete current neutral/blue aperture with dark lip and pale liner.

    The component includes the interior, not just the bright liner fragment.
    Shadowed turf keeps its green chroma and does not establish an aperture.
    Dark-only shapes are returned as proposals but cannot publish unaided.
    """
    raw = (((hsv[:,:,0] > 95) & (hsv[:,:,1] < 100)) | (hsv[:,:,1] < 55)).astype(np.uint8)
    mask = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3,3), np.uint8)) & raw
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    height, width = gray.shape
    result = []
    full_pale = cv2.inRange(hsv, np.array([0,0,170]), np.array([179,65,255]))
    for index, (stat, center) in enumerate(zip(stats[1:], centers[1:]), 1):
        x,y,w,h,area = map(int,stat)
        if not (8 <= w <= min(200,width*.19) and 3 <= h <= 40 and 2 <= w/h <= 14
                and area >= 12 and .35 <= area/(w*h) <= .95
                and height*.24 < center[1] < height*.94 and width*.06 < center[0] < width*.94):
            continue
        if any(min(x+w,px1+5)>max(x,px0-5) and min(y+h,py1+8)>max(y,py0-5)
               for px0,py0,px1,py1 in people):
            continue
        turf = turf_surround(hsv, (x,y,w,h), pad=max(12,w//2))
        if turf < .85:
            continue
        component = labels[y:y+h,x:x+w] == index
        values = gray[y:y+h,x:x+w][component]
        surround = gray[max(0,y-12):y+h+12,max(0,x-12):x+w+12]
        contrast = float(np.median(surround)-np.percentile(values,20))
        if contrast < 20:
            continue
        enclosed = enclosed_hole(gray, full_pale, (x,y,w,h))
        patch_hsv = hsv[y:y+h,x:x+w]
        core = component & (patch_hsv[:,:,2] < 170)
        upper, lower = core.copy(), core.copy()
        upper[round(h*.4):] = False
        lower[:round(h*.55)] = False
        upper_values = gray[y:y+h,x:x+w][upper]
        lower_values = gray[y:y+h,x:x+w][lower]
        if not enclosed and (min(len(upper_values),len(lower_values)) < 3
                or float(np.median(lower_values)-np.median(upper_values)) < 12):
            continue  # A bag/shoe with a bright upper face has reversed depth.
        # Use a bounded crop for the liner adjacency test.
        left,top = max(0,x-2),max(0,y-2)
        right,bottom = min(width,x+w+2),min(height,y+h+2)
        local = labels[top:bottom,left:right] == index
        adjacent = cv2.dilate(local.astype(np.uint8),np.ones((5,5),np.uint8)) > 0
        patch = hsv[top:bottom,left:right]
        pale = (patch[:,:,1] < 65) & (patch[:,:,2] >= 170) & adjacent
        liner = int(pale.sum())
        point = enclosed['point'] if enclosed else center.tolist()
        evidence = {'point':point, 'bounds':[x,y,w,h], 'provenance':'current_pixels',
                    'geometry':'neutral_aperture_with_dark_lip_and_pale_liner',
                    'aperture_pixels':area, 'dark_lip_contrast':contrast,
                    'interior_brightness_step':float(np.median(lower_values)-np.median(upper_values)) if min(len(upper_values),len(lower_values)) else None,
                    'pale_liner_pixels':liner, 'turf_fraction':turf}
        if enclosed:
            evidence.update(enclosed)
        result.append({'point':point, 'size':[w,h], 'score':float(w),
                       'method':'visible_cup_aperture', 'publishable_cup':liner >= 3,
                       'cup_evidence':evidence if liner >= 3 else None,
                       'withheld_reason':None if liner >= 3 else 'pale_liner_unresolved',
                       'aperture_evidence':evidence})
    return result
