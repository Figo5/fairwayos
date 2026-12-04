"""Shared source-view boundaries for surveying and detailed tracking."""
import cv2
import numpy as np


class SceneBoundary:
    def __init__(self):
        self.previous = None

    def __call__(self, frame):
        thumbnail = cv2.resize(frame, (160,90))
        gray = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([hsv],[0,1],None,[18,8],[0,180,0,256])
        histogram = cv2.normalize(histogram,None).ravel()
        difference = distance = 0.
        if self.previous is not None:
            difference = float(np.mean(cv2.absdiff(gray,self.previous[0])))
            distance = float(cv2.compareHist(histogram,self.previous[1],cv2.HISTCMP_BHATTACHARYYA))
        self.previous = (gray,histogram)
        reason = ('large_image_change' if difference > 35 else
                  ('color_and_image_change' if difference > 12 and distance > .45 else None))
        return {'cut':reason is not None, 'reason':reason,
                'thumbnail_mean_absolute_difference':difference, 'hsv_histogram_distance':distance}
