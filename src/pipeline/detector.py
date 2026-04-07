import cv2
import numpy as np

class MRZDetector:
    def detect(self, original_img: np.ndarray, preprocessed_img: np.ndarray) -> np.ndarray:
        # Apply morphological operations
        # Blackhat to highlight dark text on light background
        rectKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
        sqKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
        
        # Smooth and apply blackhat
        image = cv2.GaussianBlur(preprocessed_img, (3, 3), 0)
        blackhat = cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, rectKernel)
        
        # Compute Scharr gradient along x axis
        gradX = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
        gradX = np.absolute(gradX)
        (minVal, maxVal) = (np.min(gradX), np.max(gradX))
        
        if (maxVal - minVal) == 0:
            return None # Avoid div by zero
            
        gradX = (255 * ((gradX - minVal) / (maxVal - minVal))).astype("uint8")
        
        # Apply closing to group text lines into a solid block
        gradX = cv2.morphologyEx(gradX, cv2.MORPH_CLOSE, rectKernel)
        thresh = cv2.threshold(gradX, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        
        # Extra closing to close gaps
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, sqKernel)
        thresh = cv2.erode(thresh, None, iterations=2)
        
        # Find contours
        cnts, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(cnts) == 0:
            return None
            
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
        mrz_box = None
        
        for c in cnts:
            (x, y, w, h) = cv2.boundingRect(c)
            ar = w / float(h)
            crWidth = w / float(preprocessed_img.shape[1])
            
            # The MRZ should have an aspect ratio > 4 and width should span > 50% of image
            if ar > 4 and crWidth > 0.5:
                # Pad the bounding box a little to make sure we don't clip text
                pX = int((x + w) * 0.03)
                pY = int((y + h) * 0.05)
                (x, y) = (x - pX, y - pY)
                (w, h) = (w + (pX * 2), h + (pY * 2))
                
                # Keep bounds inside the image
                x = max(0, x)
                y = max(0, y)
                w = min(w, original_img.shape[1] - x)
                h = min(h, original_img.shape[0] - y)
                
                mrz_box = (x, y, w, h)
                break
                
        if mrz_box is None:
            return None
            
        (x, y, w, h) = mrz_box
        mrz_crop = original_img[y:y+h, x:x+w]
        return mrz_crop
