import cv2
import imutils
import numpy as np

class ImagePreprocessor:
    def __init__(self, target_width=1500):
        self.target_width = target_width
        
    def process(self, image: np.ndarray) -> np.ndarray:
        # Resize to standard width (increase size for better OCR-B detail)
        image = imutils.resize(image, width=self.target_width)
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE to mitigate glare and normalize illumination
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        norm_img = clahe.apply(gray)
        
        # Apply a vigorous sharpening kernel. This forces slightly blurry/glary 
        # MRZ characters to starkly contrast with the background, helping EasyOCR
        # pick up dropped characters and '<<<<' padding.
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(norm_img, -1, kernel)
        
        return sharpened
