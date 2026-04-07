import cv2
import numpy as np
from typing import Dict, Any

from .preprocessor import ImagePreprocessor
from .detector import MRZDetector
from .ocr import OCREngine
from .parser import MRZParser

class MRZScanner:
    def __init__(self):
        self.preprocessor = ImagePreprocessor()
        self.detector = MRZDetector()
        self.ocr = OCREngine()
        self.parser = MRZParser()
        
    def scan_image(self, image_bytes: bytes) -> Dict[str, Any]:
        """Scans raw image bytes and returns parsed MRZ data."""
        # Decode image
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError("Could not decode image bytes.")
            
        import imutils
        h, w = img.shape[:2]
        if w > 1200:
            img = imutils.resize(img, width=1200)
            
        # 3. Extract Text via OCR on the raw, natural image without harsh filters!
        # Deep learning models drastically degrade when given "fried" CV-binarized images.
        raw_text = self.ocr.extract_text(img)
        
        # 4. Parse
        response = self.parser.parse(raw_text)
        return response
