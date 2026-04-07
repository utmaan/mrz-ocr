import cv2
import easyocr
import numpy as np

class OCREngine:
    def __init__(self):
        # Initialize EasyOCR reader for English language
        # EasyOCR runs on CPU by default if GPU is not available.
        # It's recommended to initialize this once as loading the model takes time.
        self.reader = easyocr.Reader(['en'])
        
        # Valid MRZ charset
        self.allowlist = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
        
    def extract_text(self, mrz_image: np.ndarray) -> str:
        results = self.reader.readtext(
            mrz_image,
            allowlist=self.allowlist,
            detail=1,
            text_threshold=0.2,
            low_text=0.2,
            link_threshold=0.3,
            mag_ratio=1.5
        )
        
        if not results:
            return ""
            
        # Robust rotation-tolerant Line Grouping Algorithm
        # 1. Sort all text boxes loosely by X coordinate (left to right)
        results.sort(key=lambda x: x[0][0][0])
        
        lines = []
        for res in results:
            bbox = res[0]
            top = bbox[0][1]
            bottom = bbox[2][1]
            height = bottom - top
            
            best_line = None
            max_overlap = 0
            
            for line in lines:
                # Compute bounding box of the line we're comparing to
                l_top = sum([r[0][0][1] for r in line]) / len(line)
                l_bottom = sum([r[0][2][1] for r in line]) / len(line)
                
                # Check vertical overlap
                overlap = max(0, min(bottom, l_bottom) - max(top, l_top))
                # Normalize overlap against the box height
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_line = line
                    
            # If the box vertically overlaps with an existing line by at least 60% of its height, add it
            # This strictly prevents Line 1 and Line 2 from merging if they dip into each other due to skew
            if max_overlap > height * 0.6:
                best_line.append(res)
            else:
                lines.append([res])
                
        # 2. Sort lines top-to-bottom using their average Y coordinate
        lines.sort(key=lambda line: sum([(r[0][0][1] + r[0][2][1]) / 2 for r in line]) / len(line))
        
        mrz_strings = []
        for line_texts in lines:
            # Re-sort items in the line purely by X coordinate just in case
            line_texts.sort(key=lambda x: x[0][0][0])
            
            total_chars = sum([max(1, len(t[1].strip())) for t in line_texts])
            total_width = sum([max(1, t[0][1][0] - t[0][0][0]) for t in line_texts])
            avg_char_width = (total_width / total_chars) if total_chars > 0 else None
                
            reconstructed = ""
            last_x = None
            
            for res in line_texts:
                bbox, text, prob = res
                x1 = bbox[0][0]
                text = text.strip()
                
                # Spatial gap filling: if there is a massive pixel gap between text boxes,
                # EasyOCR missed a chunk. We patch it with '<' padding so indices align!
                if last_x is not None and avg_char_width:
                    gap = x1 - last_x
                    if gap > avg_char_width * 1.5:
                        missing_chars = int(round(gap / avg_char_width))
                        reconstructed += "<" * max(0, missing_chars)
                        
                reconstructed += text
                last_x = bbox[1][0]
            
            if reconstructed:
                mrz_strings.append(reconstructed)
                
        return "\n".join(mrz_strings)
