from mrz.checker.td3 import TD3CodeChecker
from mrz.checker.td1 import TD1CodeChecker
from mrz.checker.td2 import TD2CodeChecker
import re

class MRZParser:
    def __init__(self):
        pass
        
    def correct_ocr_mistakes(self, line: str, is_line1: bool) -> str:
        # Common MRZ misreads: 0=O, 1=I, 2=Z, 5=S, 8=B, 6=G, 4=H (in ET4 vs ETH)
        num_to_alpha = str.maketrans('0125864', 'OQIZSBH')
        alpha_to_num = str.maketrans('OQIZSBG', '0012586')
        
        if is_line1:
            line = line.translate(num_to_alpha)
            # Find where the trailing padding block begins (3 or more consecutive '<')
            import re
            match = re.search(r'<{3,}', line)
            if match:
                # Truncate all hallucinated background noise after the genuine padding starts
                line = line[:match.start()]
            return line.ljust(44, '<')[:44]
            
        if len(line) != 44:
            return line
            
        doc_no = line[0:9]
        chk_1 = line[9:10].translate(alpha_to_num)
        nat = line[10:13].translate(num_to_alpha)
        dob = line[13:19].translate(alpha_to_num)
        chk_2 = line[19:20].translate(alpha_to_num)
        
        sex = line[20:21]
        if sex in ['7', 'T', 'P', 'Y']: sex = 'F'
        elif sex in ['H', 'N', 'W']: sex = 'M'
        elif sex not in ['M', 'F', '<']: sex = '<'
            
        exp = line[21:27].translate(alpha_to_num)
        chk_3 = line[27:28].translate(alpha_to_num)
        pno = line[28:42]
        chk_4 = line[42:44].translate(alpha_to_num)
        
        return doc_no + chk_1 + nat + dob + chk_2 + sex + exp + chk_3 + pno + chk_4

        
    def clean_text(self, raw_text: str) -> list:
        lines = [line.strip().upper() for line in raw_text.split('\n')]
        
        cleaned_lines = []
        for line in lines:
            cl = re.sub(r'[^A-Z0-9<]', '', line)
            # Accept strings that have significant MRZ characteristics
            if len(cl) > 10:
                cleaned_lines.append(cl)
                
        # Smart MRZ filter: Skip background passport text
        mrz_start = -1
        for i, cl in enumerate(cleaned_lines):
            # The genuine MRZ top line definitively starts with P (Passport), I, A, C (ID) or V (Visa)
            # It also has multiple '<' AND must be long enough (MRZ lines are 30, 36, or 44 chars)
            if (cl.startswith('P') or cl.startswith('I') or cl.startswith('V') or cl.startswith('A')) and cl.count('<') >= 2 and len(cl) > 25:
                mrz_start = i
                break
                
        if mrz_start != -1:
            return cleaned_lines[mrz_start:]
            
        # Fallback if no specific trigger found, return bottom lines as usual
        return cleaned_lines[-3:] if len(cleaned_lines) >= 3 else cleaned_lines
        
    def parse(self, raw_text: str) -> dict:
        lines = self.clean_text(raw_text)
        
        if not lines:
            raise ValueError(f"No valid MRZ lines found. Raw OCR:\n{raw_text}")
            
        mrz_string = "\n".join(lines)
        
        try:
            # Let's try TD3 (Passport) first, which is 2 lines of 44 characters
            # Allow for slightly truncated lines by automatically padding with < up to 44
            if len(lines) >= 2:
                l1 = lines[0].ljust(44, '<')[:44]
                l2 = lines[1].ljust(44, '<')[:44]
                
                # Apply OCR correction heuristics
                l1 = self.correct_ocr_mistakes(l1, True)
                l2 = self.correct_ocr_mistakes(l2, False)
                
                if len(l1) == 44 and len(l2) == 44:
                    try:
                        checker = TD3CodeChecker(l1 + "\n" + l2)
                        fields = checker.fields()
                        return {
                            "type": "TD3 Passport",
                            "valid": bool(checker), 
                            "document_number": fields.document_number,
                            "country": fields.country,
                            "nationality": fields.nationality,
                            "surname": fields.surname,
                            "name": fields.name,
                            "birth_date": fields.birth_date,
                            "expiry_date": fields.expiry_date,
                            "sex": fields.sex,
                            "raw_mrz": mrz_string
                        }
                    except Exception:
                        pass # Fall through to other checks or failure
                        
            # Just fallback to exception if nothing matches
            raise ValueError(f"MRZ format not clearly identifiable. Cleaned lengths: {[len(l) for l in lines]}")
            
        except Exception as e:
            # Re-raise nicely WITH TRUE RAW TEXT
            raise Exception(f"MRZ Parsing failed: {str(e)}\n\nRAW OCR TEXT:\n{raw_text}\n\nCLEANED LINES:\n{lines}")

