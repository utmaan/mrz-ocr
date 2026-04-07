from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import traceback
import sys
import os

# Add src to path so we can import
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.pipeline.engine import MRZScanner

app = FastAPI(title="MRZ OCR Engine API", description="High-accuracy passport scanner")
scanner = MRZScanner()

@app.post("/api/v1/extract-mrz")
async def extract_mrz(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
        
    try:
        contents = await file.read()
        result = scanner.scan_image(contents)
        return JSONResponse(status_code=200, content={"success": True, "data": result})
        
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to process MRZ: {str(e)}")

# This ensures that it can be run directly from python
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
