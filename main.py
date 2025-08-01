from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PDFOCRParser import PDFOCRParser
from JsonSerializationAgent import JsonSerializationAgent
import shutil
import tempfile
import traceback
import uuid
import os

app = FastAPI()

# ✅ CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/extract-json-from-image/")
async def extract_json_from_image(image: UploadFile = File(...)):
    if not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="الملف المرفوع يجب أن يكون صورة.")

    file_ext = image.filename.split(".")[-1]
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}") as tmp:
            shutil.copyfileobj(image.file, tmp)
            temp_path = tmp.name

        print(f"📥 تم استلام الصورة: {temp_path}")

        # OCR استخراج النص
        ocr_parser = PDFOCRParser()
        image_as_markdown = ocr_parser.process_image(temp_path)

        print("📄 ناتج الـ OCR:")
        print(image_as_markdown)

        if not image_as_markdown:
            raise HTTPException(status_code=400, detail="تعذر استخراج نص من الصورة.")

        # JSON تحويل النص إلى
        result = JsonSerializationAgent.invoke({"text":image_as_markdown})

        print("✅ النتيجة النهائية:")
        print(result)
        return JSONResponse(content=result.dict())

    except Exception as e:
        print("❌ خطأ:")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail="حدث خطأ أثناء معالجة الصورة.")

    finally:
        if 'temp_path' in locals() and os.path.exists(temp_path):
            os.remove(temp_path)
