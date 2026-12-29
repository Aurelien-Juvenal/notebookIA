import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.rag_engine import index_pdf, generate_answer

app = FastAPI(
    title="RAG Document Assistant API",
    description="API pour indexer des PDF et répondre aux questions via RAG",
    version="1.0.0",
)

# --- CORS : autorise le Space Static Hugging Face à appeler l'API ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str
    top_k: int = 3


@app.get("/")
def root():
    return {"message": "RAG API is running", "docs": "/docs"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Reçoit un PDF, l'indexe dans FAISS."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Seuls les fichiers PDF sont acceptés.")

    tmp_path = f"tmp_{file.filename}"
    try:
        with open(tmp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        n_chunks = index_pdf(tmp_path)
        return {
            "message": "PDF indexé avec succès",
            "filename": file.filename,
            "chunks": n_chunks,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/ask")
def ask(request: QuestionRequest):
    """Reçoit une question, retourne la réponse générée + sources."""
    try:
        result = generate_answer(request.question, top_k=request.top_k)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))