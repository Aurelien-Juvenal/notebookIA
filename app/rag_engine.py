import os
from pypdf import PdfReader
from groq import Groq
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "openai/gpt-oss-20b"

client = Groq(api_key=GROQ_API_KEY)

# --- Stockage en mémoire ---
bm25 = None
chunks_store = []


def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def tokenize(text: str) -> list[str]:
    """Tokenisation simple : minuscules + suppression de la ponctuation basique."""
    return text.lower().split()


def index_pdf(pdf_path: str) -> int:
    """Indexe un PDF avec BM25."""
    global bm25, chunks_store

    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        raise ValueError("Le PDF ne contient pas de texte extractible.")

    chunks = chunk_text(text)
    tokenized = [tokenize(c) for c in chunks]

    bm25 = BM25Okapi(tokenized)
    chunks_store = chunks
    return len(chunks)


def search(query: str, top_k: int = 3) -> list[str]:
    """Recherche BM25."""
    if bm25 is None or not chunks_store:
        raise ValueError("Aucun document indexé. Uploadez un PDF d'abord.")

    tokenized_query = tokenize(query)
    top_chunks = bm25.get_top_n(tokenized_query, chunks_store, n=top_k)
    return top_chunks


def generate_answer(question: str, top_k: int = 3) -> dict:
    """Pipeline RAG complet : BM25 + Groq."""
    context_chunks = search(question, top_k=top_k)
    context = "\n\n---\n\n".join(context_chunks)

    prompt = f"""Tu es un assistant documentaire. Réponds à la question UNIQUEMENT à partir du contexte ci-dessous. Si la réponse n'est pas dans le contexte, dis "Je ne trouve pas cette information dans le document."

Contexte :
{context}

Question : {question}

Réponse :"""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.2,
    )

    answer = response.choices[0].message.content
    return {"answer": answer, "sources": context_chunks}