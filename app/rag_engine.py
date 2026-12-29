import os
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# --- Configuration ---
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "openai/gpt-oss-20b"

# --- Initialisation ---
print("Chargement du modèle d'embedding...")
embedder = SentenceTransformer(EMBEDDING_MODEL)
client = Groq(api_key=GROQ_API_KEY)

# --- Stockage en mémoire ---
index = None
chunks_store = []


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extrait le texte d'un PDF."""
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Découpe le texte en morceaux."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def index_pdf(pdf_path: str) -> int:
    """Indexe un PDF dans FAISS. Retourne le nombre de chunks."""
    global index, chunks_store

    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        raise ValueError("Le PDF ne contient pas de texte extractible.")

    chunks = chunk_text(text)
    embeddings = embedder.encode(chunks, normalize_embeddings=True)

    dim = embeddings.shape[1]
    new_index = faiss.IndexFlatIP(dim)
    new_index.add(np.array(embeddings).astype("float32"))

    index = new_index
    chunks_store = chunks
    return len(chunks)


def search(query: str, top_k: int = 3) -> list[str]:
    """Recherche les chunks les plus pertinents."""
    if index is None or not chunks_store:
        raise ValueError("Aucun document indexé. Uploadez un PDF d'abord.")

    q_emb = embedder.encode([query], normalize_embeddings=True).astype("float32")
    distances, indices = index.search(q_emb, top_k)

    results = []
    for idx in indices[0]:
        if idx < len(chunks_store):
            results.append(chunks_store[idx])
    return results


def generate_answer(question: str, top_k: int = 3) -> dict:
    """Pipeline RAG complet : recherche + génération via Groq."""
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