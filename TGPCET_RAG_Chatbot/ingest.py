import os, re, hashlib
from pathlib import Path
from dotenv import load_dotenv
import chromadb
from openai import OpenAI
from pypdf import PdfReader
from docx import Document

load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise SystemExit("Set OPENAI_API_KEY in your environment or .env file before ingestion.")
client = OpenAI(api_key=API_KEY)
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
DB_DIR = os.getenv("DB_DIR", "./vector_database")
COLLECTION = os.getenv("COLLECTION_NAME", "tgpcet_knowledge")
DOCS_DIR = Path(os.getenv("DOCS_DIR", "./documents"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

DEPARTMENT_NAMES = {
    "aiml": "AIML", "artificial_intelligence": "AIML", "cse": "CSE",
    "computer_science": "CSE", "data_science": "Data Science",
    "cyber_security": "Cyber Security", "it": "IT", "ece": "ECE", "ecs": "ECS",
    "mechanical": "Mechanical", "civil": "Civil", "electrical": "Electrical",
    "aeronautical": "Aeronautical", "biotechnology": "Biotechnology",
    "basic_science": "Basic Science", "diploma": "Diploma", "mba": "MBA",
    "mca": "MCA", "bba": "BBA", "bca": "BCA", "college_info": "College Information"
}

def department_from_path(path):
    for part in path.parts:
        if part.lower() in DEPARTMENT_NAMES:
            return DEPARTMENT_NAMES[part.lower()]
    return "College Information" if "college_info" in str(path).lower() else "Unclassified"

def extract_file(path):
    ext = path.suffix.lower()
    if ext == ".pdf":
        for page_no, page in enumerate(PdfReader(str(path)).pages, 1):
            text = page.extract_text() or ""
            if text.strip(): yield page_no, text
    elif ext == ".docx":
        doc = Document(str(path))
        text = "\n".join(p.text for p in doc.paragraphs)
        for table in doc.tables:
            for row in table.rows: text += "\n" + " | ".join(cell.text for cell in row.cells)
        if text.strip(): yield "DOCX", text
    elif ext in [".txt", ".md"]:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if text.strip(): yield "Text", text

def split_text(text):
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + CHUNK_SIZE // 2: end = boundary
        chunks.append(text[start:end].strip())
        if end >= len(text): break
        start = max(start + 1, end - CHUNK_OVERLAP)
    return [c for c in chunks if c]

def main():
    supported = [p for p in DOCS_DIR.rglob("*") if p.is_file() and p.suffix.lower() in [".pdf", ".docx", ".txt", ".md"]]
    if not supported:
        raise SystemExit(f"No PDF, DOCX, TXT or MD documents found in {DOCS_DIR.resolve()}")
    db = chromadb.PersistentClient(path=DB_DIR)
    try: db.delete_collection(COLLECTION)
    except Exception: pass
    collection = db.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    total = 0
    for file_path in supported:
        dept = department_from_path(file_path.relative_to(DOCS_DIR))
        print(f"Indexing {file_path} [{dept}]")
        for page, text in extract_file(file_path):
            for chunk_no, chunk in enumerate(split_text(text)):
                vector = client.embeddings.create(model=EMBED_MODEL, input=chunk).data[0].embedding
                doc_id = hashlib.sha256(f"{file_path}:{page}:{chunk_no}:{chunk}".encode()).hexdigest()
                collection.add(ids=[doc_id], documents=[chunk], embeddings=[vector], metadatas=[{
                    "source": file_path.name, "relative_path": str(file_path.relative_to(DOCS_DIR)),
                    "department": dept, "page": str(page), "chunk": str(chunk_no)
                }])
                total += 1
    print(f"Finished. Indexed {total} chunks in {DB_DIR}.")

if __name__ == "__main__": main()
