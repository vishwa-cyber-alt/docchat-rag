"""RAG chatbot: hybrid retrieval (dense + BM25 via RRF), cited streaming answers, refusal on weak context."""
import io, json, os, re, sqlite3
import numpy as np
import anthropic
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastembed import TextEmbedding
from pydantic import BaseModel
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

DB = os.getenv("DB_PATH", "rag.db")
MODEL = os.getenv("MODEL", "claude-sonnet-5-5")
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.45"))  # min cosine of best chunk, else "I don't know"
CHUNK_WORDS, OVERLAP = int(os.getenv("CHUNK_WORDS", "200")), int(os.getenv("OVERLAP", "40"))

app = FastAPI(title="Doc Chat RAG")
_emb = None

def embed(texts):
    global _emb
    _emb = _emb or TextEmbedding("BAAI/bge-small-en-v1.5")
    v = np.array(list(_emb.embed(texts)), dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)

def db():
    c = sqlite3.connect(DB)
    c.execute("CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, source TEXT, page INT, text TEXT, vec BLOB)")
    return c

def extract(name, data):
    if name.lower().endswith(".pdf"):
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(PdfReader(io.BytesIO(data)).pages)]
    return [(1, data.decode("utf-8", "ignore"))]

def chunk(text):
    w, step = text.split(), CHUNK_WORDS - OVERLAP
    return [" ".join(w[i:i + CHUNK_WORDS]) for i in range(0, len(w), step) if w[i:i + CHUNK_WORDS]]

tok = lambda s: re.findall(r"\w+", s.lower())

def retrieve(q, k=5, mode="hybrid"):
    """mode: dense | bm25 | hybrid. Returns top-k chunks with cosine score."""
    rows = db().execute("SELECT id,source,page,text,vec FROM chunks").fetchall()
    if not rows:
        return []
    M = np.stack([np.frombuffer(r[4], dtype=np.float32) for r in rows])
    cos = M @ embed([q])[0]
    fused = {}
    def add(order):
        for rank, i in enumerate(order):
            fused[i] = fused.get(i, 0) + 1 / (60 + rank)  # reciprocal rank fusion
    if mode in ("dense", "hybrid"):
        add(np.argsort(-cos))
    if mode in ("bm25", "hybrid"):
        add(np.argsort(-BM25Okapi([tok(r[3]) for r in rows]).get_scores(tok(q))))
    top = sorted(fused, key=fused.get, reverse=True)[:k]
    return [dict(source=rows[i][1], page=rows[i][2], text=rows[i][3], score=round(float(cos[i]), 3)) for i in top]

@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    out = []
    for f in files:
        data = await f.read()
        rows = [(f.filename, pg, t) for pg, txt in extract(f.filename, data) for t in chunk(txt)]
        if not rows:
            raise HTTPException(400, f"No readable text in {f.filename} (scanned PDFs need OCR).")
        vecs = embed([r[2] for r in rows])
        c = db()
        c.execute("DELETE FROM chunks WHERE source=?", (f.filename,))
        c.executemany("INSERT INTO chunks(source,page,text,vec) VALUES(?,?,?,?)",
                      [(*r, v.tobytes()) for r, v in zip(rows, vecs)])
        c.commit()
        out.append({"source": f.filename, "chunks": len(rows)})
    return out

@app.get("/api/docs")
def docs():
    return [{"source": s, "chunks": n} for s, n in db().execute("SELECT source,COUNT(*) FROM chunks GROUP BY source")]

@app.delete("/api/docs/{source}")
def delete(source: str):
    c = db(); c.execute("DELETE FROM chunks WHERE source=?", (source,)); c.commit()
    return {"ok": True}

class Ask(BaseModel):
    question: str
    history: list[dict] = []

SYSTEM = ("Answer using ONLY the numbered context passages. Cite passages inline like [1] or [2][3]. "
          "If the context does not contain the answer, say you don't know. Be concise.")

@app.post("/api/ask")
def ask(body: Ask):
    hits = retrieve(body.question)
    def stream():
        line = lambda t, d: json.dumps({"type": t, "data": d}) + "\n"
        if not hits or max(h["score"] for h in hits) < MIN_SCORE:
            yield line("sources", [])
            yield line("token", "I don't know based on the uploaded documents. Try rephrasing, or upload a relevant file.")
            return
        yield line("sources", hits)
        ctx = "\n\n".join(f"[{i+1}] ({h['source']}, p.{h['page']})\n{h['text']}" for i, h in enumerate(hits))
        msgs = body.history[-6:] + [{"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {body.question}"}]
        try:
            with anthropic.Anthropic().messages.stream(model=MODEL, max_tokens=800, system=SYSTEM, messages=msgs) as s:
                for t in s.text_stream:
                    yield line("token", t)
        except Exception as e:
            yield line("token", f"\n[LLM error: {e}]")
    return StreamingResponse(stream(), media_type="application/x-ndjson")

@app.get("/")
def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "..", "static", "index.html"))
