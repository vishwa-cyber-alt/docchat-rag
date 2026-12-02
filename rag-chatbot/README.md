# Doc Chat: RAG chatbot over your own documents

Upload PDF/TXT/MD files and ask questions. Answers stream in with clickable citations showing the exact passage and page.

## Features
- Hybrid retrieval: dense embeddings (bge-small, local) + BM25, merged with reciprocal rank fusion
- Refuses to answer ("I don't know") when the best match is below `MIN_SCORE`
- Streaming answers, conversation memory, per-passage citations
- Retrieval eval script comparing dense vs BM25 vs hybrid hit@5

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your-key
uvicorn app.main:app --reload
```
Open http://localhost:8000 and upload `sample_docs/runbook_db_pool.md`.

## Evaluate retrieval
Edit `eval/questions.json` for your docs, then `python -m eval.run_eval`. Use the numbers on your resume, e.g. "hybrid search raised hit@5 from X% to Y%".

## Design notes
- Chunks: 200 words, 40 overlap (tune via `CHUNK_WORDS`, `OVERLAP`)
- Storage: SQLite with float32 vectors; brute-force cosine is fine up to ~50k chunks. Swap in pgvector/Qdrant beyond that.
- Scanned PDFs need OCR (not included).

## Next steps
Auth + per-user collections, reranker (cross-encoder), DOCX/web ingestion, Docker, tests and CI.
