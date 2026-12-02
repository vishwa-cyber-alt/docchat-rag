"""Compare retrieval modes. Edit eval/questions.json to match your docs ('contains' = text the right chunk must include).
Run from project root: python -m eval.run_eval"""
import json
from app.main import retrieve

qs = json.load(open("eval/questions.json"))
for mode in ("dense", "bm25", "hybrid"):
    hits = sum(any(x["contains"].lower() in c["text"].lower() for c in retrieve(x["q"], 5, mode)) for x in qs)
    print(f"{mode:7s} hit@5 = {hits}/{len(qs)} ({100*hits/len(qs):.0f}%)")
