import os, argparse, pickle, json, numpy as np, faiss, pandas as pd
from typing import List, Dict, Any
from utils import load_config, tokenize_for_bm25, reciprocal_rank_fusion, from_parquet

def hybrid_search(query: str, processed_dir: str, top_k: int = 5) -> Dict[str, Any]:
    cfg = load_config()
    df = from_parquet(os.path.join(processed_dir, "chunks.parquet"))

    # BM25
    with open(os.path.join(processed_dir, "bm25_index.pkl"), "rb") as f:
        obj = pickle.load(f)
    bm25 = obj["bm25"]
    corpus_tokens = obj["corpus_tokens"]
    q_tokens = tokenize_for_bm25(query)
    bm25_scores = bm25.get_scores(q_tokens)
    bm25_ranked = list(np.argsort(-bm25_scores))

    # Embeddings
    import json
    with open(os.path.join(processed_dir, "emb_meta.json"), "r") as f:
        meta = json.load(f)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(meta["model"])
    q_emb = model.encode([query], normalize_embeddings=True).astype("float32")
    index = faiss.read_index(os.path.join(processed_dir, "faiss.index"))
    D, I = index.search(q_emb, min(100, len(df)))
    embed_ranked = list(I[0])

    # RRF combine
    combined = reciprocal_rank_fusion(
        {"bm25": bm25_ranked, "embed": embed_ranked},
        k=cfg["rrf"]["k"],
        weights={"bm25": cfg["rrf"]["weight_bm25"], "embed": cfg["rrf"]["weight_embed"]}
    )[:top_k]

    results = df.iloc[combined].to_dict(orient="records")
    return {"query": query, "results": results}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--processed_dir", default="data/processed")
    ap.add_argument("--top_k", type=int, default=5)
    args = ap.parse_args()

    out = hybrid_search(args.query, args.processed_dir, args.top_k)
    print(json.dumps(out, indent=2, ensure_ascii=False))
