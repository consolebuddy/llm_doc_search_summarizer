import os, glob, json, argparse, pickle
import pandas as pd
from tqdm import tqdm
from utils import load_config, chunk_by_tokens, clean_text, tokenize_for_bm25, build_bm25, embed_texts, build_faiss_index, save_pickle, to_parquet

def read_corpus(input_dir: str):
    paths = sorted(glob.glob(os.path.join(input_dir, "*.txt")))
    docs = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            text = f.read()
        docs.append({"id": os.path.basename(p), "title": os.path.basename(p), "text": text})
    return docs

def main(args):
    cfg = load_config()
    os.makedirs(args.out_dir, exist_ok=True)

    docs = read_corpus(args.input_dir)
    rows = []
    for d in tqdm(docs, desc="Chunking"):
        chunks = chunk_by_tokens(d["text"], args.chunk_tokens, args.chunk_overlap)
        for i, ch in enumerate(chunks):
            rows.append({
                "doc_id": d["id"],
                "title": d["title"],
                "chunk_id": f"{d['id']}::chunk{i}",
                "text": ch
            })
    df = pd.DataFrame(rows)
    to_parquet(df, os.path.join(args.out_dir, "chunks.parquet"))

    # BM25
    corpus_tokens = [tokenize_for_bm25(t) for t in df["text"].tolist()]
    bm25 = build_bm25(corpus_tokens)
    with open(os.path.join(args.out_dir, "bm25_index.pkl"), "wb") as f:
        pickle.dump({"bm25": bm25, "corpus_tokens": corpus_tokens}, f)

    # Embeddings + FAISS
    embs, model = embed_texts(df["text"].tolist(), args.embed_model or cfg["embed_model"])
    index = build_faiss_index(embs)
    import faiss
    faiss.write_index(index, os.path.join(args.out_dir, "faiss.index"))
    with open(os.path.join(args.out_dir, "emb_meta.json"), "w") as f:
        json.dump({"model": args.embed_model or cfg["embed_model"]}, f)

    print("Ingestion complete. Saved to:", args.out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--chunk_tokens", type=int, default=350)
    parser.add_argument("--chunk_overlap", type=int, default=50)
    parser.add_argument("--embed_model", type=str, default=None)
    args = parser.parse_args()
    main(args)
