import re, os, json, math, string, pickle, faiss, yaml
from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd
import nltk
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

PUNCT_TABLE = str.maketrans("", "", string.punctuation)

def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def sent_tokenize(text: str) -> List[str]:
    return nltk.sent_tokenize(text)

def clean_text(x: str) -> str:
    x = x.strip()
    x = re.sub(r"\s+", " ", x)
    return x

def tokenize_for_bm25(text: str) -> List[str]:
    text = text.lower().translate(PUNCT_TABLE)
    toks = [t for t in text.split() if t not in ENGLISH_STOP_WORDS and len(t) > 1]
    return toks

def chunk_by_tokens(text: str, approx_token_limit: int = 350, overlap: int = 50) -> List[str]:
    sents = sent_tokenize(text)
    chunks, cur, cur_len = [], [], 0
    for s in sents:
        tok_len = max(1, len(s.split()))
        if cur_len + tok_len > approx_token_limit and cur:
            chunks.append(clean_text(" ".join(cur)))
            # overlap
            back = " ".join(cur)[-overlap:].split()
            cur = back + s.split()
            cur_len = len(cur)
        else:
            cur.extend(s.split())
            cur_len += tok_len
    if cur:
        chunks.append(clean_text(" ".join(cur)))
    return chunks

def build_bm25(corpus_tokens: List[List[str]]) -> BM25Okapi:
    return BM25Okapi(corpus_tokens)

def embed_texts(texts: List[str], model_name: str) -> Tuple[np.ndarray, SentenceTransformer]:
    model = SentenceTransformer(model_name)
    embs = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    return np.array(embs).astype("float32"), model

def build_faiss_index(embs: np.ndarray) -> faiss.Index:
    d = embs.shape[1]
    index = faiss.IndexFlatIP(d)  # cosine if normalized
    index.add(embs)
    return index

def save_pickle(obj, path: str):
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)

def reciprocal_rank_fusion(rank_lists: Dict[str, List[int]], k: int = 60, weights: Dict[str, float] = None) -> List[int]:
    # rank_lists: source -> list of doc indices in ranked order
    scores = {}
    weights = weights or {src: 1.0 for src in rank_lists}
    for src, ranked in rank_lists.items():
        for r, doc_id in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + weights.get(src, 1.0) * (1.0 / (k + r + 1))
    return [doc for doc, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]

def to_parquet(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path, index=False)

def from_parquet(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)
