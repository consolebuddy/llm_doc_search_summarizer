import json, argparse, numpy as np, os
from collections import defaultdict
from typing import Dict, List
from search import hybrid_search

def recall_at_k(ranked_ids: List[str], gold_id: str, k: int) -> float:
    return 1.0 if gold_id in ranked_ids[:k] else 0.0

def mrr_at_k(ranked_ids: List[str], gold_id: str, k: int) -> float:
    for i, did in enumerate(ranked_ids[:k], start=1):
        if did == gold_id:
            return 1.0 / i
    return 0.0

def ndcg_at_k(ranked_ids: List[str], gold_id: str, k: int) -> float:
    # binary relevance
    dcg = 0.0
    for i, did in enumerate(ranked_ids[:k], start=1):
        rel = 1.0 if did == gold_id else 0.0
        dcg += (2**rel - 1) / np.log2(i + 1)
    idcg = 1.0  # ideal is rank 1
    return dcg / idcg

def main(args):
    with open(args.queries, "r") as f:
        queries = [json.loads(l) for l in f]
    K = args.k
    stats = defaultdict(list)

    for q in queries:
        out = hybrid_search(q["query"], args.processed_dir, top_k=max(50,K))
        ranked_ids = [r["doc_id"] for r in out["results"]]
        stats["recall"].append(recall_at_k(ranked_ids, q["gold_doc_id"], K))
        stats["mrr"].append(mrr_at_k(ranked_ids, q["gold_doc_id"], K))
        stats["ndcg"].append(ndcg_at_k(ranked_ids, q["gold_doc_id"], K))

    print(json.dumps({m: float(np.mean(v)) for m, v in stats.items()}, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)   # JSONL lines: {"query": "...", "gold_doc_id": "..."}
    ap.add_argument("--processed_dir", default="data/processed")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    main(args)
