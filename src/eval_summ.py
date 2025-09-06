import json, argparse, os
from typing import List, Dict, Any
from summarize import search_and_summarize

def compute_rouge(cand: str, ref: str) -> Dict[str, float]:
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)
    scores = scorer.score(ref, cand)
    return {k: v.fmeasure for k, v in scores.items()}

def compute_bertscore(cand: str, ref: str) -> Dict[str, float]:
    from bert_score import score
    P, R, F1 = score([cand], [ref], lang="en", verbose=False)
    return {"bertscore_f1": float(F1[0])}

def main(args):
    with open(args.queries, "r") as f:
        queries = [json.loads(l) for l in f]

    results = []
    for q in queries:
        out = search_and_summarize(q["query"], args.k, args.target_words, args.processed_dir)
        row = {"query": q["query"], "summary": out["summary"]}
        if args.refs:
            with open(args.refs, "r") as rf:
                refs = {j["query"]: j["reference"] for j in map(json.loads, rf)}
            ref = refs.get(q["query"], "")
            if "rouge" in args.metrics:
                row.update(compute_rouge(out["summary"], ref))
            if "bertscore" in args.metrics:
                row.update(compute_bertscore(out["summary"], ref))
        results.append(row)

    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)   # JSONL: {"query": "...."}
    ap.add_argument("--refs", default=None)       # JSONL: {"query": "...", "reference": "..."}
    ap.add_argument("--processed_dir", default="data/processed")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--target_words", type=int, default=150)
    ap.add_argument("--metrics", nargs="+", default=["rouge"])
    args = ap.parse_args()
    main(args)
