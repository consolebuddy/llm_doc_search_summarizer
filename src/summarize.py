import os, argparse, json, math
from typing import List, Dict, Any
from utils import load_config
from search import hybrid_search

def chunk_for_prompt(text: str, max_sents: int) -> List[str]:
    import nltk
    sents = nltk.sent_tokenize(text)
    chunks = []
    for i in range(0, len(sents), max_sents):
        chunks.append(" ".join(sents[i:i+max_sents]))
    return chunks

def summarize_texts(texts: List[str], target_words: int, backend: str, cfg: Dict[str, Any]) -> str:
    if backend == "transformers" or os.environ.get("SUMMARIZER_BACKEND") == "transformers":
        from transformers import pipeline
        pipe = pipeline("summarization", model=cfg["transformers_model"])
        # map-reduce
        partials = []
        for t in texts:
            partials.append(pipe(t, max_length=min(512, target_words*2), min_length=max(20, target_words//3), do_sample=False)[0]["summary_text"])
        merged = " ".join(partials)
        final = pipe(merged, max_length=min(512, target_words*2), min_length=max(30, target_words//2), do_sample=False)[0]["summary_text"]
        return final
    else:
        # OpenAI backend
        from openai import OpenAI
        client = OpenAI()
        # map-reduce style prompts
        partials = []
        for t in texts:
            prompt = f"Summarize the following passage in ~{max(60, target_words//len(texts))} words, preserving key facts:\n\n{t}"
            resp = client.chat.completions.create(
                model=cfg["openai_model"],
                messages=[{"role":"system","content":"You are a precise summarizer."},
                          {"role":"user","content":prompt}],
                temperature=0.2
            )
            partials.append(resp.choices[0].message.content.strip())
        merged = " ".join(partials)
        prompt2 = f"Combine these partial summaries into a single coherent summary of ~{target_words} words. Avoid repetition, keep citations implicit, and retain key numbers/dates.\n\n{merged}"
        resp2 = client.chat.completions.create(
            model=cfg["openai_model"],
            messages=[{"role":"system","content":"You are a precise summarizer."},
                      {"role":"user","content":prompt2}],
            temperature=0.2
        )
        return resp2.choices[0].message.content.strip()

def search_and_summarize(query: str, top_k: int, target_words: int, processed_dir: str = "data/processed") -> Dict[str, Any]:
    cfg = load_config()
    search_out = hybrid_search(query, processed_dir, top_k)
    texts = [r["text"] for r in search_out["results"]]
    # Prepare for prompt (optional further chunking)
    merged = " ".join(texts)
    chunks = chunk_for_prompt(merged, cfg["max_chunk_sents"])
    backend = cfg.get("summarizer_backend", "openai")
    summary = summarize_texts(chunks, target_words or cfg["target_words"], backend, cfg)
    return {"query": query, "top_k": top_k, "summary": summary, "sources": search_out["results"]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--target_words", type=int, default=150)
    ap.add_argument("--processed_dir", default="data/processed")
    args = ap.parse_args()

    out = search_and_summarize(args.query, args.top_k, args.target_words, args.processed_dir)
    print(json.dumps(out, indent=2, ensure_ascii=False))
