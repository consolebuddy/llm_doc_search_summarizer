# Document Search & Summarization using LLMs — Starter Kit

This is a **production-ready starter** for hybrid document search (BM25 + Embeddings) and **LLM-powered summarization** with evaluation & a minimal UI.

## Features
- **Data prep & chunking** with cleaning
- **Hybrid search**: BM25 (lexical) + Embeddings (semantic) via **Reciprocal Rank Fusion (RRF)**
- **Summarization**: token-aware map‑reduce with **OpenAI** (or local `transformers` pipeline)
- **Evaluation**: IR metrics (Recall@k, nDCG@k, MRR@k) + ROUGE/BERTScore for summaries
- **API**: FastAPI endpoints `/search`, `/summarize`, `/search_summarize`
- **UI**: Streamlit app with adjustable summary length & pagination

> Works out-of-the-box on the included tiny sample corpus. Point it at your own directory or JSONL to scale.

---

## 1) Setup

```bash
# 1. Create & activate a virtual environment (example with Python 3.10+)
python -m venv .venv && source .venv/bin/activate

# 2. Install deps
pip install -r requirements.txt
python -m nltk.downloader punkt
```

Set environment variables for LLMs:
```bash
# For OpenAI
export OPENAI_API_KEY="sk-..."
# Or use local transformers (no key needed) by setting:
export SUMMARIZER_BACKEND="transformers"
```

---

## 2) Prepare data & build indexes

Put your corpus as **`.txt` files** in `data/corpus/` or as **`jsonl`** (with `id`, `title`, `text` fields).  
For the sample, we already placed 3 docs under `data/sample_corpus`.

```bash
python src/ingest.py   --input_dir data/sample_corpus   --out_dir data/processed   --chunk_tokens 350   --chunk_overlap 50   --embed_model sentence-transformers/all-MiniLM-L6-v2
```

This produces:
- `data/processed/chunks.parquet`
- `data/processed/bm25_index.pkl`
- `data/processed/faiss.index` + `emb_meta.json`

---

## 3) Run search & summarization (CLI demo)

```bash
python src/search.py --query "air pollution health effects" --top_k 5
python src/summarize.py --query "air pollution health effects" --top_k 5 --target_words 120
```

---

## 4) API

```bash
uvicorn src.api:app --reload --port 8000
# Open http://127.0.0.1:8000/docs for Swagger
```

Endpoints:
- `POST /search` → hybrid results
- `POST /summarize` → summary from top‑k results
- `POST /search_summarize` → both in one call

---

## 5) UI (Streamlit)

```bash
streamlit run src/ui_app.py
```

Features:
- Search with auto-suggest (based on BM25 vocab)
- Inspect top‑k results & sources
- Adjust summary length
- Export summary as Markdown

---

## 6) Evaluation

**IR** (build a synthetic query set from your corpus or provide `queries.jsonl` mapping to doc ids):
```bash
python src/eval_ir.py --queries data/queries.jsonl --k 10
```

**Summaries** (provide reference summaries in `refs.jsonl` or skip for model-only eval):
```bash
python src/eval_summ.py --queries data/queries.jsonl --k 5   --refs data/refs.jsonl --metrics rouge bertscore
```

Outputs JSON with metrics (Recall@k, nDCG@k, MRR@k, ROUGE-1/2/L, BERTScore).

---

## 7) Config

Edit `config.yaml`:
- model names
- chunking params
- RRF weights
- max tokens / target words
- backends & toggles

---

## 8) Notes on Scaling
- Replace local BM25 with **Pyserini/Lucene** or **Elasticsearch/OpenSearch** for millions of docs.
- Move embeddings to a vector DB (**FAISS/Qdrant/Pinecone/Weaviate**).
- Use batched embedding + async I/O.
- Cache summaries per query + doc hash (avoid recompute).
- Introduce **streaming ingestion** (Kafka) and offline batch refresh.
- Add **guardrails**: deduping, rate limiting, PII scrubbing, toxicity check.
- For domain corpora, **finetune embeddings model** or use **E5/Contriever**-family encoders.

---

## 9) Repo Structure
```
llm-doc-search-summarizer/
├── config.yaml
├── requirements.txt
├── README.md
├── data/
│   ├── sample_corpus/
│   │   ├── air_quality.txt
│   │   ├── llm_eval.txt
│   │   └── climate_policy.txt
│   └── processed/              # created by ingest
├── src/
│   ├── api.py
│   ├── utils.py
│   ├── ingest.py
│   ├── search.py
│   ├── summarize.py
│   ├── eval_ir.py
│   ├── eval_summ.py
│   └── ui_app.py
└── scripts/ (optional)
```

---
