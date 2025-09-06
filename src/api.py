from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
from search import hybrid_search
from summarize import search_and_summarize

app = FastAPI(title="LLM Doc Search & Summarization API")

class SearchReq(BaseModel):
    query: str
    top_k: int = 5
    processed_dir: str = "data/processed"

class SummReq(BaseModel):
    query: str
    top_k: int = 5
    target_words: int = 150
    processed_dir: str = "data/processed"

@app.post("/search")
def search(req: SearchReq):
    return hybrid_search(req.query, req.processed_dir, req.top_k)

@app.post("/summarize")
def summarize(req: SummReq):
    return search_and_summarize(req.query, req.top_k, req.target_words, req.processed_dir)

@app.post("/search_summarize")
def search_summarize(req: SummReq):
    return search_and_summarize(req.query, req.top_k, req.target_words, req.processed_dir)
