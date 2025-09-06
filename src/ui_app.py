import os, json, streamlit as st
from search import hybrid_search
from summarize import search_and_summarize

st.set_page_config(page_title="LLM Doc Search & Summarizer", layout="wide")
st.title("🔎📄 LLM Document Search & Summarization")

query = st.text_input("Enter your query", "air pollution health effects")
top_k = st.slider("Top-K results", 1, 20, 5)
target_words = st.slider("Target summary length (words)", 50, 400, 150, step=25)
processed_dir = st.text_input("Processed data dir", "data/processed")

col1, col2 = st.columns(2)

with col1:
    if st.button("Search"):
        out = hybrid_search(query, processed_dir, top_k)
        st.subheader("Results")
        for i, r in enumerate(out["results"], 1):
            with st.expander(f"{i}. {r['title']} — {r['doc_id']}"):
                st.write(r["text"])
        st.session_state["last_results"] = out

with col2:
    if st.button("Search + Summarize"):
        out = search_and_summarize(query, top_k, target_words, processed_dir)
        st.subheader("Summary")
        st.write(out["summary"])
        st.subheader("Sources")
        for i, r in enumerate(out["sources"], 1):
            with st.expander(f"{i}. {r['title']} — {r['doc_id']}"):
                st.write(r["text"])
        st.download_button("Download summary.md", data=out["summary"], file_name="summary.md")
