import streamlit as st
from rag.loader import load_documents
from rag.chunker import chunk_documents
from rag.retrievers import RetrievalEngine

st.set_page_config(page_title="Retrieval Pipeline Lab", page_icon="🔎")
st.title("🔎 Data Retrieval Pipeline Lab")
st.caption("Compare six local retrieval strategies on your own text and Markdown files.")
docs = load_documents()
if not docs:
    st.warning("Add .txt or .md files to data/documents/ and refresh.")
    st.stop()
engine = RetrievalEngine(chunk_documents(docs))
query = st.text_input("Enter your question", "What is hybrid retrieval?")
strategy = st.selectbox("Retrieval strategy",
    ["hybrid", "dense", "sparse", "mmr", "rerank", "multi_query", "Compare all"])
top_k = st.slider("Top K results", 1, 10, 5)
if st.button("Retrieve"):
    outputs = engine.compare(query, top_k) if strategy == "Compare all" else {
        strategy: engine.retrieve(query, strategy, top_k)}
    for name, hits in outputs.items():
        st.subheader(name.replace("_", " ").title())
        if not hits:
            st.info("No matching chunks found.")
        for rank, hit in enumerate(hits, 1):
            st.markdown(f"**{rank}. {hit['id']}** · score `{hit['score']:.4f}`")
            st.write(hit["text"])
            st.divider()
