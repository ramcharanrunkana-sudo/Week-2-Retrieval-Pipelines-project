# Week 2 – Create Data Retrieval Pipelines

A small, offline-first Retrieval-Augmented Generation (RAG) retrieval lab.
It demonstrates six retrieval strategies over a folder of `.txt` and `.md`
documents. It is designed as a learning project: run it, inspect the code,
change the sample documents, and explain the trade-offs in your own words.

## Features
- Document loading and simple chunking
- Dense retrieval (TF-IDF cosine similarity)
- Sparse retrieval (BM25-style lexical scoring)
- Hybrid retrieval (combines dense and sparse scores)
- MMR-style retrieval (relevance plus diversity)
- Reranking (retrieve candidates, then apply a second scoring pass)
- Multi-query retrieval (query expansion and rank fusion)
- Streamlit interface and command-line demo
- Small evaluation set with Hit Rate, Recall, MRR and NDCG

> This implementation is intentionally lightweight and runs locally. TF-IDF
> is used as a reproducible dense-vector baseline; it is not a neural embedding
> model. The reranker and query expansion are local heuristic demonstrations,
> not hosted cross-encoder or LLM services.

## Requirements
- Python 3.10+
- Internet is not needed after packages are installed.
- Optional: Streamlit for the web UI.

## Setup (Windows / VS Code)
```powershell
cd Task_2_Week2_Retrieval_Pipelines
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run the demo
```powershell
python main.py --query "What is hybrid retrieval?"
```

Compare all strategies:
```powershell
python main.py --query "How does BM25 rank documents?" --compare
```

Launch the UI:
```powershell
streamlit run app.py
```

## Add your own documents
Put `.txt` or `.md` files inside `data/documents/`. Restart the command or
refresh the Streamlit app. The included sample file is only demonstration data.

## Project structure
```text
Task_2_Week2_Retrieval_Pipelines/
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── rag/
│   ├── __init__.py
│   ├── loader.py
│   ├── chunker.py
│   ├── retrievers.py
│   └── evaluation.py
├── data/documents/
│   └── rag_basics.md
└── tests/
    └── test_retrieval.py
```

## Retrieval strategies
1. **Dense:** cosine similarity over TF-IDF vectors (semantic-style baseline).
2. **Sparse:** term-frequency / inverse-document-frequency lexical scoring.
3. **Hybrid:** normalized combination of dense and sparse scores.
4. **MMR:** greedily balances query relevance and diversity between results.
5. **Rerank:** retrieves a larger candidate set and re-scores candidates using
   query-term coverage and phrase overlap.
6. **Multi-query:** creates simple query variants and merges rankings using
   reciprocal-rank fusion.

## Evaluation
The demo computes:
- **HitRate@K:** fraction of test questions with at least one relevant result.
- **Recall@K:** fraction of relevant document IDs retrieved, averaged over queries.
- **MRR@K:** reciprocal rank of the first relevant result, averaged over queries.
- **NDCG@K:** ranking quality with graded relevance (binary in this demo).

## Before submitting
- Run the commands and tests on your own computer.
- Add a few documents from your course/domain and test your own questions.
- Take screenshots of the working UI and terminal output if your internship
  portal requests evidence.
- Read the code and be prepared to explain each strategy. Follow your
  internship/provider rules for disclosure of AI-assisted work.
