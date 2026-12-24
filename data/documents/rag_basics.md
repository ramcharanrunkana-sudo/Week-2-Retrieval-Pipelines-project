# Retrieval Augmented Generation

Retrieval augmented generation, often called RAG, combines information retrieval
with text generation. A system first searches a collection of documents for
relevant passages. A language model can then use those passages as context.

# Dense Retrieval

Dense retrieval represents text as numerical vectors. A query and a passage
with similar vector representations can be considered related, even when they
do not use exactly the same words. Cosine similarity is a common comparison.

# Sparse Retrieval and BM25

Sparse retrieval scores documents using matching terms. BM25 is a popular
ranking function that considers term frequency, inverse document frequency,
and document length. It is useful when exact words, names, or identifiers matter.

# Hybrid Retrieval

Hybrid retrieval combines dense and sparse results. Dense search can find
conceptually related passages, while sparse search can find exact keyword matches.
A fusion method combines the two ranked lists or their normalized scores.

# Maximal Marginal Relevance

Maximal Marginal Relevance, or MMR, selects results by balancing relevance to
the query with diversity among already selected results. This can reduce
redundant passages in the final context.

# Reranking

A reranking pipeline first retrieves a candidate set. A second scoring stage
then reorders those candidates using a more detailed relevance signal. A
cross-encoder is one common reranking model.

# Multi Query Retrieval

Multi-query retrieval rewrites one question into several related queries.
It retrieves results for each version and merges the rankings. This can improve
coverage when a question can be expressed in different ways.

# Retrieval Evaluation

Hit Rate at K checks whether at least one relevant result appears in the first K.
Recall at K measures how many relevant items were retrieved. Mean Reciprocal
Rank rewards placing the first relevant result near the top. NDCG evaluates
ranking quality while giving higher weight to relevant results near the top.
