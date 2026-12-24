import re
from collections import Counter, defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")

def tokens(text):
    return TOKEN_RE.findall(text.lower())

class RetrievalEngine:
    """Six transparent retrieval strategies over a shared chunk collection."""
    def __init__(self, chunks):
        if not chunks:
            raise ValueError("No chunks found. Add .txt or .md files to data/documents.")
        self.chunks = chunks
        self.texts = [c["text"] for c in chunks]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def _dense(self, query):
        q = self.vectorizer.transform([query])
        return cosine_similarity(q, self.matrix).ravel()

    def _sparse(self, query):
        qterms = tokens(query)
        docs = [tokens(t) for t in self.texts]
        n = len(docs)
        df = {term: sum(term in set(doc) for doc in docs) for term in set(qterms)}
        scores = []
        avg_len = sum(map(len, docs)) / max(n, 1)
        for terms in docs:
            counts = Counter(terms)
            score = 0.0
            for term in qterms:
                freq = counts[term]
                if not freq:
                    continue
                idf = np.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                denom = freq + 1.5 * (1 - 0.75 + 0.75 * len(terms) / max(avg_len, 1))
                score += idf * (freq * 2.5) / denom
            scores.append(score)
        return np.asarray(scores, dtype=float)

    @staticmethod
    def _normalize(scores):
        scores = np.asarray(scores, dtype=float)
        span = scores.max() - scores.min() if len(scores) else 0
        return (scores - scores.min()) / span if span else np.zeros_like(scores)

    def _rank(self, scores, k):
        order = np.argsort(scores)[::-1][:k]
        return [self._hit(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def _hit(self, i, score):
        c = self.chunks[i]
        return {"id": c["id"], "chunk_id": c["chunk_id"], "text": c["text"], "score": score}

    def retrieve(self, query, strategy="hybrid", top_k=5):
        k = max(1, min(int(top_k), 20))
        dense, sparse = self._dense(query), self._sparse(query)

        if strategy == "dense":
            return self._rank(dense, k)
        if strategy == "sparse":
            return self._rank(sparse, k)
        if strategy == "hybrid":
            scores = .5 * self._normalize(dense) + .5 * self._normalize(sparse)
            return self._rank(scores, k)
        if strategy == "mmr":
            relevance = self._normalize(.5 * self._normalize(dense) + .5 * self._normalize(sparse))
            selected, remaining = [], set(range(len(self.chunks)))
            diversity = cosine_similarity(self.matrix)
            while remaining and len(selected) < k:
                best_i, best_score = None, -1e9
                for i in remaining:
                    redundancy = max((diversity[i, j] for j in selected), default=0)
                    value = .7 * relevance[i] - .3 * redundancy
                    if value > best_score:
                        best_i, best_score = i, value
                selected.append(best_i)
                remaining.remove(best_i)
            return [self._hit(i, float(relevance[i])) for i in selected if relevance[i] > 0]
        if strategy == "rerank":
            candidates = np.argsort(.5*self._normalize(dense)+.5*self._normalize(sparse))[::-1][:max(k*3,k)]
            q = set(tokens(query))
            rescored = []
            for i in candidates:
                words = tokens(self.texts[i])
                coverage = len(q.intersection(words)) / max(len(q), 1)
                phrase = 1.0 if query.lower() in self.texts[i].lower() else 0.0
                score = .65 * coverage + .25 * self._normalize(sparse)[i] + .10 * phrase
                rescored.append((int(i), float(score)))
            rescored.sort(key=lambda x: x[1], reverse=True)
            return [self._hit(i, s) for i, s in rescored[:k] if s > 0]
        if strategy == "multi_query":
            variants = [query, query + " retrieval", query + " method technique"]
            fused = defaultdict(float)
            for variant in variants:
                d = self._normalize(self._dense(variant))
                s = self._normalize(self._sparse(variant))
                order = np.argsort(.5*d + .5*s)[::-1]
                for rank, i in enumerate(order[:k*3], start=1):
                    fused[int(i)] += 1 / (60 + rank)
            ordered = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]
            return [self._hit(i, score) for i, score in ordered]
        raise ValueError(f"Unknown strategy: {strategy}")

    def compare(self, query, top_k=5):
        names = ["dense", "sparse", "hybrid", "mmr", "rerank", "multi_query"]
        return {name: self.retrieve(query, name, top_k) for name in names}
