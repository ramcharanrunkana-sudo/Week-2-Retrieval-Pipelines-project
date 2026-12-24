import unittest
from rag.loader import load_documents
from rag.chunker import chunk_documents
from rag.retrievers import RetrievalEngine
from rag.evaluation import evaluate

class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = RetrievalEngine(chunk_documents(load_documents()))

    def test_all_strategies_return_list(self):
        for name in ["dense", "sparse", "hybrid", "mmr", "rerank", "multi_query"]:
            self.assertIsInstance(self.engine.retrieve("BM25 retrieval", name, 3), list)

    def test_top_k_limit(self):
        self.assertLessEqual(len(self.engine.retrieve("retrieval", "sparse", 2)), 2)

    def test_metrics(self):
        hits = {"q": [{"id": "doc-a"}, {"id": "doc-b"}]}
        metrics = evaluate(hits, {"q": {"doc-b"}})
        self.assertEqual(metrics["HitRate@K"], 1.0)
        self.assertEqual(metrics["MRR@K"], 0.5)

if __name__ == "__main__":
    unittest.main()
