import argparse
from rag.loader import load_documents
from rag.chunker import chunk_documents
from rag.retrievers import RetrievalEngine

def main():
    parser = argparse.ArgumentParser(description="Week 2 retrieval pipeline demo")
    parser.add_argument("--query", default="What is hybrid retrieval?")
    parser.add_argument("--strategy", default="hybrid",
                        choices=["dense","sparse","hybrid","mmr","rerank","multi_query"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    engine = RetrievalEngine(chunk_documents(load_documents()))
    results = engine.compare(args.query, args.top_k) if args.compare else {
        args.strategy: engine.retrieve(args.query, args.strategy, args.top_k)}
    for strategy, hits in results.items():
        print(f"\\n=== {strategy.upper()} ===")
        for rank, hit in enumerate(hits, 1):
            print(f"{rank}. [{hit['id']}] score={hit['score']:.4f}")
            print(hit["text"][:350].replace("\\n", " ") + "...")
if __name__ == "__main__":
    main()
