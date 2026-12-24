import math

def evaluate(results_by_query, relevant_by_query, k=5):
    """Evaluate {query: [hit,...]} against {query: set(document_ids)}."""
    hit_rates, recalls, reciprocal_ranks, ndcgs = [], [], [], []
    for query, relevant in relevant_by_query.items():
        hits = results_by_query.get(query, [])[:k]
        ranked_ids = [h["id"] for h in hits]
        found = [doc_id for doc_id in ranked_ids if doc_id in relevant]
        hit_rates.append(1.0 if found else 0.0)
        recalls.append(len(set(found)) / max(len(relevant), 1))
        rr = next((1.0 / rank for rank, doc_id in enumerate(ranked_ids, 1)
                   if doc_id in relevant), 0.0)
        reciprocal_ranks.append(rr)
        dcg = sum(1 / math.log2(rank + 1) for rank, doc_id in enumerate(ranked_ids, 1)
                  if doc_id in relevant)
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
        ndcgs.append(dcg / ideal if ideal else 0.0)
    mean = lambda xs: sum(xs) / max(len(xs), 1)
    return {"HitRate@K": mean(hit_rates), "Recall@K": mean(recalls),
            "MRR@K": mean(reciprocal_ranks), "NDCG@K": mean(ndcgs)}
