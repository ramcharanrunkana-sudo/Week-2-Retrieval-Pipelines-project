def chunk_documents(documents, chunk_size=700, overlap=100):
    """Split documents into overlapping character windows."""
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    chunks = []
    step = chunk_size - overlap
    for doc in documents:
        text = doc["text"]
        for start in range(0, len(text), step):
            part = text[start:start + chunk_size].strip()
            if part:
                chunks.append({
                    "id": doc["id"],
                    "chunk_id": f'{doc["id"]}:{start}',
                    "text": part
                })
    return chunks
