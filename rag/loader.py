from pathlib import Path

def load_documents(folder="data/documents"):
    """Load .txt and .md files; each item has a stable filename ID."""
    docs = []
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() in {".txt", ".md"} and path.is_file():
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                docs.append({"id": path.name, "text": text})
    return docs
