'''Document processor that enriches raw loader output with clean metadata.
''' 

from typing import List, Dict, Any

def process_documents(raw_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Take output from ``document_loader.load_documents`` and ensure all metadata fields exist.
    Missing fields are filled with sensible defaults.
    """
    processed = []
    for doc in raw_docs:
        meta = doc.get("metadata", {})
        # Ensure required keys
        meta.setdefault("source_path", "")
        meta.setdefault("title", "Untitled")
        meta.setdefault("organization", "Unknown")
        meta.setdefault("publication_date", "")
        meta.setdefault("retrieval_date", "")
        meta.setdefault("url", None)
        meta.setdefault("version", "1.0")
        processed.append({"text": doc.get("text", ""), "metadata": meta})
    return processed
