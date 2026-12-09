import shutil
from pathlib import Path

from src.rag.rag_pipeline import build_index, answer_query
from src.rag.rag_evaluator import evaluate_query


def _reset_artifacts():
    db_path = Path("artifacts/rag/chroma_db")
    if db_path.exists():
        shutil.rmtree(db_path)


def test_build_and_query(tmp_path):
    _reset_artifacts()
    docs_dir = Path("data/documents")
    docs_dir.mkdir(parents=True, exist_ok=True)
    # simple synthetic docs
    (docs_dir / "ndma_guideline.txt").write_text(
        "National Disaster Management Authority\nGuidelines for flood risk assessment.\nPublished 2021-06-15.\nThe policy emphasizes early warning systems.",
        encoding="utf-8",
    )
    (docs_dir / "imd_report.txt").write_text(
        "India Meteorological Department\nSeasonal monsoon outlook.\n2022-05-01.\nHeavy rainfall expected in eastern coastal regions.",
        encoding="utf-8",
    )
    # build index
    build_index(corpus_dir=docs_dir)

    # query should retrieve both docs and produce citations
    answer = answer_query(
        query="What does the NDMA say about early warning systems?",
        top_k=5,
        use_reranker=False,
    )
    assert "early warning systems" in answer.lower()
    assert "[1]" in answer and "[2]" in answer

    # evaluate retrieval (synthetic relevance set)
    from src.rag.hybrid_retriever import HybridRetriever
    from src.rag.vector_store import init_collection

    coll = init_collection()
    retriever = HybridRetriever(coll)
    retrieved = retriever.retrieve(query="Seasonal monsoon outlook", top_k=5, alpha=0.5)
    relevant = {"imd_report.txt#c0"}
    metrics = evaluate_query(retrieved, relevant)
    assert metrics["R@5"] > 0.0
