"""Tests for cross-event validation and cloud/Docker deployment configurations."""

from __future__ import annotations

from pathlib import Path
import yaml

from src.models.run_cross_event_validation import run_cross_event_validation


def test_cross_event_validation_runs_and_discloses():
    """Verify cross-event validation executes reproducibly and reports disk similarity honestly."""
    res = run_cross_event_validation(save_json=False)
    assert res["random_seed"] == 42
    assert "cyclone_fani_20190504" in res["events"]
    assert "monsoon_peak_20200828" in res["events"]
    assert res["scenes_identical_on_disk"] is True
    assert "scientific_disclosure" in res
    assert res["events"]["monsoon_peak_20200828"]["change_detection_delta_vv"]["iou"] > 0.9


def test_deployment_configs_valid():
    """Verify Dockerfile, docker-compose.yml, packages.txt, .streamlit/config.toml, and render.yaml."""
    root = Path(__file__).resolve().parent.parent
    assert (root / "Dockerfile").exists()
    assert (root / "packages.txt").exists()
    assert (root / ".streamlit" / "config.toml").exists()
    assert (root / ".env.example").exists()

    compose = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "streamlit-ui" in compose["services"]
    assert "fastapi-backend" in compose["services"]

    render = yaml.safe_load((root / "render.yaml").read_text(encoding="utf-8"))
    assert render["services"][0]["name"] == "aquaguard-ai-ui"


def test_cloud_deployment_rag_and_gitignore_safety(monkeypatch):
    """Verify lightweight cloud embeddings, offline chunker, and gitignore secret exclusions."""
    from src.rag.embedding_manager import embed_texts, _use_lightweight_embeddings
    from src.rag.semantic_chunker import _split_sentences

    monkeypatch.setenv("AQUAGUARD_OFFLINE_EMBEDDINGS", "1")
    assert _use_lightweight_embeddings() is True
    vecs = embed_texts(["Cyclone Fani SAR test"])
    assert len(vecs) == 1 and len(vecs[0]) == 384

    sents = _split_sentences("Heavy rain expected. Evacuation shelters open.")
    assert len(sents) >= 2

    root = Path(__file__).resolve().parent.parent
    gi = (root / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".venv/", ".env", ".streamlit/secrets.toml", "*.pth", "*.joblib", "backup_before_phase9_fixes/"):
        assert pattern in gi
