"""Environment and dependency verification test suite for AquaGuard AI."""

import sys
import pytest


def test_python_version():
    """Verify that Python runtime is 3.11.x."""
    assert sys.version_info.major == 3
    assert sys.version_info.minor == 11, f"Expected Python 3.11, got {sys.version}"


def test_core_scientific_stack():
    """Verify core numerical and data manipulation libraries."""
    import numpy as np
    import pandas as pd
    import scipy
    import yaml
    import pydantic

    assert np.__version__ is not None
    assert pd.__version__ is not None
    assert scipy.__version__ is not None
    assert yaml.__version__ is not None
    assert pydantic.__version__ is not None


def test_geospatial_stack():
    """Verify geospatial and remote sensing libraries."""
    import shapely
    import pyproj
    import rasterio
    import geopandas as gpd
    import xarray

    assert shapely.__version__ is not None
    assert pyproj.__version__ is not None
    assert rasterio.__version__ is not None
    assert gpd.__version__ is not None
    assert xarray.__version__ is not None


def test_ml_dl_stack():
    """Verify machine learning and deep learning frameworks."""
    import sklearn
    import xgboost
    import lightgbm
    import torch
    import torchvision

    assert sklearn.__version__ is not None
    assert xgboost.__version__ is not None
    assert lightgbm.__version__ is not None
    assert torch.__version__ is not None
    assert torchvision.__version__ is not None


def test_explainability_stack():
    """Verify SHAP explainability library."""
    import shap

    assert shap.__version__ is not None


def test_rag_and_agentic_stack():
    """Verify RAG, Vector DB, Knowledge Graph and LangGraph orchestration."""
    import networkx as nx
    import chromadb
    import sentence_transformers
    import langgraph

    from importlib.metadata import version
    assert nx.__version__ is not None
    assert chromadb.__version__ is not None
    assert sentence_transformers.__version__ is not None
    assert version("langgraph") is not None
    from langgraph.graph import StateGraph
    assert StateGraph is not None


def test_api_and_ui_stack():
    """Verify Streamlit, Folium and FastAPI libraries."""
    import streamlit
    import folium
    import plotly
    import fastapi
    import uvicorn
    import reportlab

    assert streamlit.__version__ is not None
    assert folium.__version__ is not None
    assert plotly.__version__ is not None
    assert fastapi.__version__ is not None
    assert uvicorn.__version__ is not None
    assert reportlab.__version__ is not None
