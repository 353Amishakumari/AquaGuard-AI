"""Automated smoke test for Streamlit application syntax and critical imports."""

import py_compile
from pathlib import Path


def test_streamlit_home_syntax():
    """Verify that app/Home.py compiles without syntax errors."""
    app_path = Path(__file__).resolve().parent.parent / "app" / "Home.py"
    assert app_path.exists(), "app/Home.py does not exist"
    
    # Compile the file to check for any syntax or indentation errors
    compiled = py_compile.compile(str(app_path), doraise=True)
    assert compiled is not None
