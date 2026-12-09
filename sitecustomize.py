# --------------------------------------------------------------
#  sitecustomize.py
#  Added to the repository root
# --------------------------------------------------------------
"""
Bootstrap helper that makes the top‑level repository directory part of
Python’s import search path for **every** interpreter session that starts
inside this workspace.

The test suite (and many notebooks) import project modules as
`import src.xxx`.  When the current working directory is the repository
root, the interpreter only sees the root itself, *not* the `src/`
sub‑directory, which leads to:

    ModuleNotFoundError: No module named 'src'

Putting this tiny file in the root causes Python to import it automatically
(at interpreter start, before any user code runs).  The code below simply
adds the absolute path of the repository root to `sys.path` if it is not
already present.

Because it is executed in‑process, it works for:
* `pytest` runs
* ad‑hoc scripts executed from the command line
* any sub‑process that inherits the environment

No other part of the application is touched, and the file has **zero
runtime overhead**.
"""

import sys
import pathlib

# Resolve the directory that contains this file (the repo root)
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent

# Prepend it to the import path – the safest place for a user‑installed
# package that lives next to `src/`.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
