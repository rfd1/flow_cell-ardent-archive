"""Sphinx configuration for the flow-cell repository docs."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

project = "Flow Cell"
author = "Open High Fidelity"
copyright = "2026, Open High Fidelity"
release = "0.0.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.githubpages",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

autosummary_generate = False
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}
autodoc_mock_imports = [
    "basix",
    "dolfinx",
    "gmsh",
    "matplotlib",
    "mpi4py",
    "multiphenicsx",
    "osqp",
    "pandas",
    "petsc4py",
    "pyvista",
    "scipy",
    "sympy",
    "ufl",
]
napoleon_google_docstring = False
napoleon_numpy_docstring = True
add_module_names = False

html_theme = "furo"
html_title = "Flow Cell Docs"
html_static_path = ["_static"]
