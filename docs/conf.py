"""Configuration file for the Sphinx documentation builder."""

from __future__ import annotations

import sys
from pathlib import Path


DOCS_SOURCE = Path(__file__).resolve().parent
PROJECT_ROOT = DOCS_SOURCE.parents[0]
SRC_ROOTS = (
    PROJECT_ROOT / "papers" / "flow-cell-1d" / "src",
    PROJECT_ROOT / "papers" / "flow-cell-2d" / "src",
)

for path in (PROJECT_ROOT, *SRC_ROOTS):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

project = "Flow Cell"
author = "Open High Fidelity"
copyright = "2026, Open High Fidelity"
release = "0.0.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinx.ext.viewcode",
    "sphinx.ext.autosummary",
    "sphinx.ext.githubpages",
]
autosummary_generate = True
autodoc_member_order = "bysource"
autoclass_content = "class"
autodoc_typehints = "none"
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}
napoleon_google_docstring = False
napoleon_numpy_docstring = True
add_module_names = False

templates_path = ["_templates"]
exclude_patterns = []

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

nitpick_ignore_regex = [
    (r"py:class", r"optional"),
    (r"py:class", r"np\.ndarray"),
    (r"py:class", r"numpy\..*"),
    (r"py:class", r"_type_"),
    (r"py:class", r"Function"),
    (r"py:class", r"dolfinx\..*"),
]

html_theme = "alabaster"
html_title = "Flow Cell Docs"
html_static_path = ["_static"] if (DOCS_SOURCE / "_static").is_dir() else []


def setup(app):
    custom_css = DOCS_SOURCE / "_static" / "custom.css"
    if custom_css.is_file():
        app.add_css_file("custom.css")
