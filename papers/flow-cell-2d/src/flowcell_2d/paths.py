"""Centralized paths for the self-contained 2D/memo paper project."""

from __future__ import annotations

from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
SRC_DIR = PACKAGE_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

RESEARCH_DIR = PROJECT_ROOT
DATA_DIR = PROJECT_ROOT / "data"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
PAPERS_DIR = PROJECT_ROOT
PAPER_FIGURES_DIR = PROJECT_ROOT / "figures"
PAPER_ASSETS_DIR = PROJECT_ROOT / "assets"
PAPER_MANUSCRIPTS_DIR = PROJECT_ROOT / "latex"
PAPER_SLIDES_DIR = PROJECT_ROOT / "slides"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MESH_ARTIFACTS_DIR = ARTIFACTS_DIR / "meshes"
SIMULATION_ARTIFACTS_DIR = ARTIFACTS_DIR / "simulations"
FIGURE_ARTIFACTS_DIR = ARTIFACTS_DIR / "figures"
PAPER_ARTIFACTS_DIR = ARTIFACTS_DIR / "papers"


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def ensure_artifacts() -> None:
    for path in (
        ARTIFACTS_DIR,
        MESH_ARTIFACTS_DIR,
        SIMULATION_ARTIFACTS_DIR,
        FIGURE_ARTIFACTS_DIR,
        PAPER_ARTIFACTS_DIR,
    ):
        ensure_dir(path)
