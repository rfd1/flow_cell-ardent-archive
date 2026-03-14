"""Centralized repository paths and helpers for generated artifacts."""

from __future__ import annotations

from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
SRC_DIR = PACKAGE_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

RESEARCH_DIR = PROJECT_ROOT / "research"
DATA_DIR = RESEARCH_DIR / "data"
EXPERIMENTS_DIR = RESEARCH_DIR / "experiments"
PAPERS_DIR = RESEARCH_DIR / "papers"
PAPER_FIGURES_DIR = PAPERS_DIR / "figures"
PAPER_ASSETS_DIR = PAPERS_DIR / "assets"
PAPER_MANUSCRIPTS_DIR = PAPERS_DIR / "manuscripts"
PAPER_SLIDES_DIR = PAPERS_DIR / "slides"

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
