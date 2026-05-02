#!/usr/bin/env python3
"""Visualize the memo backend 2D mesh with PyVista."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_2d.memo_mesh_visualization import (
    build_memo_triangle_mesh,
    plot_memo_triangle_mesh,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build the memo backend's 2D triangle mesh and open it in a PyVista "
            "window. For interactive use on a remote machine, run the script from "
            "an X11-forwarded shell."
        )
    )
    parser.add_argument(
        "--N",
        type=int,
        default=4,
        help="Shared 1D Y-mesh parameter: N active-layer intervals before uniform refinement.",
    )
    parser.add_argument("--varphi", type=float, default=0.10, help="Active-region height fraction.")
    parser.add_argument(
        "--num-refinements",
        type=int,
        default=0,
        help="Number of uniform gmsh refinements after the base mesh is created.",
    )
    parser.add_argument(
        "--structured",
        action="store_true",
        help="Use the structured triangle generator instead of the memo default unstructured mesh.",
    )
    parser.add_argument(
        "--mesh-output-dir",
        type=Path,
        default=None,
        help="Optional directory for the generated .msh file.",
    )
    parser.add_argument(
        "--show-vertices",
        action="store_true",
        help="Overlay mesh vertices as black points.",
    )
    parser.add_argument(
        "--line-width",
        type=float,
        default=6.0,
        help="Boundary and interface overlay line width.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=(1400, 900),
        help="PyVista window size in pixels.",
    )
    parser.add_argument(
        "--off-screen",
        action="store_true",
        help="Render without an interactive display. Requires --screenshot.",
    )
    parser.add_argument(
        "--screenshot",
        type=Path,
        default=None,
        help="Optional screenshot output path. With --off-screen this becomes required.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.off_screen and args.screenshot is None:
        parser.error("--off-screen requires --screenshot")

    mesh = build_memo_triangle_mesh(
        N=args.N,
        varphi=args.varphi,
        num_refinements=args.num_refinements,
        structured=args.structured,
        mesh_output_dir=args.mesh_output_dir,
    )

    print(
        "Built memo mesh:",
        f"structured={mesh.structured}",
        f"cells={mesh.cells.shape[0]}",
        f"edges={mesh.edges.shape[0]}",
        f"h={mesh.h:.6g}",
    )

    screenshot = plot_memo_triangle_mesh(
        mesh,
        window_size=tuple(args.window_size),
        show_vertices=args.show_vertices,
        line_width=args.line_width,
        off_screen=args.off_screen,
        screenshot=args.screenshot,
    )
    if screenshot is not None:
        print(f"Saved screenshot to {screenshot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
