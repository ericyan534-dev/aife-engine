"""Draw docs/pipeline.svg, the stage map shown in the README: python scripts/pipeline_figure.py docs/pipeline.svg"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

STAGES = [  # (column, row, title, paper section, command)
    (0, 2, "WDC N-Quads", "§3", "aife corpus"),
    (1, 2, "Entity resolution", "§4.1.1, App. B", "aife canonicalize"),
    (2, 2, "Longest posting\nper firm-year", "§4.1.2", "aife extract"),
    (3, 2, "Teacher labels", "§4.2, Box 4.2.2, App. C", "aife teacher"),
    (3, 1, "Gold standard\nand isotonic map", "§4.4, App. D-E", "aife gold-* / calibrate"),
    (2, 1, "ModernBERT student", "§4.3, App. G", "aife student-train"),
    (1, 1, "Score corpus,\n[CLS] embeddings", "§4.3.3, §4.5", "aife student-score"),
    (0, 1, "Evaluation", "§4.6, Tables 1-4", "aife evaluate"),
    (1, 0, "Firm-year panel", "§4.5, §4.7, §5.1", "aife panel"),
    (2, 0, "TWFE, event study,\nCS, shift-share IV", "§5, Tables 8-12", "aife estimate"),
    (3, 0, "SLIs, TFT, conformal\nearly warning", "§6, Tables 13-16", "aife forecast"),
]
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (6, 8), (8, 9), (9, 10)]


def main(path: str) -> None:
    fig, ax = plt.subplots(figsize=(13, 6.2))
    w, h = 2.6, 1.25
    centres = {}
    for i, (col, row, title, section, command) in enumerate(STAGES):
        x, y = col * 3.3, row * 2.0
        centres[i] = (x, y)
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                fc="#F4F1EA",
                ec="#1F6F6B",
                lw=1.6,
            )
        )
        ax.text(x, y + 0.24, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#17181A")
        ax.text(x, y - 0.27, section, ha="center", va="center", fontsize=8.5, color="#555555")
        ax.text(x, y - 0.5, command, ha="center", va="center", fontsize=8.5, family="monospace", color="#1F6F6B")
    for a, b in EDGES:
        (x0, y0), (x1, y1) = centres[a], centres[b]
        start = (x0 + w / 2 * (x1 > x0) - w / 2 * (x1 < x0), y0 - h / 2 * (y1 < y0) * (x1 == x0))
        end = (x1 - w / 2 * (x1 > x0) + w / 2 * (x1 < x0), y1 + h / 2 * (y1 < y0) * (x1 == x0))
        ax.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=12, color="#17181A", lw=1.1, connectionstyle="arc3,rad=0.0"
            )
        )
    ax.set(xlim=(-1.6, 11.6), ylim=(-0.9, 4.9))
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1])
