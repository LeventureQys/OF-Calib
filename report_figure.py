"""从批量实验 CSV 生成可复现的结果图。"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np


MODES = {
    "near": "Small combined error",
    "lens": "Lens only",
    "tilt": "Tilt only",
    "position": "Position only",
    "combined": "Combined error",
    "stress": "Stress test",
}
STAGES = ("raw", "corrected")
STAGE_COLORS = ("#b95035", "#087f8c")
PAIR_COLOR = "#8b99a5"
INK = "#24313d"


def read_pairs(csv_path):
    cases = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row["camera_mode"] not in MODES or row["stage"] not in STAGES:
                continue
            key = tuple(row[name] for name in ("camera_mode", "shape", "depth", "x", "y"))
            stages = cases.setdefault(key, {})
            if row["stage"] in stages:
                raise ValueError(f"Duplicate case and stage in CSV: {key}, {row['stage']}")
            stages[row["stage"]] = row

    if not cases:
        raise ValueError("CSV contains no raw/corrected sweep cases.")
    groups = {mode: [] for mode in MODES}
    for key, stages in cases.items():
        if len(stages) != len(STAGES):
            raise ValueError(f"Case has no matching raw/corrected pair: {key}")
        groups[key[0]].append((stages["raw"], stages["corrected"]))
    return {mode: pairs for mode, pairs in groups.items() if pairs}


def metric(row, field):
    value = row[field]
    return float(value) if value not in ("", "None") else np.nan


def configure_modes(ax, groups):
    ax.set_yticks(range(len(groups)), [MODES[mode] for mode in groups])
    ax.set_ylim(len(groups) - 0.5, -0.5)
    ax.grid(axis="x", color="#dce4e9", linewidth=0.8)


def paired_distribution(ax, groups, field):
    for index, pairs in enumerate(groups.values()):
        values = np.array([[metric(row, field) for row in pair] for pair in pairs])
        positions = (index - 0.16, index + 0.16)
        for raw, corrected in values[np.isfinite(values).all(axis=1)]:
            ax.plot([raw, corrected], positions, color=PAIR_COLOR, alpha=0.30, linewidth=0.7)

        for position, color, stage_values in zip(positions, STAGE_COLORS, values.T):
            valid = stage_values[np.isfinite(stage_values)]
            if not valid.size:
                continue
            ax.boxplot(
                valid, positions=[position], orientation="horizontal", widths=0.23,
                manage_ticks=False, patch_artist=True, showfliers=False,
                boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.22},
                whiskerprops={"color": color, "linewidth": 1},
                capprops={"color": color, "linewidth": 1},
                medianprops={"color": color, "linewidth": 2},
            )
            ax.scatter(valid, np.full(valid.shape, position), s=13, color=color, alpha=0.55, zorder=3)

    configure_modes(ax, groups)


def geometry_scatter(ax, groups):
    corrected = [pair[1] for pairs in groups.values() for pair in pairs]
    for shape, color, marker, label in (
        ("sphere", "#087f8c", "o", "Spherical tip"),
        ("flat", "#77569b", "^", "Flat tip"),
    ):
        values = np.array([
            (metric(row, "geometry_epe_px"), metric(row, "cosine"))
            for row in corrected if row["shape"] == shape
        ]).reshape(-1, 2)
        values = values[np.isfinite(values).all(axis=1)]
        if values.size:
            ax.scatter(
                values[:, 0], values[:, 1], color=color, marker=marker, s=33,
                edgecolors="white", linewidths=0.45, alpha=0.72, label=label, zorder=3,
            )

    if ax.collections:
        ax.legend(loc="lower left", frameon=False)
    ax.grid(color="#dce4e9", linewidth=0.8)
    ax.set_xlabel("Mean geometric residual (px)")
    ax.set_ylabel("Corrected global cosine")


def plot_coverage(ax, groups):
    for index, pairs in enumerate(groups.values()):
        values = np.array([metric(corrected, "coverage") * 100 for _, corrected in pairs])
        values = values[np.isfinite(values)]
        if not values.size:
            continue
        ax.hlines(index, values.min(), values.max(), linewidth=2, color=PAIR_COLOR, zorder=2)
        ax.scatter(values, np.full(values.shape, index), s=24, color="#396482", alpha=0.45, zorder=3)
        ax.scatter(np.median(values), index, s=42, color="#396482", marker="|", zorder=4)

    configure_modes(ax, groups)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlim(-1, 102)
    ax.set_xlabel("Common valid share of contact ROI")


def save_report(groups, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    })
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    count = sum(len(pairs) for pairs in groups.values())
    figure.suptitle(
        f"Optical flow recovery across {count} simulated cases", ha="left", x=0.025,
        fontsize=19, fontweight="bold",
    )
    legend = [
        Patch(color=STAGE_COLORS[0], label="Raw"),
        Patch(color=STAGE_COLORS[1], label="All 3 corrections"),
    ]
    figure.legend(handles=legend, loc="outside upper right", ncols=2, frameon=False)

    cosine, epe, geometry, coverage = axes.flat
    paired_distribution(cosine, groups, "cosine")
    cosine.set_xlabel("Global cosine versus baseline")
    paired_distribution(epe, groups, "epe_px")
    epe.set_xlabel("Mean endpoint error versus baseline (px)")
    epe.set_xlim(left=0)
    geometry_scatter(geometry, groups)
    plot_coverage(coverage, groups)

    for ax, title in zip(axes.flat, (
        "A  Flow similarity", "B  Displacement error",
        "C  Residual from depth and camera position", "D  Evaluation coverage",
    )):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a8b8c2")
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, pad=5)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="批量实验 CSV")
    parser.add_argument("output", type=Path, help="输出图像路径")
    args = parser.parse_args()
    save_report(read_pairs(args.csv), args.output)


if __name__ == "__main__":
    main()
