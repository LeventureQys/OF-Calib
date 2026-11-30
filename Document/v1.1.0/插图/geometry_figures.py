"""文章中的点阵投影和视差剖面。运行 python geometry_figures.py 重新出图。"""
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from camera import Camera, CameraConfig

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "text.color": "#1d343e",
    "font.size": 11,
})
TEAL = "#067777"
BRICK = "#af4527"
GRAY = "#9aa8ac"


def grid_diagram():
    ideal = CameraConfig(shift_x=0, shift_y=0, tilt_x=0, tilt_y=0, roll=0,
                         k1=0, k2=0, fov_x=75)
    panels = [
        ("镜头径向畸变", replace(ideal, k1=-1/3)),
        ("相机倾斜", replace(ideal, tilt_y=9)),
        ("光心横移", replace(ideal, shift_x=3, shift_y=-2)),
    ]
    x = np.arange(-16, 17, 4)
    y = np.arange(-12, 13, 4)
    samples = np.linspace(-1, 1, 101)
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5), layout="constrained")
    for ax, (title, config) in zip(axes, panels):
        for model, color, style in [(ideal, GRAY, "--"), (config, TEAL, "-")]:
            cam = Camera(model, 400, 320)
            for xi in x:
                ax.plot(*cam.project(np.full_like(samples, xi), samples * 12),
                        color=color, ls=style, lw=1)
            for yi in y:
                ax.plot(*cam.project(samples * 16, np.full_like(samples, yi)),
                        color=color, ls=style, lw=1)
            if model == config:
                ax.scatter(*cam.project(*np.meshgrid(x, y)), color=TEAL, s=8)
                ax.scatter(*cam.project(0, 0), color=BRICK, s=32, zorder=4)
        ax.plot(199.5, 159.5, "+", color="#202b35", ms=12, mew=1.2, zorder=5)
        ax.set(xlim=(0, 399), ylim=(319, 0), aspect="equal", xticks=[], yticks=[])
        ax.set_title(title, fontsize=13)
        for spine in ax.spines.values():
            spine.set_color("#c5cfd1")
    fig.savefig(HERE / "点阵投影.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def parallax_diagram():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3), layout="constrained")
    for ax, z, heading in zip(axes, [0, 3], ["散斑在标定平面上", "散斑压向相机"]):
        p, d = 2.7, 9
        ax.plot([-1.3, 6.8], [0, 0], color="#52656b", lw=1.5)
        ax.text(-1.2, -0.35, "标定平面", fontsize=9)
        crossings = []
        for cx, color, name in [(0, TEAL, "基准光心"), (5.2, BRICK, "横移后的光心")]:
            q = cx + d * (p - cx) / (d - z)
            crossings.append(q)
            ax.plot([cx, q], [d, 0], c=color, lw=2)
            ax.scatter(cx, d, c=color, s=46, marker="^", zorder=3)
            ax.text(cx, d + 0.7, name, ha="center", va="top", c=color)
            if z:
                ax.plot(q, 0, "o", ms=5, color=color)
        if z:
            left, right = sorted(crossings)
            ax.annotate("", xy=(left, -0.65), xytext=(right, -0.65),
                        arrowprops={"arrowstyle": "<->", "color": "#48575c"})
            ax.text((left + right)/2, -1, "平面残差", ha="center", va="bottom")
        ax.scatter(p, z, c="#233440", s=33, zorder=4)
        ax.annotate("同一个散斑", xy=(p, z), xytext=(9, -9),
                    textcoords="offset points", fontsize=10)
        ax.set(xlim=(-1.5, 7.2), ylim=(11.7, -2.4))
        ax.set_title(heading, fontsize=13)
        ax.axis("off")
    fig.savefig(HERE / "视差剖面.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    grid_diagram()
    parallax_diagram()
