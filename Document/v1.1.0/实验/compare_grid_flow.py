"""在 PIT-ViT 的位移采样格上比较正视、误装、平面校正后的图像光流。

python -m pip install -r requirements.txt scipy matplotlib
python Document/v1.1.0/实验/compare_grid_flow.py
"""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.spatial import Delaunay

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2]))
from camera import Camera, CameraConfig, rectification, render
from simulator import (ExperimentConfig, IndenterConfig, TEXTURE_SIDE_MM, SILICONE_MM,
                       compare_flow, deformation_field, geometric_check, load_texture,
                       remap_frame, stage_from_frames)

W, H = 320, 480
SEED = 314159
NOISE_PX = 0.15  # 独立加到横纵点心坐标的高斯标准差
IDEAL = Camera(CameraConfig(shift_x=0, shift_y=0, tilt_x=0, tilt_y=0, roll=0, k1=0, k2=0), W, H)
RAW = Camera(CameraConfig(), W, H)
CENTER = np.array([IDEAL.center_x, IDEAL.center_y])
FOCAL = IDEAL.focal_px  # 约定的归一化尺度，无需由单张点阵辨识焦距


def mapped_points(params, nominal_px):
    """目标画布→原图，先到针孔理想像面，再实施 Brown 径向畸变。"""
    normalized = (nominal_px - CENTER) / FOCAL
    transform = np.append(params[:8], 1).reshape(3, 3)
    rays = normalized @ transform[:, :2].T + transform[:, 2]
    uv = rays[..., :2] / rays[..., 2:]
    r2 = np.sum(uv**2, axis=-1, keepdims=True)
    return CENTER + FOCAL * uv * (1 + params[8] * r2 + params[9] * r2**2)


def fit_calibration():
    # 假设点的行列、板中心和方向都已确认。这里评估几何拟合，跳过图像点检测。
    xx, yy = np.meshgrid((np.arange(20) - 9.5) * 1.2, (np.arange(30) - 14.5) * 1.2)
    nominal = np.column_stack(IDEAL.project(xx.ravel(), yy.ravel()))
    raw = np.column_stack(RAW.project(xx.ravel(), yy.ravel()))
    visible = np.all((raw >= 2) & (raw < [W - 2, H - 2]), axis=1)
    nominal, raw = nominal[visible], raw[visible]
    rng = np.random.default_rng(SEED)
    observed = raw + rng.normal(0, NOISE_PX, raw.shape)
    test = np.zeros(len(raw), bool)
    test[rng.permutation(len(raw))[:round(len(raw) * 0.2)]] = True
    src = (nominal[~test] - CENTER) / FOCAL
    dst = (observed[~test] - CENTER) / FOCAL
    h0, _ = cv2.findHomography(src, dst, method=0)
    solution = least_squares(
        lambda p: (mapped_points(p, nominal[~test]) - observed[~test]).ravel(),
        np.r_[h0.ravel()[:8], 0, 0], loss="soft_l1", f_scale=NOISE_PX,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    predicted = mapped_points(solution.x, nominal)
    errors = np.linalg.norm(predicted - observed, axis=1)
    rms = lambda values: float(np.sqrt(np.mean(values**2)))
    meta = {
        "seed": SEED, "noise_sigma_per_axis_px": NOISE_PX, "visible": len(raw),
        "fit_count": int((~test).sum()), "held_out_count": int(test.sum()),
        "fit_rms_px": rms(errors[~test]), "held_out_rms_px": rms(errors[test]),
        "held_out_vs_noiseless_rms_px": rms(np.linalg.norm(predicted[test] - raw[test], axis=1)),
        "homography_normalized": np.append(solution.x[:8], 1).reshape(3, 3).tolist(),
        "brown_coefficients": solution.x[8:].tolist(),
    }
    # 验证点不参与定义外推边界。只在拟合点凸包内统计光流。
    support = Delaunay(nominal[~test])
    return solution.x, support, meta, (nominal, observed, predicted, test)


def capture(view, texture, deform):
    ref, ref_valid = render(view, texture, None, TEXTURE_SIDE_MM, TEXTURE_SIDE_MM)
    pressed, pressed_valid = render(view, texture, deform, TEXTURE_SIDE_MM, TEXTURE_SIDE_MM)
    return ref, pressed, ref_valid, pressed_valid


def corrected(frames, maps):
    ref, pressed, ref_valid, pressed_valid = frames
    ref, ref_valid = remap_frame(ref, ref_valid, maps)
    pressed, pressed_valid = remap_frame(pressed, pressed_valid, maps)
    return stage_from_frames(ref, pressed, ref_valid, pressed_valid)


def sample_grid():
    # 对齐 ModelTensorLayout.cpp 的 linspaceInclusive + std::lround。
    xs = np.floor(np.linspace(10, W - 10, 64) + 0.5).astype(int)
    ys = np.floor(np.linspace(10, H - 10, 64) + 0.5).astype(int)
    return np.meshgrid(xs, ys)


def run_case(case, press, planar, texture, maps, oracle_maps, grid, in_hull):
    deform = deformation_field(press, planar=planar)
    baseline = stage_from_frames(*capture(IDEAL, texture, deform))
    raw = capture(RAW, texture, deform)
    stages = {
        "raw": stage_from_frames(*raw),
        "fitted": corrected(raw, maps),
        "oracle": corrected(raw, oracle_maps),
    }
    gx, gy = grid
    mx, my = IDEAL.pixel_to_plane(gx, gy)
    radius = max(press.contact_radius + 2 * SILICONE_MM, 2 * press.contact_radius)
    roi = np.hypot(mx - press.x, my - press.y) <= radius
    mask = roi & in_hull & baseline.valid[gy, gx]
    for stage in stages.values():
        mask &= stage.valid[gy, gx]
    coverage = mask.sum() / roi.sum()
    base_flow = baseline.flow[gy, gx]
    baseline_rms = float(np.sqrt(np.mean(np.sum(base_flow[mask]**2, axis=1))))
    geometry = geometric_check(
        ExperimentConfig(RAW.config, press, W, H, planar), deform, mx, my, mask,
        base_flow, stages["oracle"].flow[gy, gx], FOCAL / IDEAL.config.distance,
    )
    rows = []
    for name, stage in {"self": baseline, **stages}.items():
        metrics = compare_flow(base_flow, stage.flow[gy, gx], mask, coverage)
        rows.append(dict(case=case, depth_mm=press.depth, cx_mm=press.x, cy_mm=press.y,
                         planar=planar, stage=name, roi_points=int(roi.sum()),
                         common_points=int(mask.sum()), **asdict(metrics), baseline_rms_px=baseline_rms,
                         analytic_parallax_epe_px=geometry.corrected_to_nominal_epe_px,
                         baseline_dis_vs_geometry_px=geometry.baseline_dis_epe_px,
                         oracle_dis_vs_geometry_px=geometry.corrected_dis_epe_px))
    return rows, (baseline, stages["raw"], stages["fitted"], mask)


def configure_fonts():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def plot_calibration(data, meta):
    nominal, observed, predicted, test = data
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 5.0), constrained_layout=True)
    a, b = axes
    a.scatter(nominal[:, 0], nominal[:, 1], s=4, color="#c2cbd0", label="对应正视位置")
    a.scatter(*observed[~test].T, s=5, color="#2d6778", label="拟合点")
    a.scatter(*observed[test].T, s=9, color="#d47539", label="留出点")
    a.set(title="点阵在正视画布与原图中的位置", xlim=(0, W), ylim=(H, 0),
          xlabel="列 / px", ylabel="行 / px", aspect="equal")
    a.legend(loc="upper right", frameon=False, fontsize=8)
    amp = 40
    delta = (predicted - observed)[test] * amp
    b.quiver(*observed[test].T, *delta.T, angles="xy", scale_units="xy", scale=1,
             color="#a24d26", width=0.0035)
    b.set(title="留出点的重投影残差（箭长 ×40）", xlim=(0, W), ylim=(H, 0),
          xlabel="列 / px", ylabel="行 / px", aspect="equal")
    b.text(0.04, 0.05, f'{meta["held_out_count"]} 点　RMS {meta["held_out_rms_px"]:.3f} px',
           transform=b.transAxes, color="#624436")
    fig.savefig(OUT / "点阵拟合.png", dpi=180)
    plt.close(fig)


def plot_flow(data, grid):
    baseline, raw, fitted, mask = data
    gx, gy = grid
    flow_norm = Normalize(0, 3)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 5.1), layout="constrained", sharex=True, sharey=True)
    for ax, title, stage in zip(axes, ["理想正视", "误装原图", "点阵校正后"], [baseline, raw, fitted]):
        sampled = stage.flow[gy, gx]
        mag = np.linalg.norm(sampled, axis=2)
        # 同阈值、同尺度；展示整幅可见的信号，轮廓圈出实际评价区域。
        disp = stage.valid[gy, gx] & (mag >= 0.15)
        sel = np.zeros_like(disp)
        sel[::2, ::2] = disp[::2, ::2]
        ax.imshow(stage.reference, cmap="gray", vmin=0, vmax=255, alpha=0.40)
        ax.contour(gx, gy, mask.astype(float), levels=[0.5], colors="#535353", linewidths=0.9)
        arrows = ax.quiver(gx[sel], gy[sel], sampled[..., 0][sel], sampled[..., 1][sel], mag[sel],
                           cmap="plasma", norm=flow_norm, angles="xy", scale_units="xy", scale=0.12,
                           width=0.006, headwidth=3.3)
        ax.set(title=title, xlim=(0, W - 1), ylim=(H - 1, 0), xlabel="列 / px")
    axes[0].set_ylabel("行 / px")
    fig.colorbar(arrows, ax=axes, shrink=0.65, label="DIS 位移幅值 / px", extend="max")
    fig.savefig(OUT / "采样光流.png", dpi=180)
    plt.close(fig)


def main():
    cv2.setNumThreads(1)
    configure_fonts()
    texture = load_texture()
    params, support, meta, data = fit_calibration()
    yy, xx = np.indices((H, W), dtype=np.float32)
    rect_map = mapped_points(params, np.stack([xx, yy], axis=-1)).astype(np.float32)
    maps = cv2.split(rect_map)
    oracle = rectification(RAW, IDEAL, lens=True, tilt=True, position=True)
    grid = sample_grid()
    in_hull = support.find_simplex(np.stack(grid, axis=-1)) >= 0
    plot_calibration(data, meta)
    cases = [
        ("press", IndenterConfig(depth=d, x=x, y=y), False)
        for x, y in [(0, 0), (4, -3)] for d in [0.4, 0.8, 1.2]
    ] + [("plane", IndenterConfig(), True), ("unloaded", IndenterConfig(depth=0), False)]
    rows = []
    for case, press, planar in cases:
        new_rows, sample = run_case(case, press, planar, texture, maps, oracle, grid, in_hull)
        rows.extend(new_rows)
        if case == "press" and press == IndenterConfig():
            plot_flow(sample, grid)
    with (OUT / "模型采样指标.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    meta.update(raw_camera=asdict(RAW.config), ideal_camera=asdict(IDEAL.config),
                width=W, height=H, opencv=cv2.__version__, numpy=np.__version__, scipy=scipy.__version__)
    (OUT / "点阵拟合.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
