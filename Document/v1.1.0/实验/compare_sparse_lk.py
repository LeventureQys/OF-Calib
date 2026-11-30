"""在同一批材料散斑上独立比较稀疏金字塔 LK。运行方式同目录下的 DIS 实验。"""
import csv
from dataclasses import asdict

import cv2
import numpy as np

from compare_grid_flow import (CENTER, FOCAL, H, IDEAL, OUT, RAW, SILICONE_MM, W,
                               IndenterConfig, capture, compare_flow, deformation_field,
                               fit_calibration, load_texture, mapped_points, remap_frame)

WINDOW = 15
LEVEL = 2
FB_LIMIT = 0.5


def to_corrected(raw_xy, params):
    """逆解校正图上的无载起点，并用正向公式验证。"""
    intrinsics = np.array([[FOCAL, 0, CENTER[0]], [0, FOCAL, CENTER[1]], [0, 0, 1]])
    radial = np.r_[params[8:10], 0., 0.]
    rays = cv2.undistortPoints(raw_xy.astype(float).reshape(-1, 1, 2), intrinsics, radial)
    homography = np.r_[params[:8], 1].reshape(3, 3)
    normalized = cv2.perspectiveTransform(rays, np.linalg.inv(homography)).reshape(-1, 2)
    canvas_xy = normalized * FOCAL + CENTER
    np.testing.assert_allclose(mapped_points(params, canvas_xy), raw_xy, atol=1e-4, rtol=0)
    return canvas_xy.astype(np.float32)


def supported(valid, xy):
    # 2 层下采样使用 5×5 核。含最粗层半窗、导数及亚像素插值余量。
    margin = (WINDOW // 2 + 2) * 2**LEVEL + 2 * (2**LEVEL - 1)
    region = cv2.erode(valid.astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0)
    finite = np.isfinite(xy).all(axis=1)
    x, y = np.rint(np.where(finite[:, None], xy, 0)).astype(int).T
    inside = finite & (x >= 0) & (x < W) & (y >= 0) & (y < H)
    inside[inside] = region[y[inside], x[inside]] > 0
    return inside


def track(frames, starts):
    ref, pressed, valid_ref, valid_pressed = frames
    clahe = cv2.createCLAHE(2, (8, 8))
    ref, pressed = clahe.apply(ref), clahe.apply(pressed)
    opts = dict(winSize=(WINDOW, WINDOW), maxLevel=LEVEL,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    ends, forward, _ = cv2.calcOpticalFlowPyrLK(ref, pressed, starts, None, **opts)
    starts_back, backward, _ = cv2.calcOpticalFlowPyrLK(pressed, ref, ends, None, **opts)
    error = np.linalg.norm(starts - starts_back, axis=1)
    good = supported(valid_ref, starts) & supported(valid_pressed, ends) & supported(valid_ref, starts_back)
    good &= forward.ravel().astype(bool) & backward.ravel().astype(bool) & (error <= FB_LIMIT)
    return ends - starts, good


def main():
    cv2.setNumThreads(1)
    press = IndenterConfig()
    texture = load_texture()
    deform = deformation_field(press)
    baseline = capture(IDEAL, texture, deform)
    raw = capture(RAW, texture, deform)
    params, hull, _, _ = fit_calibration()
    yy, xx = np.indices((H, W), dtype=np.float32)
    pixel_xy = np.stack([xx, yy], axis=-1)
    maps = cv2.split(mapped_points(params, pixel_xy).astype(np.float32))
    ref, ref_valid = remap_frame(raw[0], raw[2], maps)
    pressed, pressed_valid = remap_frame(raw[1], raw[3], maps)
    fitted = ref, pressed, ref_valid, pressed_valid

    # 无载面上的物理点只用于匹配三个视图中 LK 的起点，终点均由图像求出。
    mm_x, mm_y = IDEAL.pixel_to_plane(xx, yy)
    radius = max(2 * press.contact_radius, press.contact_radius + 2 * SILICONE_MM)
    roi = (np.hypot(mm_x, mm_y) <= radius) & (hull.find_simplex(pixel_xy) >= 0)
    starts = cv2.goodFeaturesToTrack(baseline[0], maxCorners=500, qualityLevel=0.01,
                                     minDistance=5, blockSize=5, mask=roi.astype(np.uint8)).reshape(-1, 2)
    mx, my = IDEAL.pixel_to_plane(*starts.T)
    raw_starts = np.column_stack(RAW.project(mx, my))
    fitted_starts = to_corrected(raw_starts, params)
    tracks = {
        "baseline": track(baseline, starts),
        "raw": track(raw, raw_starts),
        "fitted": track(fitted, fitted_starts),
    }
    common = np.logical_and.reduce([good for _, good in tracks.values()])
    if not common.any():
        raise ValueError("无三幅视图均可追踪的散斑角点")
    rows = []
    for name, (flow, good) in tracks.items():
        metrics = compare_flow(tracks["baseline"][0], flow, common, common.mean())
        rows.append(dict(stage=name, candidates=len(starts), valid=int(good.sum()),
                         common=int(common.sum()), **asdict(metrics)))
    with (OUT / "稀疏LK指标.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
