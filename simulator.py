"""视触觉散斑、压头形变及相机校正实验。"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from camera import Camera, CameraConfig, rectification, render

ROOT = Path(__file__).resolve().parent
TEXTURE_PATH = ROOT / "UV油墨散斑.png"
SILICONE_MM = 3.0
TEXTURE_SIDE_MM = 54.0
NOMINAL_DISTANCE_MM = 30.0
DIRECTION_FLOOR_PX = 0.15
CORRECTIONS = {
    "lens": (True, False, False),
    "tilt": (True, True, False),
    "position": (True, False, True),
    "corrected": (True, True, True),
}


@dataclass(frozen=True)
class IndenterConfig:
    shape: str = "sphere"
    depth: float = 0.8
    radius: float = 6.0
    x: float = 0.0
    y: float = 0.0

    @property
    def contact_radius(self) -> float:
        if self.shape == "sphere":
            return float(np.sqrt(self.radius * self.depth))
        return self.radius

    def __post_init__(self):
        if self.shape not in ("sphere", "flat"):
            raise ValueError("压头必须是球头（sphere）或圆形平头（flat）。")
        if not np.isfinite([self.depth, self.radius, self.x, self.y]).all():
            raise ValueError("压头参数必须是有限数值。")
        if not 0 <= self.depth <= 2 or not 1 <= self.radius <= 15:
            raise ValueError("压入深度应为 0–2 mm，压头半径应为 1–15 mm。")
        if self.shape == "sphere" and self.depth > 0.45 * self.radius:
            raise ValueError("球头压入深度不得超过球半径的 45%。")


@dataclass(frozen=True)
class ExperimentConfig:
    camera: CameraConfig = CameraConfig()
    indenter: IndenterConfig = IndenterConfig()
    width: int = 480
    height: int = 320
    planar: bool = False  # 保留面内运动并令 z=0，用于检验平面校正。


@dataclass(frozen=True)
class Metrics:
    cosine: float | None
    direction_cosine: float | None
    epe_px: float | None
    p95_epe_px: float | None
    magnitude_ratio: float | None
    coverage: float


@dataclass(frozen=True)
class GeometryCheck:
    corrected_to_nominal_epe_px: float
    corrected_to_nominal_p95_px: float
    baseline_dis_epe_px: float
    corrected_dis_epe_px: float


@dataclass
class Stage:
    reference: np.ndarray
    pressed: np.ndarray
    flow: np.ndarray
    valid: np.ndarray
    metrics: Metrics | None = None


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    stages: dict[str, Stage]
    mask: np.ndarray
    roi: np.ndarray
    flow_scale: float
    geometry: GeometryCheck | None


def load_texture() -> np.ndarray:
    with Image.open(TEXTURE_PATH) as texture:
        return np.asarray(texture.convert("L"))


def deformation_field(indenter: IndenterConfig, *, planar=False):
    """返回以材料坐标为输入、输出毫米的连续轴对称位移场。"""
    depth = indenter.depth
    radius = indenter.radius
    contact_radius = indenter.contact_radius
    lateral_length = contact_radius + 0.65 * SILICONE_MM
    if indenter.shape == "sphere" and depth > 0:
        cap_edge = np.sqrt(radius**2 - contact_radius**2)
        edge_depth = depth - radius + cap_edge
        edge_slope = contact_radius / cap_edge

    def deform(x, y):
        x_offset = x - indenter.x
        y_offset = y - indenter.y
        radial = np.hypot(x_offset, y_offset)
        lateral = 0.45 * depth / lateral_length * np.exp(-0.5 * (radial / lateral_length)**2)
        if planar or depth == 0:
            z = np.zeros_like(radial)
        else:
            outside = np.maximum(radial - contact_radius, 0)
            envelope = np.exp(-0.5 * (outside / (0.65 * SILICONE_MM))**2)
            if indenter.shape == "sphere":
                cap = depth - radius + np.sqrt(radius**2 - np.minimum(radial, contact_radius)**2)
                skirt = edge_depth * np.exp(-outside * edge_slope / edge_depth) * envelope
                z = np.where(radial <= contact_radius, cap, skirt)
            else:
                z = depth * envelope
        return lateral * x_offset, lateral * y_offset, z

    return deform


def calculate_flow(reference: np.ndarray, pressed: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    return dis.calc(clahe.apply(reference), clahe.apply(pressed), None)


def remap_frame(frame: np.ndarray, valid: np.ndarray, maps) -> tuple[np.ndarray, np.ndarray]:
    mapped = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
    support = cv2.remap(valid.astype(np.float32), *maps, cv2.INTER_LINEAR, borderValue=0)
    inside = support >= 0.999
    mapped[~inside] = 0
    return mapped, inside


def stage_from_frames(reference, pressed, valid_reference, valid_pressed) -> Stage:
    flow = calculate_flow(reference, pressed)
    yy, xx = np.indices(reference.shape, dtype=np.float32)
    valid_endpoint = cv2.remap(
        valid_pressed.astype(np.float32), xx + flow[:, :, 0], yy + flow[:, :, 1], cv2.INTER_LINEAR
    ) >= 0.999
    valid = cv2.erode(
        (valid_reference & valid_pressed).astype(np.uint8),
        np.ones((17, 17), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    return Stage(reference, pressed, flow, valid & valid_endpoint)


def compare_flow(baseline, flow, mask, coverage) -> Metrics:
    if not mask.any():
        return Metrics(None, None, None, None, None, coverage)
    expected = baseline[mask].astype(np.float64)
    measured = flow[mask].astype(np.float64)
    a, b = np.linalg.norm(expected, axis=1), np.linalg.norm(measured, axis=1)
    dot = np.sum(expected * measured, axis=1)
    active = a >= DIRECTION_FLOOR_PX
    direction = np.divide(dot, a * b, out=np.zeros_like(dot), where=active & (b >= 1e-6))
    expected_norm, measured_norm = np.linalg.norm(a), np.linalg.norm(b)
    denominator = expected_norm * measured_norm
    epe = np.linalg.norm(measured - expected, axis=1)
    return Metrics(
        cosine=float(np.clip(dot.sum() / denominator, -1, 1)) if denominator > 1e-10 else None,
        direction_cosine=float(np.clip(direction[active], -1, 1).mean()) if active.any() else None,
        epe_px=float(epe.mean()),
        p95_epe_px=float(np.percentile(epe, 95)),
        magnitude_ratio=float(measured_norm / expected_norm) if expected_norm > 1e-8 else None,
        coverage=coverage,
    )


def geometric_check(config, deform, x_mm, y_mm, mask, baseline_flow, corrected_flow, px_per_mm):
    """跟踪同一散斑材料点，独立计算全校正后的几何残差。"""
    if not mask.any():
        return None
    x, y = np.broadcast_arrays(x_mm, y_mm)
    x, y = x[mask], y[mask]
    dx, dy, z = deform(x, y)
    rest = np.column_stack((x, y))
    pressed = np.column_stack((x + dx, y + dy))
    # 压入后的光线穿过 z=0 标定面。实体相机与基线的光心决定不同的交点。
    nominal_view = pressed * (NOMINAL_DISTANCE_MM / (NOMINAL_DISTANCE_MM - z))[:, None]
    center = np.array([config.camera.shift_x, config.camera.shift_y])
    distance = config.camera.distance
    corrected_view = center + (pressed - center) * (distance / (distance - z))[:, None]
    nominal_truth = (nominal_view - rest) * px_per_mm
    corrected_truth = (corrected_view - rest) * px_per_mm
    parallax = np.linalg.norm(corrected_truth - nominal_truth, axis=1)
    return GeometryCheck(
        corrected_to_nominal_epe_px=float(parallax.mean()),
        corrected_to_nominal_p95_px=float(np.percentile(parallax, 95)),
        baseline_dis_epe_px=float(np.linalg.norm(baseline_flow[mask] - nominal_truth, axis=1).mean()),
        corrected_dis_epe_px=float(np.linalg.norm(corrected_flow[mask] - corrected_truth, axis=1).mean()),
    )


def run_experiment(config: ExperimentConfig, texture=None) -> ExperimentResult:
    width, height = config.width, config.height
    if width < 64 or height < 64 or width > 1920 or height > 1920:
        raise ValueError("图像的宽、高各应在 64–1920 px 之间。")
    if not config.planar and config.indenter.depth >= config.camera.distance:
        raise ValueError("相机到无载散斑面的距离必须大于压入深度。")
    if texture is None:
        texture = load_texture()

    nominal_config = CameraConfig(
        shift_x=0, shift_y=0, distance=NOMINAL_DISTANCE_MM,
        tilt_x=0, tilt_y=0, roll=0, k1=0, k2=0, fov_x=config.camera.fov_x,
    )
    nominal = Camera(nominal_config, width, height)
    camera = Camera(config.camera, width, height)
    deform = deformation_field(config.indenter, planar=config.planar)

    def capture(view):
        unpressed, valid_ref = render(view, texture, None, TEXTURE_SIDE_MM, TEXTURE_SIDE_MM)
        if config.indenter.depth == 0:
            return unpressed, unpressed, valid_ref, valid_ref
        pressed, valid_press = render(view, texture, deform, TEXTURE_SIDE_MM, TEXTURE_SIDE_MM)
        return unpressed, pressed, valid_ref, valid_press

    base_ref, base_press, base_ref_valid, base_press_valid = capture(nominal)
    raw_ref, raw_press, raw_ref_valid, raw_press_valid = capture(camera)
    stages = {
        "baseline": stage_from_frames(base_ref, base_press, base_ref_valid, base_press_valid),
        "raw": stage_from_frames(raw_ref, raw_press, raw_ref_valid, raw_press_valid),
    }
    for key, (lens, tilt, position) in CORRECTIONS.items():
        maps = rectification(camera, nominal, lens=lens, tilt=tilt, position=position)
        reference, valid_ref = remap_frame(raw_ref, raw_ref_valid, maps)
        pressed, valid_press = remap_frame(raw_press, raw_press_valid, maps)
        stages[key] = stage_from_frames(reference, pressed, valid_ref, valid_press)

    # 固定在正视基线的无载物平面，用同一画布索引检查下游输入会看到什么。
    px_per_mm = nominal.focal_px / NOMINAL_DISTANCE_MM
    yy, xx = np.ogrid[:height, :width]
    x_mm = (xx - (width - 1) / 2) / px_per_mm
    y_mm = (yy - (height - 1) / 2) / px_per_mm
    radius = config.indenter.contact_radius
    roi_radius = max(radius + 2 * SILICONE_MM, 2 * radius)
    roi = np.hypot(x_mm - config.indenter.x, y_mm - config.indenter.y) <= roi_radius
    mask = roi.copy()
    for stage in stages.values():
        mask &= stage.valid
    coverage = float(mask.sum() / roi.sum()) if roi.any() else 0.0
    baseline = stages["baseline"].flow
    for key, stage in stages.items():
        if key != "baseline":
            stage.metrics = compare_flow(baseline, stage.flow, mask, coverage)
    scale = max(0.5, float(np.percentile(np.linalg.norm(baseline[mask], axis=1), 98))) if mask.any() else 0.5
    geometry = geometric_check(
        config, deform, x_mm, y_mm, mask, baseline, stages["corrected"].flow, px_per_mm
    )
    return ExperimentResult(config, stages, mask, roi, scale, geometry)


def flow_image(flow: np.ndarray, scale: float, mask=None) -> np.ndarray:
    magnitude, angle = cv2.cartToPolar(flow[:, :, 0], flow[:, :, 1], angleInDegrees=True)
    hsv = np.empty((*flow.shape[:2], 3), dtype=np.uint8)
    hsv[:, :, 0] = np.mod(angle * 0.5, 180).astype(np.uint8)
    hsv[:, :, 1] = 235
    hsv[:, :, 2] = np.clip(magnitude * (255.0 / scale), 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if mask is not None:
        rgb[~mask] = (34, 40, 48)
    return rgb


def save_result(result: ExperimentResult, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        name: asdict(stage.metrics) for name, stage in result.stages.items() if stage.metrics is not None
    }
    payload = {
        "config": asdict(result.config),
        "flow_color_scale_px": result.flow_scale,
        "roi_pixels": int(result.roi.sum()),
        "common_pixels": int(result.mask.sum()),
        "opencv_version": cv2.__version__,
        "metrics": metrics,
        "geometric_check": asdict(result.geometry) if result.geometry is not None else None,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    Image.fromarray(result.mask.astype(np.uint8) * 255).save(output_dir / "comparison_mask.png")
    for name, stage in result.stages.items():
        Image.fromarray(stage.reference).save(output_dir / f"{name}_reference.png")
        Image.fromarray(stage.pressed).save(output_dir / f"{name}_pressed.png")
        Image.fromarray(flow_image(stage.flow, result.flow_scale, stage.valid)).save(
            output_dir / f"{name}_flow.png"
        )
    np.savez_compressed(output_dir / "flow_fields.npz", mask=result.mask, roi=result.roi, **{
        name: stage.flow for name, stage in result.stages.items()
    })


def main():
    parser = argparse.ArgumentParser(description="视触觉相机校正与 DIS 光流仿真")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--gui", action="store_true", help="打开交互界面（默认）")
    modes.add_argument("--batch", action="store_true", help="运行完整对照实验并保存 CSV")
    modes.add_argument("--single", action="store_true", help="保存一个默认工况的各阶段图像与光流")
    parser.add_argument("--output", type=Path, default=ROOT / "output", help="实验输出根目录")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.batch:
        from batch_experiment import run_batch

        run_batch(args.output)
    elif args.single:
        result = run_experiment(ExperimentConfig())
        save_result(result, args.output)
        print(args.output.resolve())
    else:
        from viewer import launch

        launch()


if __name__ == "__main__":
    main()
