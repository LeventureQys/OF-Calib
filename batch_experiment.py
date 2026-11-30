"""同一压入状态下的相机误差扫描、对照及报告数据。"""
from __future__ import annotations

import csv
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from simulator import (
    CameraConfig,
    ExperimentConfig,
    IndenterConfig,
    flow_image,
    load_texture,
    run_experiment,
)

IDEAL = CameraConfig(shift_x=0, shift_y=0, tilt_x=0, tilt_y=0, roll=0, k1=0, k2=0)
CAMERAS = {
    "near": replace(IDEAL, shift_x=0.35, shift_y=-0.25, tilt_x=1.0, tilt_y=-1.4, roll=0.5, k1=-0.03),
    "lens": replace(IDEAL, k1=-1 / 3),
    "tilt": replace(IDEAL, tilt_x=8, tilt_y=-12, roll=5),
    "position": replace(IDEAL, shift_x=3, shift_y=-2, distance=28),
    "combined": CameraConfig(),
    "stress": replace(IDEAL, shift_x=6, shift_y=-4, distance=26, tilt_x=16, tilt_y=-18, roll=10, k1=-1 / 3),
}


def experiment_cases():
    for mode, camera in CAMERAS.items():
        for shape, depth, (x, y) in product(("sphere", "flat"), (0.4, 1.2), ((0, 0), (4, -3))):
            yield mode, ExperimentConfig(camera, IndenterConfig(shape, depth, 6, x, y))
    yield "control_ideal", ExperimentConfig(IDEAL, IndenterConfig())
    yield "control_planar", ExperimentConfig(CAMERAS["combined"], IndenterConfig("flat", x=4, y=-3), planar=True)
    yield "control_unloaded", ExperimentConfig(CAMERAS["combined"], IndenterConfig(depth=0))


def result_rows(mode, result):
    config = result.config
    geometry = result.geometry
    geometry_values = {
        "geometry_epe_px": None,
        "geometry_p95_px": None,
        "baseline_dis_vs_geometry_px": None,
        "corrected_dis_vs_geometry_px": None,
    }
    if geometry is not None:
        geometry_values = {
            "geometry_epe_px": geometry.corrected_to_nominal_epe_px,
            "geometry_p95_px": geometry.corrected_to_nominal_p95_px,
            "baseline_dis_vs_geometry_px": geometry.baseline_dis_epe_px,
            "corrected_dis_vs_geometry_px": geometry.corrected_dis_epe_px,
        }
    case = {
        "camera_mode": mode,
        **asdict(config.indenter),
        **asdict(config.camera),
        "width": config.width,
        "height": config.height,
        "planar": config.planar,
        "opencv_version": cv2.__version__,
        "n_roi": int(result.roi.sum()),
        "n_common": int(result.mask.sum()),
        **geometry_values,
    }
    for name, stage in result.stages.items():
        if stage.metrics is not None:
            yield {**case, "stage": name, **asdict(stage.metrics)}


def save_comparison(result, path: Path) -> None:
    names = ("baseline", "raw", "corrected")
    headings = ("Ideal frontal baseline", "Uncorrected camera", "All three corrections")
    labels = ("Unloaded", "Loaded", "DIS ref-to-load")
    gap, left, top = 12, 122, 82
    w, h = 340, 227
    image = Image.new("RGB", (left + 3 * (w + gap), top + 3 * (h + gap) + 45), "#151b24")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.load_default(size=22)
    label_font = ImageFont.load_default(size=16)
    draw.text((gap, 10), "Tactile speckle / sphere R6 mm / 0.8 mm press", font=title_font, fill="#f2f6fa")
    for index, key in enumerate(names):
        stage = result.stages[key]
        x = left + index * (w + gap)
        draw.text((x, 45), headings[index], font=label_font, fill="#dce6ee")
        frames = (
            stage.reference,
            stage.pressed,
            flow_image(stage.flow, result.flow_scale, stage.valid),
        )
        for row, frame in enumerate(frames):
            y = top + row * (h + gap)
            tile = Image.fromarray(frame).resize((w, h), Image.Resampling.LANCZOS).convert("RGB")
            if row == 2:
                mask = cv2.resize(result.mask.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST)
                boundary = mask - cv2.erode(mask, None)
                tile.paste("#e9ebf0", mask=Image.fromarray(boundary * 160))
            image.paste(tile, (x, y))
    for index, label in enumerate(labels):
        draw.text((gap, top + index * (h + gap) + 9), label, font=label_font, fill="#c5d3df")
    foot = top + 3 * (h + gap)
    draw.text(
        (left, foot),
        f"Hue = direction / brightness = displacement (cap {result.flow_scale:.2f} px) / white = comparison ROI",
        fill="#b7c6d2", font=label_font,
    )
    image.save(path)


def run_batch(output_dir) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    texture = load_texture()
    rows = []
    for index, (mode, config) in enumerate(experiment_cases(), 1):
        result = run_experiment(config, texture)
        rows.extend(result_rows(mode, result))
        print(f"{index:02d}  {mode:17s}  {config.indenter.shape:6s}  {config.indenter.depth:.1f} mm", flush=True)
    with (output_dir / "批量指标.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_comparison(run_experiment(ExperimentConfig(), texture), output_dir / "默认工况.png")
