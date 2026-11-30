"""显示散斑层剖面、相机光路及无载平面上的视野。"""

from __future__ import annotations

from dataclasses import replace
from time import monotonic
import tkinter as tk
from tkinter import ttk

import numpy as np

from camera import Camera
from simulator import NOMINAL_DISTANCE_MM, SILICONE_MM, TEXTURE_SIDE_MM, deformation_field


BG = "#10171c"
CARD = "#1b252c"
PLOT = "#111b22"
GRID = "#273b46"
TEXT = "#edf4f3"
MUTED = "#a9bec6"
TEAL = "#80dcc2"
BLUE = "#8ab4f3"
AMBER = "#ffc686"
COAT = "#dcdee2"
SILICONE = "#23514f"
FONT = "Microsoft YaHei UI"
GEL_HALF = TEXTURE_SIDE_MM / 2
CONTACT_LIMIT = 12


def sensor_border(camera: Camera) -> np.ndarray:
    """沿实际像素边界采样视野，保留径向畸变造成的弯曲。"""
    u = np.linspace(-0.5, camera.width - 0.5, 41)
    v = np.linspace(-0.5, camera.height - 0.5, 41)
    xs = np.concatenate((u, np.full_like(v, u[-1]), u[::-1], np.full_like(v, u[0])))
    ys = np.concatenate((np.full_like(u, v[0]), v, np.full_like(u, v[-1]), v[::-1]))
    x, y = camera.pixel_to_plane(xs, ys)
    return np.column_stack((x, y))


def clip_segment(start, end, bounds):
    """将线段裁到画布内的绘图区，避免大视野覆盖图例。"""
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    left, top, right, bottom = bounds
    lo, hi = 0.0, 1.0
    for p, q in ((-dx, x - left), (dx, right - x), (-dy, y - top), (dy, bottom - y)):
        if p == 0:
            if q < 0:
                return None
            continue
        limit = q / p
        if p < 0:
            lo = max(lo, limit)
        else:
            hi = min(hi, limit)
        if lo > hi:
            return None
    return x + lo * dx, y + lo * dy, x + hi * dx, y + hi * dy


def draw_clipped(canvas, start, end, bounds, **style):
    if np.isfinite([*start, *end]).all():
        segment = clip_segment(start, end, bounds)
        if segment:
            canvas.create_line(*segment, **style)


def draw_border(canvas, points, project, bounds, *, color, dash=None):
    locations = [project(x, y) for x, y in points]
    for a, b in zip(locations, locations[1:]):
        draw_clipped(canvas, a, b, bounds, fill=color, width=2, dash=dash)


def view_label(parent, text, *, accent=MUTED, size=9, bold=False):
    return tk.Label(
        parent, text=text, background=CARD, foreground=accent,
        font=(FONT, size, "bold" if bold else "normal"),
    )


class GeometryView(ttk.Frame):
    """传感器结构视图。拖动顶视图中的接触点修改实验参数。"""

    def __init__(self, parent, on_contact_change):
        style = ttk.Style(parent)
        style.configure("Geometry.TFrame", background=BG)
        super().__init__(parent, style="Geometry.TFrame")
        self.on_contact_change = on_contact_change
        self.config = None
        self._render_job = None
        self._top_area = None
        self._last_drag = 0.0
        self._last_contact = None
        self._dragging = False
        self.axis = tk.StringVar(self, "X")
        self.contact_details = tk.BooleanVar(self, False)
        self.section_summary = tk.StringVar(self)
        self.top_summary = tk.StringVar(self)
        self.columnconfigure(0, weight=6, uniform="scene")
        self.columnconfigure(1, weight=5, uniform="scene")
        self.rowconfigure(0, weight=1)

        self.section = self._panel(0, "传感器剖面与光路", self.section_summary)
        self.top = self._panel(1, "无载散斑面 · XY 顶视", self.top_summary)
        self.top.configure(cursor="crosshair")
        self.top.bind("<Button-1>", self._move_contact)
        self.top.bind("<B1-Motion>", self._move_contact)
        self.top.bind("<ButtonRelease-1>", self._move_contact)

    def _panel(self, column, title, summary):
        card = tk.Frame(self, background=CARD, padx=12, pady=10)
        card.grid(row=0, column=column, sticky="nsew", padx=(0, 5) if column == 0 else (5, 0))
        card.columnconfigure(0, weight=1)
        card.rowconfigure(1, weight=1)
        title_row = tk.Frame(card, background=CARD)
        title_row.grid(row=0, column=0, sticky="ew", pady=(0, 7))
        view_label(title_row, title, accent=TEXT, size=12, bold=True).pack(side="left")
        if column == 0:
            tk.Checkbutton(
                title_row, text="接触细节", variable=self.contact_details,
                indicatoron=False, command=self._schedule, padx=8, pady=3,
                background=GRID, foreground=MUTED, selectcolor="#285449",
                activebackground="#285449", activeforeground=TEXT,
                borderwidth=0, highlightthickness=0, font=(FONT, 9),
            ).pack(side="right", padx=(6, 0))
            for axis in ("Y", "X"):
                tk.Radiobutton(
                    title_row, text=f"{axis}–Z", variable=self.axis, value=axis,
                    indicatoron=False, command=self._schedule, padx=8, pady=3,
                    background=GRID, foreground=MUTED, selectcolor="#285449",
                    activebackground="#285449", activeforeground=TEXT,
                    borderwidth=0, highlightthickness=0, font=(FONT, 9),
                ).pack(side="right", padx=(4, 0))

        canvas = tk.Canvas(card, width=180, height=100, background=PLOT, highlightthickness=0)
        canvas.grid(row=1, column=0, sticky="nsew")
        canvas.bind("<Configure>", self._schedule)

        if column == 0:
            entries = (("无载面", MUTED), ("耐磨层", COAT), ("UV 散斑", TEAL), ("透明硅胶", "#63a69b"))
        else:
            entries = (("正视视野", BLUE), ("实际视野", AMBER), ("接触区", TEAL))
        legend = tk.Frame(card, background=CARD)
        legend.grid(row=2, column=0, sticky="w", pady=(6, 0))
        for name, color in entries:
            view_label(legend, "━", accent=color, size=10).pack(side="left")
            view_label(legend, name).pack(side="left", padx=(3, 8))
        footer = view_label(card, "")
        footer.configure(textvariable=summary, anchor="w")
        footer.grid(row=3, column=0, sticky="w")
        return canvas

    def show(self, config):
        if config != self.config:
            self.config = config
            self._schedule()

    def _schedule(self, _event=None):
        if self._render_job is None:
            self._render_job = self.after_idle(self._redraw)

    def _redraw(self):
        self._render_job = None
        if self.config is None or self.section.winfo_width() < 40 or self.top.winfo_width() < 40:
            return
        config = self.config
        measured = Camera(config.camera, config.width, config.height)
        reference = Camera(
            replace(
                config.camera, shift_x=0, shift_y=0, distance=NOMINAL_DISTANCE_MM,
                tilt_x=0, tilt_y=0, roll=0, k1=0, k2=0,
            ),
            config.width, config.height,
        )
        observed_border, ideal_border = sensor_border(measured), sensor_border(reference)
        if self.contact_details.get():
            self._draw_contact_details()
        else:
            self._draw_section(measured, reference, observed_border, ideal_border)
        self._draw_top(measured, observed_border, ideal_border)

    def _draw_material(self, canvas, pixel, axis_index, low, high):
        indenter = self.config.indenter
        material = np.linspace(low, high, 401)
        other = np.full_like(material, (indenter.y, indenter.x)[axis_index])
        deform = deformation_field(indenter, planar=self.config.planar)
        x, y = (material, other) if axis_index == 0 else (other, material)
        dx, dy, z = deform(x, y)
        displaced = material + (dx, dy)[axis_index]
        points = [pixel(xp, zp) for xp, zp in zip(displaced, z)]
        bottom = [pixel(xp, zp + SILICONE_MM) for xp, zp in zip(displaced[::-1], z[::-1])]
        canvas.create_polygon(*(xy for point in [*points, *bottom] for xy in point), fill=SILICONE)
        canvas.create_line(*pixel(low, 0), *pixel(high, 0), fill=MUTED, dash=(4, 4), width=1)
        canvas.create_line(*(xy for px, py in points for xy in (px, py - 2)), fill=COAT, width=1)
        canvas.create_line(*(xy for point in points for xy in point), fill=TEAL, width=2)
        canvas.create_line(*(xy for point in bottom for xy in point), fill="#4c8f87", width=1)
        return displaced, z

    def _draw_section(self, measured, reference, observed_border, ideal_border):
        indenter = self.config.indenter
        camera = self.config.camera
        axis = self.axis.get()
        axis_index = 0 if axis == "X" else 1
        along = (indenter.x, indenter.y)[axis_index]
        plane = self.section
        plane.delete("all")
        width, height = plane.winfo_width(), plane.winfo_height()
        z_min = -max(10, 2 * indenter.radius + 5 if indenter.shape == "sphere" else 12)
        z_max = max(camera.distance, NOMINAL_DISTANCE_MM) + 7
        side_span = 2 * (GEL_HALF + 4)
        scale = min((width - 60) / side_span, (height - 36) / (z_max - z_min))
        if scale <= 0:
            return
        center_x = width / 2
        z_zero = (height - (z_max - z_min) * scale) / 2 - z_min * scale

        def pixel(x, z):
            return center_x + x * scale, z_zero + z * scale

        bounds = (*pixel(-side_span / 2, z_min), *pixel(side_span / 2, z_max))
        self._section_grid(plane, pixel, z_min, z_max, side_span, axis)
        self._draw_rays(plane, pixel, bounds, reference, ideal_border, axis_index, BLUE, reference=True)
        self._draw_rays(plane, pixel, bounds, measured, observed_border, axis_index, AMBER)

        self._draw_material(plane, pixel, axis_index, -GEL_HALF, GEL_HALF)

        tip_z = 0 if self.config.planar else indenter.depth
        self._draw_indenter(plane, pixel, along, tip_z, indenter, scale, z_min)
        right = GEL_HALF + 1
        plane.create_line(*pixel(right, 0), *pixel(right, SILICONE_MM), fill=TEAL, arrow="both")
        plane.create_text(*pixel(right + 0.6, SILICONE_MM / 2), text="3 mm", fill=TEAL,
                          anchor="w", font=(FONT, 8))
        gel_text_y = pixel(-GEL_HALF + 1, SILICONE_MM + 0.7)[1]
        plane.create_text(pixel(-GEL_HALF + 1, 0)[0], gel_text_y, text="空腔", fill=MUTED,
                          anchor="nw", font=(FONT, 9))

        camera_x = (camera.shift_x, camera.shift_y)[axis_index]
        shape_name = "球头" if indenter.shape == "sphere" else "圆形平头"
        self.section_summary.set(
            f"{shape_name} R {indenter.radius:g} mm   压入 {indenter.depth:.2f} mm"
            f"   光心 {axis} {camera_x:+.2f} / Z {camera.distance:g} mm"
        )

    def _draw_contact_details(self):
        canvas = self.section
        canvas.delete("all")
        indenter = self.config.indenter
        axis = self.axis.get()
        axis_index = 0 if axis == "X" else 1
        at = (indenter.x, indenter.y)[axis_index]
        half_view = max(5.5, indenter.contact_radius + 3.0)
        low, high = at - half_view, at + half_view
        depth = 0 if self.config.planar else indenter.depth
        z_min, z_max = -max(4.5, min(8, indenter.radius + 1.5)), SILICONE_MM + depth + 1.3
        width, height = canvas.winfo_width(), canvas.winfo_height()
        local_width = width - 118
        scale = min(local_width / (2 * half_view), (height - 50) / (z_max - z_min))
        if scale <= 0:
            return
        x_origin = 28 + local_width / 2
        z_origin = 20 + (height - 44 - (z_max - z_min) * scale) / 2 - z_min * scale

        def pixel(x, z):
            return x_origin + (x - at) * scale, z_origin + z * scale

        tick = 2 if half_view < 10 else 5
        for x in range(tick * int(np.ceil(low / tick)), int(high) + 1, tick):
            canvas.create_line(*pixel(x, z_min), *pixel(x, z_max), fill=GRID)
            canvas.create_text(*pixel(x, z_max), text=str(x), fill=MUTED, anchor="n", font=(FONT, 8))
        for z in range(int(np.ceil(z_min)), int(z_max) + 1):
            canvas.create_line(*pixel(low, z), *pixel(high, z), fill=GRID)
            canvas.create_text(*pixel(low, z), text=f"{z} ", fill=MUTED, anchor="e", font=(FONT, 8))
        canvas.create_text(*pixel(low, z_min), text="Z ↓ (mm)", fill=MUTED, anchor="sw", font=(FONT, 8))
        canvas.create_text(*pixel(high, z_max), text=f"{axis} → (mm)", fill=MUTED, anchor="ne", font=(FONT, 8))

        displaced, z = self._draw_material(
            canvas, pixel, axis_index, max(low, -GEL_HALF), min(high, GEL_HALF),
        )
        self._draw_tip_detail(canvas, pixel, at, depth, indenter, half_view, z_min)
        surface_x = min(displaced[-1] - 0.25, at + 0.85 * half_view)
        surface_z = np.interp(surface_x, displaced, z)
        anchor_x, surface_y = pixel(surface_x, surface_z)
        label_x = pixel(high, 0)[0] + 12
        labels = (
            (surface_y - 2, surface_y - 22, COAT, "耐磨层"),
            (surface_y, surface_y + 4, TEAL, "UV 散斑层"),
            (surface_y + scale * SILICONE_MM * 0.75, surface_y + max(27, scale * 1.9),
             "#63a69b", "透明硅胶"),
        )
        for target, label_y, color, label in labels:
            canvas.create_line(anchor_x, target, label_x - 5, label_y, fill=color,
                               arrow="first", arrowshape=(4, 5, 2))
            canvas.create_text(label_x, label_y, text=label, fill=color, anchor="w", font=(FONT, 8))

        x, y = pixel(low + 0.06 * (high - low), 0)
        _, end_y = pixel(low, depth)
        if depth:
            canvas.create_line(x, y, x, end_y, fill=TEAL, arrow="both")
        canvas.create_text(x + 4, end_y + 5, text=f"Δz {depth:.2f} mm", fill=TEAL,
                           anchor="nw", font=(FONT, 9, "bold"))
        self.section_summary.set(f"等比例放大   压头半径 {indenter.radius:g} mm   硅胶厚度 {SILICONE_MM:g} mm")

    @staticmethod
    def _draw_tip_detail(canvas, pixel, at, depth, indenter, half_view, z_min):
        radius = indenter.radius
        span = min(radius, half_view * 0.96)
        if indenter.shape == "flat":
            corners = ((at - span, max(z_min, depth - 6)), (at + span, depth))
            canvas.create_rectangle(*pixel(*corners[0]), *pixel(*corners[1]), fill="#345056", outline=TEAL, width=2)
            return
        center = depth - radius
        if center < z_min:
            span = min(span, np.sqrt(radius**2 - (z_min - center)**2))
        x = np.linspace(-span, span, 121)
        curve = np.sqrt(np.maximum(0, radius**2 - x**2))
        outer = [pixel(at + offset, z) for offset, z in zip(x, center + curve)]
        inner = [pixel(at + offset, z) for offset, z in zip(x[::-1], np.maximum(z_min, center - curve[::-1]))]
        canvas.create_polygon(*(v for point in [*outer, *inner] for v in point), fill="#345056", outline=TEAL, width=2)

    @staticmethod
    def _section_grid(plane, pixel, z_min, z_max, side_span, axis):
        x_rad = side_span / 2
        for x in range(-25, 26, 5):
            plane.create_line(*pixel(x, z_min), *pixel(x, z_max), fill=GRID)
            if x % 10 == 0:
                plane.create_text(*pixel(x, z_max), text=str(x), anchor="n", fill=MUTED, font=(FONT, 8))
        for z in range(-30, 81, 10):
            if z_min + 1 < z < z_max:
                plane.create_line(*pixel(-x_rad, z), *pixel(x_rad, z), fill=GRID)
                plane.create_text(*pixel(-x_rad - 0.7, z), text=str(z), anchor="e", fill=MUTED, font=(FONT, 8))
        x, y = pixel(-x_rad, z_min)
        plane.create_text(x, y, text="Z ↓ (mm)", anchor="w", fill=MUTED, font=(FONT, 8))
        plane.create_text(*pixel(x_rad, z_max), text=f"{axis} → (mm)", anchor="ne", fill=MUTED, font=(FONT, 8))
        plane.create_text(*pixel(x_rad, z_min), text="光路投影", anchor="e", fill=MUTED, font=(FONT, 8))

    @staticmethod
    def _draw_rays(plane, pixel, bounds, cam, border, axis, color, reference=False):
        cfg = cam.config
        center = pixel((cfg.shift_x, cfg.shift_y)[axis], cfg.distance)
        at_axis = cam.pixel_to_plane(cam.center_x, cam.center_y)
        axis_tip = pixel(float(at_axis[axis]), 0)
        values = border[np.isfinite(border).all(axis=1), axis]
        dash = (4, 3) if reference else None
        if values.size:
            for edge in (values.min(), values.max()):
                draw_clipped(plane, center, pixel(edge, 0), bounds, fill=color, dash=(3, 5), width=1)
        draw_clipped(plane, center, axis_tip, bounds, fill=color, dash=dash, width=2)
        if reference:
            plane.create_oval(center[0] - 6, center[1] - 6, center[0] + 6, center[1] + 6,
                              outline=color, width=2)
            plane.create_text(center[0] - 9, center[1] + 1, text="正视光心", fill=color,
                              anchor="e", font=(FONT, 8))
            return
        direction = np.asarray(axis_tip) - center
        if not np.isfinite(direction).all():
            direction = np.array([0, -1])
        direction = direction / max(1, np.linalg.norm(direction))
        side = np.array([-direction[1], direction[0]])
        body = (center + side * 11, center - side * 11,
                center - side * 11 - 14 * direction, center + side * 11 - 14 * direction)
        plane.create_polygon(*(v for point in body for v in point), fill="#613f2b", outline=color, width=2)
        plane.create_oval(center[0] - 3, center[1] - 3, center[0] + 3, center[1] + 3,
                          fill=color, outline="")
        plane.create_text(center[0] + 14, center[1] + 12, text="实际相机", fill=color,
                          anchor="w", font=(FONT, 8))

    @staticmethod
    def _draw_indenter(plane, pixel, middle, tip, indenter, scale, z_min):
        radius = indenter.radius
        body_height = 2 * radius if indenter.shape == "sphere" else 6
        left, top = pixel(middle - radius, tip - body_height)
        right, bottom = pixel(middle + radius, tip)
        if indenter.shape == "sphere":
            plane.create_oval(left, top, right, bottom, fill="#345056", outline=TEAL, width=2)
            text = "球头"
        else:
            plane.create_rectangle(left, top, right, bottom, fill="#345056", outline=TEAL, width=2)
            text = "平头"
        if right - left > 32 and bottom - top > 19:
            plane.create_text((left + right) / 2, (top + bottom) / 2, text=text, fill=TEXT, font=(FONT, 9))
        arrow_end = max(top + 1, pixel(middle, z_min + 1)[1] + 8)
        label_x = min(plane.winfo_width() - 26, right + max(11, scale * 1.5))
        press_line_start = max(14, arrow_end)
        plane.create_line(label_x, press_line_start, label_x, bottom - 3, fill=TEAL, arrow="last", width=2)
        if abs(tip) > 0:
            plane.create_text(label_x + 4, (press_line_start + bottom) / 2, text=f"{tip:.2f} mm",
                              fill=TEAL, anchor="w", font=(FONT, 8))

    def _draw_top(self, measured, observed_border, ideal_border):
        panel = self.top
        panel.delete("all")
        width, height = panel.winfo_width(), panel.winfo_height()
        scale = min((width - 56) / 62, (height - 58) / 62)
        if scale <= 0:
            self._top_area = None
            return
        cx, cy = width / 2, (height - 8) / 2

        def pixel(x, y):
            return cx + x * scale, cy + y * scale

        bounds = (*pixel(-31, -31), *pixel(31, 31))
        self._top_area = (cx, cy, scale, bounds)
        panel.create_rectangle(*pixel(-GEL_HALF, -GEL_HALF), *pixel(GEL_HALF, GEL_HALF),
                               fill="#172b34", outline="#46636d", width=1)
        for value in range(-30, 31, 5):
            color = "#3d5563" if value == 0 else GRID
            panel.create_line(*pixel(value, -31), *pixel(value, 31), fill=color)
            panel.create_line(*pixel(-31, value), *pixel(31, value), fill=color)
            if value % 10 == 0:
                panel.create_text(*pixel(value, 31.6), text=str(value), fill=MUTED, anchor="n", font=(FONT, 8))
                panel.create_text(*pixel(-31.8, value), text=str(value), fill=MUTED, anchor="e", font=(FONT, 8))
        panel.create_text(*pixel(-31, -32.3), text="Y ↓ (mm)", fill=MUTED, anchor="sw", font=(FONT, 8))
        panel.create_text(*pixel(31, 35), text="X → (mm)", fill=MUTED, anchor="ne", font=(FONT, 8))

        draw_border(panel, ideal_border, pixel, bounds, color=BLUE, dash=(4, 3))
        draw_border(panel, observed_border, pixel, bounds, color=AMBER)
        if not (np.isfinite(observed_border) & (np.abs(observed_border) <= 31)).all():
            panel.create_text(*pixel(31, -32.3), text="实际视野超出显示范围", fill=AMBER,
                              anchor="se", font=(FONT, 8))
        config = self.config
        x, y = config.indenter.x, config.indenter.y
        panel.create_rectangle(*pixel(-CONTACT_LIMIT, -CONTACT_LIMIT), *pixel(CONTACT_LIMIT, CONTACT_LIMIT),
                               outline="#3e5e62", dash=(2, 4))
        cam_x, cam_y = pixel(config.camera.shift_x, config.camera.shift_y)
        panel.create_oval(cam_x - 4, cam_y - 4, cam_x + 4, cam_y + 4, fill=AMBER, outline=PLOT, width=1)
        aim_x, aim_y = measured.pixel_to_plane(measured.center_x, measured.center_y)
        if np.isfinite([aim_x, aim_y]).all():
            screen_aim = pixel(float(aim_x), float(aim_y))
            if bounds[0] <= screen_aim[0] <= bounds[2] and bounds[1] <= screen_aim[1] <= bounds[3]:
                panel.create_line(cam_x, cam_y, *screen_aim, fill=AMBER, dash=(3, 4))
                panel.create_oval(screen_aim[0] - 3, screen_aim[1] - 3, screen_aim[0] + 3, screen_aim[1] + 3,
                                  outline=AMBER, width=2)

        a = config.indenter.contact_radius if config.indenter.depth else 0
        if a > 0:
            panel.create_oval(*pixel(x - a, y - a), *pixel(x + a, y + a), outline=TEAL, width=2)
        px, py = pixel(x, y)
        panel.create_line(px - 8, py, px + 8, py, fill=PLOT, width=3)
        panel.create_line(px, py - 8, px, py + 8, fill=PLOT, width=3)
        panel.create_line(px - 7, py, px + 7, py, fill=TEAL, width=1)
        panel.create_line(px, py - 7, px, py + 7, fill=TEAL, width=1)
        self.top_summary.set(f"拖动接触点   ({x:+.1f}, {y:+.1f}) mm   接触半径 {a:.2f} mm")

    def _move_contact(self, event):
        if self._top_area is None:
            return
        cx, cy, scale, (left, top, right, bottom) = self._top_area
        first = event.type == tk.EventType.ButtonPress
        if first:
            self._dragging = left <= event.x <= right and top <= event.y <= bottom
        if not self._dragging:
            return
        if event.type == tk.EventType.ButtonRelease:
            self._dragging = False
        now = monotonic()
        if event.type == tk.EventType.Motion and now - self._last_drag < 0.05:
            return
        point = (
            round(float(np.clip((event.x - cx) / scale, -CONTACT_LIMIT, CONTACT_LIMIT)), 1),
            round(float(np.clip((event.y - cy) / scale, -CONTACT_LIMIT, CONTACT_LIMIT)), 1),
        )
        if first or point != self._last_contact:
            self._last_contact = point
            self._last_drag = now
            self.on_contact_change(*point)
