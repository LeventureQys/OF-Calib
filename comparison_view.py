"""用于并排检查成像、位移和校正误差的交互视图。"""
from __future__ import annotations

import tkinter as tk
from math import hypot, radians, tan
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from simulator import NOMINAL_DISTANCE_MM, flow_image


BG = "#10171c"
CARD = "#1b252c"
CANVAS = "#0c1115"
CONTROL = "#29373f"
LINE = "#31434d"
TEXT = "#e8f0ef"
MUTED = "#a8b9bd"
TEAL = "#80dcc2"
FONT = "Microsoft YaHei UI"

MODES = {
    "overview": "图像＋光流",
    "reference": "无载图",
    "pressed": "受压图",
    "flow": "光流",
    "error": "端点误差",
}
CORRECTED_NAMES = {
    "corrected": "三项全校正",
    "lens": "去畸变",
    "tilt": "去畸变＋梯形",
    "position": "去畸变＋位置",
}
CARD_NAMES = ("理想正视", "原始相机", "三项全校正")
FLOW_SWATCHES = (
    ("#ec4747", "→"),
    ("#91db49", "↓"),
    ("#48e1e1", "←"),
    ("#8a61ef", "↑"),
)


def label(parent, text="", *, background=CARD, foreground=TEXT, size=9, bold=False, **kwargs):
    return tk.Label(
        parent, text=text, background=background, foreground=foreground,
        font=(FONT, size, "bold" if bold else "normal"), **kwargs,
    )


class LinkedViewport(tk.Canvas):
    def __init__(self, parent, view, column, layer):
        super().__init__(
            parent, width=150, height=80, background=CANVAS, borderwidth=0,
            highlightthickness=1, highlightbackground=LINE, highlightcolor=TEAL,
            takefocus=True, cursor="crosshair",
        )
        self.view = view
        self.column = column
        self.layer = layer
        self.photo = None
        self.image_item = self.create_image(0, 0, anchor="nw")
        self.display_rect = None
        self.drag_start = None
        self.drag_latest = None
        self.dragged = False

        self.bind("<Configure>", lambda _event: view.schedule_render())
        self.bind("<Motion>", self._follow)
        self.bind("<Leave>", lambda _event: view.set_hover(None))
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._pan)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<MouseWheel>", lambda event: self._wheel(event, int(event.delta > 0)))
        self.bind("<Button-4>", lambda event: self._wheel(event, 1))
        self.bind("<Button-5>", lambda event: self._wheel(event, 0))
        self.bind("<Home>", lambda _event: view.reset_view())
        self.bind("<Escape>", self._escape)
        self.bind("<plus>", lambda _event: view.zoom_to(view.zoom * 1.25))
        self.bind("<minus>", lambda _event: view.zoom_to(view.zoom / 1.25))
        for key, dx, dy in (("Left", -1, 0), ("Right", 1, 0), ("Up", 0, -1), ("Down", 0, 1)):
            self.bind(f"<{key}>", lambda event, dx=dx, dy=dy: view.step_probe(dx, dy, event.state & 1))

    def display(self, pixels, bounds, zoom):
        width, height = self.winfo_width() - 4, self.winfo_height() - 4
        if width < 4 or height < 4:
            return
        aspect = pixels.width / pixels.height
        tile_width = min(width, round(height * aspect))
        tile_height = min(height, round(width / aspect))
        if min(tile_width, tile_height) < 1:
            return
        left = (self.winfo_width() - tile_width) / 2
        top = (self.winfo_height() - tile_height) / 2
        sampling = Image.Resampling.NEAREST if zoom >= 2 else Image.Resampling.BILINEAR
        tile = pixels.resize((tile_width, tile_height), resample=sampling, box=bounds)
        self.photo = ImageTk.PhotoImage(tile, master=self)
        self.coords(self.image_item, left, top)
        self.itemconfigure(self.image_item, image=self.photo)
        self.display_rect = left, top, tile_width, tile_height, bounds

    def source_position(self, x, y):
        if self.display_rect is None:
            return None
        left, top, width, height, (x0, y0, x1, y1) = self.display_rect
        fx, fy = (x - left) / width, (y - top) / height
        if 0 <= fx < 1 and 0 <= fy < 1:
            return x0 + fx * (x1 - x0), y0 + fy * (y1 - y0), fx, fy
        return None

    def draw_probe(self, point, locked):
        self.delete("probe")
        if point is None or self.display_rect is None:
            return
        left, top, width, height, (x0, y0, x1, y1) = self.display_rect
        x, y = point
        if not (x0 <= x + .5 <= x1 and y0 <= y + .5 <= y1):
            return
        cx = left + (x + .5 - x0) * width / (x1 - x0)
        cy = top + (y + .5 - y0) * height / (y1 - y0)
        color = TEAL if locked else "#f0f7f7"
        for line in (
            (max(left, cx - 11), cy, min(left + width, cx + 11), cy),
            (cx, max(top, cy - 11), cx, min(top + height, cy + 11)),
        ):
            self.create_line(*line, fill=CANVAS, width=3, tags="probe")
            self.create_line(*line, fill=color, width=1, tags="probe")

    def draw_vectors(self, stage, scale, visible):
        self.delete("vectors")
        if not visible or self.display_rect is None:
            return
        left, top, width, height, (x0, y0, x1, y1) = self.display_rect
        nx, ny = max(1, width // 31), max(1, height // 31)
        for fy in (np.arange(ny) + .5) / ny:
            y = int(y0 + fy * (y1 - y0))
            for fx in (np.arange(nx) + .5) / nx:
                x = int(x0 + fx * (x1 - x0))
                u, v = stage.flow[y, x]
                magnitude = hypot(u, v)
                if not stage.valid[y, x] or magnitude < 0.15:
                    continue
                length = min(magnitude / scale, 1.0) * 14
                if length < 3:
                    continue
                cx = left + (x + .5 - x0) * width / (x1 - x0)
                cy = top + (y + .5 - y0) * height / (y1 - y0)
                dx, dy = length * u / magnitude, length * v / magnitude
                line = (cx - dx / 2, cy - dy / 2, cx + dx / 2, cy + dy / 2)
                self.create_line(*line, fill=CANVAS, width=3, arrow=tk.LAST, tags="vectors")
                self.create_line(
                    *line, fill=TEXT, width=1, arrow=tk.LAST, arrowshape=(3, 4, 2), tags="vectors"
                )

    def _escape(self, _event):
        if self.view.locked:
            self.view.clear_probe()
            return "break"

    def _follow(self, event):
        position = self.source_position(event.x, event.y)
        self.view.set_hover(None if position is None else (int(position[0]), int(position[1])))

    def _press(self, event):
        self.focus_set()
        self.dragged = False
        self.drag_start = self.drag_latest = event.x, event.y

    def _pan(self, event):
        if self.drag_start is None or self.display_rect is None:
            return
        self.dragged |= hypot(event.x - self.drag_start[0], event.y - self.drag_start[1]) > 4
        if self.dragged:
            _, _, width, height, (x0, y0, x1, y1) = self.display_rect
            self.view.pan(
                (self.drag_latest[0] - event.x) * (x1 - x0) / width,
                (self.drag_latest[1] - event.y) * (y1 - y0) / height,
            )
            self.drag_latest = event.x, event.y

    def _release(self, event):
        if not self.dragged:
            position = self.source_position(event.x, event.y)
            if position is not None:
                self.view.probe_pixel(int(position[0]), int(position[1]))
        self.drag_start = self.drag_latest = None

    def _wheel(self, event, direction):
        step = 1.25 if direction else 1 / 1.25
        self.view.zoom_to(self.view.zoom * step, anchor=self.source_position(event.x, event.y))
        return "break"


class ComparisonView(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, background=BG)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        self.result = None
        self.mode = "overview"
        self.stage_key = "corrected"
        self.zoom = 1.0
        self.center = (0.0, 0.0)
        self.probe = None
        self.locked = False
        self.updated_draw = None
        self.images = {}
        self.errors = {}
        self.error_scale = 1.0
        self.outline = None
        self.canvases = {}
        self.buttons = {}
        self.cards = []
        self.card_names = []
        self.focus_buttons = []
        self.focus_column = None
        self.overlay_labels = []
        self.card_readouts = []
        self.legend_boxes = []
        self.roi_enabled = tk.BooleanVar(self, value=False)
        self.roi_enabled.trace_add("write", lambda *_: self.schedule_render())
        self.vectors_enabled = tk.BooleanVar(self, value=False)
        self.vectors_enabled.trace_add("write", self._toggle_vectors)
        self.stage_name = tk.StringVar(self, value=CORRECTED_NAMES[self.stage_key])
        self.zoom_text = tk.StringVar(self, value="100%")
        self.probe_text = tk.StringVar(self, value="单击图像以锁定像素坐标")
        self.legend_text = tk.StringVar(self, value="")

        self._build_toolbar()
        self._build_gallery()
        self._build_readout()
        self._update_layout()

    def _build_toolbar(self):
        bar = tk.Frame(self, bg=BG)
        bar.grid(row=0, column=0, sticky="ew")
        for column, (mode, name) in enumerate(MODES.items()):
            button = tk.Button(
                bar, text=name, command=lambda key=mode: self.display_mode(key), borderwidth=0,
                font=(FONT, 9), padx=7, pady=4, cursor="hand2", activebackground=TEAL,
                activeforeground=BG, highlightbackground=LINE,
            )
            button.grid(row=0, column=column, padx=(0, 3), sticky="w")
            self.buttons[mode] = button
        bar.columnconfigure(len(MODES), weight=1)
        label(bar, "校正阶段", background=BG, foreground=MUTED).grid(row=0, column=6, padx=(3, 5))
        stages = ttk.Combobox(
            bar, width=13, state="readonly", textvariable=self.stage_name,
            values=list(CORRECTED_NAMES.values()), font=(FONT, 9),
        )
        stages.grid(row=0, column=7)
        stages.bind("<<ComboboxSelected>>", self._choose_stage)

        tools = tk.Frame(self, bg=BG)
        tools.grid(row=1, column=0, sticky="ew", pady=(4, 6))
        roi = tk.Checkbutton(
            tools, text="公共 ROI", variable=self.roi_enabled,
            background=BG, foreground=TEXT, activebackground=BG, activeforeground=TEAL,
            selectcolor=CONTROL, font=(FONT, 9), cursor="hand2", borderwidth=0,
        )
        roi.pack(side=tk.LEFT, padx=(0, 8))
        self.vectors_check = tk.Checkbutton(
            tools, text="位移箭头", variable=self.vectors_enabled,
            background=BG, foreground=TEXT, activebackground=BG, activeforeground=TEAL,
            selectcolor=CONTROL, disabledforeground="#72838a", font=(FONT, 9), cursor="hand2", borderwidth=0,
        )
        self.vectors_check.pack(side=tk.LEFT, padx=(0, 8))
        fit = tk.Button(
            tools, text="适合窗口", command=self.reset_view, background=CONTROL, foreground=TEXT,
            activebackground=TEAL, activeforeground=BG, font=(FONT, 8), borderwidth=0, padx=6,
        )
        fit.pack(side=tk.LEFT)
        label(tools, textvariable=self.zoom_text, background=BG, foreground=TEAL, size=9, width=6).pack(side=tk.LEFT)
        self.legend = tk.Frame(tools, bg=BG)
        self.legend.pack(side=tk.RIGHT)
        label(self.legend, textvariable=self.legend_text, background=BG, foreground=MUTED, size=8).pack(side=tk.RIGHT)
        for _ in range(len(FLOW_SWATCHES)):
            chip = label(self.legend, background=BG, size=10, width=2, bold=True)
            self.legend_boxes.append(chip)

    def _build_gallery(self):
        gallery = tk.Frame(self, bg=BG)
        gallery.grid(row=2, column=0, sticky="nsew")
        gallery.rowconfigure(0, weight=1)
        self.gallery = gallery
        for gap in (1, 3):
            gallery.columnconfigure(gap, minsize=6)
        for column, name in enumerate(CARD_NAMES):
            gallery.columnconfigure(column * 2, weight=1, uniform="compare")
            card = tk.Frame(gallery, background=CARD, padx=6, pady=5)
            card.grid(row=0, column=column * 2, sticky="nsew")
            card.columnconfigure(0, weight=1)
            self.cards.append(card)
            header = tk.Frame(card, bg=CARD)
            header.grid(row=0, column=0, sticky="ew", pady=(0, 4))
            title = label(header, name, size=10, bold=True, foreground=TEAL if column == 2 else TEXT)
            title.pack(side=tk.LEFT)
            self.card_names.append(title)
            expand = tk.Button(
                header, text="放大", command=lambda index=column: self._toggle_card(index),
                font=(FONT, 8), borderwidth=0, padx=6, background=CONTROL, foreground=TEXT,
                activebackground=TEAL, activeforeground=BG, cursor="hand2",
            )
            expand.pack(side=tk.RIGHT)
            self.focus_buttons.append(expand)
            for row, layer in ((1, "primary"), (3, "secondary")):
                viewport = LinkedViewport(card, self, column, layer)
                viewport.grid(row=row, column=0, sticky="nsew")
                self.canvases[column, layer] = viewport
                card.rowconfigure(row, weight=1, uniform=f"layer_{column}")
            side = label(card, "无载 → 受压光流", foreground=MUTED, size=8)
            side.grid(row=2, column=0, sticky="w", pady=(4, 2))
            self.overlay_labels.append(side)

    def _toggle_card(self, column):
        self.focus_card(None if column == self.focus_column else column)

    def focus_card(self, column):
        if column not in (None, 0, 1, 2):
            raise ValueError("影像栏必须为 0、1、2 或 None")
        self.focus_column = column
        for gap in (1, 3):
            self.gallery.columnconfigure(gap, minsize=6 if column is None else 0)
        for index, (card, expand) in enumerate(zip(self.cards, self.focus_buttons)):
            visible = column in (None, index)
            self.gallery.columnconfigure(index * 2, weight=int(visible), uniform="compare" if column is None else "")
            if visible:
                card.grid()
            else:
                card.grid_remove()
            expand.configure(text="并排" if index == column else "放大")
        self.schedule_render()

    def _build_readout(self):
        bar = tk.Frame(self, bg=CARD, padx=6, pady=4)
        bar.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        label(bar, textvariable=self.probe_text, foreground=TEAL, bold=True).grid(
            row=0, column=0, columnspan=3, sticky="ew", pady=(0, 2)
        )
        for column in range(3):
            bar.columnconfigure(column, weight=1, uniform="readout")
            value = tk.StringVar(self, value="—")
            self.card_readouts.append(value)
            label(bar, textvariable=value, size=8, foreground=MUTED, width=1, justify="center").grid(
                row=1, column=column, sticky="ew", padx=(0, 6 if column < 2 else 0)
            )

    def _choose_stage(self, _event):
        key = next(key for key, label in CORRECTED_NAMES.items() if label == self.stage_name.get())
        self.select_stage(key)

    def display_mode(self, mode):
        if mode not in MODES:
            raise ValueError(f"未知影像视图 {mode}")
        self.mode = mode
        self._update_layout()

    def select_stage(self, stage):
        self.stage_name.set(CORRECTED_NAMES[stage])
        self.stage_key = stage
        self.card_names[2].configure(text=CORRECTED_NAMES[stage])
        self.schedule_render()

    def _update_layout(self):
        overview = self.mode == "overview"
        self.vectors_check.configure(state="normal" if self.mode in ("overview", "flow") else "disabled")
        for mode, button in self.buttons.items():
            selected = mode == self.mode
            button.configure(background=TEAL if selected else CONTROL, foreground=BG if selected else TEXT)
        for column, (card, caption) in enumerate(zip(self.cards, self.overlay_labels)):
            viewport = self.canvases[column, "secondary"]
            if overview:
                caption.grid()
                viewport.grid()
            else:
                caption.grid_remove()
                viewport.grid_remove()
            card.rowconfigure(3, weight=int(overview), uniform=f"layer_{column}" if overview else "")
        self._update_legend()
        self.schedule_render()

    def _toggle_vectors(self, *_):
        self._update_legend()
        self.schedule_render()

    def _update_legend(self):
        for chip in self.legend_boxes:
            chip.pack_forget()
        if self.mode in ("overview", "flow"):
            value = "—" if self.result is None else f"{self.result.flow_scale:.2f} px"
            description = "亮度与箭长上限" if self.vectors_enabled.get() else "亮度上限"
            self.legend_text.set(f"颜色表示方向 · {description} {value}")
            swatches = FLOW_SWATCHES
        elif self.mode == "error":
            value = "—" if self.result is None else f"{self.error_scale:.2f} px"
            self.legend_text.set(f"端点误差 0 – {value} · 公共 ROI")
            rgb = cv2.applyColorMap(np.array([[0, 70, 160, 255]], dtype=np.uint8), cv2.COLORMAP_TURBO)[0]
            swatches = tuple((f"#{r:02x}{g:02x}{b:02x}", "■") for b, g, r in rgb)
        else:
            self.legend_text.set("亮度为散斑灰度 · 黑色可包含视场外区域")
            return
        for chip, (color, text) in reversed(tuple(zip(self.legend_boxes, swatches))):
            chip.configure(text=text, fg=color)
            chip.pack(side=tk.RIGHT)

    @property
    def _stage_keys(self):
        return "baseline", "raw", self.stage_key

    def show(self, result):
        previous_size = None if self.result is None else self.result.mask.shape
        self.result = result
        if previous_size != result.mask.shape:
            self.reset_view()
            self.clear_probe()
        self.images.clear()
        baseline = result.stages["baseline"].flow
        self.errors = {
            key: np.linalg.norm(stage.flow - baseline, axis=2) for key, stage in result.stages.items()
        }
        self.error_scale = 0.05
        if result.mask.any():
            self.error_scale = max(
                self.error_scale,
                *(float(np.percentile(error[result.mask], 98)) for error in self.errors.values()),
            )
        pixel_mask = result.mask.astype(np.uint8)
        self.outline = result.mask & ~cv2.erode(
            pixel_mask, np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_CONSTANT, borderValue=0,
        ).astype(bool)
        self._update_legend()
        self.schedule_render()

    def _cached_image(self, stage_key, kind, with_roi):
        cache_key = stage_key, kind, with_roi
        if cache_key in self.images:
            return self.images[cache_key]
        stage = self.result.stages[stage_key]
        if with_roi:
            pixels = np.array(self._cached_image(stage_key, kind, False).convert("RGB"))
            if kind != "error":
                pixels[self.outline] = (146, 247, 220)
        elif kind == "flow":
            pixels = flow_image(stage.flow, self.result.flow_scale, stage.valid)
        elif kind == "error":
            indexed = np.clip(self.errors[stage_key] * (255 / self.error_scale), 0, 255).astype(np.uint8)
            pixels = cv2.cvtColor(cv2.applyColorMap(indexed, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
            pixels[~self.result.mask] = (15, 22, 27)
        else:
            pixels = getattr(stage, kind)
        image = Image.fromarray(pixels)
        self.images[cache_key] = image
        return image

    def schedule_render(self):
        if self.updated_draw is None:
            self.updated_draw = self.after(16, self._render)

    def _bounds(self):
        height, width = self.result.mask.shape
        half_width, half_height = width / (2 * self.zoom), height / (2 * self.zoom)
        x, y = self.center
        x = min(max(x, half_width), width - half_width)
        y = min(max(y, half_height), height - half_height)
        self.center = x, y
        return (
            max(0.0, x - half_width), max(0.0, y - half_height),
            min(float(width), x + half_width), min(float(height), y + half_height),
        )

    def _render(self):
        self.updated_draw = None
        if self.result is None:
            return
        bounds = self._bounds()
        overlay = self.roi_enabled.get() and self.mode != "error"
        for column, stage_key in enumerate(self._stage_keys):
            if self.focus_column not in (None, column):
                continue
            stage = self.result.stages[stage_key]
            top_kind = "pressed" if self.mode == "overview" else self.mode
            viewport = self.canvases[column, "primary"]
            viewport.display(self._cached_image(stage_key, top_kind, overlay), bounds, self.zoom)
            viewport.draw_vectors(stage, self.result.flow_scale, self.mode == "flow" and self.vectors_enabled.get())
            if self.mode == "overview":
                secondary = self.canvases[column, "secondary"]
                secondary.display(self._cached_image(stage_key, "flow", overlay), bounds, self.zoom)
                secondary.draw_vectors(stage, self.result.flow_scale, self.vectors_enabled.get())
        self._update_probe()

    def zoom_to(self, factor, *, anchor=None):
        if self.result is None:
            return
        self.zoom = min(max(float(factor), 1.0), 8.0)
        if anchor is not None:
            x, y, fx, fy = anchor
            height, width = self.result.mask.shape
            self.center = x + (.5 - fx) * width / self.zoom, y + (.5 - fy) * height / self.zoom
        self._bounds()
        self.zoom_text.set(f"{self.zoom:.0%}")
        self.schedule_render()

    def pan(self, dx, dy):
        self.center = self.center[0] + dx, self.center[1] + dy
        self._bounds()
        self.schedule_render()

    def reset_view(self):
        if self.result is not None:
            height, width = self.result.mask.shape
            self.center = width / 2, height / 2
        self.zoom_to(1.0)

    def set_hover(self, point):
        if not self.locked and point != self.probe:
            self.probe = point
            self._update_probe()

    def probe_pixel(self, x, y):
        if self.result is None:
            return
        height, width = self.result.mask.shape
        self.probe = min(max(int(x), 0), width - 1), min(max(int(y), 0), height - 1)
        self.locked = True
        self._update_probe()

    def clear_probe(self):
        self.probe = None
        self.locked = False
        self._update_probe()

    def step_probe(self, dx, dy, coarse):
        if self.result is not None:
            x, y = self.probe if self.probe is not None else self.center
            step = 10 if coarse else 1
            self.probe_pixel(x + dx * step, y + dy * step)

    def _update_probe(self):
        for viewport in self.canvases.values():
            viewport.draw_probe(self.probe, self.locked)
        if self.result is None or self.probe is None:
            self.probe_text.set("滚轮缩放 · 拖动平移 · 单击锁定 · Esc 解锁")
            for value in self.card_readouts:
                value.set("—")
            return

        x, y = self.probe
        height, width = self.result.mask.shape
        mm_per_px = (
            2 * NOMINAL_DISTANCE_MM * tan(radians(self.result.config.camera.fov_x) / 2) / width
        )
        ref_x, ref_y = (x - (width - 1) / 2) * mm_per_px, (y - (height - 1) / 2) * mm_per_px
        inside = bool(self.result.mask[y, x])
        roi = "公共 ROI 内" if inside else "公共 ROI 外"
        action = "已锁定 · Esc 解锁" if self.locked else "单击锁定"
        self.probe_text.set(
            f"像素 ({x}, {y})  ·  基线平面 ({ref_x:+.2f}, {ref_y:+.2f}) mm  ·  {roi}  ·  {action}"
        )
        for key, value in zip(self._stage_keys, self.card_readouts):
            stage = self.result.stages[key]
            if not stage.valid[y, x]:
                value.set("此阶段无有效光流")
                continue
            u, v = stage.flow[y, x]
            shift = f"u {u:+.2f}  v {v:+.2f} px"
            epe = f"误差 {self.errors[key][y, x]:.2f} px" if inside else "误差 —"
            intensity = f"灰度 {stage.reference[y, x]} → {stage.pressed[y, x]}"
            value.set(f"{shift}  ·  {epe}\n{intensity}")
