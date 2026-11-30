"""交互查看压头、成像几何和校正后的视触觉光流。"""

from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
from PIL import ImageGrab

from batch_experiment import CAMERAS, IDEAL
from comparison_view import ComparisonView
from geometry_view import GeometryView
from simulator import CameraConfig, ExperimentConfig, IndenterConfig, run_experiment


BACKGROUND = "#10171c"
SURFACE = "#1b252c"
CONTROL = "#29373f"
LINE = "#31434d"
FOREGROUND = "#e8f0ef"
MUTED = "#a8b9bd"
ACCENT = "#80dcc2"
ERROR = "#ffaf99"
FONT = "Microsoft YaHei UI"

SHAPES = {"sphere": "球形压头", "flat": "圆形平头"}
PRESETS = {
    "默认组合误差": CAMERAS["combined"],
    "理想正视": IDEAL,
    "轻微组合误差": CAMERAS["near"],
    "仅镜头畸变": CAMERAS["lens"],
    "仅相机倾角": CAMERAS["tilt"],
    "仅相机位置": CAMERAS["position"],
    "严重组合误差": CAMERAS["stress"],
}
CUSTOM = "自定义相机"
VIEW_NAMES = {"structure": "传感器结构", "comparison": "图像与光流"}
INDENTER_FIELDS = (
    ("depth", "压入深度", "mm", 0, 2, 0.05),
    ("radius", "压头半径", "mm", 1, 15, 0.5),
    ("x", "接触中心 X", "mm", -12, 12, 0.5),
    ("y", "接触中心 Y", "mm", -12, 12, 0.5),
)
CAMERA_FIELDS = (
    ("shift_x", "光心偏移 X", "mm", -15, 15, 0.5),
    ("shift_y", "光心偏移 Y", "mm", -15, 15, 0.5),
    ("distance", "光心距离", "mm", 15, 70, 1),
    ("tilt_x", "绕 X 轴旋转", "°", -35, 35, 1),
    ("tilt_y", "绕 Y 轴旋转", "°", -35, 35, 1),
    ("roll", "绕光轴旋转", "°", -60, 60, 1),
    ("fov_x", "水平视场角", "°", 25, 100, 1),
    ("k1", "径向系数 k₁", "", -1 / 3, 0.35, 0.01),
    ("k2", "径向系数 k₂", "", -0.03, 0.15, 0.01),
)
STAGES = {
    "raw": "原始相机",
    "lens": "仅去畸变",
    "tilt": "去畸变＋梯形",
    "position": "去畸变＋位置",
    "corrected": "三项全校正",
}
METRICS = (
    ("cosine", "全场余弦", ".4f"),
    ("direction_cosine", "方向余弦", ".4f"),
    ("epe_px", "平均 EPE (px)", ".3f"),
    ("p95_epe_px", "P95 EPE (px)", ".3f"),
    ("magnitude_ratio", "幅值比", ".3f"),
    ("coverage", "共同覆盖率", ".1%"),
)


def label(parent, text="", *, bg=SURFACE, fg=FOREGROUND, size=10, bold=False, **options):
    font = (FONT, size, "bold") if bold else (FONT, size)
    return tk.Label(parent, text=text, background=bg, foreground=fg, font=font, **options)


def button(parent, text, command, *, primary=False):
    fg, bg = (BACKGROUND, ACCENT) if primary else (FOREGROUND, CONTROL)
    return tk.Button(
        parent, text=text, command=command, background=bg, foreground=fg,
        activebackground="#a1e5d2" if primary else LINE, activeforeground=fg,
        font=(FONT, 10), borderwidth=0, highlightthickness=0,
        padx=11, pady=5, cursor="hand2",
    )


class SimulatorWindow:
    def __init__(self, root, config):
        self.root = root
        self.initial_config = config
        self.view = "structure"
        self.presenting = False
        self.ready_config = None
        self.requested_config = None
        self.running_config = None
        self.future = None
        self.update_id = None
        self.poll_id = None
        self.export_id = None
        self.setting_fields = False
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tactile-simulation")
        self.fields = {}
        self.metric_values = {}
        self.shape = tk.StringVar(root)
        self.preset = tk.StringVar(root)
        self.status = tk.StringVar(root, value="正在生成默认工况…")
        self.summary = tk.StringVar(root)

        root.title("视触觉仿真器")
        root.configure(background=BACKGROUND)
        root.minsize(1050, 660)
        width = min(1510, max(1050, root.winfo_screenwidth() - 65))
        height = min(950, max(660, root.winfo_screenheight() - 108))
        root.geometry(f"{width}x{height}")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<F11>", self.toggle_presentation)
        root.bind("<Escape>", self.exit_presentation)
        root.bind("<Control-s>", self.export_view)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(1, weight=1)

        self._style()
        self._header()
        self._controls()
        self._workspaces()
        self._footer()
        self._set_config(config)
        for variable in (self.shape, *self.fields.values()):
            variable.trace_add("write", self._schedule_update)
        self.select_view("structure")
        self.request_update()

    def _style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        options = {
            "fieldbackground": CONTROL, "background": CONTROL, "foreground": FOREGROUND,
            "bordercolor": LINE, "darkcolor": CONTROL, "lightcolor": CONTROL, "arrowcolor": FOREGROUND,
        }
        style.configure("TCombobox", padding=(6, 3), **options)
        style.map("TCombobox", fieldbackground=[("readonly", CONTROL)],
                  foreground=[("readonly", FOREGROUND)], selectbackground=[("readonly", CONTROL)],
                  selectforeground=[("readonly", FOREGROUND)])
        style.configure("TSpinbox", padding=(4, 1), insertcolor=FOREGROUND, **options)
        style.configure("Controls.Vertical.TScrollbar", width=12, troughcolor=SURFACE, **options)
        style.configure("Depth.Horizontal.TScale", troughcolor=CONTROL,
                        background=ACCENT, bordercolor=SURFACE, lightcolor=ACCENT, darkcolor=ACCENT)
        self.root.option_add("*TCombobox*Listbox.background", CONTROL)
        self.root.option_add("*TCombobox*Listbox.foreground", FOREGROUND)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.root.option_add("*TCombobox*Listbox.selectForeground", BACKGROUND)
        self.root.option_add("*TCombobox*Listbox.font", (FONT, 10))

    def _header(self):
        header = tk.Frame(self.root, bg=BACKGROUND)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(10, 11))
        label(header, "视触觉仿真器", bg=BACKGROUND, size=18, bold=True).pack(side="left", padx=(0, 19))
        self.tabs = {}
        for key, title in VIEW_NAMES.items():
            tab = button(header, title, lambda view=key: self.select_view(view))
            tab.pack(side="left", padx=(0, 5))
            self.tabs[key] = tab
        self.presentation_button = button(header, "全屏演示  F11", self.toggle_presentation)
        self.presentation_button.pack(side="right", padx=(7, 0))
        button(header, "导出画面  Ctrl+S", self.export_view).pack(side="right")

    def _controls(self):
        self.sidebar = tk.Frame(self.root, bg=SURFACE)
        self.sidebar.grid(row=1, column=0, sticky="nsew", padx=(16, 11), pady=(0, 7))
        self.sidebar.rowconfigure(0, weight=1)
        self.sidebar.columnconfigure(0, weight=1)

        scroll = ttk.Scrollbar(self.sidebar, orient="vertical", style="Controls.Vertical.TScrollbar")
        track = tk.Canvas(self.sidebar, bg=SURFACE, width=244, highlightthickness=0,
                          yscrollcommand=scroll.set)
        track.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        scroll.configure(command=track.yview)
        panel = tk.Frame(track, bg=SURFACE, padx=12, pady=8)
        child = track.create_window((0, 0), window=panel, anchor="nw")

        def fit_sidebar(_event):
            track.itemconfigure(child, width=track.winfo_width())
            track.configure(scrollregion=track.bbox(child))
            if panel.winfo_reqheight() > track.winfo_height():
                scroll.grid()
            else:
                scroll.grid_remove()
                track.yview_moveto(0)

        track.bind("<Configure>", fit_sidebar)
        panel.bind("<Configure>", fit_sidebar)

        def scroll_controls(event):
            if panel.winfo_height() > track.winfo_height():
                track.yview_scroll(-int(event.delta / 120), "units")
                return "break"
            return None

        def bind_scroll(widget):
            widget.bind("<MouseWheel>", scroll_controls, add="+")
            for child_widget in widget.winfo_children():
                bind_scroll(child_widget)

        panel.columnconfigure(0, weight=1)
        self._section(panel, 0, "接触与压入")
        selector = ttk.Combobox(panel, state="readonly", textvariable=self.shape,
                                values=tuple(SHAPES.values()), font=(FONT, 10))
        selector.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 3))
        self._spinbox(panel, 2, INDENTER_FIELDS[0])
        self.depth_slider = ttk.Scale(
            panel, style="Depth.Horizontal.TScale", from_=0, to=2,
            command=self._change_depth, takefocus=True,
        )
        self.depth_slider.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        for row, spec in enumerate(INDENTER_FIELDS[1:], 4):
            self._spinbox(panel, row, spec)

        self._section(panel, 7, "相机装配与畸变")
        self.preset_box = ttk.Combobox(panel, state="readonly", textvariable=self.preset,
                                       values=tuple(PRESETS), font=(FONT, 10))
        self.preset_box.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        self.preset_box.bind("<<ComboboxSelected>>", self._select_preset)
        for row, spec in enumerate(CAMERA_FIELDS, 9):
            self._spinbox(panel, row, spec)

        actions = tk.Frame(panel, bg=SURFACE)
        actions.grid(row=18, column=0, columnspan=2, sticky="ew", pady=(9, 1))
        button(actions, "运行仿真", self.request_update, primary=True).pack(side="left")
        button(actions, "恢复默认", self._reset).pack(side="right")
        bind_scroll(panel)

    def _section(self, panel, row, text):
        label(panel, text, fg=ACCENT, bold=True).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(5, 4)
        )

    def _spinbox(self, panel, row, spec):
        key, name, unit, lower, upper, step = spec
        value = self.fields[key] = tk.StringVar(self.root)
        title = f"{name}  ({unit})" if unit else name
        label(panel, title, size=9).grid(row=row, column=0, sticky="w", padx=(0, 6))
        box = ttk.Spinbox(panel, from_=lower, to=upper, increment=step, textvariable=value,
                          font=(FONT, 9), justify="right", width=8)
        box.grid(row=row, column=1, sticky="e", pady=1)
        box.bind("<Return>", lambda event: self.request_update())

    def _workspaces(self):
        self.workspace = tk.Frame(self.root, bg=BACKGROUND)
        self.workspace.grid(row=1, column=1, sticky="nsew", padx=(0, 16), pady=(0, 7))
        self.workspace.rowconfigure(0, weight=1)
        self.workspace.columnconfigure(0, weight=1)

        structure = self.geometry_view = GeometryView(self.workspace, self._move_contact)
        structure.grid(row=0, column=0, sticky="nsew")
        comparison = tk.Frame(self.workspace, bg=BACKGROUND)
        comparison.rowconfigure(0, weight=1)
        comparison.columnconfigure(0, weight=1)
        self.comparison_view = ComparisonView(comparison)
        self.comparison_view.grid(row=0, column=0, sticky="nsew")
        self._metrics(comparison)
        comparison.grid(row=0, column=0, sticky="nsew")
        self.views = {"structure": structure, "comparison": comparison}

    def _metrics(self, parent):
        table = tk.Frame(parent, bg=SURFACE, padx=9, pady=4)
        table.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        table.columnconfigure(0, weight=1)
        label(table, "相对正视基线 · 公共有效区域", size=9, bold=True).grid(row=0, column=0, sticky="w")
        for column, (_, text, _) in enumerate(METRICS, 1):
            table.columnconfigure(column, weight=1)
            label(table, text, fg=MUTED, size=9, anchor="e", padx=4).grid(row=0, column=column, sticky="ew")
        for row, (stage, title) in enumerate(STAGES.items(), 1):
            bg, fg = (CONTROL, ACCENT) if stage == "corrected" else (SURFACE, FOREGROUND)
            label(table, title, bg=bg, fg=fg, size=9, anchor="w", padx=4).grid(row=row, column=0, sticky="ew")
            for column, (key, _, _) in enumerate(METRICS, 1):
                value = self.metric_values[stage, key] = tk.StringVar(self.root, value="—")
                label(table, bg=bg, fg=fg, size=9, anchor="e", padx=4, textvariable=value).grid(
                    row=row, column=column, sticky="ew"
                )

    def _footer(self):
        footer = tk.Frame(self.root, bg=BACKGROUND)
        footer.grid(row=2, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 8))
        self.status_label = label(footer, bg=BACKGROUND, fg=MUTED, size=9, anchor="w",
                                  textvariable=self.status)
        self.status_label.pack(side="left")
        label(footer, bg=BACKGROUND, fg=MUTED, size=9, anchor="e", textvariable=self.summary).pack(side="right")

    def select_view(self, view):
        self.view = view
        for key, widget in self.views.items():
            if key == view:
                widget.grid()
                widget.tkraise()
            else:
                widget.grid_remove()
            fg, bg = (BACKGROUND, ACCENT) if key == view else (FOREGROUND, CONTROL)
            self.tabs[key].configure(background=bg, foreground=fg, activeforeground=fg)

    def _set_config(self, config):
        self.setting_fields = True
        self.shape.set(SHAPES[config.indenter.shape])
        for key, *_ in INDENTER_FIELDS:
            self.fields[key].set(str(getattr(config.indenter, key)))
        self.depth_slider.set(config.indenter.depth)
        self._set_camera_values(config.camera)
        self.setting_fields = False

    def _set_camera_values(self, camera):
        for key, *_ in CAMERA_FIELDS:
            self.fields[key].set(str(getattr(camera, key)))
        self.preset.set(next((name for name, preset in PRESETS.items() if camera == preset), CUSTOM))

    def _reset(self):
        self._set_config(ExperimentConfig(width=self.initial_config.width, height=self.initial_config.height))
        self.request_update()

    def _select_preset(self, _event):
        selected = self.preset.get()
        if selected in PRESETS:
            self.setting_fields = True
            self._set_camera_values(PRESETS[selected])
            self.setting_fields = False
            self.request_update()

    def _change_depth(self, text):
        if not self.setting_fields:
            self.fields["depth"].set(f"{float(text):.2f}")

    def _move_contact(self, x, y):
        self.setting_fields = True
        self.fields["x"].set(f"{x:.2f}")
        self.fields["y"].set(f"{y:.2f}")
        self.setting_fields = False
        self._schedule_update(delay=45)

    def _schedule_update(self, *_, delay=155):
        if self.setting_fields:
            return
        if self.update_id is not None:
            self.root.after_cancel(self.update_id)
        self.update_id = self.root.after(delay, self.request_update)

    def _read_values(self, specs):
        values = {}
        for key, name, unit, lower, upper, _ in specs:
            try:
                value = float(self.fields[key].get())
            except ValueError:
                raise ValueError(f"{name}需要填写数值。") from None
            if not lower <= value <= upper:
                raise ValueError(f"{name}范围为 {lower:.5g} 至 {upper:g} {unit}。")
            values[key] = value
        return values

    def request_update(self):
        if self.update_id is not None:
            self.root.after_cancel(self.update_id)
            self.update_id = None
        try:
            shape = next(key for key, title in SHAPES.items() if title == self.shape.get())
            indenter = IndenterConfig(shape=shape, **self._read_values(INDENTER_FIELDS))
            camera = CameraConfig(**self._read_values(CAMERA_FIELDS))
        except ValueError as error:
            self.requested_config = None
            self._set_status(str(error), error=True)
            return
        config = ExperimentConfig(
            camera, indenter, self.initial_config.width, self.initial_config.height, self.initial_config.planar
        )
        self.setting_fields = True
        self.depth_slider.set(indenter.depth)
        self.preset.set(next((name for name, preset in PRESETS.items() if camera == preset), CUSTOM))
        self.setting_fields = False

        if config != self.requested_config:
            self.geometry_view.show(config)
        self.requested_config = config
        if config == self.ready_config:
            self._set_status("仿真就绪")
        elif self.future is None:
            self._start_run()
        else:
            self._set_status("结构已更新 · 正在重算光流")

    def _start_run(self):
        self.running_config = self.requested_config
        self.future = self.executor.submit(run_experiment, self.running_config)
        self._set_status("正在生成图像和光流…")
        self.poll_id = self.root.after(45, self._poll_run)

    def _poll_run(self):
        self.poll_id = None
        if not self.future.done():
            self.poll_id = self.root.after(45, self._poll_run)
            return
        task = self.future
        self.future = None
        if self.running_config != self.requested_config:
            if self.requested_config is not None and self.requested_config != self.ready_config:
                self._start_run()
            return
        try:
            result = task.result()
        except Exception as error:
            self._set_status(f"仿真失败 · {error}", error=True)
            return
        self.ready_config = result.config
        self.comparison_view.show(result)
        for stage in STAGES:
            metrics = result.stages[stage].metrics
            for key, _, fmt in METRICS:
                value = getattr(metrics, key)
                self.metric_values[stage, key].set(format(value, fmt) if value is not None and isfinite(value) else "—")
        self._set_status("仿真就绪" if result.mask.any() else "当前工况没有共同有效像素")
        self.summary.set(f"{result.config.width} × {result.config.height} px  ·  {result.mask.sum():,} 个共同像素")

    def _set_status(self, message, *, error=False):
        self.status.set(message)
        self.status_label.configure(foreground=ERROR if error else MUTED)

    def toggle_presentation(self, _event=None):
        self.presenting = not self.presenting
        self.root.attributes("-fullscreen", self.presenting)
        if self.presenting:
            self.sidebar.grid_remove()
            self.workspace.grid_configure(column=0, columnspan=2, padx=16)
            self.presentation_button.configure(text="退出演示  Esc")
        else:
            self.workspace.grid_configure(column=1, columnspan=1, padx=(0, 16))
            self.sidebar.grid()
            self.presentation_button.configure(text="全屏演示  F11")
        return "break"

    def exit_presentation(self, _event=None):
        if self.view == "comparison" and self.comparison_view.locked:
            self.comparison_view.clear_probe()
            return "break"
        if self.presenting:
            return self.toggle_presentation()
        return None

    def export_view(self, _event=None):
        filename = filedialog.asksaveasfilename(
            parent=self.root, title="导出当前仿真画面", defaultextension=".png",
            filetypes=[("PNG 图片", "*.png")], initialfile=f"视触觉-{VIEW_NAMES[self.view]}.png",
        )
        if filename:
            if self.export_id is not None:
                self.root.after_cancel(self.export_id)
            self.export_id = self.root.after(150, self._save_view, Path(filename))
        return "break"

    def _save_view(self, path):
        self.export_id = None
        self.root.update_idletasks()
        try:
            if sys.platform == "win32":
                frame = ImageGrab.grab(window=self.root.winfo_id())
            else:
                x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
                width, height = self.root.winfo_width(), self.root.winfo_height()
                frame = ImageGrab.grab(bbox=(x, y, x + width, y + height))
            frame.save(path)
        except (OSError, TypeError, ValueError, tk.TclError) as error:
            self._set_status(f"导出失败 · {error}", error=True)
        else:
            self._set_status(f"已导出 {path.name}")

    def close(self):
        for job in (self.update_id, self.poll_id, self.export_id):
            if job is not None:
                self.root.after_cancel(job)
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def launch(config=None):
    cv2.setNumThreads(2)
    root = tk.Tk()
    SimulatorWindow(root, ExperimentConfig() if config is None else config)
    root.mainloop()


if __name__ == "__main__":
    launch()
