#!/usr/bin/env python3
"""
Part A — Spatial Filtering GUI Application
Computer Vision Assignment
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
import json
import ast
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent / "exercise_cv_gui++"
OUTPUT_DIR.mkdir(exist_ok=True)

# ═══════════════════════════════════════════════════════ Filter Configuration ═

class FilterConfig:
    """Encapsulates kernel generation and parsing for all supported filter types."""

    # Registered standard filter names mapped to internal keys
    PRESETS = {
        "Box (Average)":       "box",
        "Gaussian Blur":       "gaussian",
        "Sharpen (Laplacian)": "laplacian",
        "Unsharp Mask":        "unsharp",
        "Sobel — Horizontal":  "sobel_x",
        "Sobel — Vertical":    "sobel_y",
        "Prewitt — Horizontal":"prewitt_x",
        "Prewitt — Vertical":  "prewitt_y",
        "h1  (Diagonal Grad)": "h1",
        "h2  (Horiz. Edge)":   "h2",
        "Custom Kernel":       "custom",
    }

    # Smoothing-oriented presets (others default to sharpening/edge)
    SMOOTHING_PRESETS = {"box", "gaussian", "unsharp"}

    @staticmethod
    def box(size: int) -> np.ndarray:
        return np.ones((size, size), dtype=np.float32) / (size * size)

    @staticmethod
    def gaussian(size: int, sigma: float) -> np.ndarray:
        k = cv2.getGaussianKernel(size, sigma)
        return (k @ k.T).astype(np.float32)

    @staticmethod
    def laplacian() -> np.ndarray:
        return np.array([[0, -1, 0],
                         [-1, 5, -1],
                         [0, -1, 0]], dtype=np.float32)

    @staticmethod
    def unsharp(size: int, sigma: float) -> np.ndarray:
        gauss = FilterConfig.gaussian(size, sigma)
        identity = np.zeros_like(gauss)
        identity[size // 2, size // 2] = 1.0
        return (2.0 * identity - gauss).astype(np.float32)

    @staticmethod
    def sobel_x() -> np.ndarray:
        return np.array([[-1, 0, 1],
                         [-2, 0, 2],
                         [-1, 0, 1]], dtype=np.float32)

    @staticmethod
    def sobel_y() -> np.ndarray:
        return np.array([[-1, -2, -1],
                         [0,  0,  0],
                         [1,  2,  1]], dtype=np.float32)

    @staticmethod
    def prewitt_x() -> np.ndarray:
        return np.array([[-1, 0, 1],
                         [-1, 0, 1],
                         [-1, 0, 1]], dtype=np.float32)

    @staticmethod
    def prewitt_y() -> np.ndarray:
        return np.array([[-1, -1, -1],
                         [0,  0,  0],
                         [1,  1,  1]], dtype=np.float32)

    @staticmethod
    def h1() -> np.ndarray:
        return np.array([[-1, -1, 0],
                         [-1,  0, 1],
                         [0,   1, 1]], dtype=np.float32)

    @staticmethod
    def h2() -> np.ndarray:
        return np.array([[-1, -1, -1],
                         [0,   0,  0],
                         [1,   1,  1]], dtype=np.float32)

    @staticmethod
    def parse_text(text: str) -> np.ndarray:
        """Parse a free-form text representation of a 2-D kernel.

        Accepts Python list syntax ([[…],[…]]) or whitespace/comma-separated rows
        (one row per line).
        """
        text = text.strip()
        if not text:
            raise ValueError("Kernel text is empty.")

        # Try Python literal first (handles [[…],[…]] syntax)
        try:
            obj = ast.literal_eval(text)
            arr = np.array(obj, dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError("Kernel must be a 2-D matrix.")
            return arr
        except (ValueError, SyntaxError):
            pass

        # Fall back: one row per line, values separated by spaces or commas
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                vals = [float(v) for v in line.replace(",", " ").split()]
            except ValueError as exc:
                raise ValueError(f"Non-numeric value in kernel: {exc}") from exc
            rows.append(vals)

        if not rows:
            raise ValueError("Could not parse any rows from kernel text.")

        row_len = len(rows[0])
        if not all(len(r) == row_len for r in rows):
            raise ValueError("All kernel rows must have the same number of columns.")

        return np.array(rows, dtype=np.float32)

    @staticmethod
    def load_file(path: str) -> np.ndarray:
        """Load a kernel from a .json or plain-text file."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Kernel file not found: {p}")

        if p.suffix.lower() == ".json":
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            # Accept {"kernel": [[…]]} or raw [[…]]
            if isinstance(data, dict):
                data = data.get("kernel", data)
            return np.array(data, dtype=np.float32)

        with open(p, encoding="utf-8") as f:
            content = f.read()
        return FilterConfig.parse_text(content)


# ════════════════════════════════════════════════════════════════ Image Panel ═

class ImagePanel(tk.Frame):
    """Displays one image with a title label and size info."""

    _CANVAS_W = 400
    _CANVAS_H = 360

    def __init__(self, parent: tk.Widget, title: str, **kwargs):
        super().__init__(parent, **kwargs)
        self._photo = None
        self._build(title)

    def _build(self, title: str) -> None:
        tk.Label(self, text=title, font=("Helvetica", 11, "bold"),
                 fg="#ecf0f1", bg="#2c3e50", pady=4).pack(fill=tk.X)

        self.canvas = tk.Canvas(self, bg="#1a252f",
                                width=self._CANVAS_W, height=self._CANVAS_H,
                                highlightthickness=0)
        self.canvas.pack(padx=4, pady=4)

        self._info = tk.StringVar(value="No image loaded")
        tk.Label(self, textvariable=self._info, font=("Helvetica", 8),
                 fg="#95a5a6", bg="#2c3e50").pack(pady=(0, 4))

    def show(self, img_bgr: np.ndarray) -> None:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_bgr.shape[:2]
        pil = Image.fromarray(img_rgb)

        scale = min(self._CANVAS_W / w, self._CANVAS_H / h, 1.0)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        pil = pil.resize((nw, nh), Image.LANCZOS)

        self._photo = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        cx, cy = self._CANVAS_W // 2, self._CANVAS_H // 2
        self.canvas.create_image(cx, cy, anchor=tk.CENTER, image=self._photo)
        self._info.set(f"{w} × {h} px")

    def clear(self) -> None:
        self.canvas.delete("all")
        self._photo = None
        self._info.set("No image loaded")


# ══════════════════════════════════════════════════════════ Main Application ═

class SpatialFilterApp:
    """
    Main GUI application for spatial domain image filtering.

    Responsibilities:
    - Load and display images.
    - Configure kernels via list selection, manual text input, or file.
    - Apply kernels with cv2.filter2D.
    - Display original and filtered images side-by-side.
    - Save filtered results to OUTPUT_DIR.
    """

    _ACCENT   = "#2980b9"
    _DARK     = "#2c3e50"
    _PANEL_BG = "#34495e"
    _BTN_FG   = "#ecf0f1"

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Spatial Filtering — Computer Vision GUI  |  CV Assignment")
        self.root.configure(bg=self._DARK)
        self.root.minsize(1020, 680)

        self._orig_img:     np.ndarray | None = None
        self._filt_img:     np.ndarray | None = None
        self._active_kernel: np.ndarray | None = None
        self._save_n = 0

        self._build_ui()
        self._bind_keys()

    # ─────────────────────────────────────────────────────── UI construction ─

    def _build_ui(self) -> None:
        # ── Title bar ──
        tk.Label(self.root,
                 text="  Spatial Domain Filtering — هموارسازی / تیزکردن",
                 font=("Helvetica", 13, "bold"),
                 fg=self._BTN_FG, bg=self._ACCENT, pady=6,
                 anchor=tk.W).pack(fill=tk.X)

        body = tk.Frame(self.root, bg=self._DARK)
        body.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        # ── Left: image panels ──
        left = tk.Frame(body, bg=self._DARK)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        panels = tk.Frame(left, bg=self._DARK)
        panels.pack(fill=tk.BOTH, expand=True)

        self._orig_panel = ImagePanel(panels, "Original Image", bg=self._PANEL_BG,
                                      relief=tk.RIDGE, bd=1)
        self._orig_panel.pack(side=tk.LEFT, padx=4)

        self._filt_panel = ImagePanel(panels, "Filtered Image", bg=self._PANEL_BG,
                                      relief=tk.RIDGE, bd=1)
        self._filt_panel.pack(side=tk.LEFT, padx=4)

        # Kernel preview under panels
        kf = tk.Frame(left, bg=self._DARK)
        kf.pack(fill=tk.X, pady=(6, 0))
        tk.Label(kf, text="Active Kernel:", font=("Helvetica", 9, "bold"),
                 fg="#1abc9c", bg=self._DARK).pack(side=tk.LEFT, padx=6)
        self._kernel_disp = tk.Label(kf, text="(none)", font=("Courier", 9),
                                      fg="#1abc9c", bg="#1a252f",
                                      justify=tk.LEFT, padx=6, pady=4,
                                      relief=tk.SUNKEN)
        self._kernel_disp.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        # ── Right: controls ──
        ctrl = tk.Frame(body, bg=self._PANEL_BG, width=270,
                        relief=tk.RIDGE, bd=1)
        ctrl.pack(side=tk.RIGHT, fill=tk.Y, padx=(6, 0))
        ctrl.pack_propagate(False)
        self._build_controls(ctrl)

        # ── Status bar ──
        self._status = tk.StringVar(value="Ready — load an image to begin.")
        tk.Label(self.root, textvariable=self._status, anchor=tk.W,
                 font=("Helvetica", 9), fg=self._DARK, bg="#bdc3c7",
                 bd=1, relief=tk.SUNKEN, padx=6).pack(fill=tk.X, side=tk.BOTTOM)

    def _build_controls(self, p: tk.Frame) -> None:
        # ── Image section ──
        self._sec(p, "Image")
        self._btn(p, "Load Image   (Ctrl+O)", self.load_image, "#27ae60").pack(
            fill=tk.X, padx=8, pady=3)

        # ── Filter mode ──
        self._sec(p, "Filter Mode")
        self._mode = tk.StringVar(value="smoothing")
        for label, val in [("Smoothing  (هموارسازی)", "smoothing"),
                            ("Sharpening  (تیزکردن)",  "sharpening")]:
            tk.Radiobutton(p, text=label, variable=self._mode, value=val,
                           bg=self._PANEL_BG, fg=self._BTN_FG,
                           selectcolor=self._DARK,
                           font=("Helvetica", 9),
                           command=self._on_mode).pack(anchor=tk.W, padx=10)

        # ── Filter selection listbox ──
        self._sec(p, "Filter Preset  (select one)")
        self._lb = tk.Listbox(p, height=len(FilterConfig.PRESETS),
                               selectmode=tk.SINGLE,
                               font=("Helvetica", 9),
                               bg="#1a252f", fg="#ecf0f1",
                               selectbackground=self._ACCENT,
                               exportselection=False)
        for name in FilterConfig.PRESETS:
            self._lb.insert(tk.END, name)
        self._lb.select_set(0)
        self._lb.pack(fill=tk.X, padx=8, pady=3)
        self._lb.bind("<<ListboxSelect>>", self._on_preset)

        # ── Standard filter parameters ──
        pf = tk.Frame(p, bg=self._PANEL_BG)
        pf.pack(fill=tk.X, padx=8, pady=2)
        for col, (lbl, var_attr, from_, to_, inc, default) in enumerate([
            ("Size (odd)", "_psize", 3, 31, 2, 3),
        ]):
            tk.Label(pf, text=lbl, bg=self._PANEL_BG, fg="#bdc3c7",
                     font=("Helvetica", 8)).grid(row=0, column=col*2, sticky=tk.W)
            setattr(self, var_attr, tk.IntVar(value=default))
            tk.Spinbox(pf, from_=from_, to=to_, increment=inc,
                       textvariable=getattr(self, var_attr),
                       width=5, bg="#1a252f", fg="#ecf0f1",
                       buttonbackground=self._DARK).grid(
                           row=0, column=col*2+1, padx=4)

        sf = tk.Frame(p, bg=self._PANEL_BG)
        sf.pack(fill=tk.X, padx=8, pady=2)
        tk.Label(sf, text="Sigma", bg=self._PANEL_BG, fg="#bdc3c7",
                 font=("Helvetica", 8)).grid(row=0, column=0, sticky=tk.W)
        self._psigma = tk.DoubleVar(value=1.0)
        tk.Entry(sf, textvariable=self._psigma, width=7,
                 bg="#1a252f", fg="#ecf0f1").grid(row=0, column=1, padx=4)

        # ── Custom kernel text input ──
        self._sec(p, "Custom Kernel  (one row per line)")
        self._ktext = scrolledtext.ScrolledText(
            p, height=5, width=30, font=("Courier", 9),
            bg="#1a252f", fg="#1abc9c", insertbackground="white")
        self._ktext.pack(padx=8, pady=3)
        self._ktext.insert(tk.END, "-1 -1  0\n-1  0  1\n 0  1  1")

        self._btn(p, "Load Kernel from File", self.load_kernel_file, "#8e44ad").pack(
            fill=tk.X, padx=8, pady=2)

        # ── Actions ──
        self._sec(p, "Actions")
        self._btn(p, "Apply Filter   (Ctrl+↵)", self.apply_filter, self._ACCENT).pack(
            fill=tk.X, padx=8, pady=3)
        self._btn(p, "Save Result   (Ctrl+S)", self.save_result, "#e67e22").pack(
            fill=tk.X, padx=8, pady=3)
        self._btn(p, "Reset", self.reset, "#c0392b").pack(
            fill=tk.X, padx=8, pady=3)

    def _sec(self, parent: tk.Frame, title: str) -> None:
        tk.Label(parent, text=f"  {title}", font=("Helvetica", 9, "bold"),
                 fg=self._BTN_FG, bg=self._DARK, anchor=tk.W).pack(
                     fill=tk.X, pady=(8, 2))

    def _btn(self, parent: tk.Frame, text: str, cmd, color: str) -> tk.Button:
        return tk.Button(parent, text=text, command=cmd,
                          bg=color, fg=self._BTN_FG,
                          font=("Helvetica", 9, "bold"),
                          activebackground=color, activeforeground=self._BTN_FG,
                          relief=tk.FLAT, cursor="hand2", pady=5)

    def _bind_keys(self) -> None:
        self.root.bind("<Control-o>", lambda _: self.load_image())
        self.root.bind("<Control-Return>", lambda _: self.apply_filter())
        self.root.bind("<Control-s>", lambda _: self.save_result())

    # ────────────────────────────────────────────────────── Event callbacks ─

    def _on_mode(self) -> None:
        mode = self._mode.get()
        # Auto-select a sensible preset when mode changes
        if mode == "sharpening":
            names = list(FilterConfig.PRESETS.keys())
            idx = names.index("Sharpen (Laplacian)")
            self._lb.selection_clear(0, tk.END)
            self._lb.select_set(idx)
        self._set_status(f"Mode → {mode}")

    def _on_preset(self, _=None) -> None:
        sel = self._lb.curselection()
        if not sel:
            return
        name = self._lb.get(sel[0])
        key = FilterConfig.PRESETS[name]
        # Pre-fill custom kernel text for h1/h2
        if key in ("h1", "h2"):
            self._ktext.delete("1.0", tk.END)
            k = FilterConfig.h1() if key == "h1" else FilterConfig.h2()
            self._ktext.insert(tk.END,
                               "\n".join(" ".join(f"{v:3.0f}" for v in row)
                                         for row in k.tolist()))
        self._set_status(f"Preset selected: {name}")

    # ──────────────────────────────────────────────────── Core operations ─

    def load_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff *.tif"),
                       ("All files", "*.*")])
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Load Error", f"OpenCV cannot read:\n{path}")
            return
        self._orig_img = img
        self._filt_img = None
        self._orig_panel.show(img)
        self._filt_panel.clear()
        self._set_status(f"Loaded: {Path(path).name}  "
                         f"({img.shape[1]}×{img.shape[0]}, "
                         f"{'color' if img.ndim == 3 else 'gray'})")

    def _resolve_kernel(self) -> np.ndarray:
        """Build the kernel array from the current UI state."""
        sel = self._lb.curselection()
        if not sel:
            raise ValueError("No filter preset selected in the list.")

        name = self._lb.get(sel[0])
        key  = FilterConfig.PRESETS[name]
        size = self._psize.get()

        if size < 1 or size % 2 == 0:
            raise ValueError(f"Kernel size must be a positive odd integer (got {size}).")

        try:
            sigma = float(self._psigma.get())
        except (tk.TclError, ValueError):
            sigma = 1.0

        dispatch = {
            "box":       lambda: FilterConfig.box(size),
            "gaussian":  lambda: FilterConfig.gaussian(size, sigma),
            "laplacian": FilterConfig.laplacian,
            "unsharp":   lambda: FilterConfig.unsharp(size, sigma),
            "sobel_x":   FilterConfig.sobel_x,
            "sobel_y":   FilterConfig.sobel_y,
            "prewitt_x": FilterConfig.prewitt_x,
            "prewitt_y": FilterConfig.prewitt_y,
            "h1":        FilterConfig.h1,
            "h2":        FilterConfig.h2,
            "custom":    lambda: FilterConfig.parse_text(
                             self._ktext.get("1.0", tk.END)),
        }

        if key not in dispatch:
            raise ValueError(f"Unknown filter key: {key!r}")

        return dispatch[key]()

    def apply_filter(self) -> None:
        if self._orig_img is None:
            messagebox.showwarning("No Image", "Please load an image first.")
            return
        try:
            kernel = self._resolve_kernel()
        except Exception as exc:
            messagebox.showerror("Kernel Error", str(exc))
            return

        try:
            # Use CV_64F to preserve signed values from edge-detecting kernels,
            # then convert back for display.
            raw = cv2.filter2D(self._orig_img, ddepth=cv2.CV_64F, kernel=kernel)
            result = np.clip(raw, 0, 255).astype(np.uint8)
        except Exception as exc:
            messagebox.showerror("Filter Error", str(exc))
            return

        self._filt_img    = result
        self._active_kernel = kernel
        self._filt_panel.show(result)

        # Update kernel display widget
        lines = ["  ".join(f"{v:7.3f}" for v in row) for row in kernel]
        self._kernel_disp.config(text="\n".join(lines))

        self._set_status(
            f"Filter applied — kernel {kernel.shape[0]}×{kernel.shape[1]}, "
            f"mode: {self._mode.get()}")

    def load_kernel_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Kernel File",
            filetypes=[("Text / JSON", "*.txt *.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            k = FilterConfig.load_file(path)
        except Exception as exc:
            messagebox.showerror("File Error", str(exc))
            return

        # Populate the custom text box and switch preset to "Custom Kernel"
        self._ktext.delete("1.0", tk.END)
        self._ktext.insert(tk.END,
                            "\n".join(" ".join(f"{v}" for v in row)
                                      for row in k.tolist()))
        names = list(FilterConfig.PRESETS.keys())
        self._lb.selection_clear(0, tk.END)
        self._lb.select_set(names.index("Custom Kernel"))
        self._set_status(f"Kernel loaded from {Path(path).name}  "
                         f"(shape {k.shape[0]}×{k.shape[1]})")

    def save_result(self) -> None:
        if self._filt_img is None:
            messagebox.showwarning("Nothing to Save", "Apply a filter first.")
            return

        self._save_n += 1
        img_path    = OUTPUT_DIR / f"filtered_{self._save_n:03d}.png"
        kernel_path = OUTPUT_DIR / f"kernel_{self._save_n:03d}.txt"

        cv2.imwrite(str(img_path), self._filt_img)
        if self._active_kernel is not None:
            np.savetxt(str(kernel_path), self._active_kernel, fmt="%.6f")

        self._set_status(f"Saved → {img_path.name}")
        messagebox.showinfo("Saved", f"Filtered image saved to:\n{img_path}")

    def reset(self) -> None:
        self._orig_img = self._filt_img = self._active_kernel = None
        self._orig_panel.clear()
        self._filt_panel.clear()
        self._kernel_disp.config(text="(none)")
        self._set_status("Reset — load an image to begin.")

    def _set_status(self, msg: str) -> None:
        self.root.after(0, lambda: self._status.set(f"  {msg}"))


# ══════════════════════════════════════════════════════════════════ Entry ════

def main() -> None:
    root = tk.Tk()
    SpatialFilterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
