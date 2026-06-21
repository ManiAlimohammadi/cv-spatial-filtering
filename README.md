# cv-spatial-filtering

> Interactive spatial domain image filtering with a Tkinter GUI and automated kernel analysis.

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)
![License](https://img.shields.io/github/license/ManiAlimohammadi/cv-spatial-filtering)
![Last Commit](https://img.shields.io/github/last-commit/ManiAlimohammadi/cv-spatial-filtering)

A two-part computer vision project covering spatial domain filtering in Python.

**Part A** provides a fully interactive GUI for applying arbitrary convolution kernels to images — smoothing, sharpening, edge detection, and custom filters — with support for multiple kernel input methods and side-by-side visual comparison.

**Part B** performs a rigorous mathematical and experimental analysis of two specific kernels (`h1` — diagonal gradient detector, `h2` — horizontal edge detector / Prewitt Gᵧ) across six structurally distinct synthetic test images, saving comparison grids and a detailed Markdown report.

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Kernel Analysis — Part B](#kernel-analysis--part-b)
- [Sample Kernels](#sample-kernels)
- [License](#license)

## Features

**GUI (Part A)**
- Load any image (PNG, JPEG, BMP, TIFF)
- Select from 10 built-in filter presets via a Listbox: Box, Gaussian, Laplacian (sharpen), Unsharp Mask, Sobel X/Y, Prewitt X/Y, `h1`, `h2`
- Smoothing / Sharpening mode toggle
- Enter a fully custom `N×M` kernel by typing values directly in the text area (one row per line, space-separated — or Python `[[…]]` list syntax)
- Load a kernel from a `.txt` or `.json` file
- Side-by-side display of original and filtered image with pixel dimensions
- Live kernel weight preview
- Save filtered results with `Ctrl+S`; kernel is saved alongside automatically
- Keyboard shortcuts: `Ctrl+O` (load image), `Ctrl+↵` (apply filter), `Ctrl+S` (save)
- Exception handling for invalid kernels, non-numeric inputs, and missing files

**Kernel Analysis (Part B)**
- Generates six synthetic test images (geometric shapes, checkerboard, gradient, noise, horizontal stripes, anti-diagonal stripes)
- Applies `h1` and `h2` via `cv2.filter2D` with 64-bit signed output to preserve negative responses
- Produces 4-panel comparison figures: original, h1 response, h2 response, signed difference map
- Computes per-image response energy (Σ r²) and renders a grouped bar chart
- Writes a full technical Markdown report covering kernel mathematics, directional sensitivity analysis, predictions, and experimental validation

## Installation

```bash
git clone https://github.com/ManiAlimohammadi/cv-spatial-filtering.git
cd cv-spatial-filtering
pip install -r requirements.txt
```

Python 3.10+ is required. `tkinter` ships with the standard library; no extra install needed.

## Usage

### Launch the GUI (Part A)

```bash
python run.py
# or directly:
python spatial_filter_app.py
```

### Run kernel experiments (Part B)

```bash
python run.py --partb
```

This generates all comparison images and the technical report inside `exercise_cv_gui++/`.

### Run Part B then open the GUI

```bash
python run.py --all
```

### Typical GUI workflow

1. Click **Load Image** (or press `Ctrl+O`) and select any image file.
2. Choose a filter preset from the list, or select **Custom Kernel** and type your weights.
3. Adjust **Size** and **Sigma** for standard filters (Box, Gaussian, Unsharp Mask).
4. Press **Apply Filter** (`Ctrl+↵`). The filtered result appears on the right panel.
5. Press **Save Result** (`Ctrl+S`) to write the output PNG to `exercise_cv_gui++/`.

### Loading a custom kernel from file

```bash
# Plain text format (one row per line):
cat sample_kernels/sharpen_3x3.txt
 0  -1   0
-1   5  -1
 0  -1   0

# JSON format:
cat sample_kernels/h1_diagonal.json
```

Click **Load Kernel from File**, select the `.txt` or `.json` file, and the kernel is
loaded into the custom text area ready to apply.

## Project Structure

```
cv-spatial-filtering/
├── spatial_filter_app.py   # Part A: GUI application
│   ├── FilterConfig        #   kernel generation & parsing
│   ├── ImagePanel          #   canvas-based image display widget
│   └── SpatialFilterApp    #   main application window
├── part_b_analysis.py      # Part B: automated kernel experiments & report
├── run.py                  # Launcher (--partb / --all flags)
├── requirements.txt
├── sample_kernels/
│   ├── box_3x3.txt         # 3×3 averaging kernel
│   ├── sharpen_3x3.txt     # Laplacian-based sharpening
│   ├── emboss_3x3.txt      # Emboss effect
│   ├── h1_diagonal.json    # Diagonal gradient detector
│   └── h2_horizontal_edge.json  # Horizontal edge detector (Prewitt Gᵧ)
└── exercise_cv_gui++/      # Output directory (created at runtime)
    ├── filtered_*.png
    ├── kernel_*.txt
    ├── partB_*.png
    └── technical_report.md
```

## Kernel Analysis — Part B

### h1 — Diagonal gradient detector

```
h1 = [[-1, -1,  0],
      [-1,  0,  1],
      [ 0,  1,  1]]
```

Weight sum = 0 (high-pass). Negative weights in the top-left, positive in the
bottom-right — measures the gradient in the `(Δrow=+1, Δcol=+1)` direction.
Produces the strongest response at edges running from upper-right to lower-left
(135° anti-diagonal). Edges at 45° (upper-left to lower-right) produce near-zero
response because their gradient is orthogonal to h1's sensitivity axis.

### h2 — Horizontal edge detector (Prewitt Gᵧ)

```
h2 = [[-1, -1, -1],
      [ 0,  0,  0],
      [ 1,  1,  1]]
```

Weight sum = 0 (high-pass). Exactly the Prewitt vertical-gradient operator.
Responds strongly to horizontal step edges (dark-above / bright-below transitions)
and weakly to vertical or diagonal edges.

### Experimental summary

| Image | h1 Energy | h2 Energy | h1/h2 | Dominant |
|---|---:|---:|---:|---|
| Geometric Shapes | 467 M | 521 M | 0.90 | h2 |
| Checkerboard | 2 471 M | 2 731 M | 0.91 | h2 |
| Smooth Gradient | 1.6 M | 0.3 M | 5.07 | **h1** |
| Random Texture | 107 M | 119 M | 0.90 | ≈ Equal |
| Horizontal Stripes | 1 084 M | 2 439 M | 0.44 | **h2** |
| Anti-diagonal Stripes | 3 681 M | 1 841 M | 2.00 | **h1** |

Results confirm all theoretical predictions. Full analysis in `exercise_cv_gui++/technical_report.md`.

## Sample Kernels

| File | Type | Effect |
|---|---|---|
| `box_3x3.txt` | Plain text | 3×3 uniform averaging |
| `sharpen_3x3.txt` | Plain text | Laplacian-based edge sharpening |
| `emboss_3x3.txt` | Plain text | Emboss / relief effect |
| `h1_diagonal.json` | JSON | Diagonal gradient (135°) |
| `h2_horizontal_edge.json` | JSON | Horizontal edge (Prewitt Gᵧ) |

## License

MIT — see [LICENSE](LICENSE).
