# Newton Fractal Explorer

An interactive demo of the visualizer can be opened directly in your browser using the link below *(Ctrl+Click or middle-click to open in a new tab)*:

**[Launch Live Web App](https://lazyevaluator.github.io/newton-visualizer/)**

A GPU-accelerated **Newton fractal** and **complex domain-coloring** explorer built with **Rust**, **`egui` (`eframe`)**, and **`wgpu`**.

## Features

- **Interactive Complex Function Parser**
  - Enter arbitrary expressions in `z` with live syntax checking and forward-mode automatic differentiation on the GPU.
  - Supports polynomials, rational functions, `c` (interactive complex parameter), constants (`i`/`j`, `pi`, `e`), `+ - * / ^`, implicit multiplication (`2z^3 - 3z`), and functions: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `exp`, `ln`/`log`, `sqrt`, `pow(a, b)`.
- **Layerable Shading & Real-Time Color Controls**
  - `Smooth` base shading with stackable **Band Strength**, **Basin Glow**, and **Conv. Order** (quadratic vs. linear convergence) layers.
  - **14 built-in palettes** plus a **Custom** 4-swatch palette editor with **Random**, **Hue**, **Vivid**, **Density**, **Offset**, **Glow**, and **Bloom** (quarter-resolution Gaussian halo) controls.
- **Domain Coloring Mode (`Domain f(z)`)**
  - Toggle between the Newton fractal and a phase/magnitude domain-coloring view of $f(z)$ itself.
- **Root Highlighting & Lockable Orbit Inspector**
  - Automatically finds and highlights finite roots for polynomials and rational functions (excluding poles) with hover coordinate tooltips.
  - Toggle **Newton Orbit Path (Hover)** to trace $z_0 \to z_1 \to z_2 \dots$ with zoom-scaled arrows, and **Right-Click** (or press **`L`**) to lock an orbit and inspect every iteration step.
- **Shareable URL Permalinks**
  - Click **`Share URL`** on the top bar to encode your current function, coordinates, zoom, and color settings into a shareable `#...` link (restored automatically when opened in the browser).
- **High-Resolution Deep Zoom & Export**
  - Dynamic resolution (`Interactive` scaling while moving, progressive tiled `Idle Hi-Res` refinement when still) with `4x AA`.
  - Automatic precision scaling from `f32` → `df64` (double-float) → `qf96` (triple-float, up to $2 \times 10^{20}\times$ zoom).
  - **Export 1080p PNG** and **Export 4K PNG** saved to `exports/` (native desktop build).

## Controls

| Input | Action |
| :--- | :--- |
| **Left-click + Drag** | Pan the complex plane |
| **Scroll / Trackpad Pinch / `+` `-`** | Zoom toward cursor |
| **Double-click** | Zoom in at clicked point |
| **Right-click** or **`L`** | Lock / unlock Newton orbit at cursor |
| **Top bar** | Toggle floating translucent panels, `Domain f(z)`, `Recalibrate (0, 0)`, or `Share URL` |

## Documentation

A mathematical and architectural overview (written in Typst) is available in [docs/newton_fractal_explorer.pdf](docs/newton_fractal_explorer.pdf) (source: [docs/newton_fractal_explorer.typ](docs/newton_fractal_explorer.typ)).

## Build & Run

Requires [Rust](https://www.rust-lang.org/tools/install) (with a `wgpu`-compatible GPU: Vulkan, DirectX 12, Metal, or OpenGL).

```powershell
# Run in release mode (recommended for smooth 60 FPS interaction)
cargo run --release

# Run unit tests
cargo test
```
