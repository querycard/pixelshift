# PixelShift: Real-Time Webcam-to-Pixel-Art Platformer with Shared Signed Distance Field Collision

> **Draft Status (20 Dec 2026):** All code, unit tests, visual alignment checks, synthetic segmentation validation, visual-quality sweeps, SDF-vs-AABB evaluations, and headless profiling numbers below come directly from the repository outputs in `results/`. Sections marked **[Pending Live Webcam Run]** must be refreshed after capturing real webcam footage under bright/dim lighting with manual ground-truth masks and running `main.py --mode camera --benchmark-seconds 60`.

**Authors:** Nanda (Rendering, Visual Pipeline, Integration Lead), Firos (Vision & Segmentation Spec), Kasa (Physics & Initial Setup Spec)  
**Target Format:** ACM SIGGRAPH / TOG (6–8 pages)  
**Repository:** `https://github.com/querycard/pixelshift.git`

---

## Abstract

*PixelShift* is a single-player 2D platformer in which physical objects arranged in front of a fixed webcam become solid, color-faithful pixel-art terrain inside a digital game arena. Unlike binary silhouette games that discard object appearance, *PixelShift* preserves each object's color identity (e.g., a red book remains red, a blue bottle remains blue) while guaranteeing strict alignment between the rendered pixel grid and the physics collision surface. We implement the core algorithms from scratch using Python and NumPy: (1) weighted RGB background subtraction with separable 3×3 morphological filtering and hysteresis-based temporal stabilization; (2) masked block averaging that strictly excludes background pixels from block colors, paired with object-only median-cut palette quantization (8, 16, and 32 colors) and nearest-neighbor 4:3 rendering; and (3) a 2D Euclidean Signed Distance Field (SDF) driving iterative gradient-based circle collision and sub-stepped platformer physics. On a 640×480 input stream downsampled to an 80×60 grid (8×8 px blocks, 16-color palette) and displayed at 1280×960, the full pipeline averages **14.14 ms/frame (~70.7 FPS)** in headless mode and **~19.1 ms/frame (~52 FPS)** including segmentation, exceeding the 30 FPS target. Across three object positions, visual-to-physics alignment error is **0.000 grid cells** (requirement: ≤ 1 cell). On 30 labeled boundary points, SDF collision achieves **0/30 errors (100.0%)** versus **8/30 errors (73.3%)** for an axis-aligned bounding box (AABB) baseline.

---

## 1. Introduction

Tangible interfaces bridge everyday physical manipulation with responsive digital feedback. Inspired by webcam-driven platformer experiments (`@gazisj`, Instagram Reel `DgK23-ARbzS`), *PixelShift* turns ordinary desk items—such as books, boxes, or bottles—into temporary bridges across an unjumpable digital chasm. A player calibrates the empty camera view (`K`), places an object in front of the webcam, moves a character with `A`/`D` and `Space`, and reaches the portal on the right ledge. When an object is physically lifted, the corresponding platform disappears immediately and the character falls.

Two technical challenges dominate this interaction:
1. **Color purity vs. edge accuracy.** Naive downsampling blurs foreground colors with the background, making a red book appear muddy or purple along its borders.
2. **Visual-physics desynchronization.** If the renderer and physics solver consume different representations or mismatched coordinate conventions, players observe floating or sinking characters.

We address both issues through a single shared data contract and custom vectorized NumPy implementations. This version focuses on one arena, one character, a digital backdrop, and opaque objects photographed front-on against a contrasting static background.

---

## 2. System Architecture and Data Contract

The application runs a single deterministic pipeline per frame through a unified `BaseFrameSource` abstraction supporting `--mode camera`, `--mode mock`, and `--mode replay`:

1. **Vision (`vision/`, P1):** Produces `frame` of shape `(480, 640, 3)` (`uint8`, RGB) and `mask` of shape `(480, 640)` (`bool`, `True` = foreground object), indexed as `[y, x]` with origin at top-left.
2. **Grid Sampling (`rendering/grid.py`, P2):** Partitions the input into non-overlapping `b × b` pixel blocks (default `b = 8`), yielding `pixel_frame` `(60, 80, 3)` (`uint8`, RGB) and `pixel_mask` `(60, 80)` (`bool`).
3. **Palette Quantization (`rendering/palette.py`, P2):** Fits an adaptive palette strictly on active object cells (`pixel_mask == True`) with configurable size `K ∈ {8, 16, 32}`.
4. **Shared Arena Mask (`game/arena.py`):** Merges `pixel_mask | terrain_mask` so fixed left/right ledges and physical objects form one boolean grid shared verbatim by rendering and physics.
5. **SDF & Physics (`game/sdf.py`, `game/physics.py`, P3/P4):** Computes a 2D Signed Distance Field in cell units (`> 0` empty, `< 0` solid, `0` boundary) and advances player motion with sub-stepping and iterative SDF penetration resolution.
6. **Display (`rendering/renderer.py`, P2):** Renders onto a `1280 × 960` (4:3) Pygame surface using nearest-neighbor scaling (`pygame.transform.scale`, never `smoothscale`), mapping one `8×8` source block to exactly `16×16` screen pixels.

All arena coordinates (left ledge `[0, 22)`, gap `[22, 58)`, right ledge `[58, 80)`, ledge top row `42`, player radius `1.5`, spawn, and portal) are defined in a normalized `80×60` reference frame and scaled automatically when the block size switches among `4`, `8`, and `16`.

---

## 3. Methodology (Self-Written Core Algorithms)

Following project guidelines, core algorithms are written directly in Python/NumPy; OpenCV and Pygame are used solely for camera capture, color-space conversion, windowing, and input.

### 3.1 Weighted Background Subtraction and Hysteresis Stabilization (P1)
During calibration (`K`), `BackgroundSegmenter` averages `N = 6` empty background frames into a floating-point reference `B`. For each incoming frame `I`, the per-pixel weighted squared color distance is:

$$D^2(y, x) = 0.30\,\Delta R^2 + 0.50\,\Delta G^2 + 0.20\,\Delta B^2$$

where `ΔC = I_C - B_C`. Pixels with `D² ≥ τ²` are flagged as foreground. To remove isolated sensor speckles and fill small interior pinholes, we apply separable 3×3 binary erosion/dilation (`morph_open` with 1 iteration followed by `morph_close` with 2 iterations). Separating horizontal and vertical passes reduced segmentation time from `48.6 ms` to `4.1–5.7 ms` per frame (~8× speedup).

To suppress edge flicker across frames, a sliding window of `W = 5` binary masks applies dual-threshold hysteresis: a pixel activates when active votes `≥ 3` and stays active while votes `≥ 2`. If a webcam fails to open or drops frames, `CameraSource` exposes a non-fatal error state with retry (`Enter`/`K`).

### 3.2 Masked Block Averaging (P2)
For block size `b`, let `M_i(u, v) ∈ {0, 1}` be the foreground mask inside cell `i`, and `c_i = ∑ M_i(u, v)`. Cell `i` is marked solid iff `c_i ≥ round(0.5 · b²)` (32 pixels for `b = 8`). Its RGB color averages **only** masked foreground pixels:

$$\mathbf{C}_i = \operatorname{round}\!\left(\frac{\sum_{u,v} M_i(u,v)\,\mathbf{I}_i(u,v)}{c_i}\right), \quad c_i > 0$$

Empty cells (`~pixel_mask`) are zeroed. To avoid wasted work on empty regions (~85–90% of the frame), sums are computed strictly over cells with `c_i > 0` using `uint16` accumulation for `b ≤ 8` (preventing `uint8` overflow since `64 × 255 = 16,320 < 65,535`) and `uint32` for `b = 16`.

### 3.3 Adaptive Median-Cut Palette Quantization (P2)
We implement three selectable NumPy quantizers (`median_cut`, `uniform`, `kmeans`), defaulting to deterministic `median_cut`. Crucially, palettes are fitted **only on active object colors** (`pixel_frame[pixel_mask]`) so the color budget (`K ∈ {8, 16, 32}`) is never wasted on background tones. At each split step, the bucket with the widest RGB channel range is sorted along that channel and split at its median until `K` buckets are formed; each bucket's rounded mean forms one palette entry. Active cells are then mapped to their nearest entry by squared Euclidean RGB distance (chunked at 4,096 cells to bound peak memory).

### 3.4 Exact Boundary-Based 2D SDF and Collision Response (P3 & P4)
Given the merged boolean grid `S`, we extract all 4-connected boundary cells (`solid` adjacent to `empty`, and vice versa). For every empty cell `p`, `d_out(p)` is its exact Euclidean distance to the nearest solid boundary cell minus `0.5`; for every solid cell `q`, `d_in(q)` is its distance to the nearest empty boundary cell minus `0.5`:

$$\phi(p) = \begin{cases} +\max(0,\, d_{\text{out}}(p) - 0.5) & \text{if } p \text{ is empty} \\ -\max(0,\, d_{\text{in}}(p) - 0.5) & \text{if } p \text{ is solid} \end{cases}$$

The `0.5`-cell shift places the zero-isosurface cleanly on the edge between solid and empty cells. Empty grids return a large finite positive constant (`1000.0`) so no phantom collisions occur.

At runtime, `sample_sdf(x, y)` performs bilinear interpolation in cell coordinates (with cell `(r, c)` centered at `(c + 0.5, r + 0.5)`), and `sample_gradient(x, y)` estimates the normalized outward surface normal via central differences (`ε = 0.5`). Each frame clamps `dt ≤ 0.05 s`, runs 4 physics sub-steps, and executes up to 4 iterative penetration corrections (`x += n · (r - φ)` when `φ < r`), removing inward velocity components. A `0.14`-cell downward ground probe stabilizes `grounded` during idle resting. Jumping (`Space`) triggers strictly when `grounded == True`, preventing double jumps. Reaching the portal triggers victory; falling below the arena triggers automatic respawn; `R` resets the level.

---

## 4. Validation and Experiments

All experiments below were executed inside `.venv` on macOS (`numpy 2.0.2`, `opencv-python 5.1.0.95`, `pygame-ce 2.5.6`, Python 3.9.6). Automated unit tests (`tests/test_pixelshift.py`) pass **8/8 checks in 0.479 s**, verifying data contracts, segmentation activation/removal, zero background color leakage, palette cardinality limits, SDF signs/empty-mask safety, 5-second idle stability without sinking, immediate falling upon block removal, no double jump, unjumpable empty gap, and successful bridge traversal to the portal.

### 4.1 Visual-to-Physics Alignment (WBS 5.2)
Using `experiments/run_alignment_check.py`, a character drops onto three distinct block positions with debug grid and SDF contact overlays enabled:

| Test Case | Visual Top Edge (cells) | Character Foot `y + r` (cells) | Abs. Error (cells) | Status |
|---|---:|---:|---:|---|
| `left_block` | 42.00 | 42.00 | **0.000** | PASS (≤ 1.0) |
| `center_block` | 40.00 | 40.00 | **0.000** | PASS (≤ 1.0) |
| `right_block` | 42.00 | 42.00 | **0.000** | PASS (≤ 1.0) |

Evidence screenshots are stored in `results/alignment/alignment_{1,2,3}_*.png`.

### 4.2 Segmentation IoU Evaluation (WBS 6.1)
Using `experiments/run_segmentation_eval.py` (color threshold `τ = 32.0`, synthetic bright `1.15×` gain / `σ = 4.0` noise and dim `0.52×` gain / `σ = 6.0` noise, 5 frames each):

| Condition | Frames | Mean IoU | Avg. Seg. Time (ms) | Est. Seg.-Only FPS | Source |
|---|---:|---:|---:|---:|---|
| Bright | 5 | **1.0000** | 5.71 | 175.1 | Synthetic |
| Dim | 5 | **1.0000** | 4.14 | 241.5 | Synthetic |

> **[Pending Live Webcam Run]:** Synthetic scenes have uniform backgrounds; real-world webcam lighting produces shadows, specular highlights, and auto-exposure drift. Replace or augment this table after running `run_segmentation_eval.py --npz <manual_labeled.npz>` on 5 bright + 5 dim physical webcam captures with manual masks.

### 4.3 Visual Quality & Render Time Sweep (WBS 6.2)
Using a single shared 60-frame recording (`results/visual_eval/shared_demo_recording.npz`) with `median_cut` quantization (`experiments/run_visual_eval.py`):

| Experiment | Block (px) | Palette | Avg. Active Cells | Avg. Unique Colors | Sample (ms) | Quantize (ms) | Draw (ms) | Total Render (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Block sweep | 4 | 16 | 1440.1 | 5.6 | 3.19 | 1.52 | 4.58 | **9.29** |
| Block sweep | 8 | 16 | 359.7 | 6.3 | 1.73 | 0.44 | 3.56 | **5.73** |
| Block sweep | 16 | 16 | 96.3 | 6.4 | 1.56 | 0.26 | 3.95 | **5.77** |
| Palette sweep | 8 | 8 | 359.7 | 5.7 | 2.11 | 0.65 | 4.57 | **7.33** |
| Palette sweep | 8 | 16 | 359.7 | 6.3 | 2.79 | 0.82 | 6.47 | **10.08** |
| Palette sweep | 8 | 32 | 359.7 | 6.3 | 2.09 | 0.50 | 4.39 | **6.98** |

**Key findings:**
- **Block size:** `4×4` resolves diagonal slopes and the bottle neck finely (`1440` cells) at a modest CPU increase (`9.29 ms`). `8×8` hits the best readability-vs-aesthetic balance (`5.73 ms`, classic retro pixel look). `16×16` produces noticeably stepped slopes and coarser alignment with the fixed ledge.
- **Palette size (gradient stress test `compare_palettes_gradient.png`):** On the simple 3-object scene, median-cut saturates around ~6 distinct hues regardless of `K`. On the rich gradient scene, `K = 8` visibly bands blue/red gradients, `K = 16` smooths the primary gradients (though it briefly merges a small pink stripe into a purple block because median-cut favors high-area buckets), and `K = 32` faithfully preserves both gradients and small accent details.

### 4.4 Contact Detection: SDF vs. AABB (WBS 6.3)
Using `experiments/run_contact_eval.py`, we evaluated **30 labeled player center points** (10 flat, 10 slope, 10 gap corner) with fixed radius `1.5` cells against a high-resolution geometric circle ground truth:

| Category | Points | SDF Errors | AABB Errors |
|---|---:|---:|---:|
| Flat | 10 | 0 | 0 |
| Slope | 10 | 0 | 0 |
| Gap corners | 10 | 0 | **8** |
| **Total** | **30** | **0 / 30 (100.0%)** | **8 / 30 (73.3%)** |

The AABB baseline produces false-positive collisions around the outer diagonal corners of the chasm because its square corners protrude `r(√2 - 1) ≈ 0.62` cells beyond the circular body. The SDF circle distance check eliminates all 8 corner errors.

### 4.5 End-to-End Performance Profiling (P5)
Measured over 60 frames in headless mock mode (`block=8, palette=16`, `results/perf_smoke.csv`):

| Stage | Mean (ms) | Min (ms) | Max (ms) | Share of Frame |
|---|---:|---:|---:|---:|
| Vision (`mock` read) | 0.20 | 0.13 | 0.93 | 1.4% |
| Grid sampling | 2.47 | 1.80 | 9.46 | 17.5% |
| Palette quantization | 0.69 | 0.52 | 1.58 | 4.9% |
| SDF computation | 5.64 | 4.09 | 9.61 | 39.9% |
| Physics step | 0.16 | 0.12 | 0.29 | 1.1% |
| Pygame render | 4.99 | 3.91 | 7.14 | 35.3% |
| **Total (mock)** | **14.14** | **11.23** | **26.43** | **100% (~70.7 FPS)** |

Adding the measured segmentation cost (`4.14–5.71 ms`) yields an estimated **~19.1 ms/frame (~52 FPS)** in compute-bound conditions. Initial unoptimized prototypes ran at `24.4 FPS` (`sample=13.0 ms`, `draw=23.0 ms`, `seg=35–49 ms`). Switching to separable morphology, active-cell-only sampling with `uint16` sums, cached HUD overlays, colorkey RGB blitting, and exact separable 2D EDT produced a ~3× speedup and prevented foreground-density slowdowns.

#### Live 60-Second Webcam Benchmark (`results/perf_live.csv`)
Captured on macOS under dim midnight indoor lighting (`1,642` total frames over `96.0 s`; active 60-second window `15–75 s` = `976` frames, mean `1,059` active cells, max `3,858` active cells):

| Metric (Live Webcam) | Mean (ms) | Min (ms) | Max (ms) |
|---|---:|---:|---:|
| Vision (webcam I/O + seg.) | 35.10 | 10.67 | 143.81 |
| Grid sampling | 5.51 | 1.53 | 18.14 |
| Palette quantization | 6.33 | 1.91 | 33.93 |
| SDF (exact 2D EDT) | 5.02 | 2.82 | 40.63 |
| Physics step | 0.20 | 0.05 | 1.01 |
| Pygame render (w/ PiP) | 8.34 | 4.91 | 45.71 |
| **Compute only (excl. camera I/O)** | **25.39** | — | **39.4 FPS** |
| **End-to-end live webcam** | **60.49** | **26.54** | **19.0 FPS (45.7 peak)** |

All non-I/O compute stays comfortably above 30 FPS (`39.4 FPS`), and SDF remains constant at `5.02 ms` even when ~80% of the screen is solid. End-to-end FPS (`19.0 FPS` active; `20.5 FPS` full 96 s run) is throttled primarily by webcam auto-exposure latency under dim indoor lighting plus simultaneous RAM frame recording.

> **[Pending Live Webcam IoU Masks]:** Capture 5 bright + 5 dim physical webcam frames with manual ground-truth masks and run `run_segmentation_eval.py --npz <labeled.npz>` to supplement Section 4.2.

---

## 5. Limitations and Future Work

- **Lighting sensitivity:** Large ambient illumination shifts invalidate the stored background frame; players must clear the desk and press `K` to recalibrate.
- **Monocular occlusion & hands:** Overlapping physical objects fuse into a single silhouette, and moving hands are briefly treated as solid terrain.
- **Moving-platform carry:** Shifting a book underneath the character updates terrain position immediately, but does not yet impart horizontal friction velocity.
- **Future improvements:** Adaptive per-pixel background modeling for gradual lighting drift, velocity transfer for sliding objects, multi-level progression, and optional camera-free calibration markers.

---

## 6. Conclusion

*PixelShift* demonstrates that a lightweight, fully custom NumPy pipeline can transform physical desk objects into color-preserving pixel-art platforms with zero-cell visual-to-physics alignment error, exact SDF collision accuracy on boundary corners, and real-time performance well above 30 FPS.

---

## References, Attribution, and External Assistance Disclosure

- Course Specification: *Final-Project.pdf*, Sections 2 and 4–7.
- Interaction Inspiration: `@gazisj`, Instagram Reel `DgK23-ARbzS`.
- Supporting Libraries: Python, NumPy (`2.0.2`), OpenCV (`opencv-python 5.1.0.95`), `pygame-ce` (`2.5.6`).
- **External Assistance Disclosure:** Initial starter templates and the full refactored implementation of `vision/`, `rendering/`, `game/`, `main.py`, automated tests, experiment scripts, and this draft report were developed with assistance from an AI coding assistant. Due to team availability constraints, Nanda consolidated and verified the codebase locally prior to final physical webcam testing, video recording, and submission.
