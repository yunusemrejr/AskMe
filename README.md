# AskMe

**AskMe** (`v0.3.0`) is a compact, local-first Linux desktop application built in Rust + C11 AVX2/FMA SIMD kernels (`0` third-party Rust crate dependencies, **~1.85 MB** stripped release binary including embedded neural weights) for blazing-fast, section-, timestamp-, and spatial-region-level multimodal semantic search.

Drag and drop files, recursive folders, archives, PDFs, Office decks, source code, images, audio, and videos straight into the window. AskMe encodes every section, keyframe, embedded document graphic, PDF page, and acoustic window locally, maps them into a quantized 256-D hypersphere + 32-attribute spatial region index, and lists **every distinct match separately and clickably**—even multiple locations inside the same video, image, or document—opening straight at the exact passage, page, timestamp, and pinpointed bounding box.

## Highlights

- **Open-Vocabulary Spatial Region Pinpointing (`AskMe-PatchNet` + Multi-Scale Proposals)**:
  - Queries like `"a tinfoil icon"`, `"silver crinkled foil"`, `"warning triangle"`, `"gold logo crest"`, or `"red car on the left"` localize arbitrary visual elements across **videos, images, and documents (PDF pages, DOCX/PPTX/XLSX/ODF/EPUB embedded images, HTML images)**.
  - Extracts multi-scale spatial region proposals via O(1) integral images, spectral-residual saliency, dual-threshold connected components, and tight foreground-contour snapping, merged with `AskMe-TinyDet` detections.
  - Runs **`AskMe-PatchNet`** (`assets/patchnet.amp`, 43.9 KB int8 `AMP1` 6-stage DSConvNet, held-out int8 macro F1 **0.8565**, 0.0004 quantization drop) fused with grounded physical material/specular/contour cues to pinpoint every matching region `[x0, y0, x1, y1]` per frame or page.
- **Blazing-Fast Hybrid Retrieval (`< 1 ms` median at 2,000 chunks)**:
  - **C11 AVX2+FMA SIMD Kernels** (`src/native/simd_kernels.c`, compiled via `build.rs` with runtime CPUID dispatch and portable scalar fallback) accelerate `f32`/`int8` dot products, 256-bit POPCNT Hamming scans, and NHWC 1×1 & 3×3 depthwise convolutions.
  - **Two-Stage Hybrid Engine**: BM25+ inverted term/cluster postings + PatchNet/TinyDet attribute postings + 256-bit POPCNT binary coarse pre-filter + pure-Rust **HNSW** ANN graph (`M=16, M0=32`), fused with **Reciprocal Rank Fusion (RRF, k=60)** and **Multi-Region MaxSim Late Interaction**.
  - **Separate Clickable Multi-Match Results**: `AskMeIndex::search_matches` lists every distinct matching timestamp, region, page, or passage separately with calibrated relevance thresholds (no bogus `0.0%` noise hits).
- **Document Visual Ingestion & Bounded OCR**:
  - Extracts embedded images natively from `.docx`, `.pptx`, `.xlsx`, `.odt`, `.odp`, `.ods`, `.epub`, and local HTML/Markdown images, and renders PDF pages via `pdftoppm` so vector icons, charts, and diagrams inside PDFs are visually searchable and pinpointed.
  - Runs optional bounded `tesseract` OCR on scanned/image-only PDF pages and text-dense images/video title cards.
  - Hardened archive & format parsers: verified ZLIB Adler-32 / GZIP CRC-32, bounded external archive extraction, UTF-8-safe slicing, TypeScript `.ts` code detection (never misclassified as MPEG-TS video), EPUB spine order, and aligned XLSX shared strings.
- **Custom On-Device Object Detector & Tracker (`AskMe-TinyDet`)**:
  - 113,979-parameter anchor-free FCOS int8 detector (`assets/detector.amw`, 128.6 KB `AMW1`) with SIMD-accelerated inference, active-frame video un-letterboxing, and constant-velocity multi-object tracking.
- **Optical Pinpoint Bench GTK 3 GUI**:
  - Crisp **Studio Light** (default) and **Studio Dark** (`Dark`/`Light` toggle or `D`) themes with WCAG >= 4.5:1 contrast, clean action hierarchy, and zero third-party UI crates.
  - **Flat Clickable Multi-Match Stream**: Cropped visual thumbnails for images, document visuals, and video hit frames, spatial region badges (`Top-Left`, `Bottom-Right`, `00:06`, `Slide Img`), and live Sieve-Filter modality counts.
  - **Precision Spatial & Temporal Inspector**: Vermilion corner-bracket pinpoint overlays, **2× Optical Loupe Zoom** inset for small visual targets, multi-match clickable pin timeline scrubber with timestamps, `24px` clickable Document Match Minimap, and synchronous/cached + generation-tagged async previews.
  - Attribution footer: `a project by yunusemrevurgun.com, part of his Penguin Apps collection`.

## Quick Start

### Run directly from source

```bash
./run.sh
```

Pass files/folders or `--dark`:

```bash
./run.sh --dark ~/Documents ~/Videos/demo.mp4
```

### Search operators

Works in the search box and with `--query`, alongside natural language:

| Operator | Finds |
| --- | --- |
| `"annual report"` | these words next to each other, also across line breaks and in `annualReport` |
| `-draft`, `-"old plan"` | sections without these words |
| `type:pdf`, `type:image,video` | files with this extension or of this kind (`image`, `video`, `audio`, `code`, `documents`, `text`) |
| `name:report` | files whose name contains this |
| `in:projects`, `in:"My Files"` | files whose path contains this |

`type:`, `name:`, and `in:` can be negated (`-type:zip`), and used alone to list files.

### Install as a native Linux desktop app

```bash
./install.sh
```

Installs `~/.local/bin/askme`, `~/.local/share/applications/askme.desktop`, and `~/.local/share/icons/hicolor/scalable/apps/askme.svg`. Remove anytime with `./uninstall.sh`.

### Headless CLI mode

```bash
./run.sh --cli --add ./my_folder --query "a tinfoil icon" --objects
./run.sh --cli --query 'budget type:pdf' --json --limit 10
./run.sh --cli --stats
./run.sh --cli --clear
./run.sh --bench
./run.sh --bench-video ~/clip.mp4
```

## Requirements (Linux)

- Rust toolchain (`rustc` / `cargo`, edition 2021) + C compiler (`cc`/`gcc`/`clang`, optional for AVX2 SIMD; falls back cleanly to scalar Rust)
- GTK 3, Cairo & Pango runtime libraries
- Optional runtime helpers for extended formats, PDF visual rendering, OCR, and playback: `ffmpeg`, `ffprobe`, `pdftoppm`, `pdftotext`, `tesseract`, `pw-play` (or `aplay`), `7z`, `mpv`

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Module map, C11 AVX2 SIMD bridge, `AKM3` store (with `AKM1`/`AKM2` backward compatibility), document visual ingestion, threading, and GUI architecture.
- [docs/MATH_AND_ML.md](docs/MATH_AND_ML.md) — Mathematical specification of `AskMe-PatchNet` (`AMP1`), Multi-Scale Region Proposals, HNSW + 256-bit POPCNT + BM25+ + RRF + Multi-Region MaxSim, `ScatNet-2D`, `AudioScatNet-1D`, `TextHD-Net`, InfoNCE alignment, and `AskMe-TinyDet`.

## Measured Benchmarks (this machine)

Recorded on AMD Ryzen 5 7530U (6C/12T, CPU-only, `C-AVX2+FMA`):

| Metric | Measured |
| --- | --- |
| Stripped release binary (total) | **1.85 MB** (1,850,256 B) |
| `AskMe-PatchNet` weights (`assets/patchnet.amp`) | **43,944 B** (43 KB int8 `AMP1`) |
| `AskMe-TinyDet` weights (`assets/detector.amw`) | **128,629 B** (126 KB int8 `AMW1`) |
| `AskMe-PatchNet` held-out val macro F1 (int8) | **0.8565** (`metallic_foil` 0.9720, `chart_diagram` 1.0000, `warning_sign` 0.9565) |
| 2,000-chunk hybrid search latency (median / p95) | **0.87 ms** / **1.30 ms** |
| Multi-location image / video / doc pinpoint search | **0.10–0.26 ms** |
| `AskMe-TinyDet` latency 4-thread p95 @160×160 | **7.59 ms** |
| `AskMe-TinyDet` held-out COCO-20 val mAP@0.5 (int8) | **0.0527** (FP32 0.0531; honest compact baseline) |

## Testing

```bash
cargo clippy --release --all-targets -- -D warnings
cargo test --release -- --nocapture
bash scripts/accuracy_gate.sh
```
