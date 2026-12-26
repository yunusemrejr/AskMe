# AskMe

**AskMe** is a compact, local-first Linux desktop application written in pure Rust (`0` third-party crate dependencies, ~1.29 MB stripped release binary) for instant, section- and timestamp-level multimodal semantic search, now with on-device object detection, tracking, and object-aware video search.

Drag and drop files, recursive folders, archives, PDFs, Office decks, source code, images, audio, and videos straight into the window. AskMe encodes every section, frame, and acoustic window locally using custom pure-Rust neural networks and signal-processing pipelines, maps everything into a unified 256-dimensional Int8-quantized hypersphere, and opens each search hit directly at the relevant passage, slide, page, line, or second.

## Highlights

- **Zero External ML Libraries & Zero Pretrained Checkpoints**: Every tensor kernel, 1D/2D Radix-2 FFT, Gabor Wavelet Scattering CNN (`ScatNet-2D`), 1D Spectro-Temporal Bioacoustic Chirp/YIN/Roughness CNN (`AudioScatNet-1D`), Hyperdimensional Subword SwiGLU Text Encoder (`TextHD-Net`), InfoNCE-calibrated `CrossModalAligner`, and Int8 quantized index is built directly in Rust.
- **Custom On-Device Object Detector & Tracker**: `AskMe-TinyDet` v4 is an anchor-free FCOS-style int8 detector (depthwise-separable CNN backbone, 3-level FPN, 113,979 parameters, 128,629-byte `AMW1` weights) trained from random initialization by `tools/detector/` on a 20,000-image / 20-class COCO 2017 subset with scale/translation/flip/photometric/cutout augmentation. Video keyframes are letterboxed to 160×160 and motion-gated; detections are tracked across time with stable IDs, color buckets, and coarse positions. Pure-Rust inference, zero runtime crates.
- **Object-Aware Search & UI**: Queries like `red car on the left` or `car without red` match object attributes bound to the same detection (including negation), and video results show labeled boxes on paused matched frames, object chips, and per-track timeline stripes. CLI exposes `--objects` and object/track counts in `--stats`.
- **Comically Small Footprint**: Zero crates in `Cargo.toml`; stripped release binary is ~1.29 MB including embedded detector weights.
- **Universal Drag-and-Drop Ingestion**:
  - **Documents & Code**: `.docx`, `.pptx` (+ speaker notes), `.xlsx`, `.odt`, `.odp`, `.ods`, `.epub`, `.pdf`, `.html`, `.rtf`, `.md`, `.txt`, `.json`, `.yaml`, `.toml`, `.csv`, and 35+ programming languages.
  - **Archives**: `.zip`, `.tar`, `.tar.gz`/`.tgz`, `.gz` natively in pure Rust (Zip-Slip & zip-bomb guarded), plus `.7z`, `.rar`, `.tar.xz`, `.tar.zst`, `.tar.bz2`, `.xz`, `.zst`, `.bz2`.
  - **Media**: PNG, BMP, PPM/PGM, and WAV natively in pure Rust; JPEG, WebP, GIF, TIFF, MP3, OGG, FLAC, M4A, OPUS, MP4, MKV, WEBM, MOV, AVI via streaming `ffmpeg`/`ffprobe`. Images and video keyframes run the embedded detector; video keyframe extraction uses adaptive 4/2/1/0.5 fps sampling plus motion gating (≤0.5 s gap while moving, 2 s static heartbeat).
- **Contextual Instant-Jump Previewers**:
  - **Text / Code / Office / PDF**: Scrolls directly to the matching sentence/page/slide/line with highlighted passage and matched terms/synonyms.
  - **Video**: Built-in inline cyberpunk video player opening right at the matched second (e.g., `00:44`) with a magenta relevance heatmap timeline, per-track stripes, labeled object boxes on paused match frames, object chips, and synchronized PipeWire/ALSA audio.
  - **Audio**: Built-in waveform + magenta relevance envelope + live 16-band pixel EQ player starting right at the matched second.
  - **Image**: Crisp preview canvas with cyberpunk corner targeting brackets around the neural salient foreground region.
- **Cyberpunk Minimalist GTK 3 Native UI**: Obsidian dark palette, disciplined electric cyan and hyper magenta signals, integer-scaled pixel-art Cyber-Owl scanner mascot and modality glyphs, full keyboard navigation (`Ctrl+F`, `Ctrl+O`, `↑/↓`, `Space`, `Esc`, `Ctrl+Q`).

## Quick Start

### Run directly from source

```bash
./run.sh
```

You can also pass files or folders directly:

```bash
./run.sh ~/Documents ~/Videos/wildlife.mp4
```

### Install as a native Linux desktop app

```bash
./install.sh
```

Installs `~/.local/bin/askme`, `~/.local/share/applications/askme.desktop`, and `~/.local/share/icons/hicolor/scalable/apps/askme.svg`. Launch from your Ubuntu/GNOME app menu ("AskMe") or by running `askme`. Remove anytime with `./uninstall.sh`.

### Headless CLI mode

```bash
./run.sh --cli --add ./my_folder --query "bird at night and angry" --objects
./run.sh --cli --stats
./run.sh --cli --clear
./run.sh --bench                      # JSON: weights/binary size, latency, index growth
./run.sh --bench-video ~/clip.mp4     # adds video ingest/detection/track stats
```

## Requirements (Linux)

- Rust toolchain (`rustc` / `cargo`, edition 2021)
- GTK 3 & Cairo runtime libraries (pre-installed on Ubuntu / GNOME / Xfce desktops)
- Optional runtime helpers for extended formats and playback: `ffmpeg`, `ffprobe`, `pw-play` (or `aplay`), `pdftotext`, `7z`, `mpv`

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Module map, zero-dependency design, threading, persistence (`AKM2`, legacy `AKM1` load), detector runtime, and safety boundaries.
- [docs/MATH_AND_ML.md](docs/MATH_AND_ML.md) — Mathematical specification of `ScatNet-2D`, `AudioScatNet-1D`, `TextHD-Net`, InfoNCE alignment, `AskMe-TinyDet` FCOS detector and int8 `AMW1` format, tracker, object-bound ranking, and `AKM2`.

## Measured Benchmarks (this machine)

Recorded in `docs/benchmarks_final.json` (AMD Ryzen 5 7530U, CPU-only):

| Metric | Measured | Budget |
|---|---|---|
| Detector weights (`assets/detector.amw`) | 128,629 B | ≤ 1.2 MB |
| Stripped release binary | 1,291,032 B | ≤ 2.5 MB |
| Detector latency single-thread p95 @160×160 | 5.18 ms | — |
| Detector latency 4 concurrent workers p95 | 8.21 ms | ≤ 25 ms |
| Dense index growth (16 objects/chunk) | 1.445× | ≤ 1.6× |
| Held-out COCO-20 val mAP@0.5 (v4 epoch 8, 600 images) | **0.053** | — |
| Video ingest (50 s fixture) | 449 ms, 32 keyframes, 155 detections, 16 tracks | — |

### Accuracy (measured, honest)

The detector is a from-scratch 114k-parameter model trained on our local 20,000-image/600-val 20-class COCO 2017 subset and exported with int8 weights. On the fixed held-out 600-image COCO-20 validation split it reaches **mAP@0.5 0.053**, precision@0.25 0.071, recall@0.25 0.232 (up from v3's 0.011 / 0.032 / 0.138, a 4.8x mAP improvement), with 18 of 20 classes > 0 AP (person 0.157, tv 0.221, bus 0.180, cat 0.123, laptop 0.089, cow 0.049). It is **not COCO SOTA** and still far below the project's aspirational 0.20 mAP floor and large pretrained detectors: precision is low (many false positives at score 0.25) and rare/small classes remain weak. The pipeline, tracker, UI and index are functional and verified end-to-end on real-image and real-video fixtures (`tests/detector_accuracy.rs`); closing the remaining accuracy gap needs more training epochs/data and a stronger model within the size/latency budget. Never treat the benchmark as SOTA accuracy.

### Training Provenance

- Dataset: COCO 2017 (cocodataset.org) 20-class subset (person, bicycle, car, motorcycle, bus, truck, bird, cat, dog, horse, sheep, cow, bottle, chair, potted plant, tv, laptop, cell phone, book, clock); 20,000 train / 600 held-out val images; annotations CC BY 4.0, images under their Flickr licenses; cached letterboxed 160×160 at `/tmp/askme-data` (dev-only).
- Tooling: `tools/detector/{data.py,model.py,train.py,export.py}` (dev-only Python/PyTorch; not linked into the Rust binary).
- `assets/detector.amw` sha256 `ff58200b65bacaf3ba9cb73a46f12acf603b746e95337664fcd85875ef5161f3`; metrics copied from training run (v4 best epoch 8 of augmented run, 20k uniform images).
- Accuracy regression gates: `scripts/accuracy_gate.sh` runs `tests/detector_accuracy.rs` (8 real COCO val photos + a real-content video through the full ingest pipeline, asserting class + IoU≥0.5 + score) and, when the dev cache and checkpoint are present, `tools/detector/eval_coco.py` against `docs/accuracy_baseline.json` (held-out mAP/P/R + per-class floors).
- Weights are trained from random initialization; no downloaded or distilled pretrained weights are used.
- Architecture note: the detector stem is a learned strided 3×3 convolution (the project's Gabor wavelet scattering remains in the visual encoder `src/ml/vision_net.rs`), followed by a depthwise-separable backbone, 3-level FPN, and FCOS head.

## Testing

```bash
cargo test --release -- --nocapture
```
