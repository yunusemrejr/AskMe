# AskMe

**AskMe** is a compact, local-first Linux desktop application written in pure Rust (`0` third-party crate dependencies, ~830 KB stripped release binary) for instant, section- and timestamp-level multimodal semantic search.

Drag and drop files, recursive folders, archives, PDFs, Office decks, source code, images, audio, and videos straight into the window. AskMe encodes every section, frame, and acoustic window locally using custom pure-Rust neural networks and signal-processing pipelines, maps everything into a unified 256-dimensional Int8-quantized hypersphere, and opens each search hit directly at the relevant passage, slide, page, line, or second.

## Highlights

- **Zero External ML Libraries & Zero Pretrained Checkpoints**: Every tensor kernel, 1D/2D Radix-2 FFT, Gabor Wavelet Scattering CNN (`ScatNet-2D`), 1D Spectro-Temporal Bioacoustic Chirp/YIN/Roughness CNN (`AudioScatNet-1D`), Hyperdimensional Subword SwiGLU Text Encoder (`TextHD-Net`), InfoNCE-calibrated `CrossModalAligner`, and Int8 quantized index is built directly in Rust.
- **Comically Small Footprint**: Zero crates in `Cargo.toml`; release binary compiles in ~7 seconds to under 900 KB with fat LTO and symbol stripping.
- **Universal Drag-and-Drop Ingestion**:
  - **Documents & Code**: `.docx`, `.pptx` (+ speaker notes), `.xlsx`, `.odt`, `.odp`, `.ods`, `.epub`, `.pdf`, `.html`, `.rtf`, `.md`, `.txt`, `.json`, `.yaml`, `.toml`, `.csv`, and 35+ programming languages.
  - **Archives**: `.zip`, `.tar`, `.tar.gz`/`.tgz`, `.gz` natively in pure Rust (Zip-Slip & zip-bomb guarded), plus `.7z`, `.rar`, `.tar.xz`, `.tar.zst`, `.tar.bz2`, `.xz`, `.zst`, `.bz2`.
  - **Media**: PNG, BMP, PPM/PGM, and WAV natively in pure Rust; JPEG, WebP, GIF, TIFF, MP3, OGG, FLAC, M4A, OPUS, MP4, MKV, WEBM, MOV, AVI via streaming `ffmpeg`/`ffprobe`.
- **Contextual Instant-Jump Previewers**:
  - **Text / Code / Office / PDF**: Scrolls directly to the matching sentence/page/slide/line with highlighted passage and matched terms/synonyms.
  - **Video**: Built-in inline cyberpunk video player opening right at the matched second (e.g., `00:44`) with a magenta relevance heatmap timeline and synchronized PipeWire/ALSA audio.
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
./run.sh --cli --add ./my_folder --query "bird at night and angry"
./run.sh --cli --stats
./run.sh --cli --clear
```

## Requirements (Linux)

- Rust toolchain (`rustc` / `cargo`, edition 2021)
- GTK 3 & Cairo runtime libraries (pre-installed on Ubuntu / GNOME / Xfce desktops)
- Optional runtime helpers for extended formats and playback: `ffmpeg`, `ffprobe`, `pw-play` (or `aplay`), `pdftotext`, `7z`, `mpv`

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Module map, zero-dependency design, threading, persistence (`AKM1`), and safety boundaries.
- [docs/MATH_AND_ML.md](docs/MATH_AND_ML.md) — Mathematical specification of `ScatNet-2D`, `AudioScatNet-1D`, `TextHD-Net`, InfoNCE cross-modal alignment, Int8 quantization, and Modality-Aware Soft-AND ranking.

## Testing

```bash
cargo test --release -- --nocapture
```
