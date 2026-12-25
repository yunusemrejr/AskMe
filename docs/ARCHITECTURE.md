# AskMe Architecture

## Design Principles

1. **Zero third-party Rust crates**: Every core subsystem (neural layers, DSP/FFT, DEFLATE/ZIP/TAR/PNG/BMP/WAV/OpenXML/PDF decoders, quantized vector store, binary serialization, pixel renderer, GTK 3 FFI wrapper) lives in `src/` with zero external crate bloat.
2. **Strict `unsafe` isolation**: The crate sets `#![deny(unsafe_code)]` at the root (`src/lib.rs`). All raw C ABI calls live exclusively inside `src/ui/ffi.rs` (and thin Cairo calls in `src/ui/pixel.rs` / `src/ui/mod.rs`), verified directly against host `gtk+-3.0` and `cairo` headers.
3. **Bounded resource budgets**:
   - Parallel ingestion uses `std::thread::scope` capped to `min(available_parallelism, 6)` threads.
   - Archive extraction enforces Zip-Slip path sanitization, 32 MB per-entry caps, 96 MB per-archive caps, and 512-entry limits.
   - Media files stream via `ffmpeg` pipes at compact analysis resolutions (`96×64` frames, `16 kHz` mono PCM) rather than loading multi-gigabyte videos into memory.

## Module Map

| Module | Responsibility |
| --- | --- |
| `src/ml/tensor.rs` | 8-wide unrolled dot products, GELU/SiLU/RMSNorm, Gram-Schmidt orthogonal init, `ResidualMlp`, symmetric InfoNCE contrastive training with AdamW, per-vector `Int8Vec` quantization, Power Iteration PCA. |
| `src/ml/fft.rs` | In-place Radix-2 Cooley-Tukey 1D & 2D FFT/IFFT, Hann windows, 40-band Mel filterbank, DCT-II MFCCs, YIN fundamental pitch (`f0`) estimator. |
| `src/ml/concepts.rs` | 64 grounded perceptual-semantic axes, modality observability weights, compact ~150-stem cross-modal ontology with synonym clusters, Porter-style stemmer, negation/intensifier algebra, multi-facet query decomposition. |
| `src/ml/projection.rs` | `CrossModalAligner` (physical coupling bridge + InfoNCE-calibrated residual MLP), `assemble_embedding`, and 4-head gated cross-modal attention fusion (`fuse_multimodal_streams`). |
| `src/ml/text_net.rs` | `TextHD-Net` (subword + stem + bigram + char 3/4-gram + synonym-cluster hyperdimensional projection + residual MLP) and exact byte-offset sentence/term span localization (`localize_text_match`). |
| `src/ml/vision_net.rs` | `ScatNet-2D` (CIELAB/HSV color layout, 2-layer 4-orientation Gabor wavelet scattering, 2D FFT Spectral Residual visual saliency + foreground box, contour Fourier lobe & Bar-Neta angularity morphology, Lucas-Kanade dense optical flow). |
| `src/ml/audio_net.rs` | `AudioScatNet-1D` (STFT, 40-Mel/MFCC+Δ, 2D spectro-temporal chirp-ridge filter, YIN `f0` & FM sweep rate, Zwicker roughness 20–75 Hz modulation, onset density, chroma stability, compact waveform generator). |
| `src/ingest/` | Pure-Rust RFC 1951 DEFLATE/ZLIB/GZIP (`deflate.rs`), ZIP/TAR/external archives (`archive.rs`), DOCX/PPTX/XLSX/ODF/EPUB/PDF/HTML/RTF/Code parsers (`documents.rs`), PNG/BMP/PPM/WAV/`ffmpeg` decoders (`media.rs`), parallel router (`mod.rs`). |
| `src/index/` | Quantized multimodal index, online BM25+ IDF, online PPMI semantic co-occurrence expansion, isotropic mean-centering, Modality-Aware Soft-AND re-ranking, temporal peak coalescing (`mod.rs`), and atomic `AKM1` binary store (`store.rs`). |
| `src/media/mod.rs` | Synchronized inline BGRA video frame streamer + PipeWire (`pw-play`) / ALSA (`aplay`) audio playback + live 16-band EQ meter with deterministic child-process cleanup on stop/drop. |
| `src/ui/` | Minimal ABI-verified GTK 3/Cairo FFI (`ffi.rs`), obsidian cyberpunk CSS (`theme.rs`), integer-scaled pixel-art sprites & timeline heatmap (`pixel.rs`), split Master/Inspector GUI with native DnD and keyboard shortcuts (`mod.rs`). |

## Threading & Persistence Model

- **GTK Main Thread**: Owns all widgets and runs a unified 30 Hz `g_timeout_add(33, ...)` loop that drains completed background ingestion payloads, animates the pixel-art Cyber-Owl mascot and drop reticle, and blits decoded BGRA video frames and EQ bars without cross-thread GTK calls.
- **Index Persistence (`AKM1`)**: Written atomically (`index.akm.tmp` → `rename`) to `~/.local/share/askme/index.akm`. Each chunk stores its 256-D Int8 quantized vector (260 bytes), compact stems/clusters, location metadata, salient box, and waveform envelope.
