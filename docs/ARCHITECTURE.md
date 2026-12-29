# AskMe Architecture (`v0.3.0`)

## Design Principles

1. **Zero third-party Rust crates**: Every neural layer, DSP transform, DEFLATE/ZIP/TAR/PNG/BMP/WAV/OpenXML/PDF decoder, HNSW/inverted index, `AKM3` serializer, optical Cairo renderer, and GTK 3 FFI wrapper lives directly in `src/` alongside a tiny optional C11 AVX2+FMA SIMD kernel library (`src/native/simd_kernels.c`).
2. **Strict `unsafe` isolation**: `#![deny(unsafe_code)]` is enforced at crate root (`src/lib.rs`). Raw FFI is isolated strictly to `src/ml/simd.rs` (bounds-checked slice wrappers around `simd_kernels.c`) and `src/ui/{ffi.rs,pixel.rs,mod.rs}` (GTK 3 / Cairo / Pango C ABI).
3. **Bounded resource & safety budgets**:
   - Parallel ingestion uses `std::thread::scope` capped to `min(available_parallelism, 6)` threads.
   - ZLIB/GZIP streams verify Adler-32 and CRC-32/ISIZE checksums; external archive extraction (`tar`/`7z`/`xz`/`zst`/`bz2`) enforces 32 MB per-entry, 96 MB total, and 512-entry limits while rejecting symlinks and path traversal (`..`/absolute/drive paths).
   - Image decoders enforce `MAX_IMG_DIM = 16384` and `MAX_IMG_PIXELS = 33_554_432`; PDF visual rendering caps at 16 pages (`pdftoppm -r 100`) and bounded OCR (`tesseract`, <= 4 s/page, <= 8 pages/PDF, <= 4 title cards/video).
   - Video keyframes are motion-gated (`MAX_KEYFRAMES = 900`), un-letterboxed back to exact source aspect (`unletterbox_video_frame`) before detection, region proposal, color estimation, OCR, and visual encoding.

## Module Map

| Module | Responsibility |
| --- | --- |
| `src/native/simd_kernels.c` + `src/ml/simd.rs` | C11 runtime-dispatched AVX2+FMA kernels (`dot_f32`, `dot_i8_f32`, `dot_i8_i8`, `hamming_256`, `conv1x1_nhwc`, `conv_dw3x3_nhwc`) with portable scalar fallback. |
| `src/ml/tensor.rs` | SIMD-accelerated dot products, GELU/SiLU/RMSNorm, `ResidualMlp`, symmetric bidirectional InfoNCE training with AdamW, per-vector `Int8Vec` quantization + 256-bit `sign_bits`. |
| `src/ml/fft.rs` | In-place Radix-2 Cooley-Tukey 1D & 2D FFT/IFFT, Hann windows, 40-band Mel filterbank, MFCCs, YIN `f0`. |
| `src/ml/concepts.rs` | 64 grounded perceptual axes, strictly sorted `STOPWORDS`, ~850-stem open-vocabulary visual/material/icon/shape/object lexicon, Porter stemmer, negation algebra, `PatchQueryTarget` 32-attribute mapper. |
| `src/ml/patch_net.rs` | `AskMe-PatchNet` (`AMP1`, 43.9 KB int8) 48×48 6-stage DSConvNet runtime predicting 32 visual material, icon/form, and shape attributes via AVX2 SIMD. |
| `src/ml/regions.rs` | Multi-scale visual region proposer (O(1) integral images, border-ring Lab foreground distance, 64×64 spectral-residual saliency, dual-threshold connected components, multi-scale peaks, tight foreground-contour snapping `refine_bbox_to_foreground`, TinyDet merge, PatchNet + physical material/icon fusion). |
| `src/ml/detect.rs` | `AskMe-TinyDet` (`AMW1`, 128.6 KB int8) DSConv-FPN-FCOS object detector with strict scale/bias validation and SIMD conv dispatch. |
| `src/ml/vision_net.rs` | `ScatNet-2D` (Gabor wavelet scattering, spectral residual saliency, morphology, optical flow, graphic/title-card water-false-positive gating). |
| `src/ml/text_net.rs` & `src/ml/audio_net.rs` & `src/ml/projection.rs` | `TextHD-Net` + exact byte-offset span localization, `AudioScatNet-1D`, and InfoNCE-calibrated `CrossModalAligner`. |
| `src/objects.rs` | Multi-object constant-velocity tracker retaining completed summaries, safe non-zero track ID wrap, foreground-weighted color estimation, 3×3 spatial position buckets. |
| `src/ingest/` | Checksummed DEFLATE/ZLIB/GZIP (`deflate.rs`), safe archives (`archive.rs`), UTF-8-safe Office/PDF/EPUB/HTML/Code parsers + embedded ZIP/PDF/local visual extraction & OCR (`documents.rs`), bounded image/audio/video decoders (`media.rs`), `.ts` TypeScript-aware parallel router (`mod.rs`). |
| `src/index/` | Pure-Rust `HnswIndex` + 256-bit POPCNT scanner (`ann.rs`), BM25+ / attribute / class inverted postings, RRF (k=60), Multi-Region MaxSim late interaction, flat clickable `SearchMatch` API (`mod.rs`), and atomic `AKM3` persistence with `AKM1`/`AKM2` backward compatibility (`store.rs`). |
| `src/media/mod.rs` | Synchronized BGRA video + PipeWire/ALSA audio controller with deterministic thread-join-first child cleanup, audio-clock A/V sync, `clear_media()`, `load_document_visual_bgra()`, and `load_still_frame_bgra_exact()`. |
| `src/ui/` | Optical Pinpoint Bench GTK 3 + Cairo GUI: Studio Light & Dark themes (`theme.rs`), geometric vector Owl mark, cropped thumbnails, pinpoint overlays, 2× Optical Loupe inset, match-pin timeline, and 24px document minimap (`pixel.rs`), leak-free RAII CSS & FFI (`ffi.rs`), and cached + generation-tagged async master-detail bench (`mod.rs`). |

## Index Jobs & Sync

- **Index Jobs (`src/index/sync.rs`)**: Adding, syncing, and removing run one at a time on a worker thread against a copy of the indexed content; the GTK thread keeps searching the current index and swaps in the finished one. A sync compares size and modification time, and re-reads files once when `INGEST_VERSION` is raised. Bump it whenever extraction or encoding improves.
- **Catalog**: Added folders, removed paths, and files without content are stored in a `CATL` section after the last chunk. v0.3.0 ignores it, so indexes stay readable in both directions.

## Threading & Persistence Model

- **GTK Main Thread**: Owns all widgets, caches up to 24 decoded BGRA preview frames (`preview_cache`), runs fast synchronous decode for small images/ZIP visuals, and dispatches heavy PDF/video still decodes off-thread tagged with a monotonic `preview_gen` counter drained in a 30 Hz `g_timeout_add` loop (cleaned up via `g_source_remove` on destroy).
- **Index Persistence (`AKM3`)**: Written atomically (`index.akm.tmp` → `rename`) to `~/.local/share/askme/index.akm` using `u32` counts throughout (eliminating `u16` overflow), storing Int8 vectors, quantized detections, per-chunk `VisualRegion` descriptors, `visual_ref` visual-source locators, and track summaries. `load_index` validates `file_id` bounds and finite floats and seamlessly loads legacy `AKM1` and `AKM2` files.
