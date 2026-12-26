# Mathematics & Custom Machine Learning in AskMe (`v0.3.0`)

AskMe combines **compact int8 convolutional networks** (`AskMe-PatchNet` + `AskMe-TinyDet`), **multi-scale integral-image + spectral-residual region proposals**, **wavelet-scattering signal encoders**, **hyperdimensional subword coding**, **symmetric bidirectional InfoNCE alignment**, and **two-stage hybrid ANN + Multi-Region MaxSim retrieval** in a ~1.85 MB native binary with C11 AVX2+FMA SIMD kernels.

## 1. Unified 256-D Hyperspherical Representation (`S^255`) & 256-Bit Binary Sketches

Every chunk and query maps onto a unit vector `z ∈ S^255` stored as per-vector symmetric Int8 (`260 B/chunk`) alongside a 256-bit sign sketch `b ∈ {0,1}^256` (`32 B/chunk`):
- **Subspace 1 (`z[0..64]`)**: 64 grounded perceptual-semantic physical axes.
- **Subspace 2 (`z[64..192]`)**: Structural / hyperdimensional subword, Gabor scattering, or MFCC+chroma subspace.
- **Subspace 3 (`z[192..256]`)**: Cross-modal bottleneck trained via symmetric bidirectional InfoNCE (`(L_{a→b} + L_{b→a})/2`) with RMSNorm and AdamW over 24 structured modality-partial scene archetypes (36 epochs).

## 2. Open-Vocabulary Spatial Pinpointing (`AskMe-PatchNet` + Multi-Scale Regions)

### Multi-Scale Region Proposer (`src/ml/regions.rs`)
1. Resizes active image/frame/document-page (after cropping video letterbox bars via `unletterbox_video_frame`) to a `128×128` working grid.
2. Computes O(1) integral images (`luma`, `luma²`, `saturation`, `Sobel edge`, `specular-crinkle highlight`), border-ring opponent-Lab foreground distance, and `64×64` 2D FFT spectral-residual saliency.
3. Extracts candidate regions from dual-threshold Union-Find connected components, multi-scale sliding-window peaks, and `AskMe-TinyDet` detections; snaps coarse open-vocab proposals tightly around active foreground contours (`refine_bbox_to_foreground`) and merges with IoU NMS.

### `AskMe-PatchNet` (`AMP1`, 43,944 bytes int8, `src/ml/patch_net.rs`)
- Input: `48×48×3` bilinear crop (6% context margin), normalized `x = rgb / 127.5 - 1.0`.
- Backbone: `stem(3→24,s2)` → `b1(24→32,s2)` → `b2(32→48,s2)` → `b3(48→48,s1,res)` → `b4(48→64,s2)` → `b5(64→96,s1)` (depthwise-separable Conv+BN+ReLU6 folded into per-channel int8), followed by `[GAP(96), GMP(96)] → fc1(192→96, ReLU6) → head(96→32, sigmoid)` (39,104 parameters).
- Predicts 32 multi-label visual attributes spanning **Materials** (`metallic_foil`, `shiny_metal`, `gold_brass`, `glass_crystal`, `paper_document`, `wood_natural`, `fabric_soft`, `glossy_plastic`, `liquid_water`, `glowing_light`), **Visual Forms** (`icon_emblem`, `logo_crest`, `text_label`, `chart_diagram`, `ui_control`, `warning_sign`, `kitchen_utensil`, `food_organic`, `tech_device`, `living_subject`), and **Geometry/Tone** (`crinkled_faceted`, `circular_round`, `rectangular_box`, `triangular_pointed`, `star_burst`, `elongated_slim`, `high_contrast_graphic`, `photorealistic`, `dark_moody`, `bright_vivid`, `warm_toned`, `cool_achromatic`).
- Held-out validation macro F1 (`tools/patchnet/train_patchnet.py`, strictly disjoint COCO-2017 splits + realistic rendered icon/material/foil/document crops): **FP32 0.8569 → int8 AMP1 0.8565**.
- At inference, neural probabilities (`0.65`) blend with grounded physical specular-crinkle, icon perimeter-contrast, and shape-moment cues (`0.35`), paired with foreground-weighted CIELAB dominant color and 3×3 position bucket.

## 3. Two-Stage Hybrid Retrieval, RRF & Multi-Region MaxSim (`src/index/`)

1. **Stage 1 — Fast Candidate Generation**:
   - Corpora `<= 512` chunks run exact SIMD scan (`< 0.25 ms`).
   - Larger corpora union four O(sublinear) candidate streams: BM25+ inverted term/cluster postings (top-80), PatchNet attribute + TinyDet class postings (top-80), 256-bit POPCNT Hamming coarse scan (top-96), and pure-Rust **HNSW** (`M=16, M0=32, ef_search=36`, top-48) using C AVX2 `_mm256_madd_epi16` int8×int8 cosine distance.
2. **Stage 2 — Multi-Region MaxSim & Reciprocal Rank Fusion**:
   - Every proposed `VisualRegion` inside a candidate chunk is scored conjunctively (arithmetic + geometric) against `PatchQueryTarget` attributes, color hints, 3×3 position hints, and precomputed class bitmasks (zero per-candidate string allocations).
   - Non-overlapping matching regions within the **same** image, video frame, or document page emit **separate clickable `SectionHit`s** (with IoU + containment + center-distance suppression preventing duplicate sub-boxes on the same icon).
   - Lexical BM25+, dense SIMD cosine, and Multi-Region MaxSim rankings fuse via **RRF (`k = 60`)** blended with calibrated absolute confidence and per-file + per-hit relevance cutoffs, preventing bogus `0.0%` results.
   - Measured 2,000-chunk latency: **0.87 ms median / 1.30 ms p95**.

## 4. Vision (`ScatNet-2D`), Audio (`AudioScatNet-1D`), & Object Detector (`AskMe-TinyDet`)

- **`ScatNet-2D`**: 2-layer 4-orientation Gabor wavelet scattering + 2D FFT spectral-residual saliency + foreground contour harmonics + Lucas-Kanade optical flow, with flat-graphic gating so solid/patterned blue title cards route to `DocumentTextUi`/`ArtMedia` rather than `WaterOcean`.
- **`AudioScatNet-1D`**: 512-sample Hann STFT, 40-Mel/MFCC+Δ, 2D chirp-ridge convolution, YIN `f0` + FM sweep velocity, Zwicker roughness (20–75 Hz), onset rate.
- **`AskMe-TinyDet` (`AMW1`, 128,629 B int8)**: 113,979-param DSConv + 3-level FPN + FCOS head @160×160 with C AVX2 conv acceleration (`7.59 ms` 4-thread p95). True int8 `.amw` eval (`tools/detector/eval_coco.py --amw`) on held-out 600-image COCO-20 val: mAP@0.50 **0.0527**, P@0.25 0.0707, R@0.25 0.2320.
