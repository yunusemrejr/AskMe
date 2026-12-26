# Mathematics & Custom Machine Learning in AskMe

AskMe solves local cross-modal retrieval (`Text ↔ Image ↔ Audio ↔ Video`) without external ML libraries or downloaded multi-hundred-megabyte checkpoints by combining **mathematically grounded wavelet-scattering networks**, **hyperdimensional subword coding**, **startup InfoNCE contrastive alignment**, **online corpus adaptation**, and **modality-aware compositional Soft-AND ranking**.

## 1. Unified 256-D Hyperspherical Representation (`S^255`)

Every indexed section, image, audio window, video timestamp, and user query is projected onto a single L2-normalized vector `z ∈ S^255` partitioned into three balanced orthogonal subspaces:

1. **Subspace 1 (`z[0..64]`, energy weight `0.65`) — Grounded Perceptual-Semantic Manifold `P`**:
   64 physical-perceptual axes spanning Illumination/Time (6), Chromatic/Material (10), Visual Morphology & Scene Geometry (14), Acoustic & Bioacoustic Physics (16), Russell's Circumplex Affect & Motion Dynamics (12), and High-Level Domains (6).
2. **Subspace 2 (`z[64..192]`, energy weight `0.58`) — Structural / Lexical Residual Subspace**:
   - *Text/Code/Docs*: Signed orthogonal Johnson-Lindenstrauss projections of exact tokens, Porter stems, word bigrams, character 3/4-grams, and canonical synonym-cluster IDs, passed through `TextHD-Net`'s residual GELU + RMSNorm MLP (`128 → 160 → 128`).
   - *Images/Frames*: 4×4 spatial RGB pyramid + 12-bin perceptual hue histogram + Layer-1 & Layer-2 Gabor scattering energies + saliency/morphology/flow scalars, projected via `VisionNet`'s residual MLP (`96 → 128 → 128`).
   - *Audio*: Mean/std/Δ MFCCs + 12-bin chroma + spectral/modulation descriptors, projected via `AudioNet`'s residual MLP (`64 → 112 → 128`).
3. **Subspace 3 (`z[192..256]`, energy weight `0.49`) — Cross-Modal Contrastive Bottleneck**:
   Computed by `CrossModalAligner`: a symmetric physical cross-axis coupling matrix (`AvianBird ↔ AvianChirp`, `AngerThreat ↔ HarshAggressiveSound + HighArousal + MotionFastErratic`, etc.) feeding a residual GELU/RMSNorm MLP (`64 → 80 → 64`) trained at startup (~2 ms) using 36 epochs of **InfoNCE contrastive loss** with decoupled AdamW over 24 structured modality-partial scene archetypes.

## 2. Vision Neural Pipeline (`ScatNet-2D`)

Inspired by Bruna & Mallat (2013) Wavelet Scattering Networks and Hou & Zhang (2007) Spectral Residual Saliency:

- **Layer-1 Gabor Convolution**: Convolves `64×64` Rec. 709 luminance with complex zero-DC Gabor wavelets at `θ ∈ {0°, 45°, 90°, 135°}` and takes modulus `M_θ(x,y) = |I * ψ_θ|`.
- **Layer-2 Scattering**: Extracts directional spatial gradients of each modulus map (`16` cross-orientation features), cleanly separating organic feather/foliage micro-texture from rectilinear architecture and periodic document text lines.
- **2D FFT Spectral Residual Saliency**: Transforms luminance via custom Radix-2 2D FFT, computes log-amplitude residual `R = log|F| - h_3 * log|F|`, and reconstructs the foreground saliency heatmap via 2D IFFT.
- **Foreground Morphology & Affect**:
  - Radial contour 16-sector Fourier harmonics (`H_2`, `H_3`) + concavity (`1 - solidity`) detect winged/beaked silhouettes vs solid blobs or rectangles.
  - Bar & Neta (2006) edge angularity (`45°/135°` foreground dominance) + high contrast + internal warm/crimson focal spots + Lucas-Kanade erratic optical flow burst score drive visual `AngerThreat` and `HighArousal`.

## 3. Audio Neural Pipeline (`AudioScatNet-1D`)

Operating on 2.0-second windows of 16 kHz mono PCM (512-sample Hann STFT, 256-sample hop):

- **Bioacoustic Avian Chirp Detector**: Combines `1.65–7.8 kHz` band energy, peak-to-mean tonal crest (rejecting broadband noise), **2D spectro-temporal diagonal ridge convolution** over upper log-Mel bands (detecting narrowband rising/falling chirp trajectories), and **YIN pitch `f0(t)`** with FM sweep velocity `|df0/dt|`.
- **Psychoacoustic Aggression & Loudness**: Combines RMS dBFS loudness, upper-band spectral sharpness (`> 2.4 kHz`), **Zwicker Roughness** (20–75 Hz high-pass envelope amplitude modulation), half-wave rectified spectral flux, and rapid agitated onset rate (`onsets/sec`).

## 4. Video Cross-Modal Attention Fusion

Each video timestamp combines `Visual`, `Motion`, `Audio` (weighted by acoustic RMS energy so silent gaps never dilute vision), and optional `Subtitle` streams via **4-head scaled dot-product attention** over the 64-D perceptual subspace blended with cross-stream peak pooling so visual-only cues (`night`) and audio-only cues (`bird chirp`) jointly survive in the fused embedding.

## 5. Per-Vector Symmetric Int8 Quantization

Each unit-norm vector `x ∈ R^256` is stored as:

$$s = \frac{\max_j |x_j|}{127}, \qquad q_j = \operatorname{round}\!\left(\frac{x_j}{s}\right) \in [-127, 127]$$

Shrinking vector storage **4×** (260 bytes/chunk) while keeping >95% recall@10 verified in `tests/multimodal_suite.rs`.

## 6. Online Corpus Adaptation & Modality-Aware Soft-AND Ranking

- **Online Adaptation**: Every index update recomputes smoothed BM25+ IDF weights, an online Positive Pointwise Mutual Information (**PPMI**) co-occurrence graph for domain-specific query expansion, and an **All-but-the-Top** mean centering vector to mitigate embedding anisotropy.
- **Compositional Multi-Facet Soft-AND**: Queries like `"bird at night and angry"` are decomposed into independent facets `F = {bird, night, angry}` with negation/intensifier modifiers. Each chunk is scored with a geometric-arithmetic Soft-AND conjunction weighted by each axis's **modality observability** `(text, image, audio, video)`:
  - Visual+audio videos and text documents that satisfy all three facets receive a strong conjunction peak.
  - Audio-only recordings are judged heavily on audio-observable facets (`bird`, `angry`) without being unfairly zeroed out by purely visual facets (`night`).
- **Temporal Peak Coalescing**: Adjacent matching timestamps within `2.5 s` are coalesced to surface the exact peak second (e.g., `00:44`) while preserving secondary distinct moments and exporting a 96-bin relevance heatmap for the GUI scrubber.


## 7. Custom Detector (`AskMe-TinyDet v4`, AMW1 int8)

**Architecture (trained from random initialization, ~114k parameters).**
- Stem: 3×3 stride-2 conv (3→32) + BatchNorm + ReLU6.
- Learned depthwise-separable CNN backbone: `s1(32→48,s2)`, `s2(48→64,s2)`, `s3(64→64,s1)`, `s3b(64→64,s1)`, `s4(64→96,s2)`, `s5(96→96,s1)`, `s6(96→128,s2)`, `s7(128→128,s1)`, each `DSBlock = depthwise conv → BN → ReLU6 → pointwise conv → BN`.
- 3-level top-down FPN at 64 channels with nearest-neighbor 2× upsampling from stride 32 → 16 → 8.
- Shared FCOS-style per-scale head (`dwise 64→64 → pw 64→64 → cls[20], box[4], ctr[1]`) on grids `20×20` (stride 8), `10×10` (stride 16), `5×5` (stride 32).

**Targets & loss.** Each GT is assigned to one scale by `max(w,h)` in 160 px: `<=30` stride 8, `<=76` stride 16, else stride 32. Positive cells lie inside the box within `1.5·stride` of the box center; if none qualify the center cell is used. Each positive predicts `l,t,r,b = exp(raw)` in stride units, a one-hot class target, and centerness `sqrt((min(l,r)/max(l,r))·(min(t,b)/max(t,b)))`.
Loss = focal classification (sum over all anchors, α=0.25, γ=2, normalized by positive count) + `2·GIoU + 0.5·L1` box loss + BCE centerness loss on positives. Optimizer AdamW, warmup + cosine LR, uniform image sampling (no class-balanced oversampling, which hurt held-out mAP), and augmentation: random zoom-in crop/square window with translation (scale 0.90–1.35, batched `grid_sample`; boxes transformed as `(coord-origin)*s`), horizontal/vertical flips, brightness/contrast/desaturation jitter, and cutout. Trained 6 epochs over 20,000 COCO-20 images (batch 32, AdamW lr 3e-3 cosine, uniform sampling) then 8 augmented fine-tune epochs at lr 1.5e-3 (best held-out checkpoint epoch 8: mAP@0.5 0.053, P@0.25 0.071, R@0.25 0.232; 4.8x v3's 0.011).

**Decode & NMS.** For cell `(gx,gy)` on grid `g`: `x0=(gx+0.5-l)/g`, etc., score `sqrt(sigmoid(cls)·sigmoid(ctr))`. Per-class NMS (`iou_thr=0.45`, threshold 0.25, top-16) preserves overlapping objects of different classes.

**Quantization (AMW1).** BatchNorm is folded into each conv; per-output-channel int8 weights with float32 scale + bias:
`q = round(w / scale)`, `scale = max|w| / 127`, `y = Σ q·x · (scale_w·scale_x) + bias`.
Input is letterboxed with bilinear sampling and normalized `x = rgb/127.5 - 1` (pad `114/127.5 - 1`). The container stores tensor names/shapes and is embedded with `include_bytes!`; zero runtime crates, `#![deny(unsafe_code)]`.

## 8. Video Keyframes, Tracking & Object Ranking

- **Motion gate.** At 160×160, luma difference on a 20×20 grid is computed against the last kept keyframe and previous sample. A frame is kept when appearance changes (`>=0.015`, priority `>=0.18`), when moving and `>=0.5 s` since the last kept frame, or on a `2.0 s` static heartbeat. Optical flow between kept frames feeds the existing visual encoder; audio windows and subtitles stay timestamp-aligned.
- **Tracker.** Detections are associated per class with a greedy best-first score based on IoU > 0.15 or normalized center distance < 1.0 against constant-velocity predicted boxes; unmatched detections spawn a new track. Tracks expire after 2.5 s or 6 missed updates. Each detection stores a color bucket (hue/saturation/value class) and 3×3 position bucket.
- **Object-bound search.** Query facets that name detector classes, colors, or coarse positions are evaluated against detections. Each facet match checks the best object; a separate bound-object score requires the *same* object to satisfy all positive object facets (geometric/arithmetic conjunction), scaling media scores by `0.45 + 0.55·bound`. Negated object facets bind to the positive class facets when present (e.g. `car without red` penalizes a red car, not a red bottle beside a blue car).

## 9. AKM2 Persistence

`AKM2` extends `AKM1` with per-file track summaries (`track_id u16, class u8, t0/t1 f32, hits u16, max_score f32`) and per-chunk quantized detections (`class u8, conf u8, box 4×u16, track u16, color u8, position u8` = 14 bytes/detection) appended after existing chunk fields. File-level summaries carry `t0/t1`; boxes are quantized to 16-bit normalized coordinates and confidence to 8 bits. `load_index` detects `AKM1` and loads legacy indexes with empty objects/tracks; `save_index` always writes `AKM2`.
