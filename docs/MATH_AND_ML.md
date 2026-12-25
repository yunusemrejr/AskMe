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
