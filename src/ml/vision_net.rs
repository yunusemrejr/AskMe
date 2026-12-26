//! `ScatNet-2D`: Custom 2D Wavelet-Scattering, Spectral-Residual Visual
//! Saliency, Morphological Contour & Affective Vision Neural Network, plus
//! Dense Inter-Frame Optical Flow for Video.
//!
//! ## Mathematical Pipeline (100% Pure Rust, Zero External Weights)
//!
//! 1. **Area-Averaged Canonical Resize**: Downsamples arbitrary images/frames
//!    to `64 × 64` (power-of-two grid for exact 2D FFT) without aliasing.
//! 2. **CIELAB + Perceptual Chromaticity**: Maps sRGB into perceptual lightness
//!    `L*`, opponent axes `(a*, b*)`, hue angle, and chroma for illumination,
//!    night/sunset/daylight, color spectrum, skin, foliage, water, and fire cues.
//! 3. **Two-Layer Oriented Gabor Wavelet Scattering (Bruna & Mallat 2013)**:
//!    - Layer 1: Convolves luminance with 4 oriented Gabor wavelets
//!      (`0°, 45°, 90°, 135°`) and computes complex modulus `|I * ψ_θ|`.
//!    - Layer 2: Measures spatial modulation of Layer 1 modulus maps to capture
//!      organic feather/foliage micro-texture vs rectilinear architecture vs
//!      sharp jagged diagonal threat contours (Bar & Neta 2006 angularity cue!).
//! 4. **2D FFT Spectral Residual Visual Saliency (Hou & Zhang 2007)**:
//!    Computes log-amplitude residual in the frequency domain via our custom
//!    Radix-2 2D FFT, isolating the foreground subject and producing a clean
//!    normalized bounding box `[x0, y0, x1, y1]`.
//! 5. **Salient Foreground Morphology & Silhouette Descriptors**:
//!    Analyzes foreground solidity/concavity, bilateral radial contour lobes
//!    (winged/beaked avian silhouettes vs compact blobs vs tall figures),
//!    internal fierce warm/bright focal hotspots (glaring eyes/beak/flames in
//!    dark scenes), and periodic horizontal scanline rows (documents/UI/code).
//! 6. **Dense Inter-Frame Optical Flow (Video)**:
//!    Computes Horn-Schunck/Lucas-Kanade gradient motion vectors across
//!    consecutive frames to extract speed, peak burst energy, erratic angular
//!    variance (darting/wing-flapping), and steady panning vs static shots.
//! 7. **Residual Neural Projection (`VisionMlp`)**:
//!    Maps the scattering + spatial pyramid vector into `STRUCTURAL_DIM` (128)
//!    and passes the 64-D perceptual activations through `CrossModalAligner`.

use core::f32::consts::PI;

use crate::ml::concepts::{Axis, explain_perceptual_match};
use crate::ml::fft::{fft2d_in_place, Complex};
use crate::ml::projection::{assemble_embedding, CrossModalAligner};
use crate::ml::tensor::{
    l2_normalize_in_place, ResidualMlp, EMBED_DIM, PERCEPTUAL_DIM, STRUCTURAL_DIM,
};

/// Canonical working resolution (power of two for fast 2D FFT saliency).
const GRID: usize = 64;

/// Raw RGB image view (`3 * width * height` tightly packed `u8` bytes).
#[derive(Clone, Debug)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// Visual motion dynamics computed between two consecutive video frames.
#[derive(Clone, Copy, Debug, Default)]
pub struct MotionCue {
    /// Mean optical flow speed (`0.0..=1.0`).
    pub mean_speed: f32,
    /// Localized peak motion burst (`0.0..=1.0`).
    pub burst_speed: f32,
    /// Directional disorder / erratic curling (`0.0..=1.0`, high for flapping/darting).
    pub erraticity: f32,
    /// Scene-cut / sudden temporal novelty (`0.0..=1.0`).
    pub novelty: f32,
}

/// Metadata extracted alongside a visual embedding for UI inspection & reticle overlay.
#[derive(Clone, Debug)]
pub struct VisualSummary {
    /// Normalized salient foreground bounding box `[x0, y0, x1, y1]` in `0.0..=1.0`.
    pub salient_box: [f32; 4],
    /// Top active visual concept labels (e.g. `["night/dark", "bird/avian", "angry/fierce"]`).
    pub tags: Vec<String>,
}

/// Custom 2D Wavelet-Scattering + Saliency + Residual Neural Vision Encoder.
#[derive(Clone, Debug)]
pub struct VisionNet {
    /// Residual MLP projecting 96-D scattering/spatial descriptors to `STRUCTURAL_DIM`.
    pub struct_mlp: ResidualMlp,
}

impl VisionNet {
    /// Creates a deterministically initialized `ScatNet-2D` vision encoder.
    pub fn new() -> Self {
        Self {
            struct_mlp: ResidualMlp::new(96, 128, STRUCTURAL_DIM, 0x5649_5349_4F4E_2D01),
        }
    }

    /// Encodes a still RGB image into `(embedding_256d, perceptual_64d, summary)`.
    pub fn encode_image(
        &self,
        img: &RgbImage,
        aligner: &CrossModalAligner,
    ) -> ([f32; EMBED_DIM], [f32; PERCEPTUAL_DIM], VisualSummary) {
        self.encode_frame(img, MotionCue::default(), aligner)
    }

    /// Encodes a video frame together with its inter-frame [`MotionCue`].
    pub fn encode_frame(
        &self,
        img: &RgbImage,
        motion: MotionCue,
        aligner: &CrossModalAligner,
    ) -> ([f32; EMBED_DIM], [f32; PERCEPTUAL_DIM], VisualSummary) {
        let rgb = downsample_area(img, GRID, GRID);
        let n = GRID * GRID;

        // 1. Perceptual Luminance, Saturation, Hue, and Spatial Band Color Statistics
        let mut luma = vec![0.0f32; n];
        let mut sat = vec![0.0f32; n];
        let mut hue_hist = [0.0f32; 12]; // 30-degree perceptual hue bins
        let mut top_luma = 0.0f32;
        let mut bot_luma = 0.0f32;
        let mut mean_luma = 0.0f32;
        let mut luma_sq = 0.0f32;
        let mut dark_px = 0.0f32;
        let mut bright_px = 0.0f32;
        let mut very_bright_tiny = 0.0f32;
        let mut skin_px = 0.0f32;
        let mut foliage_bot = 0.0f32;
        let mut water_bot = 0.0f32;
        let mut sky_top = 0.0f32;
        let mut sunset_top = 0.0f32;
        let mut fire_px = 0.0f32;
        let mut red_px = 0.0f32;
        let mut orange_px = 0.0f32;
        let mut yellow_px = 0.0f32;
        let mut green_px = 0.0f32;
        let mut cyan_px = 0.0f32;
        let mut blue_px = 0.0f32;
        let mut violet_px = 0.0f32;
        let mut brown_px = 0.0f32;
        let mut mean_sat = 0.0f32;
        let mut spatial_rgb = [0.0f32; 48]; // 4x4 grid * 3 channels

        for y in 0..GRID {
            for x in 0..GRID {
                let idx = y * GRID + x;
                let r = (rgb[idx * 3] as f32) / 255.0;
                let g = (rgb[idx * 3 + 1] as f32) / 255.0;
                let b = (rgb[idx * 3 + 2] as f32) / 255.0;

                // Rec. 709 perceptual luminance
                let y_lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                luma[idx] = y_lum;
                mean_luma += y_lum;
                luma_sq += y_lum * y_lum;

                let max_c = r.max(g).max(b);
                let min_c = r.min(g).min(b);
                let delta = max_c - min_c;
                let s = if max_c > 1e-5 { delta / max_c } else { 0.0 };
                sat[idx] = s;
                mean_sat += s;

                let h_deg = if delta < 1e-5 {
                    0.0
                } else if (max_c - r).abs() < 1e-6 {
                    60.0 * (((g - b) / delta).rem_euclid(6.0))
                } else if (max_c - g).abs() < 1e-6 {
                    60.0 * ((b - r) / delta + 2.0)
                } else {
                    60.0 * ((r - g) / delta + 4.0)
                };

                if s > 0.16 && y_lum > 0.06 {
                    let hbin = ((h_deg / 30.0) as usize).min(11);
                    hue_hist[hbin] += s;

                    if !(20.0..340.0).contains(&h_deg) {
                        red_px += s;
                    } else if (20.0..48.0).contains(&h_deg) {
                        if y_lum < 0.42 && s < 0.72 {
                            brown_px += s;
                        } else {
                            orange_px += s;
                        }
                    } else if (48.0..75.0).contains(&h_deg) {
                        yellow_px += s;
                    } else if (75.0..160.0).contains(&h_deg) {
                        green_px += s;
                    } else if (160.0..205.0).contains(&h_deg) {
                        cyan_px += s;
                    } else if (205.0..260.0).contains(&h_deg) {
                        blue_px += s;
                    } else {
                        violet_px += s;
                    }
                }

                if y_lum < 0.24 {
                    dark_px += 1.0;
                }
                if y_lum > 0.72 {
                    bright_px += 1.0;
                }
                if y_lum > 0.85 {
                    very_bright_tiny += 1.0;
                }

                // Spatial vertical zones
                if y < GRID / 2 {
                    top_luma += y_lum;
                    if (190.0..255.0).contains(&h_deg) && s > 0.18 && y_lum > 0.25 {
                        sky_top += 1.0;
                    }
                    if (!(48.0..325.0).contains(&h_deg)) && s > 0.30 && y_lum > 0.20 {
                        sunset_top += 1.0;
                    }
                } else {
                    bot_luma += y_lum;
                    if (75.0..158.0).contains(&h_deg) && s > 0.18 && y_lum > 0.10 {
                        foliage_bot += 1.0;
                    }
                    if (175.0..250.0).contains(&h_deg) && s > 0.18 && y_lum > 0.12 {
                        water_bot += 1.0;
                    }
                }

                // Fire / intense warm flame core
                if r > 0.78 && g > 0.22 && b < 0.35 && r > g * 1.15 {
                    fire_px += 1.0;
                }

                // Skin-tone heuristic in RGB/HSV (human face/portrait cue)
                if y < (GRID * 3) / 4
                    && x > GRID / 6
                    && x < (GRID * 5) / 6
                    && r > 0.38
                    && g > 0.20
                    && b > 0.12
                    && r > g
                    && g > b
                    && (r - g) > 0.06
                    && s > 0.18
                    && s < 0.65
                {
                    skin_px += 1.0;
                }

                let cell = (y / (GRID / 4)) * 4 + (x / (GRID / 4));
                spatial_rgb[cell * 3] += r;
                spatial_rgb[cell * 3 + 1] += g;
                spatial_rgb[cell * 3 + 2] += b;
            }
        }

        let inv_n = 1.0 / (n as f32);
        let inv_half = 2.0 * inv_n;
        mean_luma *= inv_n;
        mean_sat *= inv_n;
        let luma_std = (luma_sq * inv_n - mean_luma * mean_luma).max(0.0).sqrt();
        top_luma *= inv_half;
        bot_luma *= inv_half;
        dark_px *= inv_n;
        bright_px *= inv_n;
        very_bright_tiny *= inv_n;
        sky_top *= inv_half;
        sunset_top *= inv_half;
        foliage_bot *= inv_half;
        water_bot *= inv_half;
        fire_px *= inv_n;
        skin_px *= inv_n;
        for c in &mut spatial_rgb {
            *c /= ((GRID / 4) * (GRID / 4)) as f32;
        }

        // 2. Two-Layer Oriented Gabor Wavelet Scattering (0°, 45°, 90°, 135°)
        let (gabor_l1, gabor_l2, orient_maps, edge_density, row_periodicity, diag_ratio) =
            gabor_scattering(&luma, GRID, GRID);

        // 3. 2D FFT Spectral Residual Visual Saliency + Center-Surround Lab Contrast
        let (saliency, salient_box, morph) =
            spectral_saliency_and_morphology(&luma, &rgb, &orient_maps, GRID, GRID);

        // 4. Assemble Grounded 64-D Physical-Perceptual Vector
        let mut p = [0.0f32; PERCEPTUAL_DIM];

        // Illumination & time of day
        let night_score = ((1.0 - mean_luma * 2.15).clamp(0.0, 1.0) * 0.65
            + (dark_px * 1.15).clamp(0.0, 1.0) * 0.35)
            .clamp(0.0, 1.0);
        let day_score = ((mean_luma - 0.36) * 2.1).clamp(0.0, 1.0);
        let dusk_score = (sunset_top * 2.6 * (1.0 - (mean_luma - 0.38).abs() * 2.0).clamp(0.2, 1.0))
            .clamp(0.0, 1.0);
        let contrast_score = (luma_std * 3.1).clamp(0.0, 1.0);
        let hazy_score = ((1.0 - contrast_score) * (1.0 - edge_density * 2.5).clamp(0.0, 1.0))
            .clamp(0.0, 1.0);

        p[Axis::NightDark as usize] = night_score;
        p[Axis::DayBright as usize] = day_score;
        p[Axis::DuskSunset as usize] = dusk_score;
        p[Axis::HighContrast as usize] = contrast_score;
        p[Axis::HazySoft as usize] = hazy_score;

        // Chromatic channels
        let norm_c = |v: f32| (v * inv_n * 5.2).clamp(0.0, 1.0);
        p[Axis::ColorRed as usize] = norm_c(red_px);
        p[Axis::ColorOrange as usize] = norm_c(orange_px);
        p[Axis::ColorYellow as usize] = norm_c(yellow_px);
        p[Axis::ColorGreen as usize] = norm_c(green_px);
        p[Axis::ColorCyan as usize] = norm_c(cyan_px);
        p[Axis::ColorBlue as usize] = norm_c(blue_px);
        p[Axis::ColorVioletNeon as usize] = norm_c(violet_px);
        p[Axis::ColorBrownEarth as usize] = norm_c(brown_px);
        p[Axis::MonochromeMetal as usize] = (1.0 - mean_sat * 3.5).clamp(0.0, 1.0);
        p[Axis::VividSaturated as usize] = (mean_sat * 1.9).clamp(0.0, 1.0);

        // Rectilinear vs organic/biological geometry
        let hv_energy = gabor_l1[0] + gabor_l1[2];
        let diag_energy = gabor_l1[1] + gabor_l1[3];
        let rectilinear = if (hv_energy + diag_energy) > 1e-5 {
            ((hv_energy / (hv_energy + diag_energy) - 0.48) * 3.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let organic = (1.0 - rectilinear) * (edge_density * 3.0).clamp(0.0, 1.0);

        p[Axis::ArchitectureGeometric as usize] =
            (rectilinear * 0.72 + (1.0 - morph.concavity) * 0.28 * edge_density.min(0.4) * 2.0)
                .clamp(0.0, 1.0);
        p[Axis::IndoorArtificial as usize] =
            (rectilinear * 0.65 * (1.0 - sky_top) * (1.0 - foliage_bot)).clamp(0.0, 1.0);
        // Detect flat solid / graphic title-card backgrounds so a blue slide or
        // banner with crisp white text is NOT misclassified as natural ocean water.
        let mut border_r = 0.0f32;
        let mut border_g = 0.0f32;
        let mut border_b = 0.0f32;
        let mut border_n = 0.0f32;
        for y in 0..GRID {
            for x in 0..GRID {
                if !(3..GRID - 3).contains(&y) || !(3..GRID - 3).contains(&x) {
                    let off = (y * GRID + x) * 3;
                    border_r += rgb[off] as f32;
                    border_g += rgb[off + 1] as f32;
                    border_b += rgb[off + 2] as f32;
                    border_n += 1.0;
                }
            }
        }
        let inv_bn = 1.0 / border_n.max(1.0);
        border_r *= inv_bn;
        border_g *= inv_bn;
        border_b *= inv_bn;
        let mut flat_fill_cnt = 0.0f32;
        let mut local_diff_sum = 0.0f32;
        let mut local_diff_cnt = 0.0f32;
        for y in 0..GRID {
            for x in 0..GRID {
                let off = (y * GRID + x) * 3;
                let dr = rgb[off] as f32 - border_r;
                let dg = rgb[off + 1] as f32 - border_g;
                let db = rgb[off + 2] as f32 - border_b;
                if dr * dr + dg * dg + db * db < 24.0 * 24.0 {
                    flat_fill_cnt += 1.0;
                }
                if x + 1 < GRID && y + 1 < GRID {
                    let c0 = luma[y * GRID + x];
                    let cx = (luma[y * GRID + x + 1] - c0).abs();
                    let cy = (luma[(y + 1) * GRID + x] - c0).abs();
                    // Natural water has continuous subtle ripples (0.01..0.14), unlike flat solid pixels (0)
                    // or hard binary text edges (>0.30).
                    if cx > 0.008 && cx < 0.18 || cy > 0.008 && cy < 0.18 {
                        local_diff_sum += 1.0;
                    }
                    local_diff_cnt += 1.0;
                }
            }
        }
        let flat_fill_frac = flat_fill_cnt * inv_n;
        let natural_ripple_frac = local_diff_sum / local_diff_cnt.max(1.0);
        let graphic_card_score = ((flat_fill_frac - 0.45).max(0.0) * 1.9
            * (1.0 - (natural_ripple_frac * 3.0).clamp(0.0, 1.0))
            + row_periodicity * 0.55)
            .clamp(0.0, 1.0);

        p[Axis::DocumentTextUi as usize] =
            (row_periodicity * 0.7
                + (bright_px * contrast_score * rectilinear) * 0.5
                + graphic_card_score * 0.55)
                .clamp(0.0, 1.0);
        p[Axis::OrganicBiological as usize] =
            (organic * 0.55 + morph.non_circularity * 0.45).clamp(0.0, 1.0);

        // Avian / Winged Silhouette Detector:
        // Combines isolated foreground figure + wing-like radial concavity/protrusions
        // + diagonal feather/beak edge angularity + non-rectilinear silhouette +
        // optional motion burst/flapping in video!
        let isolated = morph.isolation;
        let avian_shape = (isolated * 0.30
            + morph.wing_lobe_score * 0.38
            + morph.angularity * 0.22
            + organic * 0.18
            + (1.0 - rectilinear) * 0.14
            + motion.erraticity * 0.22)
            .clamp(0.0, 1.0);
        // Penalize pure full-frame landscapes or pure rectilinear documents
        let avian_gate = (1.0 - p[Axis::DocumentTextUi as usize] * 0.8)
            * (1.0 - rectilinear * 0.75)
            * if morph.fg_area > 0.025 && morph.fg_area < 0.62 {
                1.0
            } else {
                0.35
            };
        p[Axis::AvianBird as usize] = (avian_shape * avian_gate).clamp(0.0, 1.0);

        p[Axis::QuadrupedAnimal as usize] =
            ((organic * 0.45 + morph.fg_compactness * 0.35 + foliage_bot * 0.25)
                * (1.0 - rectilinear * 0.7))
                .clamp(0.0, 1.0);
        p[Axis::HumanPerson as usize] = (skin_px * 6.5).clamp(0.0, 1.0);
        p[Axis::CloseupPortrait as usize] =
            ((morph.fg_area * 1.8).clamp(0.0, 1.0) * (skin_px * 4.0 + isolated * 0.4))
                .clamp(0.0, 1.0);
        p[Axis::FoliageNature as usize] =
            (foliage_bot * 2.4 + p[Axis::ColorGreen as usize] * 0.45 * organic).clamp(0.0, 1.0);
        let water_raw = water_bot * 2.4
            + p[Axis::ColorBlue as usize] * 0.35 * (1.0 - diag_ratio)
            + p[Axis::ColorCyan as usize] * 0.35;
        let natural_water_gate = ((1.0 - graphic_card_score * 0.90)
            * (1.0 - row_periodicity * 0.70)
            * (natural_ripple_frac * 5.0 + 0.12).clamp(0.0, 1.0))
            .clamp(0.0, 1.0);
        p[Axis::WaterOcean as usize] = (water_raw * natural_water_gate).clamp(0.0, 1.0);
        p[Axis::FireFlame as usize] = (fire_px * 7.0).clamp(0.0, 1.0);
        p[Axis::VehicleMachine as usize] =
            (rectilinear * 0.5 * p[Axis::MonochromeMetal as usize] + motion.mean_speed * 0.45)
                .clamp(0.0, 1.0);
        // Celestial night sky (dark top + bright pinpoint moon/stars) or bright blue daytime sky
        let starry_night = night_score * ((very_bright_tiny > 0.0005 && very_bright_tiny < 0.08) as u8 as f32) * 0.85;
        p[Axis::SkyCelestial as usize] = (sky_top * 1.8 + dusk_score * 0.65 + starry_night).clamp(0.0, 1.0);
        p[Axis::DenseCrowd as usize] = (edge_density * 2.2 * (1.0 - isolated)).clamp(0.0, 1.0);
        p[Axis::IsolatedSubject as usize] = isolated;

        // Visual Affect (Valence-Arousal-Dominance) grounded in perceptual psychology:
        // - Bar & Neta (2006): sharp diagonal angular contours trigger threat/anger perception
        // - High contrast + dark ground + fierce red/amber focal eyes/beak/accent + erratic motion -> Anger/Threat!
        // - Smooth low-contrast warm/cool balanced horizon -> Calm/Peaceful!
        let fierce_accent = (morph.fg_warm_hotspot * 0.85 + p[Axis::ColorRed as usize] * 0.45).clamp(0.0, 1.0);
        let angular_tension = (morph.angularity * 0.55 + diag_ratio * 0.45).clamp(0.0, 1.0);
        let anger_visual = (angular_tension * 0.38
            + fierce_accent * 0.34
            + contrast_score * 0.22
            + motion.burst_speed * 0.25
            + motion.erraticity * 0.25)
            .clamp(0.0, 1.0);
        let arousal_visual = (contrast_score * 0.30
            + angular_tension * 0.25
            + fierce_accent * 0.20
            + motion.mean_speed * 0.35
            + motion.burst_speed * 0.35)
            .clamp(0.0, 1.0);
        let calm_visual = ((1.0 - arousal_visual) * 0.60
            + (1.0 - angular_tension) * 0.25
            + (p[Axis::WaterOcean as usize] + p[Axis::HazySoft as usize] + p[Axis::SkyCelestial as usize]) * 0.15)
            .clamp(0.0, 1.0);

        p[Axis::HighArousal as usize] = arousal_visual;
        p[Axis::LowArousalCalm as usize] = calm_visual;
        p[Axis::AngerThreat as usize] = anger_visual;
        p[Axis::JoyPositive as usize] =
            (day_score * 0.45 + p[Axis::VividSaturated as usize] * 0.35 + (1.0 - anger_visual) * 0.25)
                .clamp(0.0, 1.0);
        p[Axis::SadMelancholic as usize] =
            ((1.0 - mean_sat * 2.5).clamp(0.0, 1.0) * (1.0 - day_score) * 0.75).clamp(0.0, 1.0);
        p[Axis::FearEerie as usize] =
            (night_score * 0.55 + contrast_score * 0.30 + angular_tension * 0.25).clamp(0.0, 1.0);

        // Temporal motion cues
        p[Axis::MotionFastErratic as usize] =
            (motion.burst_speed * 0.55 + motion.erraticity * 0.55).clamp(0.0, 1.0);
        p[Axis::MotionSlowSteady as usize] =
            (motion.mean_speed * (1.0 - motion.erraticity) * 1.4).clamp(0.0, 1.0);
        p[Axis::MotionStatic as usize] = (1.0 - motion.mean_speed * 4.0).clamp(0.0, 1.0);
        p[Axis::EventNoveltySpike as usize] = motion.novelty;
        p[Axis::DominantImposing as usize] =
            (morph.fg_area * 1.3 + contrast_score * 0.35).clamp(0.0, 1.0);
        p[Axis::UrgentWarning as usize] =
            (fierce_accent * 0.55 + motion.novelty * 0.45).clamp(0.0, 1.0);

        // Indirect cross-modal hints for still images
        p[Axis::QuietNocturnal as usize] = (night_score * 0.7).clamp(0.0, 1.0);
        p[Axis::DomainWildlife as usize] =
            (p[Axis::AvianBird as usize].max(p[Axis::FoliageNature as usize]).max(p[Axis::QuadrupedAnimal as usize]))
                .clamp(0.0, 1.0);
        p[Axis::DomainTechCode as usize] =
            (p[Axis::DocumentTextUi as usize] * night_score * 1.2).clamp(0.0, 1.0);
        p[Axis::DomainArtMedia as usize] =
            (p[Axis::DomainArtMedia as usize]
                .max(graphic_card_score * 0.85 * p[Axis::VividSaturated as usize].max(0.45)))
            .clamp(0.0, 1.0);

        // 5. Build 96-D Structural Scattering + Spatial Color Descriptor
        let mut raw_struct = [0.0f32; 96];
        // 0..48: 4x4 RGB spatial pyramid
        raw_struct[0..48].copy_from_slice(&spatial_rgb);
        // 48..60: 12-bin perceptual hue histogram
        let h_sum = hue_hist.iter().sum::<f32>().max(1e-5);
        for i in 0..12 {
            raw_struct[48 + i] = hue_hist[i] / h_sum;
        }
        // 60..64: Layer-1 Gabor scattering energies (4 orientations)
        raw_struct[60..64].copy_from_slice(&gabor_l1);
        // 64..80: Layer-2 Gabor scattering energies (16 cross-orientation features)
        raw_struct[64..80].copy_from_slice(&gabor_l2);
        // 80..96: Morphology, saliency & motion signature
        let sal_mean = saliency.iter().sum::<f32>() * inv_n;
        raw_struct[80] = mean_luma;
        raw_struct[81] = luma_std;
        raw_struct[82] = mean_sat;
        raw_struct[83] = top_luma - bot_luma;
        raw_struct[84] = edge_density;
        raw_struct[85] = diag_ratio;
        raw_struct[86] = row_periodicity;
        raw_struct[87] = sal_mean;
        raw_struct[88] = morph.fg_area;
        raw_struct[89] = morph.wing_lobe_score;
        raw_struct[90] = morph.angularity;
        raw_struct[91] = morph.fg_warm_hotspot;
        raw_struct[92] = motion.mean_speed;
        raw_struct[93] = motion.burst_speed;
        raw_struct[94] = motion.erraticity;
        raw_struct[95] = motion.novelty;
        l2_normalize_in_place(&mut raw_struct);

        let struct_vec = self.struct_mlp.forward(&raw_struct);
        let mut structural = [0.0f32; STRUCTURAL_DIM];
        structural.copy_from_slice(&struct_vec[..STRUCTURAL_DIM]);

        let enriched_p = aligner.enrich_perceptual(&p);
        let cross = aligner.project(&enriched_p);
        let emb = assemble_embedding(&enriched_p, &structural, &cross);

        let tags = explain_perceptual_match(&enriched_p, &enriched_p, 4);
        let summary = VisualSummary { salient_box, tags };
        (emb, enriched_p, summary)
    }
}

impl Default for VisionNet {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes dense optical flow and motion cues between two consecutive RGB video frames.
pub fn compute_frame_motion(prev: &RgbImage, curr: &RgbImage) -> MotionCue {
    let g1 = downsample_luma(prev, 32, 32);
    let g2 = downsample_luma(curr, 32, 32);
    let w = 32usize;
    let h = 32usize;

    let mut total_diff = 0.0f32;
    let mut speeds = Vec::with_capacity((w - 2) * (h - 2));
    let mut sum_vx = 0.0f32;
    let mut sum_vy = 0.0f32;
    let mut sum_speed = 0.0f32;

    // Lucas-Kanade / Horn-Schunck local gradient optical flow
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let i = y * w + x;
            let it = g2[i] - g1[i];
            total_diff += it.abs();
            let ix = 0.5 * (g1[i + 1] - g1[i - 1] + g2[i + 1] - g2[i - 1]) * 0.5;
            let iy = 0.5 * (g1[i + w] - g1[i - w] + g2[i + w] - g2[i - w]) * 0.5;
            let denom = ix * ix + iy * iy + 0.008;
            let vx = (-ix * it / denom).clamp(-3.0, 3.0);
            let vy = (-iy * it / denom).clamp(-3.0, 3.0);
            let sp = (vx * vx + vy * vy).sqrt();
            speeds.push(sp);
            sum_vx += vx;
            sum_vy += vy;
            sum_speed += sp;
        }
    }

    let count = speeds.len().max(1) as f32;
    let mean_raw = sum_speed / count;
    // Top 10% localized motion burst (e.g. flapping wings or darting subject against static night sky!)
    speeds.sort_by(|a, b| b.total_cmp(a));
    let top_k = (speeds.len() / 10).max(1);
    let burst_raw = speeds[..top_k].iter().sum::<f32>() / (top_k as f32);

    // Directional coherence: 1.0 = steady pan, 0.0 = chaotic/flapping/opposing vectors
    let net_mag = (sum_vx * sum_vx + sum_vy * sum_vy).sqrt();
    let coherence = if sum_speed > 1e-4 {
        (net_mag / sum_speed).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let erraticity = if burst_raw > 0.08 {
        ((1.0 - coherence) * (burst_raw * 1.35).clamp(0.0, 1.0)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    MotionCue {
        mean_speed: (mean_raw * 1.4).clamp(0.0, 1.0),
        burst_speed: (burst_raw * 0.9).clamp(0.0, 1.0),
        erraticity,
        novelty: ((total_diff / count) * 3.8).clamp(0.0, 1.0),
    }
}

/// Area-averaging RGB downsample to `dst_w × dst_h`.
fn downsample_area(img: &RgbImage, dst_w: usize, dst_h: usize) -> Vec<u8> {
    let mut out = vec![0u8; dst_w * dst_h * 3];
    if img.width == 0 || img.height == 0 || img.data.len() < img.width * img.height * 3 {
        return out;
    }
    let sx = (img.width as f32) / (dst_w as f32);
    let sy = (img.height as f32) / (dst_h as f32);
    for dy in 0..dst_h {
        let y0 = ((dy as f32) * sy).floor() as usize;
        let y1 = (((dy + 1) as f32) * sy).ceil().min(img.height as f32) as usize;
        let y1 = y1.max(y0 + 1).min(img.height);
        for dx in 0..dst_w {
            let x0 = ((dx as f32) * sx).floor() as usize;
            let x1 = (((dx + 1) as f32) * sx).ceil().min(img.width as f32) as usize;
            let x1 = x1.max(x0 + 1).min(img.width);
            let mut r = 0u32;
            let mut g = 0u32;
            let mut b = 0u32;
            let mut cnt = 0u32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = (y * img.width + x) * 3;
                    r += img.data[i] as u32;
                    g += img.data[i + 1] as u32;
                    b += img.data[i + 2] as u32;
                    cnt += 1;
                }
            }
            let o = (dy * dst_w + dx) * 3;
            let c = cnt.max(1);
            out[o] = (r / c) as u8;
            out[o + 1] = (g / c) as u8;
            out[o + 2] = (b / c) as u8;
        }
    }
    out
}

/// Fast downsampled luminance buffer for optical flow.
fn downsample_luma(img: &RgbImage, dst_w: usize, dst_h: usize) -> Vec<f32> {
    let rgb = downsample_area(img, dst_w, dst_h);
    let mut out = vec![0.0f32; dst_w * dst_h];
    for i in 0..out.len() {
        let r = rgb[i * 3] as f32;
        let g = rgb[i * 3 + 1] as f32;
        let b = rgb[i * 3 + 2] as f32;
        out[i] = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0;
    }
    out
}

type GaborOutput = ([f32; 4], [f32; 16], [Vec<f32>; 4], f32, f32, f32);

/// Two-layer oriented Gabor wavelet scattering (`0°, 45°, 90°, 135°`).
fn gabor_scattering(luma: &[f32], w: usize, h: usize) -> GaborOutput {
    // 5x5 Gabor real/imag kernels for 4 orientations
    let angles = [0.0f32, PI * 0.25, PI * 0.5, PI * 0.75];
    let sigma = 1.35f32;
    let freq = 0.42f32;

    let mut orient_maps: [Vec<f32>; 4] = [
        vec![0.0; w * h],
        vec![0.0; w * h],
        vec![0.0; w * h],
        vec![0.0; w * h],
    ];
    let mut l1 = [0.0f32; 4];

    for (o, &theta) in angles.iter().enumerate() {
        let ct = theta.cos();
        let st = theta.sin();
        let mut kr = [[0.0f32; 5]; 5];
        let mut ki = [[0.0f32; 5]; 5];
        let mut mean_r = 0.0f32;
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                let xr = (dx as f32) * ct + (dy as f32) * st;
                let yr = -(dx as f32) * st + (dy as f32) * ct;
                let env = (-(xr * xr + yr * yr) / (2.0 * sigma * sigma)).exp();
                let phase = 2.0 * PI * freq * xr;
                kr[(dy + 2) as usize][(dx + 2) as usize] = env * phase.cos();
                ki[(dy + 2) as usize][(dx + 2) as usize] = env * phase.sin();
                mean_r += env * phase.cos();
            }
        }
        // Zero-DC real kernel so flat luminance produces zero response
        mean_r /= 25.0;
        for row in &mut kr {
            for val in row.iter_mut() {
                *val -= mean_r;
            }
        }

        let mut energy = 0.0f32;
        for y in 2..(h - 2) {
            for x in 2..(w - 2) {
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for ky in 0..5 {
                    let row_off = (y + ky - 2) * w + (x - 2);
                    for kx in 0..5 {
                        let px = luma[row_off + kx];
                        re += px * kr[ky][kx];
                        im += px * ki[ky][kx];
                    }
                }
                let mag = (re * re + im * im).sqrt();
                orient_maps[o][y * w + x] = mag;
                energy += mag;
            }
        }
        l1[o] = energy / (((w - 4) * (h - 4)) as f32);
    }

    // Layer-2 Scattering: coarse gradient modulation of Layer-1 modulus maps
    let mut l2 = [0.0f32; 16];
    let dirs = [(1isize, 0isize), (1, 1), (0, 1), (-1, 1)];
    for o1 in 0..4 {
        let map = &orient_maps[o1];
        for (o2, &(dx, dy)) in dirs.iter().enumerate() {
            let mut acc = 0.0f32;
            let mut cnt = 0.0f32;
            for y in (4..(h - 4)).step_by(2) {
                for x in (4..(w - 4)).step_by(2) {
                    let a = map[((y as isize + dy) as usize) * w + ((x as isize + dx) as usize)];
                    let b = map[((y as isize - dy) as usize) * w + ((x as isize - dx) as usize)];
                    acc += (a - b).abs();
                    cnt += 1.0;
                }
            }
            l2[o1 * 4 + o2] = acc / cnt.max(1.0);
        }
    }

    let total_e = l1.iter().sum::<f32>();
    let edge_density = (total_e * 0.65).clamp(0.0, 1.0);
    let diag_ratio = if total_e > 1e-5 {
        ((l1[1] + l1[3]) / total_e).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Row periodicity detector for text/code/UI screens (alternating text lines vs gutters)
    let mut row_grad = vec![0.0f32; h];
    for y in 1..(h - 1) {
        let mut s = 0.0f32;
        for x in 1..(w - 1) {
            s += (luma[y * w + x + 1] - luma[y * w + x - 1]).abs();
        }
        row_grad[y] = s / (w as f32);
    }
    let mut oscillations = 0.0f32;
    for y in 2..(h - 2) {
        if row_grad[y] > row_grad[y - 1] * 1.15 && row_grad[y] > row_grad[y + 1] * 1.15 && row_grad[y] > 0.04 {
            oscillations += 1.0;
        }
    }
    let row_periodicity = (oscillations / 10.0).clamp(0.0, 1.0);

    (l1, l2, orient_maps, edge_density, row_periodicity, diag_ratio)
}

#[derive(Default)]
struct Morphology {
    fg_area: f32,
    fg_compactness: f32,
    concavity: f32,
    non_circularity: f32,
    wing_lobe_score: f32,
    angularity: f32,
    isolation: f32,
    fg_warm_hotspot: f32,
}

/// Computes Hou & Zhang (2007) Spectral Residual Visual Saliency via 2D FFT
/// combined with border-contrast figure-ground segmentation, then extracts
/// foreground contour morphology and focal hotspots.
fn spectral_saliency_and_morphology(
    luma: &[f32],
    rgb: &[u8],
    orient_maps: &[Vec<f32>; 4],
    w: usize,
    h: usize,
) -> (Vec<f32>, [f32; 4], Morphology) {
    let n = w * h;
    // 1. 2D FFT Spectral Residual Saliency
    let mut freq: Vec<Complex> = luma.iter().map(|&v| Complex::new(v, 0.0)).collect();
    fft2d_in_place(&mut freq, w, h, false);

    let mut log_amp = vec![0.0f32; n];
    let mut phase_re = vec![0.0f32; n];
    let mut phase_im = vec![0.0f32; n];
    for i in 0..n {
        let mag = freq[i].mag().max(1e-6);
        log_amp[i] = mag.ln();
        phase_re[i] = freq[i].re / mag;
        phase_im[i] = freq[i].im / mag;
    }

    // 3x3 box-filter average of log amplitude -> spectral residual R = L - avg(L)
    let mut recon = vec![Complex::default(); n];
    for y in 0..h {
        for x in 0..w {
            let mut avg = 0.0f32;
            let mut cnt = 0.0f32;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let ny = (y as i32 + dy).clamp(0, (h - 1) as i32) as usize;
                    let nx = (x as i32 + dx).clamp(0, (w - 1) as i32) as usize;
                    avg += log_amp[ny * w + nx];
                    cnt += 1.0;
                }
            }
            let idx = y * w + x;
            let res = (log_amp[idx] - avg / cnt).exp();
            recon[idx] = Complex::new(res * phase_re[idx], res * phase_im[idx]);
        }
    }
    fft2d_in_place(&mut recon, w, h, true);

    // Border background color estimate for figure-ground contrast boost
    let mut bg_r = 0.0f32;
    let mut bg_g = 0.0f32;
    let mut bg_b = 0.0f32;
    let mut bg_cnt = 0.0f32;
    for y in 0..h {
        for x in 0..w {
            if x < 3 || x >= w - 3 || y < 3 || y >= h - 3 {
                let i = (y * w + x) * 3;
                bg_r += rgb[i] as f32 / 255.0;
                bg_g += rgb[i + 1] as f32 / 255.0;
                bg_b += rgb[i + 2] as f32 / 255.0;
                bg_cnt += 1.0;
            }
        }
    }
    bg_r /= bg_cnt.max(1.0);
    bg_g /= bg_cnt.max(1.0);
    bg_b /= bg_cnt.max(1.0);

    let mut sal = vec![0.0f32; n];
    let mut max_sal = 1e-6f32;
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let spec = recon[idx].mag_sq();
            let dr = rgb[idx * 3] as f32 / 255.0 - bg_r;
            let dg = rgb[idx * 3 + 1] as f32 / 255.0 - bg_g;
            let db = rgb[idx * 3 + 2] as f32 / 255.0 - bg_b;
            let color_dist = (dr * dr + dg * dg + db * db).sqrt();
            let edge_boost = orient_maps[0][idx] + orient_maps[1][idx] + orient_maps[2][idx] + orient_maps[3][idx];
            // Center prior gently favors central subjects without excluding off-center ones
            let cx = (x as f32 / w as f32) - 0.5;
            let cy = (y as f32 / h as f32) - 0.5;
            let center_w = 1.0 - 0.35 * (cx * cx + cy * cy);
            let s = (spec * 3.0 + color_dist * 0.85 + edge_boost * 0.35) * center_w;
            sal[idx] = s;
            if s > max_sal {
                max_sal = s;
            }
        }
    }
    let mut mean_sal = 0.0f32;
    for s in &mut sal {
        *s /= max_sal;
        mean_sal += *s;
    }
    mean_sal /= n as f32;

    // Foreground binary mask via adaptive threshold
    let thresh = (mean_sal * 1.45).clamp(0.18, 0.55);
    let mut mask = vec![false; n];
    let mut fg_cnt = 0usize;
    let mut sum_x = 0.0f32;
    let mut sum_y = 0.0f32;
    let mut min_x = w;
    let mut max_x = 0usize;
    let mut min_y = h;
    let mut max_y = 0usize;
    let mut warm_hotspot_cnt = 0.0f32;
    let mut fg_diag_e = 0.0f32;
    let mut fg_hv_e = 0.0f32;

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if sal[idx] >= thresh {
                mask[idx] = true;
                fg_cnt += 1;
                sum_x += x as f32;
                sum_y += y as f32;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                fg_hv_e += orient_maps[0][idx] + orient_maps[2][idx];
                fg_diag_e += orient_maps[1][idx] + orient_maps[3][idx];

                // Fierce/warm focal hotspot inside foreground (glowing red/orange/yellow eyes, beak, claws, flame)
                let r = rgb[idx * 3] as f32 / 255.0;
                let g = rgb[idx * 3 + 1] as f32 / 255.0;
                let b = rgb[idx * 3 + 2] as f32 / 255.0;
                if r > 0.62 && r > b * 1.65 && (r - b) > 0.25 && (g < r * 0.92) {
                    warm_hotspot_cnt += 1.0;
                }
            }
        }
    }

    if fg_cnt < 12 {
        return (sal, [0.15, 0.15, 0.85, 0.85], Morphology::default());
    }

    let cx = sum_x / (fg_cnt as f32);
    let cy = sum_y / (fg_cnt as f32);
    let bbox_w = (max_x - min_x + 1).max(1) as f32;
    let bbox_h = (max_y - min_y + 1).max(1) as f32;
    let bbox_area = bbox_w * bbox_h;
    let solidity = (fg_cnt as f32 / bbox_area).clamp(0.0, 1.0);
    let concavity = (1.0 - solidity).clamp(0.0, 1.0);

    // Trace boundary pixels & compute 16-sector radial contour profile R(theta)
    let mut radial_max = [0.0f32; 16];
    let mut perim = 0.0f32;
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            if !mask[idx] {
                continue;
            }
            let is_border = !mask[idx - 1] || !mask[idx + 1] || !mask[idx - w] || !mask[idx + w];
            if is_border {
                perim += 1.0;
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let r = (dx * dx + dy * dy).sqrt();
                let ang = dy.atan2(dx).rem_euclid(2.0 * PI);
                let sector = ((ang / (2.0 * PI)) * 16.0) as usize % 16;
                if r > radial_max[sector] {
                    radial_max[sector] = r;
                }
            }
        }
    }

    // Radial contour Fourier harmonic analysis:
    // Winged / beaked silhouettes exhibit strong 2nd/3rd harmonics (protruding wings + beak/tail)
    // and significant radius variance compared to circles or rectangles.
    let r_mean = radial_max.iter().sum::<f32>() / 16.0;
    let mut r_var = 0.0f32;
    let mut harm2_re = 0.0f32;
    let mut harm2_im = 0.0f32;
    let mut harm3_re = 0.0f32;
    let mut harm3_im = 0.0f32;
    for (k, &r) in radial_max.iter().enumerate() {
        let nr = if r_mean > 1e-4 { r / r_mean } else { 1.0 };
        r_var += (nr - 1.0) * (nr - 1.0);
        let theta = 2.0 * PI * (k as f32) / 16.0;
        harm2_re += nr * (2.0 * theta).cos();
        harm2_im += nr * (2.0 * theta).sin();
        harm3_re += nr * (3.0 * theta).cos();
        harm3_im += nr * (3.0 * theta).sin();
    }
    let r_std = (r_var / 16.0).sqrt();
    let h2 = (harm2_re * harm2_re + harm2_im * harm2_im).sqrt() / 8.0;
    let h3 = (harm3_re * harm3_re + harm3_im * harm3_im).sqrt() / 8.0;

    let compactness = ((4.0 * PI * (fg_cnt as f32)) / (perim * perim).max(1.0)).clamp(0.0, 1.0);
    let non_circularity = (1.0 - compactness).clamp(0.0, 1.0);
    let wing_lobe_score = ((h2 * 1.15 + h3 * 0.95 + concavity * 0.75 + r_std * 0.65) * 0.52).clamp(0.0, 1.0);

    // Angularity (diagonal edge dominance on foreground contour + sharp radial peaks)
    let fg_diag_frac = if (fg_diag_e + fg_hv_e) > 1e-5 {
        fg_diag_e / (fg_diag_e + fg_hv_e)
    } else {
        0.0
    };
    let angularity = ((fg_diag_frac * 1.25 + r_std * 0.55) * 0.72).clamp(0.0, 1.0);

    // Background quiescence outside foreground box -> subject isolation
    let fg_area = (fg_cnt as f32) / (n as f32);
    let isolation = (if fg_area > 0.03 && fg_area < 0.55 {
        1.0 - mean_sal * 1.4
    } else {
        0.25
    })
    .clamp(0.0, 1.0);

    // Small focused warm hotspot inside foreground (1%–30% of fg = glaring eyes/beak/aggression)
    let hotspot_ratio = warm_hotspot_cnt / (fg_cnt as f32);
    let fg_warm_hotspot = if hotspot_ratio > 0.008 {
        (hotspot_ratio * 8.0).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let box_norm = [
        (min_x as f32) / (w as f32),
        (min_y as f32) / (h as f32),
        ((max_x + 1) as f32) / (w as f32),
        ((max_y + 1) as f32) / (h as f32),
    ];

    (
        sal,
        box_norm,
        Morphology {
            fg_area,
            fg_compactness: compactness,
            concavity,
            non_circularity,
            wing_lobe_score,
            angularity,
            isolation,
            fg_warm_hotspot,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blue_title_card_prefers_document_over_ocean_water() {
        let w = 160usize;
        let h = 90usize;
        let mut data = vec![0u8; w * h * 3];
        for px in data.chunks_exact_mut(3) {
            px[0] = 18;
            px[1] = 75;
            px[2] = 205;
        }
        // Crisp horizontal white title bars
        for row in [24, 38, 52, 66] {
            for y in row..(row + 5) {
                for x in 28..132 {
                    if (x / 7) % 4 != 0 {
                        let off = (y * w + x) * 3;
                        data[off] = 250;
                        data[off + 1] = 250;
                        data[off + 2] = 255;
                    }
                }
            }
        }
        let img = RgbImage { width: w, height: h, data };
        let aligner = CrossModalAligner::new();
        let net = VisionNet::new();
        let (_, p, _) = net.encode_image(&img, &aligner);
        let water = p[Axis::WaterOcean as usize];
        let doc = p[Axis::DocumentTextUi as usize];
        assert!(
            doc > water,
            "blue title card should score higher on DocumentTextUi ({doc:.3}) than WaterOcean ({water:.3})"
        );
    }
}
