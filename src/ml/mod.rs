//! Top-level facade for AskMe's 100% custom pure-Rust multimodal neural engine.
//!
//! Combines:
//! - [`text_net::TextHDNet`]: Hyperdimensional subword + semantic ontology + SwiGLU/GELU text encoder
//! - [`vision_net::VisionNet`]: 2D Wavelet-Scattering + Spectral-Residual Saliency + Contour/Affect CNN
//! - [`audio_net::AudioNet`]: 1D Spectro-Temporal Chirp-Ridge + YIN Pitch + Zwicker Roughness CNN
//! - [`projection::CrossModalAligner`]: InfoNCE-calibrated residual cross-modal projection & attention fusion

pub mod audio_net;
pub mod concepts;
pub mod detect;
pub mod fft;
pub mod patch_net;
pub mod projection;
pub mod regions;
pub mod simd;
pub mod tensor;
pub mod text_net;
pub mod vision_net;

use audio_net::{AudioNet, AudioSummary};
use detect::{Detection, Detector};
use patch_net::PatchNet;
use projection::{fuse_multimodal_streams, CrossModalAligner};
use regions::{propose_and_encode_regions, VisualRegion};
use tensor::{EMBED_DIM, PERCEPTUAL_DIM};
use text_net::{QueryEncoding, TextHDNet};
use vision_net::{MotionCue, RgbImage, VisionNet, VisualSummary};

/// Coarse modality classification used for modality-aware facet weighting,
/// UI pixel glyphs, and contextual previewer dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Modality {
    Text = 0,
    Code = 1,
    Document = 2,
    Image = 3,
    Audio = 4,
    Video = 5,
}

impl Modality {
    /// Short uppercase tag used in compact UI rows and CLI output.
    pub fn short_tag(self) -> &'static str {
        match self {
            Modality::Text => "TXT",
            Modality::Code => "CODE",
            Modality::Document => "DOC",
            Modality::Image => "IMG",
            Modality::Audio => "AUD",
            Modality::Video => "VID",
        }
    }

    /// Reconstructs [`Modality`] from its serialized byte discriminant.
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Modality::Text,
            1 => Modality::Code,
            2 => Modality::Document,
            3 => Modality::Image,
            4 => Modality::Audio,
            5 => Modality::Video,
            _ => Modality::Text,
        }
    }

    /// Returns `true` for text-like readable modalities (`Text`, `Code`, `Document`).
    pub fn is_textual(self) -> bool {
        matches!(self, Modality::Text | Modality::Code | Modality::Document)
    }
}

/// Complete, thread-safe (`Send + Sync`), zero-dependency multimodal neural engine.
#[derive(Clone, Debug)]
pub struct AskMeEncoder {
    pub aligner: CrossModalAligner,
    pub text: TextHDNet,
    pub vision: VisionNet,
    pub audio: AudioNet,
    pub detector: Detector,
    pub patch_net: PatchNet,
}

impl AskMeEncoder {
    /// Constructs and calibrates all neural sub-networks in pure Rust (~2 ms).
    pub fn new() -> Self {
        Self {
            aligner: CrossModalAligner::new(),
            text: TextHDNet::new(),
            vision: VisionNet::new(),
            audio: AudioNet::new(),
            detector: Detector::new(),
            patch_net: PatchNet::new(),
        }
    }

    /// Encodes a text passage (document section, slide, page, code block).
    pub fn encode_text(&self, text: &str) -> ([f32; EMBED_DIM], [f32; PERCEPTUAL_DIM]) {
        self.text.encode(text, &self.aligner)
    }

    /// Encodes a natural-language search query with multi-facet decomposition.
    pub fn encode_query(&self, query: &str) -> QueryEncoding {
        self.text.encode_query(query, &self.aligner)
    }

    /// Encodes a still RGB image and returns its embedding, perceptual vector,
    /// and visual saliency summary.
    pub fn encode_image(
        &self,
        img: &RgbImage,
    ) -> ([f32; EMBED_DIM], [f32; PERCEPTUAL_DIM], VisualSummary) {
        self.vision.encode_image(img, &self.aligner)
    }

    /// Detects class-labeled object bounding boxes with the embedded
    /// AskMe-TinyDet neural detector.
    pub fn detect_objects(&self, img: &RgbImage) -> Vec<Detection> {
        self.detector.detect(img)
    }

    /// Proposes salient/icon/object visual regions and encodes their material,
    /// form, shape, color, and position attributes with AskMe-PatchNet + physical cues.
    pub fn extract_regions(
        &self,
        img: &RgbImage,
        detections: &[Detection],
    ) -> Vec<VisualRegion> {
        propose_and_encode_regions(img, detections, &self.patch_net, 8)
    }

    /// Encodes a 16 kHz mono audio window.
    pub fn encode_audio(
        &self,
        samples: &[f32],
    ) -> ([f32; EMBED_DIM], [f32; PERCEPTUAL_DIM], AudioSummary) {
        self.audio.encode_window(samples, &self.aligner)
    }

    /// Encodes a synchronized video segment combining visual frame, inter-frame
    /// optical flow motion, optional synchronized audio window, and optional
    /// time-aligned subtitle text via gated cross-modal attention fusion.
    pub fn encode_video_segment(
        &self,
        frame: &RgbImage,
        motion: MotionCue,
        audio_window: Option<&[f32]>,
        subtitle: Option<&str>,
    ) -> ([f32; EMBED_DIM], VisualSummary, Option<AudioSummary>) {
        let (vis_emb, _, vis_sum) = self.vision.encode_frame(frame, motion, &self.aligner);

        let mut streams_owned: Vec<([f32; EMBED_DIM], f32)> = vec![(vis_emb, 1.0)];
        let mut aud_summary = None;

        if let Some(pcm) = audio_window {
            let (aud_emb, _, a_sum) = self.audio.encode_window(pcm, &self.aligner);
            // Weight audio proportionally to real signal energy so silent tracks don't dilute vision
            let energy_weight = (a_sum.rms * 14.0).clamp(0.15, 1.15);
            streams_owned.push((aud_emb, energy_weight));
            aud_summary = Some(a_sum);
        }

        if let Some(sub) = subtitle {
            if !sub.trim().is_empty() {
                let (sub_emb, _) = self.text.encode(sub, &self.aligner);
                streams_owned.push((sub_emb, 0.90));
            }
        }

        let refs: Vec<(&[f32; EMBED_DIM], f32)> =
            streams_owned.iter().map(|(e, w)| (e, *w)).collect();
        let fused = fuse_multimodal_streams(&refs, &self.aligner);
        (fused, vis_sum, aud_summary)
    }
}

impl Default for AskMeEncoder {
    fn default() -> Self {
        Self::new()
    }
}
