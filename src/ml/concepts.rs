//! Grounded 64-Axis Perceptual-Semantic Basis, Compact Semantic Ontology,
//! Morphological Stemmer, Negation/Intensity Algebra, and Multi-Facet Query
//! Decomposition.
//!
//! ## Why This Makes Zero-Weight Cross-Modal Retrieval Work
//!
//! Rather than relying on an opaque 400 MB pretrained latent space, AskMe
//! anchors all four modalities (`Text`, `Image`, `Audio`, `Video`) onto a
//! common 64-axis physical-perceptual manifold `P ⊂ R^64`. Each axis has:
//! 1. An exact physical-signal operator in Vision (`ScatNet-2D`) and/or Audio
//!    (`AudioScatNet-1D`) and/or Motion (`OpticalFlow`).
//! 2. A lexical & semantic projection in Language (`TextHD-Net`).
//! 3. Modality observability weights `(text, image, audio, video)` so
//!    multi-facet scoring never unfairly penalizes an audio clip for a
//!    purely visual facet (such as visual darkness) while still rewarding
//!    multimodal videos and text that satisfy all facets simultaneously.

use crate::ml::tensor::PERCEPTUAL_DIM;

/// The 64 grounded perceptual-semantic axes bridging Language, Vision, Audio,
/// and Temporal Motion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum Axis {
    // --- Illumination & Time of Day (0..6) ---
    NightDark = 0,
    DayBright = 1,
    DuskSunset = 2,
    IndoorArtificial = 3,
    HighContrast = 4,
    HazySoft = 5,

    // --- Chromatic & Material Spectrum (6..16) ---
    ColorRed = 6,
    ColorOrange = 7,
    ColorYellow = 8,
    ColorGreen = 9,
    ColorCyan = 10,
    ColorBlue = 11,
    ColorVioletNeon = 12,
    ColorBrownEarth = 13,
    MonochromeMetal = 14,
    VividSaturated = 15,

    // --- Visual Morphology & Scene Semantics (16..30) ---
    OrganicBiological = 16,
    AvianBird = 17,
    QuadrupedAnimal = 18,
    HumanPerson = 19,
    ArchitectureGeometric = 20,
    DocumentTextUi = 21,
    FoliageNature = 22,
    WaterOcean = 23,
    FireFlame = 24,
    VehicleMachine = 25,
    SkyCelestial = 26,
    CloseupPortrait = 27,
    DenseCrowd = 28,
    IsolatedSubject = 29,

    // --- Acoustic & Bioacoustic Physics (30..46) ---
    LoudIntense = 30,
    HighPitch = 31,
    LowBass = 32,
    AvianChirp = 33,
    HumanSpeech = 34,
    MusicMelodic = 35,
    PercussiveImpact = 36,
    AmbientWindWater = 37,
    AlarmSiren = 38,
    HarshAggressiveSound = 39,
    CalmGentleSound = 40,
    QuietNocturnal = 41,
    RapidAgitatedRhythm = 42,
    AnimalGrowlBark = 43,
    MechanicalHum = 44,
    JoyfulBrightVocal = 45,

    // --- Affect (Valence-Arousal-Dominance) & Temporal Motion (46..58) ---
    HighArousal = 46,
    LowArousalCalm = 47,
    AngerThreat = 48,
    JoyPositive = 49,
    SadMelancholic = 50,
    FearEerie = 51,
    MotionFastErratic = 52,
    MotionSlowSteady = 53,
    MotionStatic = 54,
    EventNoveltySpike = 55,
    DominantImposing = 56,
    UrgentWarning = 57,

    // --- High-Level Semantic Domains (58..64) ---
    DomainWildlife = 58,
    DomainTechCode = 59,
    DomainBusiness = 60,
    DomainArtMedia = 61,
    DomainScienceMath = 62,
    DomainPeopleLife = 63,
}

impl Axis {
    /// Human-readable short descriptor displayed in search match explanations.
    pub fn label(idx: usize) -> &'static str {
        const LABELS: [&str; PERCEPTUAL_DIM] = [
            "night/dark", "daylight", "dusk/sunset", "indoor", "high-contrast", "soft/hazy",
            "red", "orange/amber", "yellow/gold", "green", "cyan", "blue",
            "violet/neon", "earth/brown", "monochrome", "vivid",
            "organic", "bird/avian", "animal", "human", "architecture", "doc/text",
            "foliage/forest", "water/ocean", "fire/flame", "vehicle", "sky/celestial", "close-up",
            "crowded", "isolated subject",
            "loud", "high-pitch", "deep-bass", "bird chirp", "speech/voice", "music",
            "impact/blast", "rain/wind", "siren/alarm", "harsh/aggressive", "gentle/calm", "nocturnal quiet",
            "rapid/agitated", "growl/bark", "engine/hum", "bright vocal",
            "intense/arousal", "calm/peaceful", "angry/fierce", "happy/joy", "sad/gloom", "eerie/fear",
            "fast erratic motion", "steady motion", "still/static", "event spike", "imposing", "warning/urgent",
            "wildlife", "code/tech", "business", "art/media", "science/math", "everyday",
        ];
        LABELS.get(idx).copied().unwrap_or("signal")
    }

    /// How observable axis `idx` is in `(image, audio, video)` signals (`0.0..=1.0`).
    ///
    /// Text can express every axis (`1.0`). Visual-only axes (e.g., colors,
    /// illumination) have low audio observability; acoustic-only axes (e.g.,
    /// pitch, speech, chirp) have low still-image observability; video observes
    /// both visual and acoustic axes!
    pub fn modality_observability(idx: usize) -> (f32, f32, f32) {
        match idx {
            // Illumination: full in image/video; subtle in audio (except night ambience)
            0 => (1.0, 0.20, 1.0), // NightDark
            1..=5 => (1.0, 0.05, 1.0),
            // Colors: visual-only
            6..=15 => (1.0, 0.02, 1.0),
            // Visual morphology: strong in image/video; avian/animal/human/water/vehicle partially audible
            17 => (1.0, 0.85, 1.0), // AvianBird (correlates with AvianChirp in audio)
            18 => (0.95, 0.65, 1.0), // QuadrupedAnimal
            19 => (0.95, 0.70, 1.0), // HumanPerson
            23 => (1.0, 0.55, 1.0), // WaterOcean
            24 => (1.0, 0.50, 1.0), // FireFlame
            25 => (0.95, 0.60, 1.0), // VehicleMachine
            16 | 20..=22 | 26..=29 => (1.0, 0.10, 1.0),
            // Acoustic physics: full in audio/video; partial indirect cues in still image
            33 => (0.45, 1.0, 1.0), // AvianChirp
            30 | 39 | 40 | 42 => (0.45, 1.0, 1.0), // Loud/Harsh/Calm/Agitated
            41 => (0.65, 1.0, 1.0), // QuietNocturnal
            31 | 32 | 34..=38 | 43..=45 => (0.10, 1.0, 1.0),
            // Affect & Motion: observable across modalities!
            46..=51 | 56 | 57 => (0.90, 0.95, 1.0),
            52..=55 => (0.35, 0.75, 1.0), // Motion best in video & audio dynamics
            // High-level domains
            58 => (0.90, 0.80, 1.0), // Wildlife
            59..=63 => (0.55, 0.45, 0.70),
            _ => (0.5, 0.5, 0.5),
        }
    }
}

/// Compact static entry mapping a root word or stem to weighted perceptual axes
/// and a canonical semantic cluster ID (for synonym resonance in Subspace 2).
struct LexEntry {
    stem: &'static str,
    cluster: u16,
    axes: &'static [(usize, f32)],
}

const fn a(axis: Axis, w: f32) -> (usize, f32) {
    (axis as usize, w)
}

/// Curated compact multimodal ontology linking natural-language concepts,
/// synonyms, and hypernyms onto the 64 grounded perceptual-semantic axes.
///
/// Cluster IDs group true synonyms so text queries like `"bird"` match `"owl"`,
/// `"crow"`, `"sparrow"`, and `"angry"` matches `"furious"`, `"enraged"`,
/// `"fierce"`, `"hostile"` even with zero literal character overlap.
static LEXICON: &[LexEntry] = &[
    // --- BIRDS / AVIAN (Cluster 10) ---
    LexEntry { stem: "bird", cluster: 10, axes: &[a(Axis::AvianBird, 1.0), a(Axis::AvianChirp, 0.92), a(Axis::OrganicBiological, 0.6), a(Axis::DomainWildlife, 0.8)] },
    LexEntry { stem: "avian", cluster: 10, axes: &[a(Axis::AvianBird, 1.0), a(Axis::AvianChirp, 0.85), a(Axis::DomainWildlife, 0.8)] },
    LexEntry { stem: "owl", cluster: 10, axes: &[a(Axis::AvianBird, 1.0), a(Axis::AvianChirp, 0.85), a(Axis::NightDark, 0.65), a(Axis::QuietNocturnal, 0.45), a(Axis::DomainWildlife, 0.8)] },
    LexEntry { stem: "crow", cluster: 10, axes: &[a(Axis::AvianBird, 1.0), a(Axis::AvianChirp, 0.90), a(Axis::HarshAggressiveSound, 0.35), a(Axis::NightDark, 0.35), a(Axis::DomainWildlife, 0.8)] },
    LexEntry { stem: "raven", cluster: 10, axes: &[a(Axis::AvianBird, 1.0), a(Axis::AvianChirp, 0.88), a(Axis::NightDark, 0.50), a(Axis::FearEerie, 0.30), a(Axis::DomainWildlife, 0.8)] },
    LexEntry { stem: "hawk", cluster: 10, axes: &[a(Axis::AvianBird, 1.0), a(Axis::AvianChirp, 0.85), a(Axis::AngerThreat, 0.35), a(Axis::MotionFastErratic, 0.45), a(Axis::DomainWildlife, 0.8)] },
    LexEntry { stem: "eagl", cluster: 10, axes: &[a(Axis::AvianBird, 1.0), a(Axis::AvianChirp, 0.85), a(Axis::DominantImposing, 0.55), a(Axis::DomainWildlife, 0.8)] },
    LexEntry { stem: "falcon", cluster: 10, axes: &[a(Axis::AvianBird, 1.0), a(Axis::MotionFastErratic, 0.6), a(Axis::DomainWildlife, 0.8)] },
    LexEntry { stem: "sparrow", cluster: 10, axes: &[a(Axis::AvianBird, 0.95), a(Axis::AvianChirp, 0.95), a(Axis::HighPitch, 0.6), a(Axis::DomainWildlife, 0.7)] },
    LexEntry { stem: "pigeon", cluster: 10, axes: &[a(Axis::AvianBird, 0.95), a(Axis::AvianChirp, 0.75), a(Axis::DomainWildlife, 0.6)] },
    LexEntry { stem: "dove", cluster: 10, axes: &[a(Axis::AvianBird, 0.95), a(Axis::CalmGentleSound, 0.5), a(Axis::LowArousalCalm, 0.5)] },
    LexEntry { stem: "parrot", cluster: 10, axes: &[a(Axis::AvianBird, 0.95), a(Axis::AvianChirp, 0.95), a(Axis::VividSaturated, 0.6), a(Axis::LoudIntense, 0.4)] },
    LexEntry { stem: "seagul", cluster: 10, axes: &[a(Axis::AvianBird, 0.95), a(Axis::AvianChirp, 0.95), a(Axis::WaterOcean, 0.45)] },
    LexEntry { stem: "gull", cluster: 10, axes: &[a(Axis::AvianBird, 0.95), a(Axis::AvianChirp, 0.90), a(Axis::WaterOcean, 0.45)] },
    LexEntry { stem: "robin", cluster: 10, axes: &[a(Axis::AvianBird, 0.95), a(Axis::AvianChirp, 0.95), a(Axis::ColorRed, 0.3)] },
    LexEntry { stem: "finch", cluster: 10, axes: &[a(Axis::AvianBird, 0.95), a(Axis::AvianChirp, 0.95), a(Axis::HighPitch, 0.6)] },
    LexEntry { stem: "canary", cluster: 10, axes: &[a(Axis::AvianBird, 0.95), a(Axis::AvianChirp, 0.95), a(Axis::ColorYellow, 0.5)] },
    LexEntry { stem: "duck", cluster: 10, axes: &[a(Axis::AvianBird, 0.90), a(Axis::AvianChirp, 0.75), a(Axis::WaterOcean, 0.4)] },
    LexEntry { stem: "swan", cluster: 10, axes: &[a(Axis::AvianBird, 0.90), a(Axis::WaterOcean, 0.45), a(Axis::LowArousalCalm, 0.4)] },
    LexEntry { stem: "goose", cluster: 10, axes: &[a(Axis::AvianBird, 0.90), a(Axis::AvianChirp, 0.80), a(Axis::AngerThreat, 0.3)] },
    LexEntry { stem: "magpie", cluster: 10, axes: &[a(Axis::AvianBird, 0.95), a(Axis::AvianChirp, 0.90)] },
    LexEntry { stem: "jay", cluster: 10, axes: &[a(Axis::AvianBird, 0.90), a(Axis::AvianChirp, 0.90), a(Axis::ColorBlue, 0.4)] },
    LexEntry { stem: "starl", cluster: 10, axes: &[a(Axis::AvianBird, 0.95), a(Axis::AvianChirp, 0.90)] },
    LexEntry { stem: "vultur", cluster: 10, axes: &[a(Axis::AvianBird, 0.95), a(Axis::FearEerie, 0.4), a(Axis::DomainWildlife, 0.8)] },
    LexEntry { stem: "penguin", cluster: 10, axes: &[a(Axis::AvianBird, 0.85), a(Axis::DomainWildlife, 0.75)] },
    LexEntry { stem: "chicken", cluster: 10, axes: &[a(Axis::AvianBird, 0.85), a(Axis::AvianChirp, 0.75)] },
    LexEntry { stem: "rooster", cluster: 10, axes: &[a(Axis::AvianBird, 0.90), a(Axis::AvianChirp, 0.95), a(Axis::LoudIntense, 0.65)] },
    LexEntry { stem: "wing", cluster: 10, axes: &[a(Axis::AvianBird, 0.85), a(Axis::MotionFastErratic, 0.35), a(Axis::OrganicBiological, 0.5)] },
    LexEntry { stem: "feather", cluster: 10, axes: &[a(Axis::AvianBird, 0.90), a(Axis::OrganicBiological, 0.6)] },
    LexEntry { stem: "beak", cluster: 10, axes: &[a(Axis::AvianBird, 0.92), a(Axis::OrganicBiological, 0.5)] },
    LexEntry { stem: "talon", cluster: 10, axes: &[a(Axis::AvianBird, 0.85), a(Axis::AngerThreat, 0.4)] },
    LexEntry { stem: "flock", cluster: 10, axes: &[a(Axis::AvianBird, 0.90), a(Axis::AvianChirp, 0.75), a(Axis::DenseCrowd, 0.4)] },
    LexEntry { stem: "nest", cluster: 10, axes: &[a(Axis::AvianBird, 0.80), a(Axis::FoliageNature, 0.4)] },
    LexEntry { stem: "chirp", cluster: 10, axes: &[a(Axis::AvianChirp, 1.0), a(Axis::AvianBird, 0.90), a(Axis::HighPitch, 0.80)] },
    LexEntry { stem: "tweet", cluster: 10, axes: &[a(Axis::AvianChirp, 1.0), a(Axis::AvianBird, 0.88), a(Axis::HighPitch, 0.80)] },
    LexEntry { stem: "squawk", cluster: 10, axes: &[a(Axis::AvianChirp, 1.0), a(Axis::AvianBird, 0.90), a(Axis::HarshAggressiveSound, 0.75), a(Axis::LoudIntense, 0.70), a(Axis::AngerThreat, 0.50)] },
    LexEntry { stem: "screech", cluster: 10, axes: &[a(Axis::AvianChirp, 0.95), a(Axis::HighPitch, 0.85), a(Axis::HarshAggressiveSound, 0.95), a(Axis::LoudIntense, 0.90), a(Axis::AngerThreat, 0.75), a(Axis::HighArousal, 0.85)] },
    LexEntry { stem: "caw", cluster: 10, axes: &[a(Axis::AvianChirp, 0.95), a(Axis::AvianBird, 0.90), a(Axis::HarshAggressiveSound, 0.55)] },
    LexEntry { stem: "hoot", cluster: 10, axes: &[a(Axis::AvianChirp, 0.90), a(Axis::AvianBird, 0.90), a(Axis::NightDark, 0.55), a(Axis::QuietNocturnal, 0.55)] },
    LexEntry { stem: "flap", cluster: 10, axes: &[a(Axis::AvianBird, 0.80), a(Axis::MotionFastErratic, 0.75), a(Axis::HighArousal, 0.4)] },
    LexEntry { stem: "perch", cluster: 10, axes: &[a(Axis::AvianBird, 0.75), a(Axis::IsolatedSubject, 0.4)] },
    LexEntry { stem: "soar", cluster: 10, axes: &[a(Axis::AvianBird, 0.70), a(Axis::SkyCelestial, 0.65), a(Axis::MotionSlowSteady, 0.5)] },
    LexEntry { stem: "fly", cluster: 10, axes: &[a(Axis::AvianBird, 0.55), a(Axis::SkyCelestial, 0.55), a(Axis::MotionFastErratic, 0.45)] },

    // --- NIGHT / DARKNESS / ILLUMINATION (Clusters 20..24) ---
    LexEntry { stem: "night", cluster: 20, axes: &[a(Axis::NightDark, 1.0), a(Axis::QuietNocturnal, 0.75), a(Axis::SkyCelestial, 0.35)] },
    LexEntry { stem: "midnight", cluster: 20, axes: &[a(Axis::NightDark, 1.0), a(Axis::QuietNocturnal, 0.80), a(Axis::FearEerie, 0.25)] },
    LexEntry { stem: "nocturn", cluster: 20, axes: &[a(Axis::NightDark, 1.0), a(Axis::QuietNocturnal, 0.85), a(Axis::DomainWildlife, 0.4)] },
    LexEntry { stem: "dark", cluster: 20, axes: &[a(Axis::NightDark, 0.95), a(Axis::HighContrast, 0.30)] },
    LexEntry { stem: "shadow", cluster: 20, axes: &[a(Axis::NightDark, 0.85), a(Axis::HighContrast, 0.55), a(Axis::FearEerie, 0.35)] },
    LexEntry { stem: "black", cluster: 20, axes: &[a(Axis::NightDark, 0.80), a(Axis::MonochromeMetal, 0.50)] },
    LexEntry { stem: "pitch", cluster: 20, axes: &[a(Axis::NightDark, 0.75)] },
    LexEntry { stem: "dim", cluster: 20, axes: &[a(Axis::NightDark, 0.80), a(Axis::HazySoft, 0.30)] },
    LexEntry { stem: "gloom", cluster: 20, axes: &[a(Axis::NightDark, 0.80), a(Axis::SadMelancholic, 0.60)] },
    LexEntry { stem: "moon", cluster: 20, axes: &[a(Axis::NightDark, 0.90), a(Axis::SkyCelestial, 0.85), a(Axis::QuietNocturnal, 0.60)] },
    LexEntry { stem: "moonlight", cluster: 20, axes: &[a(Axis::NightDark, 0.92), a(Axis::SkyCelestial, 0.80), a(Axis::ColorBlue, 0.35)] },
    LexEntry { stem: "star", cluster: 20, axes: &[a(Axis::NightDark, 0.85), a(Axis::SkyCelestial, 0.95)] },
    LexEntry { stem: "even", cluster: 20, axes: &[a(Axis::NightDark, 0.65), a(Axis::DuskSunset, 0.65)] },
    LexEntry { stem: "dusk", cluster: 21, axes: &[a(Axis::DuskSunset, 1.0), a(Axis::NightDark, 0.55), a(Axis::ColorOrange, 0.55)] },
    LexEntry { stem: "twilight", cluster: 21, axes: &[a(Axis::DuskSunset, 0.95), a(Axis::NightDark, 0.65), a(Axis::ColorVioletNeon, 0.45)] },
    LexEntry { stem: "sunset", cluster: 21, axes: &[a(Axis::DuskSunset, 1.0), a(Axis::ColorOrange, 0.80), a(Axis::ColorRed, 0.45), a(Axis::SkyCelestial, 0.70)] },
    LexEntry { stem: "sunris", cluster: 21, axes: &[a(Axis::DuskSunset, 0.90), a(Axis::DayBright, 0.60), a(Axis::ColorOrange, 0.75), a(Axis::ColorYellow, 0.55)] },
    LexEntry { stem: "dawn", cluster: 21, axes: &[a(Axis::DuskSunset, 0.85), a(Axis::DayBright, 0.45), a(Axis::ColorOrange, 0.50)] },
    LexEntry { stem: "day", cluster: 22, axes: &[a(Axis::DayBright, 0.95)] },
    LexEntry { stem: "daylight", cluster: 22, axes: &[a(Axis::DayBright, 1.0), a(Axis::SkyCelestial, 0.45)] },
    LexEntry { stem: "sun", cluster: 22, axes: &[a(Axis::DayBright, 0.95), a(Axis::ColorYellow, 0.75), a(Axis::SkyCelestial, 0.75)] },
    LexEntry { stem: "sunni", cluster: 22, axes: &[a(Axis::DayBright, 1.0), a(Axis::ColorYellow, 0.60), a(Axis::JoyPositive, 0.45)] },
    LexEntry { stem: "bright", cluster: 22, axes: &[a(Axis::DayBright, 0.95), a(Axis::VividSaturated, 0.45)] },
    LexEntry { stem: "morn", cluster: 22, axes: &[a(Axis::DayBright, 0.80), a(Axis::DuskSunset, 0.30)] },
    LexEntry { stem: "noon", cluster: 22, axes: &[a(Axis::DayBright, 1.0)] },
    LexEntry { stem: "indoor", cluster: 23, axes: &[a(Axis::IndoorArtificial, 1.0), a(Axis::ArchitectureGeometric, 0.55)] },
    LexEntry { stem: "room", cluster: 23, axes: &[a(Axis::IndoorArtificial, 0.90), a(Axis::ArchitectureGeometric, 0.60)] },
    LexEntry { stem: "offic", cluster: 23, axes: &[a(Axis::IndoorArtificial, 0.90), a(Axis::DomainBusiness, 0.70), a(Axis::DocumentTextUi, 0.45)] },
    LexEntry { stem: "fog", cluster: 24, axes: &[a(Axis::HazySoft, 1.0), a(Axis::FearEerie, 0.30)] },
    LexEntry { stem: "mist", cluster: 24, axes: &[a(Axis::HazySoft, 0.95), a(Axis::WaterOcean, 0.30)] },
    LexEntry { stem: "cloud", cluster: 24, axes: &[a(Axis::SkyCelestial, 0.80), a(Axis::HazySoft, 0.55)] },

    // --- ANGER / AGGRESSION / HIGH AROUSAL AFFECT (Cluster 30) ---
    LexEntry { stem: "angri", cluster: 30, axes: &[a(Axis::AngerThreat, 1.0), a(Axis::HighArousal, 0.92), a(Axis::HarshAggressiveSound, 0.90), a(Axis::LoudIntense, 0.78), a(Axis::RapidAgitatedRhythm, 0.65), a(Axis::MotionFastErratic, 0.55)] },
    LexEntry { stem: "anger", cluster: 30, axes: &[a(Axis::AngerThreat, 1.0), a(Axis::HighArousal, 0.92), a(Axis::HarshAggressiveSound, 0.88), a(Axis::LoudIntense, 0.75)] },
    LexEntry { stem: "furiou", cluster: 30, axes: &[a(Axis::AngerThreat, 1.0), a(Axis::HighArousal, 0.98), a(Axis::HarshAggressiveSound, 0.95), a(Axis::LoudIntense, 0.88), a(Axis::MotionFastErratic, 0.70)] },
    LexEntry { stem: "furi", cluster: 30, axes: &[a(Axis::AngerThreat, 1.0), a(Axis::HighArousal, 0.95), a(Axis::HarshAggressiveSound, 0.90)] },
    LexEntry { stem: "enrag", cluster: 30, axes: &[a(Axis::AngerThreat, 1.0), a(Axis::HighArousal, 0.98), a(Axis::HarshAggressiveSound, 0.95), a(Axis::LoudIntense, 0.85)] },
    LexEntry { stem: "rage", cluster: 30, axes: &[a(Axis::AngerThreat, 1.0), a(Axis::HighArousal, 0.98), a(Axis::HarshAggressiveSound, 0.92), a(Axis::LoudIntense, 0.88)] },
    LexEntry { stem: "mad", cluster: 30, axes: &[a(Axis::AngerThreat, 0.95), a(Axis::HighArousal, 0.85), a(Axis::HarshAggressiveSound, 0.80)] },
    LexEntry { stem: "wrath", cluster: 30, axes: &[a(Axis::AngerThreat, 1.0), a(Axis::DominantImposing, 0.65), a(Axis::HighArousal, 0.90)] },
    LexEntry { stem: "fierc", cluster: 30, axes: &[a(Axis::AngerThreat, 0.95), a(Axis::HighArousal, 0.90), a(Axis::DominantImposing, 0.60), a(Axis::HighContrast, 0.40)] },
    LexEntry { stem: "aggress", cluster: 30, axes: &[a(Axis::AngerThreat, 1.0), a(Axis::HighArousal, 0.92), a(Axis::HarshAggressiveSound, 0.92), a(Axis::MotionFastErratic, 0.65)] },
    LexEntry { stem: "hostil", cluster: 30, axes: &[a(Axis::AngerThreat, 0.95), a(Axis::HighArousal, 0.80), a(Axis::HarshAggressiveSound, 0.75)] },
    LexEntry { stem: "menac", cluster: 30, axes: &[a(Axis::AngerThreat, 0.90), a(Axis::FearEerie, 0.55), a(Axis::DominantImposing, 0.55)] },
    LexEntry { stem: "viciou", cluster: 30, axes: &[a(Axis::AngerThreat, 0.98), a(Axis::HighArousal, 0.90), a(Axis::HarshAggressiveSound, 0.85)] },
    LexEntry { stem: "feroci", cluster: 30, axes: &[a(Axis::AngerThreat, 0.98), a(Axis::HighArousal, 0.92), a(Axis::DominantImposing, 0.65)] },
    LexEntry { stem: "irritat", cluster: 30, axes: &[a(Axis::AngerThreat, 0.82), a(Axis::RapidAgitatedRhythm, 0.65), a(Axis::HarshAggressiveSound, 0.75)] },
    LexEntry { stem: "agitat", cluster: 30, axes: &[a(Axis::AngerThreat, 0.80), a(Axis::HighArousal, 0.88), a(Axis::RapidAgitatedRhythm, 0.85), a(Axis::MotionFastErratic, 0.70)] },
    LexEntry { stem: "annoy", cluster: 30, axes: &[a(Axis::AngerThreat, 0.75), a(Axis::HarshAggressiveSound, 0.65)] },
    LexEntry { stem: "glare", cluster: 30, axes: &[a(Axis::AngerThreat, 0.82), a(Axis::HighContrast, 0.45)] },
    LexEntry { stem: "scowl", cluster: 30, axes: &[a(Axis::AngerThreat, 0.88), a(Axis::CloseupPortrait, 0.35)] },
    LexEntry { stem: "snarl", cluster: 30, axes: &[a(Axis::AngerThreat, 0.92), a(Axis::HarshAggressiveSound, 0.90), a(Axis::AnimalGrowlBark, 0.80)] },
    LexEntry { stem: "attack", cluster: 30, axes: &[a(Axis::AngerThreat, 0.92), a(Axis::MotionFastErratic, 0.85), a(Axis::HighArousal, 0.92), a(Axis::EventNoveltySpike, 0.70)] },
    LexEntry { stem: "fight", cluster: 30, axes: &[a(Axis::AngerThreat, 0.90), a(Axis::MotionFastErratic, 0.85), a(Axis::HighArousal, 0.90)] },
    LexEntry { stem: "violent", cluster: 30, axes: &[a(Axis::AngerThreat, 0.95), a(Axis::HighArousal, 0.95), a(Axis::PercussiveImpact, 0.60)] },
    LexEntry { stem: "scream", cluster: 30, axes: &[a(Axis::LoudIntense, 1.0), a(Axis::HarshAggressiveSound, 0.95), a(Axis::HighPitch, 0.80), a(Axis::AngerThreat, 0.75), a(Axis::HighArousal, 0.95)] },
    LexEntry { stem: "shriek", cluster: 30, axes: &[a(Axis::LoudIntense, 0.95), a(Axis::HarshAggressiveSound, 0.95), a(Axis::HighPitch, 0.90), a(Axis::AvianChirp, 0.55), a(Axis::AngerThreat, 0.75)] },
    LexEntry { stem: "shout", cluster: 30, axes: &[a(Axis::LoudIntense, 0.95), a(Axis::HumanSpeech, 0.80), a(Axis::HarshAggressiveSound, 0.80), a(Axis::AngerThreat, 0.75)] },
    LexEntry { stem: "yell", cluster: 30, axes: &[a(Axis::LoudIntense, 0.95), a(Axis::HumanSpeech, 0.75), a(Axis::HarshAggressiveSound, 0.80), a(Axis::AngerThreat, 0.75)] },
    LexEntry { stem: "harsh", cluster: 30, axes: &[a(Axis::HarshAggressiveSound, 1.0), a(Axis::AngerThreat, 0.70), a(Axis::HighContrast, 0.45)] },

    // --- OTHER EMOTIONS / AFFECT (Clusters 31..35) ---
    LexEntry { stem: "calm", cluster: 31, axes: &[a(Axis::LowArousalCalm, 1.0), a(Axis::CalmGentleSound, 0.95), a(Axis::MotionSlowSteady, 0.55)] },
    LexEntry { stem: "peac", cluster: 31, axes: &[a(Axis::LowArousalCalm, 1.0), a(Axis::CalmGentleSound, 0.92), a(Axis::JoyPositive, 0.45)] },
    LexEntry { stem: "seren", cluster: 31, axes: &[a(Axis::LowArousalCalm, 1.0), a(Axis::CalmGentleSound, 0.92), a(Axis::HazySoft, 0.40)] },
    LexEntry { stem: "gentl", cluster: 31, axes: &[a(Axis::CalmGentleSound, 0.95), a(Axis::LowArousalCalm, 0.90)] },
    LexEntry { stem: "relax", cluster: 31, axes: &[a(Axis::LowArousalCalm, 0.95), a(Axis::CalmGentleSound, 0.85)] },
    LexEntry { stem: "quiet", cluster: 31, axes: &[a(Axis::QuietNocturnal, 0.95), a(Axis::LowArousalCalm, 0.85), a(Axis::CalmGentleSound, 0.75)] },
    LexEntry { stem: "silenc", cluster: 31, axes: &[a(Axis::QuietNocturnal, 1.0), a(Axis::LowArousalCalm, 0.85)] },
    LexEntry { stem: "silent", cluster: 31, axes: &[a(Axis::QuietNocturnal, 1.0), a(Axis::LowArousalCalm, 0.85)] },
    LexEntry { stem: "soft", cluster: 31, axes: &[a(Axis::CalmGentleSound, 0.85), a(Axis::HazySoft, 0.75), a(Axis::LowArousalCalm, 0.70)] },
    LexEntry { stem: "happi", cluster: 32, axes: &[a(Axis::JoyPositive, 1.0), a(Axis::JoyfulBrightVocal, 0.80), a(Axis::DayBright, 0.45)] },
    LexEntry { stem: "joy", cluster: 32, axes: &[a(Axis::JoyPositive, 1.0), a(Axis::JoyfulBrightVocal, 0.85)] },
    LexEntry { stem: "cheer", cluster: 32, axes: &[a(Axis::JoyPositive, 0.95), a(Axis::JoyfulBrightVocal, 0.85)] },
    LexEntry { stem: "laugh", cluster: 32, axes: &[a(Axis::JoyfulBrightVocal, 1.0), a(Axis::JoyPositive, 0.92), a(Axis::HumanSpeech, 0.55)] },
    LexEntry { stem: "smile", cluster: 32, axes: &[a(Axis::JoyPositive, 0.90), a(Axis::HumanPerson, 0.55)] },
    LexEntry { stem: "sad", cluster: 33, axes: &[a(Axis::SadMelancholic, 1.0), a(Axis::LowArousalCalm, 0.45)] },
    LexEntry { stem: "melanchol", cluster: 33, axes: &[a(Axis::SadMelancholic, 1.0), a(Axis::CalmGentleSound, 0.45)] },
    LexEntry { stem: "lone", cluster: 33, axes: &[a(Axis::SadMelancholic, 0.75), a(Axis::IsolatedSubject, 0.75)] },
    LexEntry { stem: "cry", cluster: 33, axes: &[a(Axis::SadMelancholic, 0.90), a(Axis::HighPitch, 0.45)] },
    LexEntry { stem: "fear", cluster: 34, axes: &[a(Axis::FearEerie, 1.0), a(Axis::HighArousal, 0.75), a(Axis::NightDark, 0.40)] },
    LexEntry { stem: "scari", cluster: 34, axes: &[a(Axis::FearEerie, 1.0), a(Axis::NightDark, 0.55), a(Axis::HighContrast, 0.45)] },
    LexEntry { stem: "creepi", cluster: 34, axes: &[a(Axis::FearEerie, 1.0), a(Axis::NightDark, 0.55)] },
    LexEntry { stem: "eeri", cluster: 34, axes: &[a(Axis::FearEerie, 1.0), a(Axis::NightDark, 0.60), a(Axis::QuietNocturnal, 0.50)] },
    LexEntry { stem: "spooki", cluster: 34, axes: &[a(Axis::FearEerie, 0.95), a(Axis::NightDark, 0.65)] },
    LexEntry { stem: "horror", cluster: 34, axes: &[a(Axis::FearEerie, 1.0), a(Axis::NightDark, 0.65), a(Axis::AngerThreat, 0.45)] },
    LexEntry { stem: "tens", cluster: 34, axes: &[a(Axis::FearEerie, 0.75), a(Axis::HighArousal, 0.75), a(Axis::AngerThreat, 0.45)] },
    LexEntry { stem: "danger", cluster: 35, axes: &[a(Axis::UrgentWarning, 1.0), a(Axis::AngerThreat, 0.70), a(Axis::AlarmSiren, 0.65)] },
    LexEntry { stem: "warn", cluster: 35, axes: &[a(Axis::UrgentWarning, 1.0), a(Axis::AlarmSiren, 0.75)] },
    LexEntry { stem: "alert", cluster: 35, axes: &[a(Axis::UrgentWarning, 0.95), a(Axis::AlarmSiren, 0.85)] },
    LexEntry { stem: "emerg", cluster: 35, axes: &[a(Axis::UrgentWarning, 1.0), a(Axis::AlarmSiren, 0.90), a(Axis::HighArousal, 0.85)] },
    LexEntry { stem: "intens", cluster: 35, axes: &[a(Axis::HighArousal, 1.0), a(Axis::LoudIntense, 0.75), a(Axis::HighContrast, 0.55)] },

    // --- COLORS (Clusters 40..49) ---
    LexEntry { stem: "red", cluster: 40, axes: &[a(Axis::ColorRed, 1.0), a(Axis::VividSaturated, 0.45)] },
    LexEntry { stem: "crimson", cluster: 40, axes: &[a(Axis::ColorRed, 1.0), a(Axis::HighContrast, 0.35)] },
    LexEntry { stem: "scarlet", cluster: 40, axes: &[a(Axis::ColorRed, 1.0), a(Axis::VividSaturated, 0.60)] },
    LexEntry { stem: "orang", cluster: 41, axes: &[a(Axis::ColorOrange, 1.0), a(Axis::VividSaturated, 0.45)] },
    LexEntry { stem: "amber", cluster: 41, axes: &[a(Axis::ColorOrange, 0.90), a(Axis::ColorYellow, 0.45)] },
    LexEntry { stem: "yellow", cluster: 42, axes: &[a(Axis::ColorYellow, 1.0), a(Axis::DayBright, 0.35)] },
    LexEntry { stem: "gold", cluster: 42, axes: &[a(Axis::ColorYellow, 0.85), a(Axis::ColorOrange, 0.40)] },
    LexEntry { stem: "green", cluster: 43, axes: &[a(Axis::ColorGreen, 1.0), a(Axis::FoliageNature, 0.45)] },
    LexEntry { stem: "emerald", cluster: 43, axes: &[a(Axis::ColorGreen, 1.0), a(Axis::VividSaturated, 0.55)] },
    LexEntry { stem: "cyan", cluster: 44, axes: &[a(Axis::ColorCyan, 1.0), a(Axis::ColorVioletNeon, 0.35)] },
    LexEntry { stem: "teal", cluster: 44, axes: &[a(Axis::ColorCyan, 0.95), a(Axis::ColorGreen, 0.35)] },
    LexEntry { stem: "blue", cluster: 45, axes: &[a(Axis::ColorBlue, 1.0)] },
    LexEntry { stem: "navi", cluster: 45, axes: &[a(Axis::ColorBlue, 0.90), a(Axis::NightDark, 0.45)] },
    LexEntry { stem: "purpl", cluster: 46, axes: &[a(Axis::ColorVioletNeon, 1.0)] },
    LexEntry { stem: "violet", cluster: 46, axes: &[a(Axis::ColorVioletNeon, 1.0)] },
    LexEntry { stem: "magenta", cluster: 46, axes: &[a(Axis::ColorVioletNeon, 0.95), a(Axis::ColorRed, 0.40), a(Axis::VividSaturated, 0.70)] },
    LexEntry { stem: "pink", cluster: 46, axes: &[a(Axis::ColorVioletNeon, 0.70), a(Axis::ColorRed, 0.50)] },
    LexEntry { stem: "neon", cluster: 46, axes: &[a(Axis::ColorVioletNeon, 0.85), a(Axis::ColorCyan, 0.75), a(Axis::VividSaturated, 0.90), a(Axis::NightDark, 0.55)] },
    LexEntry { stem: "cyberpunk", cluster: 46, axes: &[a(Axis::ColorVioletNeon, 0.80), a(Axis::ColorCyan, 0.80), a(Axis::NightDark, 0.75), a(Axis::ArchitectureGeometric, 0.55)] },
    LexEntry { stem: "brown", cluster: 47, axes: &[a(Axis::ColorBrownEarth, 1.0)] },
    LexEntry { stem: "wood", cluster: 47, axes: &[a(Axis::ColorBrownEarth, 0.90), a(Axis::FoliageNature, 0.35)] },
    LexEntry { stem: "gray", cluster: 48, axes: &[a(Axis::MonochromeMetal, 0.95)] },
    LexEntry { stem: "grey", cluster: 48, axes: &[a(Axis::MonochromeMetal, 0.95)] },
    LexEntry { stem: "silver", cluster: 48, axes: &[a(Axis::MonochromeMetal, 0.95)] },
    LexEntry { stem: "metal", cluster: 48, axes: &[a(Axis::MonochromeMetal, 0.90), a(Axis::VehicleMachine, 0.45)] },
    LexEntry { stem: "white", cluster: 49, axes: &[a(Axis::DayBright, 0.85), a(Axis::MonochromeMetal, 0.55)] },

    // --- ANIMALS / WILDLIFE / NATURE (Clusters 50..56) ---
    LexEntry { stem: "anim", cluster: 50, axes: &[a(Axis::QuadrupedAnimal, 0.85), a(Axis::OrganicBiological, 0.80), a(Axis::DomainWildlife, 0.90)] },
    LexEntry { stem: "wildlif", cluster: 50, axes: &[a(Axis::DomainWildlife, 1.0), a(Axis::OrganicBiological, 0.75), a(Axis::FoliageNature, 0.55)] },
    LexEntry { stem: "dog", cluster: 50, axes: &[a(Axis::QuadrupedAnimal, 1.0), a(Axis::AnimalGrowlBark, 0.85), a(Axis::DomainWildlife, 0.55)] },
    LexEntry { stem: "wolf", cluster: 50, axes: &[a(Axis::QuadrupedAnimal, 1.0), a(Axis::AnimalGrowlBark, 0.85), a(Axis::NightDark, 0.40), a(Axis::DomainWildlife, 0.85)] },
    LexEntry { stem: "cat", cluster: 50, axes: &[a(Axis::QuadrupedAnimal, 1.0), a(Axis::OrganicBiological, 0.70)] },
    LexEntry { stem: "lion", cluster: 50, axes: &[a(Axis::QuadrupedAnimal, 1.0), a(Axis::AnimalGrowlBark, 0.90), a(Axis::DominantImposing, 0.75), a(Axis::DomainWildlife, 0.90)] },
    LexEntry { stem: "bear", cluster: 50, axes: &[a(Axis::QuadrupedAnimal, 1.0), a(Axis::AnimalGrowlBark, 0.85), a(Axis::DominantImposing, 0.75), a(Axis::DomainWildlife, 0.90)] },
    LexEntry { stem: "hors", cluster: 50, axes: &[a(Axis::QuadrupedAnimal, 1.0), a(Axis::DomainWildlife, 0.70)] },
    LexEntry { stem: "deer", cluster: 50, axes: &[a(Axis::QuadrupedAnimal, 1.0), a(Axis::FoliageNature, 0.55), a(Axis::DomainWildlife, 0.90)] },
    LexEntry { stem: "bark", cluster: 50, axes: &[a(Axis::AnimalGrowlBark, 1.0), a(Axis::LoudIntense, 0.60)] },
    LexEntry { stem: "growl", cluster: 50, axes: &[a(Axis::AnimalGrowlBark, 1.0), a(Axis::LowBass, 0.65), a(Axis::HarshAggressiveSound, 0.80), a(Axis::AngerThreat, 0.75)] },
    LexEntry { stem: "roar", cluster: 50, axes: &[a(Axis::AnimalGrowlBark, 1.0), a(Axis::LoudIntense, 0.95), a(Axis::LowBass, 0.70), a(Axis::DominantImposing, 0.80), a(Axis::AngerThreat, 0.70)] },
    LexEntry { stem: "natur", cluster: 51, axes: &[a(Axis::FoliageNature, 0.90), a(Axis::DomainWildlife, 0.90), a(Axis::OrganicBiological, 0.70)] },
    LexEntry { stem: "forest", cluster: 51, axes: &[a(Axis::FoliageNature, 1.0), a(Axis::ColorGreen, 0.80), a(Axis::ColorBrownEarth, 0.45), a(Axis::DomainWildlife, 0.80)] },
    LexEntry { stem: "tree", cluster: 51, axes: &[a(Axis::FoliageNature, 1.0), a(Axis::ColorGreen, 0.75), a(Axis::ColorBrownEarth, 0.50)] },
    LexEntry { stem: "jungl", cluster: 51, axes: &[a(Axis::FoliageNature, 1.0), a(Axis::ColorGreen, 0.85), a(Axis::DomainWildlife, 0.85)] },
    LexEntry { stem: "grass", cluster: 51, axes: &[a(Axis::FoliageNature, 0.90), a(Axis::ColorGreen, 0.85)] },
    LexEntry { stem: "leaf", cluster: 51, axes: &[a(Axis::FoliageNature, 0.90), a(Axis::ColorGreen, 0.75)] },
    LexEntry { stem: "flower", cluster: 51, axes: &[a(Axis::FoliageNature, 0.80), a(Axis::VividSaturated, 0.65), a(Axis::OrganicBiological, 0.70)] },
    LexEntry { stem: "mountain", cluster: 52, axes: &[a(Axis::SkyCelestial, 0.50), a(Axis::FoliageNature, 0.55), a(Axis::DominantImposing, 0.60)] },
    LexEntry { stem: "ocean", cluster: 53, axes: &[a(Axis::WaterOcean, 1.0), a(Axis::ColorBlue, 0.80), a(Axis::ColorCyan, 0.60), a(Axis::AmbientWindWater, 0.85)] },
    LexEntry { stem: "sea", cluster: 53, axes: &[a(Axis::WaterOcean, 1.0), a(Axis::ColorBlue, 0.80), a(Axis::AmbientWindWater, 0.80)] },
    LexEntry { stem: "water", cluster: 53, axes: &[a(Axis::WaterOcean, 1.0), a(Axis::ColorCyan, 0.55), a(Axis::AmbientWindWater, 0.85)] },
    LexEntry { stem: "beach", cluster: 53, axes: &[a(Axis::WaterOcean, 0.95), a(Axis::DayBright, 0.60), a(Axis::ColorBlue, 0.65), a(Axis::ColorYellow, 0.45), a(Axis::AmbientWindWater, 0.75)] },
    LexEntry { stem: "wave", cluster: 53, axes: &[a(Axis::WaterOcean, 0.95), a(Axis::AmbientWindWater, 0.85), a(Axis::MotionSlowSteady, 0.50)] },
    LexEntry { stem: "river", cluster: 53, axes: &[a(Axis::WaterOcean, 0.95), a(Axis::AmbientWindWater, 0.85), a(Axis::FoliageNature, 0.45)] },
    LexEntry { stem: "lake", cluster: 53, axes: &[a(Axis::WaterOcean, 0.95), a(Axis::LowArousalCalm, 0.55), a(Axis::ColorBlue, 0.65)] },
    LexEntry { stem: "rain", cluster: 54, axes: &[a(Axis::AmbientWindWater, 1.0), a(Axis::WaterOcean, 0.60), a(Axis::HazySoft, 0.55), a(Axis::SadMelancholic, 0.30)] },
    LexEntry { stem: "storm", cluster: 54, axes: &[a(Axis::AmbientWindWater, 0.85), a(Axis::LowBass, 0.75), a(Axis::NightDark, 0.55), a(Axis::HighArousal, 0.80), a(Axis::PercussiveImpact, 0.65)] },
    LexEntry { stem: "thunder", cluster: 54, axes: &[a(Axis::LowBass, 1.0), a(Axis::LoudIntense, 0.95), a(Axis::PercussiveImpact, 0.85)] },
    LexEntry { stem: "wind", cluster: 54, axes: &[a(Axis::AmbientWindWater, 1.0), a(Axis::MotionSlowSteady, 0.45)] },
    LexEntry { stem: "fire", cluster: 55, axes: &[a(Axis::FireFlame, 1.0), a(Axis::ColorOrange, 0.85), a(Axis::ColorRed, 0.80), a(Axis::ColorYellow, 0.65), a(Axis::HighArousal, 0.65)] },
    LexEntry { stem: "flame", cluster: 55, axes: &[a(Axis::FireFlame, 1.0), a(Axis::ColorOrange, 0.90), a(Axis::ColorRed, 0.75)] },
    LexEntry { stem: "burn", cluster: 55, axes: &[a(Axis::FireFlame, 0.95), a(Axis::ColorOrange, 0.75)] },
    LexEntry { stem: "explos", cluster: 55, axes: &[a(Axis::FireFlame, 0.90), a(Axis::PercussiveImpact, 1.0), a(Axis::LoudIntense, 1.0), a(Axis::LowBass, 0.90), a(Axis::EventNoveltySpike, 1.0), a(Axis::HighArousal, 0.95)] },
    LexEntry { stem: "explod", cluster: 55, axes: &[a(Axis::FireFlame, 0.90), a(Axis::PercussiveImpact, 1.0), a(Axis::LoudIntense, 1.0), a(Axis::LowBass, 0.90)] },
    LexEntry { stem: "boom", cluster: 55, axes: &[a(Axis::PercussiveImpact, 1.0), a(Axis::LowBass, 0.95), a(Axis::LoudIntense, 0.90)] },
    LexEntry { stem: "sky", cluster: 56, axes: &[a(Axis::SkyCelestial, 1.0), a(Axis::ColorBlue, 0.60)] },

    // --- AUDIO / MUSIC / SPEECH / SOUNDS (Clusters 60..66) ---
    LexEntry { stem: "loud", cluster: 60, axes: &[a(Axis::LoudIntense, 1.0), a(Axis::HighArousal, 0.80)] },
    LexEntry { stem: "nois", cluster: 60, axes: &[a(Axis::LoudIntense, 0.85), a(Axis::HarshAggressiveSound, 0.65)] },
    LexEntry { stem: "noisi", cluster: 60, axes: &[a(Axis::LoudIntense, 0.85), a(Axis::HarshAggressiveSound, 0.65)] },
    LexEntry { stem: "music", cluster: 61, axes: &[a(Axis::MusicMelodic, 1.0), a(Axis::DomainArtMedia, 0.90)] },
    LexEntry { stem: "song", cluster: 61, axes: &[a(Axis::MusicMelodic, 0.95), a(Axis::DomainArtMedia, 0.85)] },
    LexEntry { stem: "melodi", cluster: 61, axes: &[a(Axis::MusicMelodic, 1.0), a(Axis::CalmGentleSound, 0.45)] },
    LexEntry { stem: "piano", cluster: 61, axes: &[a(Axis::MusicMelodic, 1.0), a(Axis::CalmGentleSound, 0.55), a(Axis::DomainArtMedia, 0.80)] },
    LexEntry { stem: "guitar", cluster: 61, axes: &[a(Axis::MusicMelodic, 1.0), a(Axis::DomainArtMedia, 0.80)] },
    LexEntry { stem: "violin", cluster: 61, axes: &[a(Axis::MusicMelodic, 1.0), a(Axis::HighPitch, 0.55), a(Axis::DomainArtMedia, 0.80)] },
    LexEntry { stem: "jazz", cluster: 61, axes: &[a(Axis::MusicMelodic, 1.0), a(Axis::CalmGentleSound, 0.45), a(Axis::DomainArtMedia, 0.80)] },
    LexEntry { stem: "drum", cluster: 62, axes: &[a(Axis::PercussiveImpact, 0.95), a(Axis::MusicMelodic, 0.70), a(Axis::LowBass, 0.65)] },
    LexEntry { stem: "beat", cluster: 62, axes: &[a(Axis::PercussiveImpact, 0.80), a(Axis::MusicMelodic, 0.75)] },
    LexEntry { stem: "bass", cluster: 62, axes: &[a(Axis::LowBass, 1.0), a(Axis::MusicMelodic, 0.55)] },
    LexEntry { stem: "speech", cluster: 63, axes: &[a(Axis::HumanSpeech, 1.0), a(Axis::HumanPerson, 0.60)] },
    LexEntry { stem: "voic", cluster: 63, axes: &[a(Axis::HumanSpeech, 1.0), a(Axis::HumanPerson, 0.60)] },
    LexEntry { stem: "talk", cluster: 63, axes: &[a(Axis::HumanSpeech, 1.0), a(Axis::HumanPerson, 0.55)] },
    LexEntry { stem: "speak", cluster: 63, axes: &[a(Axis::HumanSpeech, 1.0), a(Axis::HumanPerson, 0.55)] },
    LexEntry { stem: "podcast", cluster: 63, axes: &[a(Axis::HumanSpeech, 1.0), a(Axis::DomainArtMedia, 0.50)] },
    LexEntry { stem: "interview", cluster: 63, axes: &[a(Axis::HumanSpeech, 0.95), a(Axis::HumanPerson, 0.65)] },
    LexEntry { stem: "siren", cluster: 64, axes: &[a(Axis::AlarmSiren, 1.0), a(Axis::UrgentWarning, 0.95), a(Axis::LoudIntense, 0.85), a(Axis::HighPitch, 0.70)] },
    LexEntry { stem: "alarm", cluster: 64, axes: &[a(Axis::AlarmSiren, 1.0), a(Axis::UrgentWarning, 0.95), a(Axis::LoudIntense, 0.80), a(Axis::HighPitch, 0.70)] },
    LexEntry { stem: "beep", cluster: 64, axes: &[a(Axis::AlarmSiren, 0.85), a(Axis::HighPitch, 0.75)] },
    LexEntry { stem: "crash", cluster: 65, axes: &[a(Axis::PercussiveImpact, 1.0), a(Axis::LoudIntense, 0.90), a(Axis::EventNoveltySpike, 0.90)] },
    LexEntry { stem: "bang", cluster: 65, axes: &[a(Axis::PercussiveImpact, 1.0), a(Axis::LoudIntense, 0.90)] },
    LexEntry { stem: "gunshot", cluster: 65, axes: &[a(Axis::PercussiveImpact, 1.0), a(Axis::LoudIntense, 0.95), a(Axis::AngerThreat, 0.65)] },
    LexEntry { stem: "engin", cluster: 66, axes: &[a(Axis::MechanicalHum, 1.0), a(Axis::VehicleMachine, 0.90), a(Axis::LowBass, 0.65)] },
    LexEntry { stem: "motor", cluster: 66, axes: &[a(Axis::MechanicalHum, 0.95), a(Axis::VehicleMachine, 0.90)] },
    LexEntry { stem: "hum", cluster: 66, axes: &[a(Axis::MechanicalHum, 0.90), a(Axis::LowBass, 0.55)] },

    // --- PEOPLE / CITY / VEHICLES / MOTION (Clusters 70..75) ---
    LexEntry { stem: "person", cluster: 70, axes: &[a(Axis::HumanPerson, 1.0), a(Axis::DomainPeopleLife, 0.75)] },
    LexEntry { stem: "peopl", cluster: 70, axes: &[a(Axis::HumanPerson, 1.0), a(Axis::DenseCrowd, 0.65), a(Axis::DomainPeopleLife, 0.80)] },
    LexEntry { stem: "human", cluster: 70, axes: &[a(Axis::HumanPerson, 1.0), a(Axis::DomainPeopleLife, 0.75)] },
    LexEntry { stem: "face", cluster: 70, axes: &[a(Axis::HumanPerson, 0.95), a(Axis::CloseupPortrait, 0.90)] },
    LexEntry { stem: "portrait", cluster: 70, axes: &[a(Axis::CloseupPortrait, 1.0), a(Axis::HumanPerson, 0.90)] },
    LexEntry { stem: "crowd", cluster: 70, axes: &[a(Axis::DenseCrowd, 1.0), a(Axis::HumanPerson, 0.85), a(Axis::LoudIntense, 0.45)] },
    LexEntry { stem: "citi", cluster: 71, axes: &[a(Axis::ArchitectureGeometric, 1.0), a(Axis::DenseCrowd, 0.45)] },
    LexEntry { stem: "build", cluster: 71, axes: &[a(Axis::ArchitectureGeometric, 1.0), a(Axis::DominantImposing, 0.45)] },
    LexEntry { stem: "architectur", cluster: 71, axes: &[a(Axis::ArchitectureGeometric, 1.0), a(Axis::DomainArtMedia, 0.45)] },
    LexEntry { stem: "street", cluster: 71, axes: &[a(Axis::ArchitectureGeometric, 0.85), a(Axis::VehicleMachine, 0.45)] },
    LexEntry { stem: "hous", cluster: 71, axes: &[a(Axis::ArchitectureGeometric, 0.90), a(Axis::DomainPeopleLife, 0.55)] },
    LexEntry { stem: "car", cluster: 72, axes: &[a(Axis::VehicleMachine, 1.0), a(Axis::MechanicalHum, 0.70)] },
    LexEntry { stem: "vehicl", cluster: 72, axes: &[a(Axis::VehicleMachine, 1.0), a(Axis::MechanicalHum, 0.65)] },
    LexEntry { stem: "truck", cluster: 72, axes: &[a(Axis::VehicleMachine, 1.0), a(Axis::LowBass, 0.55)] },
    LexEntry { stem: "train", cluster: 72, axes: &[a(Axis::VehicleMachine, 0.95), a(Axis::MechanicalHum, 0.75)] },
    LexEntry { stem: "plane", cluster: 72, axes: &[a(Axis::VehicleMachine, 0.95), a(Axis::SkyCelestial, 0.70)] },
    LexEntry { stem: "fast", cluster: 73, axes: &[a(Axis::MotionFastErratic, 0.95), a(Axis::HighArousal, 0.70), a(Axis::RapidAgitatedRhythm, 0.75)] },
    LexEntry { stem: "quick", cluster: 73, axes: &[a(Axis::MotionFastErratic, 0.85), a(Axis::RapidAgitatedRhythm, 0.75)] },
    LexEntry { stem: "rapid", cluster: 73, axes: &[a(Axis::RapidAgitatedRhythm, 0.95), a(Axis::MotionFastErratic, 0.90)] },
    LexEntry { stem: "run", cluster: 73, axes: &[a(Axis::MotionFastErratic, 0.85), a(Axis::HighArousal, 0.65)] },
    LexEntry { stem: "chase", cluster: 73, axes: &[a(Axis::MotionFastErratic, 0.95), a(Axis::HighArousal, 0.90), a(Axis::UrgentWarning, 0.55)] },
    LexEntry { stem: "slow", cluster: 74, axes: &[a(Axis::MotionSlowSteady, 0.95), a(Axis::LowArousalCalm, 0.60)] },
    LexEntry { stem: "still", cluster: 74, axes: &[a(Axis::MotionStatic, 1.0), a(Axis::LowArousalCalm, 0.65)] },

    // --- TECH / CODE / BUSINESS / SCIENCE / DOCUMENTS (Clusters 80..85) ---
    LexEntry { stem: "code", cluster: 80, axes: &[a(Axis::DomainTechCode, 1.0), a(Axis::DocumentTextUi, 0.85)] },
    LexEntry { stem: "rust", cluster: 80, axes: &[a(Axis::DomainTechCode, 1.0)] },
    LexEntry { stem: "python", cluster: 80, axes: &[a(Axis::DomainTechCode, 1.0)] },
    LexEntry { stem: "algorithm", cluster: 80, axes: &[a(Axis::DomainTechCode, 0.95), a(Axis::DomainScienceMath, 0.85)] },
    LexEntry { stem: "function", cluster: 80, axes: &[a(Axis::DomainTechCode, 0.95)] },
    LexEntry { stem: "sort", cluster: 80, axes: &[a(Axis::DomainTechCode, 0.85), a(Axis::DomainScienceMath, 0.55)] },
    LexEntry { stem: "recurs", cluster: 80, axes: &[a(Axis::DomainTechCode, 0.95), a(Axis::DomainScienceMath, 0.65)] },
    LexEntry { stem: "databas", cluster: 80, axes: &[a(Axis::DomainTechCode, 0.95), a(Axis::DomainBusiness, 0.45)] },
    LexEntry { stem: "server", cluster: 80, axes: &[a(Axis::DomainTechCode, 0.95)] },
    LexEntry { stem: "neural", cluster: 80, axes: &[a(Axis::DomainTechCode, 0.85), a(Axis::DomainScienceMath, 0.95)] },
    LexEntry { stem: "embed", cluster: 80, axes: &[a(Axis::DomainTechCode, 0.85), a(Axis::DomainScienceMath, 0.85)] },
    LexEntry { stem: "screen", cluster: 80, axes: &[a(Axis::DocumentTextUi, 0.95), a(Axis::DomainTechCode, 0.70)] },
    LexEntry { stem: "chart", cluster: 81, axes: &[a(Axis::DocumentTextUi, 0.90), a(Axis::DomainBusiness, 0.80), a(Axis::DomainScienceMath, 0.55)] },
    LexEntry { stem: "revenu", cluster: 81, axes: &[a(Axis::DomainBusiness, 1.0), a(Axis::DocumentTextUi, 0.50)] },
    LexEntry { stem: "profit", cluster: 81, axes: &[a(Axis::DomainBusiness, 1.0)] },
    LexEntry { stem: "budget", cluster: 81, axes: &[a(Axis::DomainBusiness, 1.0)] },
    LexEntry { stem: "quarter", cluster: 81, axes: &[a(Axis::DomainBusiness, 0.85)] },
    LexEntry { stem: "growth", cluster: 81, axes: &[a(Axis::DomainBusiness, 0.80), a(Axis::JoyPositive, 0.30)] },
    LexEntry { stem: "invoic", cluster: 81, axes: &[a(Axis::DomainBusiness, 0.95), a(Axis::DocumentTextUi, 0.75)] },
    LexEntry { stem: "contract", cluster: 81, axes: &[a(Axis::DomainBusiness, 0.90), a(Axis::DocumentTextUi, 0.75)] },
    LexEntry { stem: "slide", cluster: 81, axes: &[a(Axis::DocumentTextUi, 0.90), a(Axis::DomainBusiness, 0.70)] },
    LexEntry { stem: "document", cluster: 81, axes: &[a(Axis::DocumentTextUi, 1.0)] },
    LexEntry { stem: "math", cluster: 82, axes: &[a(Axis::DomainScienceMath, 1.0)] },
    LexEntry { stem: "equat", cluster: 82, axes: &[a(Axis::DomainScienceMath, 1.0)] },
    LexEntry { stem: "matrix", cluster: 82, axes: &[a(Axis::DomainScienceMath, 1.0), a(Axis::DomainTechCode, 0.55)] },
    LexEntry { stem: "physic", cluster: 82, axes: &[a(Axis::DomainScienceMath, 1.0)] },
    LexEntry { stem: "quantum", cluster: 82, axes: &[a(Axis::DomainScienceMath, 1.0)] },
    LexEntry { stem: "biolog", cluster: 82, axes: &[a(Axis::DomainScienceMath, 0.90), a(Axis::OrganicBiological, 0.75)] },
];

/// Common English stopwords filtered during facet decomposition (kept for phrase context).
static STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for",
    "from", "had", "has", "have", "he", "her", "his", "i", "in", "into", "is",
    "it", "its", "of", "on", "or", "she", "some", "that", "the", "their",
    "them", "there", "they", "this", "to", "was", "we", "were", "where",
    "which", "who", "with", "would", "you", "your", "about", "like", "just",
    "maybe", "possibly", "looking", "look", "looks", "moment", "section",
    "part", "file", "files", "something", "someone", "sound", "sounds",
];

static NEGATORS: &[&str] = &["not", "no", "never", "without", "non", "isnt", "arent", "dont"];
static INTENSIFIERS: &[&str] = &["very", "too", "extremely", "super", "really", "ultra", "so", "highly", "excessively"];

/// Returns `true` if `word` is a low-information stopword.
pub fn is_stopword(word: &str) -> bool {
    STOPWORDS.binary_search(&word).is_ok() || STOPWORDS.contains(&word)
}

/// Returns `true` if `word` negates the following concept.
pub fn is_negator(word: &str) -> bool {
    NEGATORS.contains(&word)
}

/// Returns `true` if `word` intensifies the following concept.
pub fn is_intensifier(word: &str) -> bool {
    INTENSIFIERS.contains(&word)
}

/// Tokenizes text into normalized lowercase words, splitting `camelCase`,
/// `snake_case`, and punctuation while preserving technical identifiers.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut prev_lower = false;

    for ch in text.chars() {
        if ch.is_alphanumeric() {
            // Split camelCase boundaries while keeping acronyms intact
            if ch.is_uppercase() && prev_lower && cur.len() >= 2 {
                tokens.push(cur.to_ascii_lowercase());
                cur.clear();
            }
            cur.push(ch);
            prev_lower = ch.is_lowercase();
        } else {
            if !cur.is_empty() {
                tokens.push(cur.to_ascii_lowercase());
                cur.clear();
            }
            prev_lower = false;
        }
    }
    if !cur.is_empty() {
        tokens.push(cur.to_ascii_lowercase());
    }
    tokens
}

/// Lightweight, fast Porter-inspired English morphological stemmer.
///
/// Maps inflections (`birds -> bird`, `chirping -> chirp`, `angrily -> angri`,
/// `furious -> furiou`, `screaming -> scream`, `nocturnal -> nocturn`) into
/// stable roots matching [`LEXICON`].
pub fn stem(word: &str) -> String {
    if word.len() <= 3 {
        return word.to_string();
    }
    let mut w = word.to_string();

    // Irregular / high-frequency stems
    match w.as_str() {
        "angry" | "angrily" | "angrier" | "angriest" => return "angri".to_string(),
        "happy" | "happily" | "happier" => return "happi".to_string(),
        "scary" | "scarier" => return "scari".to_string(),
        "creepy" => return "creepi".to_string(),
        "eerie" => return "eeri".to_string(),
        "spooky" => return "spooki".to_string(),
        "sunny" => return "sunni".to_string(),
        "noisy" => return "noisi".to_string(),
        "noisyly" | "noisily" => return "noisi".to_string(),
        "cities" | "city" => return "citi".to_string(),
        "melodies" | "melody" => return "melodi".to_string(),
        "furious" | "furiously" => return "furiou".to_string(),
        "fury" => return "furi".to_string(),
        "vicious" | "viciously" => return "viciou".to_string(),
        "ferocious" | "ferociously" => return "feroci".to_string(),
        "enraged" | "enraging" | "enrage" => return "enrag".to_string(),
        "fierce" | "fiercely" => return "fierc".to_string(),
        "leaves" => return "leaf".to_string(),
        "wolves" => return "wolf".to_string(),
        "geese" => return "goose".to_string(),
        "flying" | "flew" | "flies" => return "fly".to_string(),
        "crying" | "cried" | "cries" => return "cry".to_string(),
        "running" | "ran" => return "run".to_string(),
        _ => {}
    }

    // Standard suffix stripping with minimum root length guard
    const SUFFIXES: &[&str] = &[
        "ations", "ation", "ingly", "ously", "ness", "ment", "able", "ible",
        "ical", "ious", "eous", "tive", "sive", "less", "full", "ally",
        "ings", "ing", "ied", "ies", "ily", "est", "ers", "ful", "ous",
        "ive", "ize", "ise", "al", "ed", "er", "es", "ly", "s",
    ];

    for &suf in SUFFIXES {
        if w.len() > suf.len() + 2 && w.ends_with(suf) {
            w.truncate(w.len() - suf.len());
            // Collapse doubled trailing consonant after stripping -ing/-ed (e.g., flapping -> flap)
            let bytes = w.as_bytes();
            if bytes.len() >= 4
                && bytes[bytes.len() - 1] == bytes[bytes.len() - 2]
                && !matches!(bytes[bytes.len() - 1], b'l' | b's' | b'z' | b'e')
            {
                w.pop();
            }
            break;
        }
    }

    // Trailing 'e' normalization to match lexicon stems when > 4 chars
    if w.len() > 4 && w.ends_with('e') {
        let trimmed = &w[..w.len() - 1];
        if lookup_lexicon_exact(trimmed).is_some() {
            return trimmed.to_string();
        }
    }
    w
}

/// Exact lookup in [`LEXICON`].
fn lookup_lexicon_exact(s: &str) -> Option<&'static LexEntry> {
    LEXICON.iter().find(|e| e.stem == s)
}

/// Looks up a token (raw or stemmed) in [`LEXICON`], returning its semantic
/// cluster ID and weighted perceptual axis activations.
pub fn lookup_concept(raw_token: &str) -> Option<(u16, &'static [(usize, f32)])> {
    if let Some(e) = lookup_lexicon_exact(raw_token) {
        return Some((e.cluster, e.axes));
    }
    let st = stem(raw_token);
    if let Some(e) = lookup_lexicon_exact(&st) {
        return Some((e.cluster, e.axes));
    }
    // Prefix fallback for longer derived forms (e.g., "nocturnally" -> "nocturn")
    if st.len() >= 5 {
        for e in LEXICON {
            if e.stem.len() >= 4 && st.starts_with(e.stem) && (st.len() - e.stem.len()) <= 3 {
                return Some((e.cluster, e.axes));
            }
        }
    }
    None
}

/// Projects any text string onto the 64-D perceptual basis using compositional
/// negation and intensifier algebra.
///
/// Also returns the list of matched semantic cluster IDs so downstream text
/// embeddings get rich synonym overlap.
pub fn text_to_perceptual(text: &str) -> ([f32; PERCEPTUAL_DIM], Vec<u16>) {
    let tokens = tokenize(text);
    let mut vec = [0.0f32; PERCEPTUAL_DIM];
    let mut clusters = Vec::new();
    let mut negate_window = 0u8;
    let mut intensity = 1.0f32;

    for tok in &tokens {
        if is_negator(tok) {
            negate_window = 2;
            continue;
        }
        if is_intensifier(tok) {
            intensity = 1.35;
            continue;
        }

        if let Some((cluster, axes)) = lookup_concept(tok) {
            let sign = if negate_window > 0 { -0.65 } else { 1.0 };
            let mult = sign * intensity;
            for &(ax, w) in axes {
                vec[ax] += w * mult;
            }
            // Semantic inversion for negated anger -> mild calm
            if negate_window > 0 && cluster == 30 {
                vec[Axis::LowArousalCalm as usize] += 0.45;
            }
            if negate_window == 0 {
                clusters.push(cluster);
            }
            intensity = 1.0;
        }
        negate_window = negate_window.saturating_sub(1);
    }

    // Soft saturation via tanh(0.85 * x) so repeated mentions strengthen signal
    // without drowning out other facets in a multi-concept passage.
    for v in &mut vec {
        *v = (0.85 * *v).tanh();
    }
    (vec, clusters)
}

/// A single decomposed semantic facet extracted from a user search query
/// (e.g., `"bird"`, `"night"`, `"angry"`).
#[derive(Clone, Debug)]
pub struct QueryFacet {
    /// Original normalized token.
    pub term: String,
    /// Stemmed token for lexical matching.
    pub stem: String,
    /// Optional synonym cluster ID if recognized by the ontology.
    pub cluster: Option<u16>,
    /// Grounded perceptual profile for this individual facet (`L2`-normalized).
    pub perceptual: [f32; PERCEPTUAL_DIM],
    /// Whether this facet carries perceptual (non-text) physical grounding.
    pub has_perceptual: bool,
    /// Whether the facet was negated (`"not angry"`).
    pub negated: bool,
    /// Weight multiplier (boosted by intensifiers like `"very"`, `"too"`).
    pub weight: f32,
}

/// Decomposes a natural-language search query into distinct semantic facets
/// for compositional Soft-AND cross-modal scoring.
pub fn decompose_query_facets(query: &str) -> Vec<QueryFacet> {
    let tokens = tokenize(query);
    let mut facets = Vec::new();
    let mut negated = false;
    let mut weight = 1.0f32;

    for tok in tokens {
        if is_negator(&tok) {
            negated = true;
            continue;
        }
        if is_intensifier(&tok) {
            weight = 1.35;
            continue;
        }
        if is_stopword(&tok) || tok.len() <= 1 {
            continue;
        }
        let st = stem(&tok);
        let mut perceptual = [0.0f32; PERCEPTUAL_DIM];
        let mut cluster = None;
        let mut has_perceptual = false;
        if let Some((cl, axes)) = lookup_concept(&tok) {
            cluster = Some(cl);
            has_perceptual = true;
            let sign = if negated { -0.7 } else { 1.0 };
            for &(ax, w) in axes {
                perceptual[ax] = w * sign;
            }
            crate::ml::tensor::l2_normalize_in_place(&mut perceptual);
        }

        // Merge duplicate clusters within the same query (e.g. "loud angry screeching")
        if let Some(cl) = cluster {
            if let Some(existing) = facets
                .iter_mut()
                .find(|f: &&mut QueryFacet| f.cluster == Some(cl) && f.negated == negated)
            {
                for (dst, &src) in existing.perceptual.iter_mut().zip(perceptual.iter()) {
                    *dst += src;
                }
                crate::ml::tensor::l2_normalize_in_place(&mut existing.perceptual);
                existing.weight = (existing.weight + 0.35).min(1.6);
                negated = false;
                weight = 1.0;
                continue;
            }
        }

        facets.push(QueryFacet {
            term: tok,
            stem: st,
            cluster,
            perceptual,
            has_perceptual,
            negated,
            weight,
        });
        negated = false;
        weight = 1.0;
    }

    // If all query words were stopwords, keep raw tokens so search still works.
    if facets.is_empty() {
        for tok in tokenize(query) {
            if !tok.is_empty() {
                facets.push(QueryFacet {
                    stem: stem(&tok),
                    term: tok,
                    cluster: None,
                    perceptual: [0.0; PERCEPTUAL_DIM],
                    has_perceptual: false,
                    negated: false,
                    weight: 1.0,
                });
            }
        }
    }

    facets
}

/// Returns top human-readable perceptual axis labels shared between two 64-D
/// perceptual vectors, for transparent UI match explanations.
pub fn explain_perceptual_match(
    query_p: &[f32; PERCEPTUAL_DIM],
    doc_p: &[f32; PERCEPTUAL_DIM],
    max_tags: usize,
) -> Vec<String> {
    let mut contribs: Vec<(usize, f32)> = (0..PERCEPTUAL_DIM)
        .map(|i| (i, query_p[i] * doc_p[i]))
        .filter(|&(_, score)| score > 0.03)
        .collect();
    contribs.sort_by(|a, b| b.1.total_cmp(&a.1));
    contribs
        .into_iter()
        .take(max_tags)
        .map(|(idx, _)| Axis::label(idx).to_string())
        .collect()
}
