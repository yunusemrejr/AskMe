//! `AudioScatNet-1D`: Custom Pure-Rust Spectro-Temporal Modulation,
//! Bioacoustic Bird-Chirp Ridge Detector, YIN Pitch Contour Tracker, and
//! Psychoacoustic Affect Neural Encoder.
//!
//! ## How Audio-to-Text Cross-Modal Search Works
//!
//! Every 16 kHz mono audio window (typically 2.0 s, 1.0 s hop) runs through:
//! 1. **STFT** (`512`-sample Hann window = 32 ms, `256`-sample hop = 16 ms).
//! 2. **40-Band Log-Mel Spectrogram + 13 MFCCs + Δ + ΔΔ**.
//! 3. **2D Spectro-Temporal Chirp Ridge Kernels** (diagonal rising/falling
//!    and narrowband tonal contrast filters across `1.6–7.8 kHz`): directly
//!    detects avian chirps, tweets, squawks, and screeches independent of species!
//! 4. **YIN Fundamental Pitch `f0(t)` & FM Sweep Rate `|df0/dt|`**: cleanly
//!    separates bird vocalizations (`1.4–7.5 kHz`, rapid FM sweeps) from
//!    human speech (`85–320 Hz`, `3–7 Hz` syllable modulation) and bass rumble
//!    (`< 250 Hz`).
//! 5. **Psychoacoustic Anger & Intensity Metrics**:
//!    - RMS loudness (`dBFS`) & peak crest
//!    - **Zwicker Roughness** (`20–75 Hz` envelope amplitude modulation energy —
//!      the acoustic signature of harsh, grating, angry screeching/shouting/growling!)
//!    - Spectral sharpness (`> 2.5 kHz` weighted energy)
//!    - Half-wave rectified spectral flux & rapid agitated onset rate
//! 6. **Residual Neural Projection (`AudioMlp`)** + `CrossModalAligner` into `S^255`.

use crate::ml::concepts::{explain_perceptual_match, Axis};
use crate::ml::fft::{dct_ii, hann_window, real_fft_magnitudes, yin_pitch, MelFilterbank};
use crate::ml::projection::{assemble_embedding, CrossModalAligner};
use crate::ml::tensor::{
    l2_normalize_in_place, ResidualMlp, EMBED_DIM, PERCEPTUAL_DIM, STRUCTURAL_DIM,
};

/// Canonical internal audio sample rate (Hz).
pub const AUDIO_SR: u32 = 16_000;

/// Metadata extracted for an analyzed audio window.
#[derive(Clone, Debug)]
pub struct AudioSummary {
    /// Mean RMS amplitude (`0.0..=1.0`).
    pub rms: f32,
    /// Top active acoustic concept labels (e.g. `["bird chirp", "loud", "harsh/aggressive"]`).
    pub tags: Vec<String>,
}

/// Custom 1D Spectro-Temporal + Bioacoustic Neural Audio Encoder.
#[derive(Clone, Debug)]
pub struct AudioNet {
    window: Vec<f32>,
    mel: MelFilterbank,
    /// Residual MLP mapping 64-D acoustic/MFCC/modulation tensor to `STRUCTURAL_DIM`.
    pub struct_mlp: ResidualMlp,
}

impl AudioNet {
    /// Initializes `AudioScatNet-1D` for 16 kHz mono audio windows.
    pub fn new() -> Self {
        let fft_size = 512usize;
        Self {
            window: hann_window(fft_size),
            mel: MelFilterbank::new(40, fft_size, AUDIO_SR as f32, 60.0, 7800.0),
            struct_mlp: ResidualMlp::new(64, 112, STRUCTURAL_DIM, 0x4155_4449_4F31_0001),
        }
    }

    /// Encodes a mono 16 kHz PCM slice into `(embedding_256d, perceptual_64d, summary)`.
    pub fn encode_window(
        &self,
        samples: &[f32],
        aligner: &CrossModalAligner,
    ) -> ([f32; EMBED_DIM], [f32; PERCEPTUAL_DIM], AudioSummary) {
        let fft_size = 512usize;
        let hop = 256usize;
        let sr = AUDIO_SR as f32;

        if samples.len() < fft_size {
            let p = [0.0f32; PERCEPTUAL_DIM];
            let s = [0.0f32; STRUCTURAL_DIM];
            let c = [0.0f32; crate::ml::tensor::CROSS_DIM];
            return (
                assemble_embedding(&p, &s, &c),
                p,
                AudioSummary {
                    rms: 0.0,
                    tags: vec!["quiet".to_string()],
                },
            );
        }

        // Global amplitude & ZCR statistics
        let mut sum_sq = 0.0f32;
        let mut peak = 0.0f32;
        let mut zcr_cnt = 0usize;
        for i in 0..samples.len() {
            let x = samples[i];
            sum_sq += x * x;
            peak = peak.max(x.abs());
            if i > 0 && ((samples[i - 1] >= 0.0) != (x >= 0.0)) {
                zcr_cnt += 1;
            }
        }
        let rms = (sum_sq / (samples.len() as f32)).sqrt();
        let zcr = (zcr_cnt as f32) / (samples.len() as f32);
        let rms_db = 20.0 * (rms.max(1e-6)).log10(); // -120..0 dBFS
        let loudness = ((rms_db + 48.0) / 38.0).clamp(0.0, 1.0);

        // STFT loop
        let num_frames = ((samples.len() - fft_size) / hop + 1).min(240);
        let num_bins = fft_size / 2 + 1;
        let bin_hz = sr / (fft_size as f32); // 31.25 Hz per bin

        let mut mel_frames: Vec<Vec<f32>> = Vec::with_capacity(num_frames);
        let mut mfcc_frames: Vec<Vec<f32>> = Vec::with_capacity(num_frames);
        let mut frame_rms = Vec::with_capacity(num_frames);
        let mut flux_vals = Vec::with_capacity(num_frames);
        let mut prev_mag = vec![0.0f32; num_bins];

        let mut centroid_sum = 0.0f32;
        let mut flatness_sum = 0.0f32;
        let mut bass_ratio_sum = 0.0f32;
        let mut mid_speech_ratio_sum = 0.0f32;
        let mut high_bird_ratio_sum = 0.0f32;
        let mut high_tonal_peak_sum = 0.0f32;
        let mut active_frames = 0.0f32;
        let mut sharp_energy_sum = 0.0f32;
        let mut chroma = [0.0f32; 12];

        // Pitch contour (YIN sampled every 3rd frame for blazing edge speed!)
        let mut f0_vals = Vec::new();
        let mut high_f0_hits = 0.0f32;
        let mut speech_f0_hits = 0.0f32;
        let mut tonal_hits = 0.0f32;
        let mut pitch_checked = 0.0f32;

        let mut windowed = vec![0.0f32; fft_size];

        for f in 0..num_frames {
            let start = f * hop;
            let frame_slice = &samples[start..start + fft_size];
            let mut f_sq = 0.0f32;
            for i in 0..fft_size {
                let s = frame_slice[i];
                f_sq += s * s;
                windowed[i] = s * self.window[i];
            }
            let f_rms = (f_sq / (fft_size as f32)).sqrt();
            frame_rms.push(f_rms);

            let mag = real_fft_magnitudes(&windowed);
            let power: Vec<f32> = mag.iter().map(|&m| m * m).collect();

            // Log-Mel & MFCC
            let log_mel = self.mel.apply_log(&power);
            let mfcc = dct_ii(&log_mel, 13);
            mel_frames.push(log_mel);
            mfcc_frames.push(mfcc);

            // Half-wave rectified spectral flux (onset strength)
            let mut flux = 0.0f32;
            for k in 1..num_bins {
                let diff = mag[k] - prev_mag[k];
                if diff > 0.0 {
                    flux += diff;
                }
            }
            flux_vals.push(flux);
            prev_mag = mag.clone();

            if f_rms > 0.008 {
                active_frames += 1.0;

                // Spectral centroid, band ratios, sharpness, Wiener flatness
                let mut total_m = 1e-8f32;
                let mut total_p = 1e-10f32;
                let mut weighted_hz = 0.0f32;
                let mut log_p_sum = 0.0f32;
                let mut bass_p = 0.0f32;
                let mut speech_p = 0.0f32;
                let mut bird_p = 0.0f32;
                let mut bird_max_m = 0.0f32;
                let mut bird_sum_m = 1e-6f32;
                let mut bird_cnt = 0.0f32;
                let mut sharp_p = 0.0f32;

                for k in 1..num_bins {
                    let hz = (k as f32) * bin_hz;
                    let m = mag[k];
                    let pw = power[k];
                    total_m += m;
                    total_p += pw;
                    weighted_hz += hz * m;
                    log_p_sum += (pw + 1e-12).ln();

                    if hz < 280.0 {
                        bass_p += pw;
                    }
                    if (280.0..=3200.0).contains(&hz) {
                        speech_p += pw;
                    }
                    if (1650.0..=7800.0).contains(&hz) {
                        bird_p += pw;
                        bird_sum_m += m;
                        bird_cnt += 1.0;
                        if m > bird_max_m {
                            bird_max_m = m;
                        }
                    }
                    if hz >= 2400.0 {
                        sharp_p += pw * (hz / 2400.0).min(2.5);
                    }

                    // 12-bin Musical Chroma projection (110 Hz – 4000 Hz)
                    if (110.0..=4000.0).contains(&hz) {
                        let midi = 69.0 + 12.0 * (hz / 440.0).log2();
                        let pc = (midi.round() as i32).rem_euclid(12) as usize;
                        chroma[pc] += m;
                    }
                }

                centroid_sum += weighted_hz / total_m;
                let geom_mean = (log_p_sum / ((num_bins - 1) as f32)).exp();
                let arith_mean = total_p / ((num_bins - 1) as f32);
                flatness_sum += (geom_mean / arith_mean.max(1e-12)).clamp(0.0, 1.0);
                bass_ratio_sum += bass_p / total_p;
                mid_speech_ratio_sum += speech_p / total_p;
                high_bird_ratio_sum += bird_p / total_p;
                sharp_energy_sum += (sharp_p / total_p).clamp(0.0, 2.0);
                // Peak-to-mean crest in the 1.65–7.8 kHz bird vocal band:
                // Narrowband chirps/squawks have huge peak-to-mean tonal contrast vs white noise!
                let bird_mean_m = bird_sum_m / bird_cnt.max(1.0);
                high_tonal_peak_sum += ((bird_max_m / bird_mean_m.max(1e-6)) - 2.0).clamp(0.0, 14.0) / 14.0;

                // YIN pitch estimate every 3rd active frame
                if f % 3 == 0 {
                    pitch_checked += 1.0;
                    let (f0, aper) = yin_pitch(frame_slice, sr, 75.0, 6200.0);
                    if f0 > 70.0 && aper < 0.35 {
                        tonal_hits += 1.0;
                        f0_vals.push(f0);
                        if f0 >= 1250.0 {
                            high_f0_hits += 1.0;
                        } else if (85.0..=360.0).contains(&f0) {
                            speech_f0_hits += 1.0;
                        }
                    }
                }
            }
        }

        let af = active_frames.max(1.0);
        let mean_centroid = centroid_sum / af;
        let mean_flatness = flatness_sum / af;
        let bass_ratio = bass_ratio_sum / af;
        let speech_ratio = mid_speech_ratio_sum / af;
        let bird_band_ratio = high_bird_ratio_sum / af;
        let high_tonal_crest = high_tonal_peak_sum / af;
        let sharpness = (sharp_energy_sum / af).clamp(0.0, 1.0);

        let pc = pitch_checked.max(1.0);
        let high_f0_frac = high_f0_hits / pc;
        let speech_f0_frac = speech_f0_hits / pc;
        let tonal_frac = tonal_hits / pc;

        // FM Pitch Sweep Rate |df0/dt| (rapid frequency glides = classic bird chirp / alarm!)
        let mut fm_sweep_sum = 0.0f32;
        let mut fm_pairs = 0.0f32;
        for w in f0_vals.windows(2) {
            if w[0] > 700.0 && w[1] > 700.0 {
                let rel_jump = ((w[1] - w[0]).abs() / w[0].max(100.0)).clamp(0.0, 1.5);
                fm_sweep_sum += rel_jump;
                fm_pairs += 1.0;
            }
        }
        let fm_sweep_rate = if fm_pairs > 0.0 {
            (fm_sweep_sum / fm_pairs * 2.4).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // 2D Spectro-Temporal Chirp Ridge Convolution over log-Mel upper bands (bands 18..39 ≈ 1.5–7.8 kHz)
        let chirp_ridge_score = detect_spectro_temporal_chirps(&mel_frames);

        // Onset Detection & Burst Repetition Rate
        let mean_flux = flux_vals.iter().sum::<f32>() / (flux_vals.len().max(1) as f32);
        let mut onsets = Vec::new();
        for i in 1..flux_vals.len().saturating_sub(1) {
            if flux_vals[i] > mean_flux * 1.65
                && flux_vals[i] > 0.45
                && flux_vals[i] >= flux_vals[i - 1]
                && flux_vals[i] >= flux_vals[i + 1]
            {
                onsets.push(i);
            }
        }
        let dur_sec = (samples.len() as f32 / sr).max(0.25);
        let onset_rate = (onsets.len() as f32) / dur_sec; // onsets per second
        let rapid_agitated = ((onset_rate - 2.0) / 8.0).clamp(0.0, 1.0);

        // Envelope Amplitude Modulation Spectrum (FFT of frame_rms):
        // - 3–8 Hz: syllable modulation (speech / rhythmic chirps)
        // - 18–31 Hz (Nyquist of 62.5 Hz frame rate) + raw sample high-rate AM: Zwicker Roughness!
        let (speech_mod, roughness_mod) = envelope_modulation(&frame_rms, samples, sr);

        // Musical Chroma Peakiness (strong distinct musical notes vs noise/chirp sweeps)
        let c_sum = chroma.iter().sum::<f32>().max(1e-6);
        let mut c_norm = [0.0f32; 12];
        let mut c_max = 0.0f32;
        for i in 0..12 {
            c_norm[i] = chroma[i] / c_sum;
            c_max = c_max.max(c_norm[i]);
        }
        let chroma_peaked = ((c_max - 0.12) * 3.5).clamp(0.0, 1.0);

        // Silence / Nocturnal Quiet Ratio (sparse active bursts separated by quiet gaps!)
        let active_frac = active_frames / (num_frames.max(1) as f32);
        let quiet_score = (1.0 - loudness * 1.45).clamp(0.0, 1.0);
        let sparse_bursts = if active_frac > 0.08 && active_frac < 0.78 {
            1.0 - (active_frac - 0.42).abs() * 2.0
        } else {
            0.0
        }
        .clamp(0.0, 1.0);

        // --- Populate Grounded 64-D Physical-Perceptual Vector ---
        let mut p = [0.0f32; PERCEPTUAL_DIM];

        let high_pitch_score = ((mean_centroid - 1400.0) / 2800.0).clamp(0.0, 1.0);

        // Bioacoustic Bird Chirp / Call Score:
        // High-frequency band energy + narrowband tonal crest + 2D spectro-temporal chirp ridge
        // + high-pitch YIN f0 + FM sweep / burst modulation (NOT broadband noise, NOT low bass!)
        let bird_chirp = ((bird_band_ratio * 0.34
            + high_tonal_crest * 0.30
            + chirp_ridge_score * 0.36
            + high_f0_frac * 0.30
            + fm_sweep_rate * 0.22
            + sparse_bursts * 0.12)
            * (1.0 - mean_flatness * 0.70)
            * (1.0 - bass_ratio * 0.85))
            .clamp(0.0, 1.0);

        // Harsh / Rough / Aggressive Psychoacoustic Score:
        // Loudness + Zwicker roughness + spectral sharpness + rapid onset bursts + high flux!
        let flux_intensity = (mean_flux / 4.5).clamp(0.0, 1.0);
        let harsh_aggressive = (loudness * 0.34
            + roughness_mod * 0.32
            + sharpness * 0.22
            + rapid_agitated * 0.24
            + flux_intensity * 0.20)
            .clamp(0.0, 1.0);

        // Speech vs Music vs Impact vs Ambient vs Alarm vs Growl
        let speech_score = (speech_ratio * 0.35
            + speech_f0_frac * 0.35
            + speech_mod * 0.35
            + (1.0 - bird_band_ratio) * 0.15)
            .clamp(0.0, 1.0)
            * (1.0 - bird_chirp * 0.65);

        let music_score = (chroma_peaked * 0.48
            + tonal_frac * 0.35
            + (1.0 - mean_flatness) * 0.25
            + (1.0 - roughness_mod * 0.6) * 0.15)
            .clamp(0.0, 1.0)
            * (1.0 - bird_chirp * 0.55);

        let crest_factor = peak / rms.max(1e-5);
        let impact_score = (((crest_factor - 4.0) / 8.0).clamp(0.0, 1.0) * 0.45
            + flux_intensity * 0.40
            + loudness * 0.30)
            .clamp(0.0, 1.0);

        let ambient_noise = (mean_flatness * 0.75 + (1.0 - tonal_frac) * 0.30)
            .clamp(0.0, 1.0)
            * (1.0 - impact_score * 0.6);

        let alarm_score = (high_tonal_crest * 0.40
            + high_pitch_score * 0.30
            + loudness * 0.30
            + (1.0 - fm_sweep_rate * 0.4) * 0.20
            + (onset_rate > 1.0 && onset_rate < 5.0) as u8 as f32 * 0.20)
            .clamp(0.0, 1.0)
            * (1.0 - speech_f0_frac);

        let growl_score = (bass_ratio * 0.45
            + roughness_mod * 0.40
            + loudness * 0.25
            + (1.0 - high_pitch_score) * 0.25)
            .clamp(0.0, 1.0)
            * (1.0 - bird_chirp * 0.7);

        let engine_hum = (bass_ratio * 0.55 + (1.0 - flux_intensity) * 0.45 + (1.0 - rapid_agitated) * 0.2)
            .clamp(0.0, 1.0)
            * loudness.min(0.8);

        let calm_sound = ((1.0 - harsh_aggressive) * 0.50
            + (1.0 - rapid_agitated) * 0.25
            + (1.0 - loudness * 0.65) * 0.25
            + (music_score * 0.25 + ambient_noise * 0.20))
            .clamp(0.0, 1.0);

        p[Axis::LoudIntense as usize] = loudness;
        p[Axis::HighPitch as usize] = high_pitch_score;
        p[Axis::LowBass as usize] = (bass_ratio * 1.65).clamp(0.0, 1.0);
        p[Axis::AvianChirp as usize] = bird_chirp;
        p[Axis::AvianBird as usize] = (bird_chirp * 0.92).clamp(0.0, 1.0);
        p[Axis::HumanSpeech as usize] = speech_score;
        p[Axis::MusicMelodic as usize] = music_score;
        p[Axis::PercussiveImpact as usize] = impact_score;
        p[Axis::AmbientWindWater as usize] = ambient_noise;
        p[Axis::AlarmSiren as usize] = alarm_score;
        p[Axis::HarshAggressiveSound as usize] = harsh_aggressive;
        p[Axis::CalmGentleSound as usize] = calm_sound;
        p[Axis::QuietNocturnal as usize] = (quiet_score * 0.75 + sparse_bursts * 0.35).clamp(0.0, 1.0);
        p[Axis::RapidAgitatedRhythm as usize] = rapid_agitated;
        p[Axis::AnimalGrowlBark as usize] = growl_score;
        p[Axis::MechanicalHum as usize] = engine_hum;
        p[Axis::JoyfulBrightVocal as usize] =
            (music_score * 0.45 + speech_score * 0.35 + (1.0 - harsh_aggressive) * 0.30).clamp(0.0, 1.0);

        // Cross-modal Affect (VAD) driven directly by psychoacoustic physics
        let arousal = (loudness * 0.35 + harsh_aggressive * 0.35 + rapid_agitated * 0.35).clamp(0.0, 1.0);
        let anger = (harsh_aggressive * 0.62 + loudness * 0.25 + rapid_agitated * 0.25)
            .clamp(0.0, 1.0);
        p[Axis::HighArousal as usize] = arousal;
        p[Axis::LowArousalCalm as usize] = calm_sound;
        p[Axis::AngerThreat as usize] = anger;
        p[Axis::JoyPositive as usize] =
            (music_score * 0.55 + (1.0 - anger) * 0.30 + (1.0 - bass_ratio) * 0.20).clamp(0.0, 1.0);
        p[Axis::SadMelancholic as usize] =
            (calm_sound * 0.45 * (1.0 - high_pitch_score) * (1.0 - rapid_agitated)).clamp(0.0, 1.0);
        p[Axis::FearEerie as usize] =
            ((quiet_score * 0.45 + impact_score * 0.40 + roughness_mod * 0.30) * (1.0 - music_score * 0.6))
                .clamp(0.0, 1.0);
        p[Axis::EventNoveltySpike as usize] = (impact_score * 0.6 + flux_intensity * 0.4).clamp(0.0, 1.0);
        p[Axis::UrgentWarning as usize] = (alarm_score * 0.65 + anger * 0.35).clamp(0.0, 1.0);
        p[Axis::DomainWildlife as usize] = bird_chirp.max(growl_score * 0.85);
        p[Axis::DomainArtMedia as usize] = music_score;

        // --- Build 64-D Structural MFCC + Delta + Chroma + Spectral Descriptor ---
        let mut raw_struct = [0.0f32; 64];
        let nf = mfcc_frames.len().max(1) as f32;
        // 0..13: Mean MFCCs
        for frame in &mfcc_frames {
            for k in 0..13 {
                raw_struct[k] += frame[k] / nf;
            }
        }
        // 13..26: Std-dev MFCCs
        for frame in &mfcc_frames {
            for k in 0..13 {
                let d = frame[k] - raw_struct[k];
                raw_struct[13 + k] += (d * d) / nf;
            }
        }
        for k in 0..13 {
            raw_struct[13 + k] = raw_struct[13 + k].sqrt();
        }
        // 26..39: Mean absolute Δ-MFCC (temporal velocity)
        if mfcc_frames.len() >= 2 {
            let denom = (mfcc_frames.len() - 1) as f32;
            for f in 1..mfcc_frames.len() {
                for k in 0..13 {
                    raw_struct[26 + k] += (mfcc_frames[f][k] - mfcc_frames[f - 1][k]).abs() / denom;
                }
            }
        }
        // 39..51: 12-bin Musical Chroma
        raw_struct[39..51].copy_from_slice(&c_norm);
        // 51..64: Core scalar psychoacoustic descriptors
        raw_struct[51] = loudness;
        raw_struct[52] = zcr * 4.0;
        raw_struct[53] = mean_centroid / 4000.0;
        raw_struct[54] = mean_flatness;
        raw_struct[55] = bass_ratio;
        raw_struct[56] = speech_ratio;
        raw_struct[57] = bird_band_ratio;
        raw_struct[58] = high_tonal_crest;
        raw_struct[59] = chirp_ridge_score;
        raw_struct[60] = fm_sweep_rate;
        raw_struct[61] = roughness_mod;
        raw_struct[62] = rapid_agitated;
        raw_struct[63] = speech_mod;
        l2_normalize_in_place(&mut raw_struct);

        let struct_vec = self.struct_mlp.forward(&raw_struct);
        let mut structural = [0.0f32; STRUCTURAL_DIM];
        structural.copy_from_slice(&struct_vec[..STRUCTURAL_DIM]);

        let enriched_p = aligner.enrich_perceptual(&p);
        let cross = aligner.project(&enriched_p);
        let emb = assemble_embedding(&enriched_p, &structural, &cross);

        let tags = explain_perceptual_match(&enriched_p, &enriched_p, 4);
        (emb, enriched_p, AudioSummary { rms, tags })
    }
}

impl Default for AudioNet {
    fn default() -> Self {
        Self::new()
    }
}

/// 2D Time-Frequency Diagonal Ridge Detector on upper log-Mel bands (`1.5–7.8 kHz`).
///
/// Bird chirps and squawks appear as crisp narrowband rising, falling, or arched
/// ridges lasting 30–250 ms against quieter surrounding frequency bands.
fn detect_spectro_temporal_chirps(mel_frames: &[Vec<f32>]) -> f32 {
    if mel_frames.len() < 5 {
        return 0.0;
    }
    let t_len = mel_frames.len();
    let mut ridge_hits = 0.0f32;
    let mut total_cells = 0.0f32;

    for t in 1..(t_len - 1) {
        for b in 20..38 {
            let c = mel_frames[t][b];
            // Local frequency contrast: narrowband peak above neighboring mel bands
            let freq_contrast = c - 0.5 * (mel_frames[t][b - 2] + mel_frames[t][b + 2]);
            if freq_contrast <= 1.2 {
                continue;
            }
            // Rising diagonal, falling diagonal, or short pulse ridge
            let rising = (mel_frames[t - 1][b - 1] + c + mel_frames[t + 1][b + 1]) / 3.0;
            let falling = (mel_frames[t - 1][b + 1] + c + mel_frames[t + 1][b - 1]) / 3.0;
            let bg = 0.25
                * (mel_frames[t - 1][b + 1]
                    + mel_frames[t + 1][b - 1]
                    + mel_frames[t - 1][b - 1]
                    + mel_frames[t + 1][b + 1]);
            let ridge = (rising.max(falling) - bg).max(0.0);
            if freq_contrast > 1.8 || ridge > 0.65 {
                ridge_hits += (freq_contrast * 0.25 + ridge * 0.55).clamp(0.0, 1.5);
            }
            total_cells += 1.0;
        }
    }
    if total_cells < 1.0 {
        return 0.0;
    }
    (ridge_hits / (t_len as f32 * 0.45)).clamp(0.0, 1.0)
}

/// Estimates syllable-rate modulation (`3–8 Hz`) and Zwicker roughness
/// (`20–75 Hz` rapid amplitude fluctuation characteristic of harsh angry calls).
fn envelope_modulation(frame_rms: &[f32], samples: &[f32], sr: f32) -> (f32, f32) {
    // Frame RMS rate is sr / 256 = 62.5 Hz -> check 3-8 Hz modulation via autocorrelation/energy
    let n = frame_rms.len();
    if n < 16 {
        return (0.0, 0.0);
    }
    let mean = frame_rms.iter().sum::<f32>() / (n as f32);
    if mean < 1e-4 {
        return (0.0, 0.0);
    }

    // Speech-rate modulation (4–7 Hz ≈ period 9..16 frames at 62.5 Hz)
    let mut speech_mod = 0.0f32;
    let mut denom = 1e-6f32;
    for &x in frame_rms {
        let d = x - mean;
        denom += d * d;
    }
    for lag in 8..=16 {
        if lag < n {
            let mut acc = 0.0f32;
            for i in 0..(n - lag) {
                acc += (frame_rms[i] - mean) * (frame_rms[i + lag] - mean);
            }
            speech_mod = speech_mod.max((acc / denom).clamp(0.0, 1.0));
        }
    }

    // Zwicker roughness: envelope at 200 Hz (80-sample sub-blocks) -> rapid 20–75 Hz fluctuation
    let blk = ((sr / 200.0) as usize).max(16);
    let nb = samples.len() / blk;
    if nb < 8 {
        return (speech_mod, 0.0);
    }
    let mut env = Vec::with_capacity(nb);
    for i in 0..nb {
        let mut s = 0.0f32;
        for &v in &samples[i * blk..(i + 1) * blk] {
            s += v.abs();
        }
        env.push(s / (blk as f32));
    }
    let e_mean = env.iter().sum::<f32>() / (nb as f32);
    if e_mean < 1e-4 {
        return (speech_mod, 0.0);
    }
    // High-pass envelope diff measures rapid 25–75 Hz harsh amplitude modulation (roughness)
    let mut rough_sum = 0.0f32;
    for w in env.windows(2) {
        rough_sum += (w[1] - w[0]).abs();
    }
    let roughness = ((rough_sum / ((nb - 1) as f32)) / (e_mean * 1.15)).clamp(0.0, 1.0);
    (speech_mod, roughness)
}

/// Computes a compact peak-amplitude waveform envelope (`bars` buckets in `0.0..=1.0`)
/// for instant cyberpunk waveform rendering in the GUI audio player.
pub fn compute_waveform_envelope(samples: &[f32], bars: usize) -> Vec<u8> {
    if samples.is_empty() || bars == 0 {
        return vec![0; bars];
    }
    let mut out = vec![0u8; bars];
    let step = (samples.len() as f32) / (bars as f32);
    let mut max_p = 1e-5f32;
    let mut peaks = vec![0.0f32; bars];
    for (b, peak) in peaks.iter_mut().enumerate() {
        let s0 = ((b as f32) * step) as usize;
        let s1 = (((b + 1) as f32) * step).ceil().min(samples.len() as f32) as usize;
        let mut pk = 0.0f32;
        for &v in &samples[s0..s1.max(s0 + 1).min(samples.len())] {
            pk = pk.max(v.abs());
        }
        *peak = pk;
        max_p = max_p.max(pk);
    }
    for b in 0..bars {
        out[b] = ((peaks[b] / max_p).sqrt() * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    out
}
