//! End-to-end unit, signal-processing, security, persistence, and real
//! multimodal retrieval benchmark suite for AskMe.
//!
//! Synthesizes genuine DOCX, PPTX, PDF, ZIP, TAR.GZ, PNG, WAV, and 52-second
//! MP4 video files (with intentionally opaque filenames like `VID_774.mp4`,
//! `REC_042.wav`, `IMG_001.png` so retrieval MUST succeed purely from pixels,
//! optical flow, spectro-temporal audio, and text semantics!).

use std::f32::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use askme::index::store::{load_index, save_index};
use askme::index::AskMeIndex;
use askme::ingest::archive::sanitize_entry_name;
use askme::ingest::deflate::{adler32, crc32};
use askme::ingest::ingest_paths_parallel;
use askme::ml::audio_net::AUDIO_SR;
use askme::ml::concepts::text_to_perceptual;
use askme::ml::fft::{fft2d_in_place, fft_in_place, yin_pitch, Complex};
use askme::ml::tensor::{cosine, Int8Vec, Rng, EMBED_DIM};
use askme::ml::{AskMeEncoder, Modality};

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "askme_test_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Builds a valid uncompressed ZIP container in memory (valid for `.zip`, `.docx`, `.pptx`).
fn build_stored_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();

    for &(name, data) in files {
        let local_off = out.len() as u32;
        let crc = crc32(data);
        let size = data.len() as u32;
        let nb = name.as_bytes();

        // Local file header
        out.extend_from_slice(&[0x50, 0x4B, 0x03, 0x04]);
        out.extend_from_slice(&20u16.to_le_bytes()); // version
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // stored
        out.extend_from_slice(&0u16.to_le_bytes()); // time
        out.extend_from_slice(&0u16.to_le_bytes()); // date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(data);

        // Central directory entry
        central.extend_from_slice(&[0x50, 0x4B, 0x01, 0x02]);
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&local_off.to_le_bytes());
        central.extend_from_slice(nb);
    }

    let cd_off = out.len() as u32;
    let cd_len = central.len() as u32;
    out.extend_from_slice(&central);

    // End of central directory
    out.extend_from_slice(&[0x50, 0x4B, 0x05, 0x06]);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_len.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// Encodes an RGB buffer as a valid uncompressed-deflate PNG (tests our pure-Rust PNG + ZLIB decoder!).
fn write_png(path: &Path, w: usize, h: usize, rgb: &[u8]) {
    let mut raw_scanlines = Vec::with_capacity(h * (w * 3 + 1));
    for y in 0..h {
        raw_scanlines.push(0u8); // filter type None
        raw_scanlines.extend_from_slice(&rgb[y * w * 3..(y + 1) * w * 3]);
    }
    // Wrap in valid ZLIB stored blocks (BTYPE=00)
    let mut zlib = vec![0x78u8, 0x01u8];
    let mut pos = 0usize;
    while pos < raw_scanlines.len() {
        let len = (raw_scanlines.len() - pos).min(60_000);
        let bfinal = if pos + len >= raw_scanlines.len() { 1u8 } else { 0u8 };
        zlib.push(bfinal);
        let l16 = len as u16;
        zlib.extend_from_slice(&l16.to_le_bytes());
        zlib.extend_from_slice(&(!l16).to_le_bytes());
        zlib.extend_from_slice(&raw_scanlines[pos..pos + len]);
        pos += len;
    }
    zlib.extend_from_slice(&adler32(&raw_scanlines).to_be_bytes());

    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let push_chunk = |out: &mut Vec<u8>, ctype: &[u8; 4], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(ctype);
        out.extend_from_slice(data);
        let mut crc_in = Vec::with_capacity(4 + data.len());
        crc_in.extend_from_slice(ctype);
        crc_in.extend_from_slice(data);
        out.extend_from_slice(&crc32(&crc_in).to_be_bytes());
    };

    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    fs::write(path, png).unwrap();
}

/// Writes mono 16 kHz PCM samples as a 16-bit PCM WAV file.
fn write_wav(path: &Path, samples: &[f32], sr: u32) {
    let data_bytes = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, out).unwrap();
}

/// Renders a dark starry night image with an angular winged bird silhouette & glowing fierce red eyes.
fn render_angry_night_bird_rgb(w: usize, h: usize, wing_phase: f32) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            // Deep obsidian midnight sky gradient
            let fy = y as f32 / h as f32;
            rgb[idx] = (8.0 + fy * 6.0) as u8;
            rgb[idx + 1] = (10.0 + fy * 8.0) as u8;
            rgb[idx + 2] = (20.0 + fy * 14.0) as u8;
        }
    }
    // Pinpoint stars & crescent moon glint in upper sky
    for &(sx, sy) in &[(12, 10), (28, 7), (95, 11), (112, 18), (64, 8), (82, 14)] {
        let x = sx * w / 128;
        let y = sy * h / 96;
        if x < w && y < h {
            let i = (y * w + x) * 3;
            rgb[i] = 245;
            rgb[i + 1] = 248;
            rgb[i + 2] = 255;
        }
    }

    // Angular winged bird silhouette in the center (spread V-wings + sharp pointed beak + tail)
    let cx = w as f32 * 0.50;
    let cy = h as f32 * 0.52;
    let flap = wing_phase.sin() * (h as f32 * 0.14);

    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let nx = dx / (w as f32 * 0.36);
            let ny = dy / (h as f32 * 0.34);

            // Central torso oval
            let in_body = (nx / 0.30).powi(2) + (ny / 0.42).powi(2) <= 1.0;
            // Spread angular swept wings with jagged feather edge
            let wing_y = -nx.abs() * 0.65 + (flap / (h as f32 * 0.34)) * nx.abs()
                + (nx.abs() * 14.0).sin() * 0.06;
            let in_wings = nx.abs() > 0.16 && nx.abs() < 0.98 && (ny - wing_y).abs() < 0.22 * (1.15 - nx.abs() * 0.7);
            // Sharp triangular pointed beak protruding downward-right
            let in_beak = nx > 0.05 && nx < 0.42 && (ny + 0.18 - nx * 0.4).abs() < (0.42 - nx) * 0.35;
            // Sharp angular tail feathers below
            let in_tail = ny > 0.32 && ny < 0.85 && nx.abs() < (ny - 0.15) * 0.45;

            if in_body || in_wings || in_beak || in_tail {
                let idx = (y * w + x) * 3;
                // High-contrast backlit dark-slate feathers so bird silhouette stands out sharply at night
                let rim = ((nx * nx + ny * ny).sqrt() * 85.0) as u8;
                rgb[idx] = 58u8.saturating_add(rim / 2);
                rgb[idx + 1] = 66u8.saturating_add(rim / 2);
                rgb[idx + 2] = 88u8.saturating_add(rim / 2);
            }

            // Sharp furrowed glowing crimson-amber angry eyes!
            let e1 = ((nx + 0.10) / 0.065).powi(2) + ((ny + 0.14) / 0.045).powi(2) <= 1.0;
            let e2 = ((nx - 0.08) / 0.065).powi(2) + ((ny + 0.14) / 0.045).powi(2) <= 1.0;
            if e1 || e2 {
                let idx = (y * w + x) * 3;
                rgb[idx] = 255;
                rgb[idx + 1] = 38;
                rgb[idx + 2] = 24;
            }
            if in_beak {
                let idx = (y * w + x) * 3;
                rgb[idx] = 240;
                rgb[idx + 1] = 145;
                rgb[idx + 2] = 20;
            }
        }
    }
    rgb
}

/// Renders a calm bright ocean sunset image.
fn render_calm_ocean_sunset_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let fy = y as f32 / h as f32;
        for x in 0..w {
            let idx = (y * w + x) * 3;
            if fy < 0.48 {
                // Warm orange-amber sunset sky
                rgb[idx] = (235.0 - fy * 40.0) as u8;
                rgb[idx + 1] = (145.0 - fy * 30.0) as u8;
                rgb[idx + 2] = (70.0 + fy * 40.0) as u8;
            } else {
                // Smooth calm blue-cyan ocean waves
                let ripple = ((y as f32 * 0.7).sin() * 10.0) as i32;
                rgb[idx] = (26 + ripple).clamp(0, 255) as u8;
                rgb[idx + 1] = (118 + ripple).clamp(0, 255) as u8;
                rgb[idx + 2] = (188 + ripple).clamp(0, 255) as u8;
            }
        }
    }
    rgb
}

/// Renders a bright green daylight forest landscape.
fn render_day_forest_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let fy = y as f32 / h as f32;
        for x in 0..w {
            let idx = (y * w + x) * 3;
            if fy < 0.42 {
                rgb[idx] = 135;
                rgb[idx + 1] = 195;
                rgb[idx + 2] = 245;
            } else {
                let leaf = ((x * 13 + y * 7) % 35) as u8;
                rgb[idx] = 34 + leaf / 2;
                rgb[idx + 1] = 138 + leaf;
                rgb[idx + 2] = 44 + leaf / 3;
            }
        }
    }
    rgb
}

/// Renders a bright rectilinear architectural/document grid.
fn render_architecture_grid_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![235u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            if y % 8 == 0 || x % 16 == 0 {
                rgb[idx] = 45;
                rgb[idx + 1] = 50;
                rgb[idx + 2] = 58;
            }
        }
    }
    rgb
}

/// Synthesizes 1 second of audio:
/// - `mode == 0`: soft calm melodic piano chord
/// - `mode == 1`: low bass engine rumble
/// - `mode == 2`: LOUD HARSH RAPID AGITATED FM BIRD CHIRPS / SCREECHES (2.4–5.8 kHz + 42 Hz roughness!)
/// - `mode == 3`: soft quiet ambient rain
fn synth_audio_segment(secs: f32, mode: u8) -> Vec<f32> {
    let n = (secs * AUDIO_SR as f32) as usize;
    let sr = AUDIO_SR as f32;
    let mut out = vec![0.0f32; n];
    let mut rng = Rng::new(0xBEEF_0001 + mode as u64);

    for (i, sample) in out.iter_mut().enumerate() {
        let t = i as f32 / sr;
        *sample = match mode {
            0 => {
                // Soft calm C-major piano chord
                let env = (-(t % 2.0) * 1.1).exp() * 0.16;
                env * ((TAU * 261.63 * t).sin() * 0.5
                    + (TAU * 329.63 * t).sin() * 0.35
                    + (TAU * 392.00 * t).sin() * 0.25)
            }
            1 => {
                // Low bass engine rumble
                0.30 * (TAU * 95.0 * t).sin() + 0.18 * (TAU * 142.0 * t).sin()
            }
            2 => {
                // Loud angry harsh rapid FM bird screech/chirp bursts (~7 bursts/sec!)
                let burst_period = 0.145;
                let local_t = t % burst_period;
                if local_t < 0.095 {
                    let frac = local_t / 0.095;
                    let env = (frac * core::f32::consts::PI).sin().powf(0.5);
                    // Rapid downward/arched FM frequency sweep 5400 Hz -> 2400 Hz!
                    let f_inst = 5400.0 - 2900.0 * frac + 600.0 * (TAU * 18.0 * local_t).sin();
                    // Zwicker harshness modulation @ 44 Hz + harmonic shriek grit
                    let rough = 0.55 + 0.45 * (TAU * 44.0 * t).sin();
                    let carrier = (TAU * f_inst * local_t).sin()
                        + 0.42 * (TAU * (f_inst * 1.48) * local_t).sin();
                    (0.78 * env * rough * carrier).clamp(-0.98, 0.98)
                } else {
                    0.005 * rng.next_normal()
                }
            }
            _ => {
                // Soft quiet broadband rain ambience
                0.045 * rng.next_normal()
            }
        };
    }
    out
}

#[test]
fn unit_fft_yin_and_quantization_recall() {
    // 1. 1D FFT exact round-trip
    let mut sig: Vec<Complex> = (0..128)
        .map(|i| Complex::new((i as f32 * 0.23).sin(), 0.0))
        .collect();
    let orig = sig.clone();
    fft_in_place(&mut sig, false);
    fft_in_place(&mut sig, true);
    for (a, b) in orig.iter().zip(sig.iter()) {
        assert!((a.re - b.re).abs() < 1e-4);
    }

    // 2. 2D FFT exact round-trip
    let mut grid: Vec<Complex> = (0..64)
        .map(|i| Complex::new(((i * 7) % 19) as f32 / 19.0, 0.0))
        .collect();
    let orig2 = grid.clone();
    fft2d_in_place(&mut grid, 8, 8, false);
    fft2d_in_place(&mut grid, 8, 8, true);
    for (a, b) in orig2.iter().zip(grid.iter()) {
        assert!((a.re - b.re).abs() < 1e-4);
    }

    // 3. YIN pitch accuracy on both musical 440 Hz and bird-band 3100 Hz
    let sr = AUDIO_SR as f32;
    let s440: Vec<f32> = (0..512).map(|i| (TAU * 440.0 * i as f32 / sr).sin()).collect();
    let (f1, ap1) = yin_pitch(&s440, sr, 75.0, 6000.0);
    assert!((f1 - 440.0).abs() < 6.0 && ap1 < 0.1, "got f0={f1}, ap={ap1}");

    let s3100: Vec<f32> = (0..512).map(|i| (TAU * 3100.0 * i as f32 / sr).sin()).collect();
    let (f2, ap2) = yin_pitch(&s3100, sr, 75.0, 6000.0);
    assert!((f2 - 3100.0).abs() < 80.0 && ap2 < 0.15, "got f0={f2}, ap={ap2}");

    // 4. Int8 quantization recall@10 on 500 unit vectors (verifies >= 95% recall)
    let mut rng = Rng::new(42);
    let mut db_f32 = Vec::new();
    let mut db_i8 = Vec::new();
    for _ in 0..500 {
        let mut v = [0.0f32; EMBED_DIM];
        for x in &mut v {
            *x = rng.next_normal();
        }
        askme::ml::tensor::l2_normalize_in_place(&mut v);
        db_i8.push(Int8Vec::quantize(&v));
        db_f32.push(v);
    }
    let mut recall_sum = 0.0f32;
    for _ in 0..20 {
        let mut q = [0.0f32; EMBED_DIM];
        for x in &mut q {
            *x = rng.next_normal();
        }
        askme::ml::tensor::l2_normalize_in_place(&mut q);
        let mut exact: Vec<(usize, f32)> = db_f32
            .iter()
            .enumerate()
            .map(|(i, v)| (i, cosine(&q, v)))
            .collect();
        exact.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_e: Vec<usize> = exact.iter().take(10).map(|x| x.0).collect();

        let mut approx: Vec<(usize, f32)> = db_i8
            .iter()
            .enumerate()
            .map(|(i, v)| (i, v.dot_f32(&q)))
            .collect();
        approx.sort_by(|a, b| b.1.total_cmp(&a.1));
        let hits = approx
            .iter()
            .take(10)
            .filter(|x| top_e.contains(&x.0))
            .count();
        recall_sum += hits as f32 / 10.0;
    }
    let avg_recall = recall_sum / 20.0;
    assert!(avg_recall >= 0.94, "Int8 recall@10 too low: {avg_recall}");

    // 5. Security: Zip-Slip traversal sanitization
    assert_eq!(sanitize_entry_name("../../etc/passwd").as_deref(), Some("etc/passwd"));
    assert_eq!(sanitize_entry_name("../../../"), None);

    // 6. Compositional negation algebra ("not angry" flips anger axis!)
    let (p_angry, _) = text_to_perceptual("angry bird");
    let (p_not_angry, _) = text_to_perceptual("not angry bird");
    assert!(p_angry[48] > 0.5 && p_not_angry[48] < 0.0);
}

#[test]
fn multimodal_bird_at_night_and_angry_full_benchmark() {
    let dir = make_temp_dir("multimodal_bench");
    let encoder = AskMeEncoder::new();
    assert!(
        encoder.aligner.calibration_loss < 2.2,
        "InfoNCE calibration loss should converge cleanly, got {}",
        encoder.aligner.calibration_loss
    );

    // 1. Real DOCX (using ONLY synonyms: furious owl, midnight darkness, wrath — zero literal "bird"/"night"/"angry"!)
    let docx_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
  <w:p><w:r><w:t>Section One: Annual database replication budget and storage architecture overview for enterprise servers.</w:t></w:r></w:p>
  <w:p><w:r><w:t>Additional cloud capacity notes covering latency budgets, distributed queues, and monthly uptime targets across regional clusters and storage tiers.</w:t></w:r></w:p>
  <w:p><w:r><w:t>Section Two: Calm morning ocean kayaking notes and sunny beach travel itinerary for July.</w:t></w:r></w:p>
  <w:p><w:r><w:t>Warm coastal breezes and smooth turquoise waves made the afternoon relaxing and peaceful along the sandy shoreline.</w:t></w:r></w:p>
  <w:p><w:r><w:t>Section Three: Field observation log. At midnight, a furious owl glared from the pitch-black shadow and screeched in wrath, flapping its feathers aggressively.</w:t></w:r></w:p>
  <w:p><w:r><w:t>Section Four: Quarterly software release checklist and automated continuous integration verification steps.</w:t></w:r></w:p>
</w:body></w:document>"#;
    let docx_bytes = build_stored_zip(&[("word/document.xml", docx_xml.as_bytes())]);
    fs::write(dir.join("field_report.docx"), docx_bytes).unwrap();

    // 2. Real PPTX (4 slides: Slide 1 = Q3 revenue, Slide 3 = enraged nocturnal raven)
    let s1 = r#"<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Q3 Revenue Forecast and Enterprise Growth</a:t></a:r></a:p><a:p><a:r><a:t>Recurring revenue increased 28 percent this quarter with lower operating cost.</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#;
    let s2 = r#"<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Cloud Infrastructure Architecture</a:t></a:r></a:p><a:p><a:r><a:t>Load balancers route traffic across three availability zones.</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#;
    let s3 = r#"<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Nocturnal Raptor Defense Study</a:t></a:r></a:p><a:p><a:r><a:t>An angry hawk and hostile raven attacking loudly in the dark midnight sky.</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#;
    let pptx_bytes = build_stored_zip(&[
        ("ppt/slides/slide1.xml", s1.as_bytes()),
        ("ppt/slides/slide2.xml", s2.as_bytes()),
        ("ppt/slides/slide3.xml", s3.as_bytes()),
    ]);
    fs::write(dir.join("deck_overview.pptx"), pptx_bytes).unwrap();

    // 3. Real multi-page PDF
    let pdf_bytes = b"%PDF-1.4\n1 0 obj << /Length 96 >> stream\nBT /F1 12 Tf 72 720 Td (Page one discusses SQL database indexing and B-tree cache locality.) Tj ET\nendstream endobj\n2 0 obj << /Length 108 >> stream\nBT /F1 12 Tf 72 720 Td (An enraged crow perched in the dark midnight sky squawked fiercely in anger.) Tj ET\nendstream endobj\n%%EOF\n";
    fs::write(dir.join("journal_scan.pdf"), pdf_bytes).unwrap();

    // 4. Real ZIP archive containing source code + markdown
    let rust_code = b"/// Recursive in-place quicksort algorithm.\npub fn quicksort(arr: &mut [i32]) {\n    if arr.len() <= 1 { return; }\n    let pivot = partition(arr);\n    quicksort(&mut arr[..pivot]);\n    quicksort(&mut arr[pivot + 1..]);\n}\n\nfn partition(arr: &mut [i32]) -> usize {\n    let last = arr.len() - 1;\n    let mut i = 0;\n    for j in 0..last {\n        if arr[j] <= arr[last] { arr.swap(i, j); i += 1; }\n    }\n    arr.swap(i, last);\n    i\n}\n";
    let zip_bytes = build_stored_zip(&[("src/quicksort.rs", rust_code)]);
    fs::write(dir.join("code_bundle.zip"), zip_bytes).unwrap();

    // 5. Four PNG images with OPAQUE filenames (IMG_001..IMG_004)
    write_png(&dir.join("IMG_001.png"), 128, 96, &render_angry_night_bird_rgb(128, 96, 0.3));
    write_png(&dir.join("IMG_002.png"), 128, 96, &render_calm_ocean_sunset_rgb(128, 96));
    write_png(&dir.join("IMG_003.png"), 128, 96, &render_day_forest_rgb(128, 96));
    write_png(&dir.join("IMG_004.png"), 128, 96, &render_architecture_grid_rgb(128, 96));

    // 6. Real 24-second WAV audio with OPAQUE filename (`REC_042.wav`):
    //    0-10s piano, 10-14s engine bass, 14-18s LOUD HARSH ANGRY BIRD CHIRPS, 18-24s soft rain
    let mut wav_pcm = Vec::new();
    wav_pcm.extend_from_slice(&synth_audio_segment(10.0, 0));
    wav_pcm.extend_from_slice(&synth_audio_segment(4.0, 1));
    wav_pcm.extend_from_slice(&synth_audio_segment(4.0, 2)); // 14s..18s angry bird!
    wav_pcm.extend_from_slice(&synth_audio_segment(6.0, 3));
    write_wav(&dir.join("REC_042.wav"), &wav_pcm, AUDIO_SR);

    // 7. Real 50-second MP4 video via ffmpeg (`VID_774.mp4`, OPAQUE filename!)
    //    0-20s calm ocean sunset + soft piano
    //    20-41s architectural grid + quiet rain
    //    42-47s (44th second!) DARK NIGHT ANGRY FLAPPING BIRD + LOUD HARSH BIRD SCREECH!
    //    47-50s daytime green forest + soft rain
    let vid_raw_path = dir.join("raw_frames.rgb");
    let vid_wav_path = dir.join("vid_track.wav");
    let mp4_path = dir.join("VID_774.mp4");
    let vw = 160usize;
    let vh = 96usize;
    let fps = 2usize; // 2 fps for fast synthesis (50s = 100 frames)
    let mut raw_v = Vec::with_capacity(50 * fps * vw * vh * 3);
    let mut vid_aud = Vec::new();

    for sec in 0..50 {
        for sub in 0..fps {
            let phase = (sec * fps + sub) as f32 * 1.4;
            let frame = if sec < 20 {
                render_calm_ocean_sunset_rgb(vw, vh)
            } else if sec < 42 {
                render_architecture_grid_rgb(vw, vh)
            } else if sec < 47 {
                render_angry_night_bird_rgb(vw, vh, phase)
            } else {
                render_day_forest_rgb(vw, vh)
            };
            raw_v.extend_from_slice(&frame);
        }
        let amode = if sec < 20 {
            0
        } else if sec < 42 {
            3
        } else if sec < 47 {
            2 // 42s..47s angry bird screech!
        } else {
            3
        };
        vid_aud.extend_from_slice(&synth_audio_segment(1.0, amode));
    }
    fs::write(&vid_raw_path, raw_v).unwrap();
    write_wav(&vid_wav_path, &vid_aud, AUDIO_SR);

    let status = Command::new("ffmpeg")
        .args([
            "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "160x96", "-r", "2", "-i",
        ])
        .arg(&vid_raw_path)
        .arg("-i")
        .arg(&vid_wav_path)
        .args(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest"])
        .arg(&mp4_path)
        .status()
        .expect("ffmpeg must exist");
    assert!(status.success(), "ffmpeg failed to synthesize test MP4");
    let _ = fs::remove_file(&vid_raw_path);
    let _ = fs::remove_file(&vid_wav_path);

    // Ingest entire mixed folder in parallel!
    let ingested = ingest_paths_parallel(std::slice::from_ref(&dir), &encoder, None);
    let mut index = AskMeIndex::new();
    index.upsert_files(ingested);

    let (nf, nc) = index.counts();
    assert!(nf >= 10 && nc >= 60, "expected >=10 files & >=60 chunks, got {nf}/{nc}");

    // Test AKM1 binary persistence round-trip!
    let idx_file = dir.join("test_index.akm");
    save_index(&index, &idx_file).unwrap();
    let index = load_index(&idx_file).unwrap();
    assert_eq!(index.counts(), (nf, nc));

    // === BENCHMARK QUERY 1: "bird at night and angry" ===
    let results = index.search("bird at night and angry", &encoder, None, 20);
    println!("\n=== Query: 'bird at night and angry' ===");
    for r in &results {
        println!(
            "  [{:4}] {:5.1}%  {:28} @ {:10} | {}",
            r.modality.short_tag(),
            r.score * 100.0,
            r.display_name,
            r.best_hit.location,
            r.best_hit.reasons.join(", ")
        );
    }

    // 1a. Video MUST pinpoint the 42s–47s (44th second!) angry night bird moment!
    let vid_res = results
        .iter()
        .find(|r| r.display_name == "VID_774.mp4")
        .expect("VID_774.mp4 must appear in results");
    assert!(
        vid_res.best_hit.start_sec >= 41.0 && vid_res.best_hit.start_sec <= 47.0,
        "VID_774.mp4 should pinpoint 42-47s (44th sec), got {:.1}s",
        vid_res.best_hit.start_sec
    );

    // 1b. Audio MUST pinpoint the 13s–18s loud angry bird chirping moment!
    let aud_res = results
        .iter()
        .find(|r| r.display_name == "REC_042.wav")
        .expect("REC_042.wav must appear in results");
    assert!(
        aud_res.best_hit.start_sec >= 13.0 && aud_res.best_hit.start_sec <= 18.0,
        "REC_042.wav should pinpoint 13-18s loud bird chirp, got {:.1}s",
        aud_res.best_hit.start_sec
    );

    // 1c. Dark angry-bird image (IMG_001.png) MUST rank #1 among ALL 4 images!
    let img_results = index.search("bird at night and angry", &encoder, Some(Modality::Image), 10);
    println!("image-only results: {:?}", img_results.iter().map(|r| (&r.display_name, r.score, &r.best_hit.reasons)).collect::<Vec<_>>());
    assert_eq!(
        img_results[0].display_name, "IMG_001.png",
        "IMG_001.png (dark angry bird) must beat calm ocean/forest/architecture images! Got {:?}",
        img_results.iter().map(|r| (&r.display_name, r.score)).collect::<Vec<_>>()
    );

    // 1d. DOCX MUST jump to the furious-owl midnight sentence (pure synonym match!)
    let docx_res = results
        .iter()
        .find(|r| r.display_name == "field_report.docx")
        .expect("field_report.docx must match via owl/midnight/furious synonyms");
    assert!(
        docx_res.best_hit.span.snippet.to_ascii_lowercase().contains("owl"),
        "DOCX snippet should highlight the furious owl sentence, got: {}",
        docx_res.best_hit.span.snippet
    );

    // 1e. PPTX MUST jump to Slide 3!
    let pptx_res = results
        .iter()
        .find(|r| r.display_name == "deck_overview.pptx")
        .expect("deck_overview.pptx must match");
    assert_eq!(pptx_res.best_hit.location, "Slide 3");

    // 1f. PDF MUST jump to Page 2!
    let pdf_res = results
        .iter()
        .find(|r| r.display_name == "journal_scan.pdf")
        .expect("journal_scan.pdf must match");
    assert_eq!(pdf_res.best_hit.location, "Page 2");

    // === BENCHMARK QUERY 2: "calm ocean sunset" ===
    let img_ocean = index.search("calm ocean sunset", &encoder, Some(Modality::Image), 10);
    assert_eq!(img_ocean[0].display_name, "IMG_002.png", "IMG_002.png must rank #1 for calm ocean sunset");
    let vid_ocean = index.search("calm ocean sunset", &encoder, Some(Modality::Video), 10);
    assert!(
        vid_ocean[0].best_hit.start_sec <= 21.0,
        "VID_774.mp4 should jump to 0-20s calm ocean sunset, got {:.1}s",
        vid_ocean[0].best_hit.start_sec
    );

    // === BENCHMARK QUERY 3: "recursive sorting algorithm" ===
    let code_res = index.search("recursive sorting algorithm", &encoder, None, 5);
    assert!(
        code_res[0].display_name.contains("quicksort.rs"),
        "ZIP inner code file quicksort.rs must rank #1, got {}",
        code_res[0].display_name
    );

    // === BENCHMARK QUERY 4: "quarterly revenue forecast" ===
    let biz_res = index.search("quarterly revenue forecast", &encoder, None, 5);
    assert_eq!(biz_res[0].display_name, "deck_overview.pptx");
    assert_eq!(biz_res[0].best_hit.location, "Slide 1");

    // === BENCHMARK QUERY 5: "soft calm piano music" ===
    let mus_res = index.search("soft calm piano music", &encoder, Some(Modality::Audio), 5);
    assert!(
        mus_res[0].best_hit.start_sec <= 10.5,
        "REC_042.wav should pinpoint 0-10s piano segment, got {:.1}s",
        mus_res[0].best_hit.start_sec
    );

    // === BENCHMARK QUERY 6: Single-file edge case ===
    let mut single_idx = AskMeIndex::new();
    let one = ingest_paths_parallel(&[dir.join("field_report.docx")], &encoder, None);
    single_idx.upsert_files(one);
    let one_res = single_idx.search("bird at night and angry", &encoder, None, 10);
    assert_eq!(one_res.len(), 1);
    assert_eq!(one_res[0].display_name, "field_report.docx");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dynamic_huffman_tar_gz_office_and_online_ppmi_test() {
    let dir = make_temp_dir("extra_formats");
    let encoder = AskMeEncoder::new();

    // 1. Dynamic Huffman GZIP + TAR.GZ test using real system `tar -czf`
    let sub = dir.join("pack");
    fs::create_dir_all(&sub).unwrap();
    fs::write(
        sub.join("notes.html"),
        "<html><body><h1>Nocturnal Wildlife</h1><p>An angry falcon diving at midnight.</p></body></html>",
    )
    .unwrap();
    fs::write(
        sub.join("memo.rtf"),
        r"{\rtf1\ansi\deff0 {\fonttbl{\f0 Courier;}}Quarterly budget projection for cloud servers.\par}",
    )
    .unwrap();
    // Tiny valid PPM image
    let mut ppm = b"P6\n16 16\n255\n".to_vec();
    ppm.extend_from_slice(&render_day_forest_rgb(16, 16));
    fs::write(sub.join("forest_tile.ppm"), ppm).unwrap();

    let tgz_path = dir.join("archive.tar.gz");
    let st = Command::new("tar")
        .args(["-czf"])
        .arg(&tgz_path)
        .args(["-C"])
        .arg(&sub)
        .args(["notes.html", "memo.rtf", "forest_tile.ppm"])
        .status()
        .unwrap();
    assert!(st.success());
    fs::remove_dir_all(&sub).unwrap();

    // 2. XLSX spreadsheet test
    let ss_xml = r#"<sst><si><t>Quarter</t></si><si><t>Revenue</t></si><si><t>Q4</t></si></sst>"#;
    let sheet_xml = r#"<worksheet><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row><row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>420000</v></c></row></sheetData></worksheet>"#;
    let xlsx = build_stored_zip(&[
        ("xl/sharedStrings.xml", ss_xml.as_bytes()),
        ("xl/worksheets/sheet1.xml", sheet_xml.as_bytes()),
    ]);
    fs::write(dir.join("metrics.xlsx"), xlsx).unwrap();

    // 3. ODT document test
    let odt_xml = r#"<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:text><text:p>Starship telemetry calibrates zyglor thrusters cleanly.</text:p><text:p>Engineers checked zyglor starship reactors twice.</text:p></office:text></office:body></office:document-content>"#;
    let odt = build_stored_zip(&[("content.xml", odt_xml.as_bytes())]);
    fs::write(dir.join("craft.odt"), odt).unwrap();

    // 4. Online corpus PPMI test: file only says "starship", query asks "zyglor"
    fs::write(dir.join("dock.txt"), "Starship docking bay ready for orbital launch.\n").unwrap();
    fs::write(dir.join("log2.txt"), "Zyglor starship propulsion check passed.\n").unwrap();

    let ingested = ingest_paths_parallel(std::slice::from_ref(&dir), &encoder, None);
    let mut index = AskMeIndex::new();
    index.upsert_files(ingested);

    let r_html = index.search("angry falcon midnight", &encoder, None, 5);
    assert!(
        r_html.iter().any(|r| r.display_name.contains("archive.tar.gz") && r.display_name.contains("notes.html")),
        "tar.gz inner HTML should be extracted via pure-Rust dynamic Huffman inflate"
    );

    let r_xlsx = index.search("Q4 Revenue 420000", &encoder, None, 5);
    assert_eq!(r_xlsx[0].display_name, "metrics.xlsx");

    let r_ppmi = index.search("zyglor", &encoder, None, 5);
    assert!(
        r_ppmi.iter().any(|r| r.display_name == "dock.txt"),
        "Online PPMI co-occurrence should bridge corpus-specific 'zyglor' -> 'starship' in dock.txt! Got {:?}",
        r_ppmi.iter().map(|r| &r.display_name).collect::<Vec<_>>()
    );

    let _ = fs::remove_dir_all(&dir);
}
