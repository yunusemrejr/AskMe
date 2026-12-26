//! Universal Image, Audio, and Video Decoders.
//!
//! - **Pure-Rust Zero-Dependency Decoders**: PNG (all 5 scanline filters,
//!   RGB/RGBA/Gray/GrayAlpha/Palette/16-bit), BMP (24/32-bit), PPM/PGM, and
//!   WAV (8/16/24/32-bit PCM & IEEE float32 with linear resampling to 16 kHz).
//! - **Streaming `ffmpeg` / `ffprobe` Bridge**: Decodes JPEG, WebP, GIF, TIFF,
//!   MP3, OGG, FLAC, M4A, OPUS, MP4, MKV, WEBM, MOV, AVI at native C/AVX2
//!   speed without bloating AskMe's binary size.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::ingest::deflate::inflate_zlib;
use crate::ml::audio_net::AUDIO_SR;
use crate::ml::vision_net::{compute_frame_motion, MotionCue, RgbImage};

const MAX_IMG_DIM: usize = 16_384;
const MAX_IMG_PIXELS: usize = 33_554_432;

static MEDIA_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static HAS_TESSERACT: OnceLock<bool> = OnceLock::new();

fn unique_media_temp(prefix: &str, ext: &str) -> PathBuf {
    let seq = MEDIA_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("{prefix}_{}_{seq}_{nanos}.{ext}", std::process::id()))
}

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn check_image_dims(w: usize, h: usize) -> Result<(), String> {
    if w == 0 || h == 0 || w > MAX_IMG_DIM || h > MAX_IMG_DIM {
        return Err("invalid or oversized image dimensions".into());
    }
    match w.checked_mul(h) {
        Some(px) if px <= MAX_IMG_PIXELS => Ok(()),
        _ => Err("image pixel count exceeds safety limit".into()),
    }
}

/// Decodes image bytes from memory without an on-disk path.
pub fn decode_image_bytes(bytes: &[u8]) -> Result<RgbImage, String> {
    decode_image(bytes, None)
}

/// Probed metadata of a video or audio file.
#[derive(Clone, Debug, Default)]
pub struct MediaProbe {
    pub duration_sec: f32,
    pub width: usize,
    pub height: usize,
    pub has_audio: bool,
    pub has_subtitles: bool,
}

/// A motion-gated video keyframe selected for detection and visual encoding.
#[derive(Clone, Debug)]
pub struct VideoFrame {
    pub t: f32,
    /// Letterboxed `160 x 160` RGB frame matching the detector input contract.
    pub image: RgbImage,
    /// Optical-flow cue relative to the previous kept keyframe.
    pub motion: MotionCue,
    /// Mean normalized luma change against the previous kept keyframe.
    pub motion_diff: f32,
}

/// Synchronized keyframes, audio track, and optional subtitles extracted from a video.
#[derive(Clone, Debug)]
pub struct ExtractedVideo {
    pub probe: MediaProbe,
    /// Motion-gated, letterboxed keyframes with exact timestamps in seconds.
    pub frames: Vec<VideoFrame>,
    /// Mono 16 kHz PCM audio track (if present).
    pub audio_pcm: Vec<f32>,
    /// Time-aligned subtitle cues `(start_sec, end_sec, text)`.
    pub subtitles: Vec<(f32, f32, String)>,
}

/// Maximum number of keyframes retained in memory per video (~69 MB raw RGB).
pub const MAX_KEYFRAMES: usize = 900;

/// Letterboxed detector input size used for video streams.
pub const VIDEO_FRAME_SIZE: usize = 160;

/// Normalized luma difference between two letterboxed frames on a 20x20 grid.
pub fn frame_luma_diff(a: &RgbImage, b: &RgbImage) -> f32 {
    if a.width != b.width || a.height != b.height || a.width == 0 || a.height == 0 {
        return 1.0;
    }
    const G: usize = 20;
    let mut sum = 0.0f32;
    for gy in 0..G {
        let y = ((gy * a.height) / G).min(a.height - 1);
        for gx in 0..G {
            let x = ((gx * a.width) / G).min(a.width - 1);
            let oa = (y * a.width + x) * 3;
            let ob = (y * b.width + x) * 3;
            if oa + 2 >= a.data.len() || ob + 2 >= b.data.len() {
                continue;
            }
            let la = 0.299 * a.data[oa] as f32 + 0.587 * a.data[oa + 1] as f32 + 0.114 * a.data[oa + 2] as f32;
            let lb = 0.299 * b.data[ob] as f32 + 0.587 * b.data[ob + 1] as f32 + 0.114 * b.data[ob + 2] as f32;
            sum += (la - lb).abs();
        }
    }
    (sum / (G * G) as f32) / 255.0
}

/// Decodes any image from memory or disk into an [`RgbImage`].
///
/// Uses pure-Rust decoders for PNG, BMP, and PPM/PGM first, falling back to
/// `ffmpeg` for JPEG, WebP, GIF, TIFF, HEIC, AVIF, etc.
pub fn decode_image(bytes: &[u8], disk_path: Option<&Path>) -> Result<RgbImage, String> {
    if bytes.len() >= 8 && bytes[0..8] == [137, 80, 78, 71, 13, 10, 26, 10] {
        if let Ok(img) = decode_png(bytes) {
            return Ok(img);
        }
    }
    if bytes.len() >= 54 && &bytes[0..2] == b"BM" {
        if let Ok(img) = decode_bmp(bytes) {
            return Ok(img);
        }
    }
    if bytes.len() >= 10 && (&bytes[0..2] == b"P6" || &bytes[0..2] == b"P5") {
        if let Ok(img) = decode_pnm(bytes) {
            return Ok(img);
        }
    }
    decode_image_ffmpeg(bytes, disk_path, 384, 384)
}

/// Decodes an image scaled to fit inside `(max_w, max_h)` for crisp GUI previewing.
pub fn decode_image_preview(path: &Path, max_w: usize, max_h: usize) -> Result<RgbImage, String> {
    if let Ok(bytes) = std::fs::read(path) {
        if bytes.len() >= 8 && bytes[0..8] == [137, 80, 78, 71, 13, 10, 26, 10] {
            if let Ok(img) = decode_png(&bytes) {
                return Ok(fit_image(&img, max_w, max_h));
            }
        }
        if bytes.len() >= 54 && &bytes[0..2] == b"BM" {
            if let Ok(img) = decode_bmp(&bytes) {
                return Ok(fit_image(&img, max_w, max_h));
            }
        }
        return decode_image_ffmpeg(&bytes, Some(path), max_w, max_h);
    }
    Err("could not read image file".into())
}

/// Pure-Rust PNG decoder (RGB, RGBA, Grayscale, GrayAlpha, Palette; 8- and 16-bit).
pub fn decode_png(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.len() < 33 || bytes[0..8] != [137, 80, 78, 71, 13, 10, 26, 10] {
        return Err("not a valid PNG".into());
    }
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start.saturating_add(len);
        if data_end + 4 > bytes.len() {
            break;
        }
        let chunk = &bytes[data_start..data_end];
        match ctype {
            b"IHDR" if chunk.len() >= 13 => {
                width = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
                height = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as usize;
                bit_depth = chunk[8];
                color_type = chunk[9];
                interlace = chunk[12];
            }
            b"PLTE" => {
                for rgb in chunk.chunks_exact(3) {
                    palette.push([rgb[0], rgb[1], rgb[2]]);
                }
            }
            b"IDAT" => idat.extend_from_slice(chunk),
            b"IEND" => break,
            _ => {}
        }
        pos = data_end + 4;
    }

    check_image_dims(width, height)?;
    if interlace != 0 || (bit_depth != 8 && bit_depth != 16) {
        return Err("unsupported interlaced or sub-byte PNG; fallback to ffmpeg".into());
    }

    let channels = match color_type {
        0 => 1usize,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err("unsupported PNG color type".into()),
    };
    let bpp = channels * (bit_depth as usize / 8);
    let stride = width * bpp;
    let expected = height * (stride + 1);
    let raw = inflate_zlib(&idat, expected.max(1024) + 64)?;
    if raw.len() < expected {
        return Err("truncated PNG IDAT".into());
    }

    let mut prev_row = vec![0u8; stride];
    let mut cur_row = vec![0u8; stride];
    let mut rgb_out = vec![0u8; width * height * 3];

    for y in 0..height {
        let row_off = y * (stride + 1);
        let filter = raw[row_off];
        let src = &raw[row_off + 1..row_off + 1 + stride];

        for i in 0..stride {
            let a = if i >= bpp { cur_row[i - bpp] } else { 0 };
            let b = prev_row[i];
            let c = if i >= bpp { prev_row[i - bpp] } else { 0 };
            cur_row[i] = match filter {
                0 => src[i],
                1 => src[i].wrapping_add(a),
                2 => src[i].wrapping_add(b),
                3 => src[i].wrapping_add((((a as u16) + (b as u16)) >> 1) as u8),
                4 => src[i].wrapping_add(paeth_predictor(a, b, c)),
                _ => return Err("unknown PNG scanline filter".into()),
            };
        }

        let step = if bit_depth == 16 { 2 } else { 1 };
        for x in 0..width {
            let base = x * bpp;
            let dst = (y * width + x) * 3;
            match color_type {
                0 => {
                    let v = cur_row[base];
                    rgb_out[dst] = v;
                    rgb_out[dst + 1] = v;
                    rgb_out[dst + 2] = v;
                }
                2 | 6 => {
                    rgb_out[dst] = cur_row[base];
                    rgb_out[dst + 1] = cur_row[base + step];
                    rgb_out[dst + 2] = cur_row[base + 2 * step];
                }
                3 => {
                    let idx = cur_row[base] as usize;
                    let col = palette.get(idx).copied().unwrap_or([0, 0, 0]);
                    rgb_out[dst] = col[0];
                    rgb_out[dst + 1] = col[1];
                    rgb_out[dst + 2] = col[2];
                }
                4 => {
                    let v = cur_row[base];
                    rgb_out[dst] = v;
                    rgb_out[dst + 1] = v;
                    rgb_out[dst + 2] = v;
                }
                _ => {}
            }
        }
        prev_row.copy_from_slice(&cur_row);
    }

    Ok(RgbImage {
        width,
        height,
        data: rgb_out,
    })
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let ai = a as i32;
    let bi = b as i32;
    let ci = c as i32;
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Pure-Rust uncompressed 24/32-bit BMP decoder.
pub fn decode_bmp(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.len() < 54 || &bytes[0..2] != b"BM" {
        return Err("invalid BMP".into());
    }
    let data_off = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let width = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]).unsigned_abs() as usize;
    let raw_h = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let height = raw_h.unsigned_abs() as usize;
    let top_down = raw_h < 0;
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
    let comp = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
    if (bpp != 24 && bpp != 32) || comp != 0 {
        return Err("unsupported BMP variant".into());
    }
    check_image_dims(width, height)?;
    let px_bytes = (bpp / 8) as usize;
    let row_stride = width
        .checked_mul(px_bytes)
        .and_then(|v| v.checked_add(3))
        .map(|v| v & !3)
        .ok_or_else(|| "BMP stride overflow".to_string())?;
    let total_px_bytes = row_stride
        .checked_mul(height)
        .ok_or_else(|| "BMP array size overflow".to_string())?;
    if data_off.checked_add(total_px_bytes).is_none_or(|end| end > bytes.len()) {
        return Err("truncated BMP pixel array".into());
    }
    let mut out = vec![0u8; width * height * 3];
    for y in 0..height {
        let src_y = if top_down { y } else { height - 1 - y };
        let row = &bytes[data_off + src_y * row_stride..];
        for x in 0..width {
            let s = x * px_bytes;
            let d = (y * width + x) * 3;
            out[d] = row[s + 2];
            out[d + 1] = row[s + 1];
            out[d + 2] = row[s];
        }
    }
    Ok(RgbImage {
        width,
        height,
        data: out,
    })
}

/// Pure-Rust binary PPM (`P6`) and PGM (`P5`) decoder.
pub fn decode_pnm(bytes: &[u8]) -> Result<RgbImage, String> {
    let is_rgb = bytes.starts_with(b"P6");
    let mut i = 2usize;
    let mut nums = Vec::new();
    while nums.len() < 3 && i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if start < i {
            let val = std::str::from_utf8(&bytes[start..i])
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(|| "invalid PNM header".to_string())?;
            nums.push(val);
        } else {
            break;
        }
    }
    if nums.len() < 3 || i >= bytes.len() {
        return Err("incomplete PNM header".into());
    }
    i += 1; // single whitespace separator
    let (w, h) = (nums[0], nums[1]);
    check_image_dims(w, h)?;
    let mut out = vec![0u8; w * h * 3];
    if is_rgb {
        if i + w * h * 3 > bytes.len() {
            return Err("truncated PPM".into());
        }
        out.copy_from_slice(&bytes[i..i + w * h * 3]);
    } else {
        if i + w * h > bytes.len() {
            return Err("truncated PGM".into());
        }
        for idx in 0..(w * h) {
            let v = bytes[i + idx];
            out[idx * 3] = v;
            out[idx * 3 + 1] = v;
            out[idx * 3 + 2] = v;
        }
    }
    Ok(RgbImage {
        width: w,
        height: h,
        data: out,
    })
}

fn decode_image_ffmpeg(
    bytes: &[u8],
    disk_path: Option<&Path>,
    max_w: usize,
    max_h: usize,
) -> Result<RgbImage, String> {
    let _tmp_guard;
    let path = if let Some(p) = disk_path {
        _tmp_guard = None;
        p.to_path_buf()
    } else {
        let p = unique_media_temp("askme_img", "bin");
        std::fs::write(&p, bytes).map_err(|e| format!("temp image write failed: {e}"))?;
        _tmp_guard = Some(TempFileGuard(p.clone()));
        p
    };

    // Probe true aspect ratio first via ffprobe
    let probe = Command::new("ffprobe")
        .stdin(Stdio::null())
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=s=x:p=0",
        ])
        .arg(&path)
        .output();

    let (mut w, mut h) = (max_w.min(256), max_h.min(256));
    if let Ok(out) = probe {
        let s = String::from_utf8_lossy(&out.stdout);
        let parts: Vec<&str> = s.trim().split('x').collect();
        if parts.len() == 2 {
            if let (Ok(pw), Ok(ph)) = (parts[0].parse::<usize>(), parts[1].parse::<usize>()) {
                if pw > 0 && ph > 0 {
                    let scale = ((max_w as f32) / (pw as f32))
                        .min((max_h as f32) / (ph as f32))
                        .min(1.0);
                    w = ((pw as f32 * scale).round() as usize).max(16);
                    h = ((ph as f32 * scale).round() as usize).max(16);
                }
            }
        }
    }

    let vf = format!("scale={w}:{h}");
    let out = Command::new("ffmpeg")
        .stdin(Stdio::null())
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(&path)
        .args(["-frames:v", "1", "-vf", &vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .output()
        .map_err(|e| format!("ffmpeg image decode failed: {e}"))?;
    if !out.status.success() || out.stdout.len() < w * h * 3 {
        return Err("ffmpeg could not decode image".into());
    }
    Ok(RgbImage {
        width: w,
        height: h,
        data: out.stdout[..w * h * 3].to_vec(),
    })
}

/// Resizes an [`RgbImage`] to fit within `(max_w, max_h)` preserving aspect ratio.
fn fit_image(img: &RgbImage, max_w: usize, max_h: usize) -> RgbImage {
    if img.width <= max_w && img.height <= max_h {
        return img.clone();
    }
    let scale = ((max_w as f32) / (img.width as f32)).min((max_h as f32) / (img.height as f32));
    let nw = ((img.width as f32 * scale).round() as usize).max(1);
    let nh = ((img.height as f32 * scale).round() as usize).max(1);
    let mut out = vec![0u8; nw * nh * 3];
    for y in 0..nh {
        let sy = ((y as f32) / scale).min((img.height - 1) as f32) as usize;
        for x in 0..nw {
            let sx = ((x as f32) / scale).min((img.width - 1) as f32) as usize;
            let s = (sy * img.width + sx) * 3;
            let d = (y * nw + x) * 3;
            out[d..d + 3].copy_from_slice(&img.data[s..s + 3]);
        }
    }
    RgbImage {
        width: nw,
        height: nh,
        data: out,
    }
}

/// Decodes any audio file into mono 16 kHz `f32` PCM (`[-1.0, 1.0]`).
///
/// Uses pure-Rust WAV decoding first, falling back to `ffmpeg` for MP3/OGG/FLAC/M4A/OPUS.
pub fn decode_audio(bytes: &[u8], disk_path: Option<&Path>) -> Result<Vec<f32>, String> {
    if bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        if let Ok(pcm) = decode_wav(bytes) {
            return Ok(pcm);
        }
    }
    decode_audio_ffmpeg(bytes, disk_path)
}

/// Pure-Rust WAV decoder (PCM 8/16/24/32-bit int & 32-bit float -> mono 16 kHz).
pub fn decode_wav(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let mut pos = 12usize;
    let mut audio_fmt = 1u16;
    let mut channels = 1u16;
    let mut sample_rate = AUDIO_SR;
    let mut bits_per_sample = 16u16;
    let mut pcm_data: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size =
            u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]])
                as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(bytes.len());
        match id {
            b"fmt " if end - pos >= 16 => {
                audio_fmt = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
                channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]).max(1);
                sample_rate = u32::from_le_bytes([
                    bytes[pos + 4],
                    bytes[pos + 5],
                    bytes[pos + 6],
                    bytes[pos + 7],
                ])
                .max(1000);
                bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
            }
            b"data" => {
                pcm_data = Some(&bytes[pos..end]);
            }
            _ => {}
        }
        pos = end + (size & 1);
    }

    let data = pcm_data.ok_or_else(|| "WAV missing data chunk".to_string())?;
    let bytes_per_sample = (bits_per_sample / 8) as usize;
    if bytes_per_sample == 0 {
        return Err("invalid WAV bit depth".into());
    }
    let frame_size = bytes_per_sample * (channels as usize);
    let num_frames = (data.len() / frame_size).min(sample_rate as usize * 1800); // cap 30 min
    let mut mono = Vec::with_capacity(num_frames);

    for f in 0..num_frames {
        let mut acc = 0.0f32;
        for c in 0..(channels as usize) {
            let off = f * frame_size + c * bytes_per_sample;
            let sample = match (audio_fmt, bits_per_sample) {
                (1, 8) => ((data[off] as f32) - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([data[off], data[off + 1]]) as f32 / 32768.0,
                (1, 24) => {
                    let v = ((data[off] as i32)
                        | ((data[off + 1] as i32) << 8)
                        | ((data[off + 2] as i8 as i32) << 16)) as f32;
                    v / 8_388_608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
                        as f32
                        / 2_147_483_648.0
                }
                (3, 32) => {
                    f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
                }
                _ => return Err("unsupported WAV sample encoding".into()),
            };
            acc += sample;
        }
        mono.push((acc / (channels as f32)).clamp(-1.0, 1.0));
    }

    Ok(resample_linear(&mono, sample_rate, AUDIO_SR))
}

fn resample_linear(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || input.len() < 2 {
        return input.to_vec();
    }
    let ratio = (src_sr as f64) / (dst_sr as f64);
    let out_len = ((input.len() as f64) / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = (pos as usize).min(input.len() - 2);
        let frac = (pos - idx as f64) as f32;
        out.push(input[idx] * (1.0 - frac) + input[idx + 1] * frac);
    }
    out
}

fn decode_audio_ffmpeg(bytes: &[u8], disk_path: Option<&Path>) -> Result<Vec<f32>, String> {
    let _tmp_guard;
    let path = if let Some(p) = disk_path {
        _tmp_guard = None;
        p.to_path_buf()
    } else {
        let p = unique_media_temp("askme_aud", "bin");
        std::fs::write(&p, bytes).map_err(|e| format!("temp audio write failed: {e}"))?;
        _tmp_guard = Some(TempFileGuard(p.clone()));
        p
    };

    let out = Command::new("ffmpeg")
        .stdin(Stdio::null())
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(&path)
        .args([
            "-t",
            "1800",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ])
        .output()
        .map_err(|e| format!("ffmpeg audio decode failed: {e}"))?;
    if !out.status.success() || out.stdout.len() < 4 {
        return Err("ffmpeg could not decode audio".into());
    }
    let samples = out
        .stdout
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(samples)
}

/// Probes duration, dimensions, audio stream, and subtitle stream via `ffprobe`.
pub fn probe_media(path: &Path) -> MediaProbe {
    let mut probe = MediaProbe::default();
    let out = Command::new("ffprobe")
        .stdin(Stdio::null())
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output();

    if let Ok(out) = out {
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines() {
            if let Some(v) = line.strip_prefix("duration=") {
                if let Ok(d) = v.trim().parse::<f32>() {
                    if d.is_finite() && d > 0.0 {
                        probe.duration_sec = d;
                    }
                }
            } else if let Some(v) = line.strip_prefix("width=") {
                if let Ok(w) = v.trim().parse::<usize>() {
                    if w > 0 {
                        probe.width = w;
                    }
                }
            } else if let Some(v) = line.strip_prefix("height=") {
                if let Ok(h) = v.trim().parse::<usize>() {
                    if h > 0 {
                        probe.height = h;
                    }
                }
            } else if line.trim() == "codec_type=audio" {
                probe.has_audio = true;
            } else if line.trim() == "codec_type=subtitle" {
                probe.has_subtitles = true;
            }
        }
    }
    probe
}

/// Extracts motion-gated letterboxed keyframes, synchronized mono 16 kHz audio,
/// and optional embedded subtitles from a video file.
///
/// Frames are streamed from `ffmpeg` one at a time (never buffering the full
/// raw video), sampled at an adaptive motion rate and passed through a
/// motion/appearance gate:
/// - `<= 120 s`: 4 fps sampling; `<= 300 s`: 2 fps; `<= 900 s`: 1 fps; longer: 0.5 fps.
/// - A frame is kept on large appearance change, at most every 0.5 s while the
///   scene is moving, and at a 2 s heartbeat for static shots (no redundant
///   detections on frozen video).
/// - At most [`MAX_KEYFRAMES`] frames are retained and encoded at `160 x 160`
///   with aspect-preserving letterbox padding (color `0x727272`), exactly
///   matching the detector's training preprocessing.
pub fn extract_video(path: &Path) -> Result<ExtractedVideo, String> {
    let mut probe = probe_media(path);
    let fps: f32 = if probe.duration_sec <= 120.0 {
        4.0
    } else if probe.duration_sec <= 300.0 {
        2.0
    } else if probe.duration_sec <= 900.0 {
        1.0
    } else {
        0.5
    };
    let fw = VIDEO_FRAME_SIZE;
    let fh = VIDEO_FRAME_SIZE;
    let vf = format!(
        "fps={fps},scale=w={fw}:h={fh}:force_original_aspect_ratio=decrease,pad=w={fw}:h={fh}:x=(ow-iw)/2:y=(oh-ih)/2:color=0x727272,setsar=1"
    );

    let mut child = Command::new("ffmpeg")
        .stdin(Stdio::null())
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(path)
        .args([
            "-t",
            "1800",
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("ffmpeg video frame extraction failed: {e}"))?;

    let frame_bytes = fw * fh * 3;
    let mut frames: Vec<VideoFrame> = Vec::new();
    let mut buf = vec![0u8; frame_bytes];
    let mut last_kept: Option<RgbImage> = None;
    let mut prev_frame: Option<RgbImage> = None;
    let mut last_kept_t = 0.0f32;
    let mut idx = 0usize;
    const MOVE_DIFF: f32 = 0.004;
    const KEEP_DIFF: f32 = 0.015;
    const PRIORITY_DIFF: f32 = 0.18;

    let decoded_count = if let Some(mut stdout) = child.stdout.take() {
        while stdout.read_exact(&mut buf).is_ok() {
            let t = (idx as f32) / fps;
            idx += 1;
            let img = RgbImage {
                width: fw,
                height: fh,
                data: buf.clone(),
            };
            let keep;
            let motion_diff;
            if let Some(ref kept) = last_kept {
                motion_diff = frame_luma_diff(kept, &img);
                let prev_diff = prev_frame
                    .as_ref()
                    .map(|p| frame_luma_diff(p, &img))
                    .unwrap_or(0.0);
                let moving = prev_diff >= MOVE_DIFF || motion_diff >= MOVE_DIFF;
                let since = t - last_kept_t;
                keep = motion_diff >= KEEP_DIFF
                    || motion_diff >= PRIORITY_DIFF
                    || (moving && since >= 0.5 - 1e-4)
                    || since >= 2.0 - 1e-4;
            } else {
                keep = true;
                motion_diff = 0.0;
            }
            prev_frame = Some(img.clone());
            if keep {
                let motion = last_kept
                    .as_ref()
                    .map(|p| compute_frame_motion(p, &img))
                    .unwrap_or_default();
                frames.push(VideoFrame {
                    t,
                    image: img.clone(),
                    motion,
                    motion_diff,
                });
                last_kept = Some(img);
                last_kept_t = t;
                if frames.len() >= MAX_KEYFRAMES {
                    break;
                }
            }
        }
        idx
    } else {
        0
    };
    let _ = child.kill();
    let _ = child.wait();
    let _ = decoded_count;

    if frames.is_empty() {
        return Err("no video frames decoded".into());
    }
    if probe.duration_sec <= 0.1 {
        probe.duration_sec = frames.last().map(|f| f.t + 1.0 / fps).unwrap_or(1.0);
    }

    let audio_pcm = if probe.has_audio {
        decode_audio_ffmpeg(&[], Some(path)).unwrap_or_default()
    } else {
        Vec::new()
    };

    let subtitles = if probe.has_subtitles {
        extract_embedded_subtitles(path)
    } else {
        Vec::new()
    };

    Ok(ExtractedVideo {
        probe,
        frames,
        audio_pcm,
        subtitles,
    })
}

/// Extracts a single crisp RGB video frame at timestamp `sec` for static fallback preview.
pub fn extract_video_frame_at(path: &Path, sec: f32, max_w: usize, max_h: usize) -> Result<RgbImage, String> {
    let ts = format!("{:.2}", sec.max(0.0));
    let probe = probe_media(path);
    let (pw, ph) = (probe.width.max(320), probe.height.max(180));
    let scale = ((max_w as f32) / (pw as f32))
        .min((max_h as f32) / (ph as f32))
        .min(1.0);
    let w = (((pw as f32 * scale).round() as usize).max(32)) & !1;
    let h = (((ph as f32 * scale).round() as usize).max(32)) & !1;
    let vf = format!("scale={w}:{h}");

    let out = Command::new("ffmpeg")
        .stdin(Stdio::null())
        .args(["-nostdin", "-v", "error", "-ss", &ts, "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-vf", &vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .output()
        .map_err(|e| format!("ffmpeg frame grab failed: {e}"))?;
    if !out.status.success() || out.stdout.len() < w * h * 3 {
        return Err("could not decode video frame".into());
    }
    Ok(RgbImage {
        width: w,
        height: h,
        data: out.stdout[..w * h * 3].to_vec(),
    })
}

fn extract_embedded_subtitles(path: &Path) -> Vec<(f32, f32, String)> {
    let Ok(out) = Command::new("ffmpeg")
        .stdin(Stdio::null())
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:s:0", "-f", "srt", "pipe:1"])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    parse_srt(&String::from_utf8_lossy(&out.stdout))
}

fn parse_srt(srt: &str) -> Vec<(f32, f32, String)> {
    let normalized = srt.replace("\r\n", "\n").replace('\r', "\n");
    let mut cues = Vec::new();
    for block in normalized.split("\n\n") {
        let lines: Vec<&str> = block.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        if lines.len() < 2 {
            continue;
        }
        let Some(time_idx) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let parts: Vec<&str> = lines[time_idx].split("-->").collect();
        if parts.len() != 2 {
            continue;
        }
        if let (Some(s), Some(e)) = (parse_srt_ts(parts[0]), parse_srt_ts(parts[1])) {
            let text = lines[time_idx + 1..].join(" ");
            if !text.is_empty() {
                cues.push((s, e, text));
            }
        }
    }
    cues
}

fn parse_srt_ts(s: &str) -> Option<f32> {
    let clean = s.trim().replace(',', ".");
    let p: Vec<&str> = clean.split(':').collect();
    if p.len() != 3 {
        return None;
    }
    let h: f32 = p[0].parse().ok()?;
    let m: f32 = p[1].parse().ok()?;
    let sec: f32 = p[2].parse().ok()?;
    Some(h * 3600.0 + m * 60.0 + sec)
}

/// Returns true if the system `tesseract` CLI binary is available (cached once).
pub fn tesseract_available() -> bool {
    *HAS_TESSERACT.get_or_init(|| {
        Command::new("tesseract")
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    })
}

/// Cheap heuristic estimating whether an image or video keyframe resembles a
/// text-dense graphic, slide, document scan, or title card.
pub fn looks_text_dense(img: &RgbImage) -> bool {
    if img.width < 32 || img.height < 16 || img.data.len() < img.width * img.height * 3 {
        return false;
    }
    let step_x = (img.width / 48).max(1);
    let step_y = (img.height / 36).max(1);
    let mut strong_edges = 0usize;
    let mut samples = 0usize;
    let mut extreme_luma = 0usize;
    let luma = |x: usize, y: usize| -> f32 {
        let i = (y * img.width + x) * 3;
        0.299 * img.data[i] as f32 + 0.587 * img.data[i + 1] as f32 + 0.114 * img.data[i + 2] as f32
    };
    let mut y = 0;
    while y + step_y < img.height {
        let mut x = 0;
        while x + step_x < img.width {
            let l0 = luma(x, y);
            let lx = luma(x + step_x, y);
            let ly = luma(x, y + step_y);
            if (l0 - lx).abs() > 55.0 || (l0 - ly).abs() > 55.0 {
                strong_edges += 1;
            }
            if !(52.0..=205.0).contains(&l0) {
                extreme_luma += 1;
            }
            samples += 1;
            x += step_x;
        }
        y += step_y;
    }
    if samples < 32 {
        return false;
    }
    let edge_ratio = strong_edges as f32 / samples as f32;
    let bimodal_ratio = extreme_luma as f32 / samples as f32;
    (0.08..=0.60).contains(&edge_ratio) && bimodal_ratio >= 0.45
}

/// Runs bounded `tesseract` OCR on an on-disk image file with a strict timeout.
pub fn run_tesseract_file(path: &Path, timeout: Duration) -> Option<String> {
    if !tesseract_available() {
        return None;
    }
    let mut child = Command::new("tesseract")
        .arg(path)
        .arg("stdout")
        .args(["--psm", "6"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let start = Instant::now();
    let stdout = child.stdout.take()?;
    let reader_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout.take(128 * 1024).read_to_end(&mut buf);
        buf
    });
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let raw = reader_handle.join().ok()?;
                if !status.success() {
                    return None;
                }
                let text = String::from_utf8_lossy(&raw);
                let cleaned: String = text
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                let alnum = cleaned.chars().filter(|c| c.is_alphanumeric()).count();
                return if alnum >= 3 { Some(cleaned) } else { None };
            }
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = reader_handle.join();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader_handle.join();
                return None;
            }
        }
    }
}

/// Fast bounded OCR helper for images and text-dense video title cards.
///
/// Cleanly returns `None` if `tesseract` is not installed, if the image is too
/// small, or if OCR exceeds the 3-second budget.
pub fn ocr_image_optional(img: &RgbImage) -> Option<String> {
    if !tesseract_available() || img.width < 32 || img.height < 16 {
        return None;
    }
    if img.data.len() < img.width * img.height * 3 {
        return None;
    }
    let tmp = unique_media_temp("askme_ocr", "ppm");
    let _guard = TempFileGuard(tmp.clone());
    let header = format!("P6\n{} {}\n255\n", img.width, img.height);
    let px_len = img.width * img.height * 3;
    let mut ppm = Vec::with_capacity(header.len() + px_len);
    ppm.extend_from_slice(header.as_bytes());
    ppm.extend_from_slice(&img.data[..px_len]);
    std::fs::write(&tmp, &ppm).ok()?;
    run_tesseract_file(&tmp, Duration::from_secs(3))
}
