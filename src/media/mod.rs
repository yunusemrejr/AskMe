//! Inline Synchronized Video & Audio Playback Engine.
//!
//! Streams decoded video frames directly into AskMe's Cairo preview surface
//! (`BGRA32`, matching `CAIRO_FORMAT_RGB24`/`ARGB32` natively with zero swizzle!)
//! and pipes synchronized audio through PipeWire (`pw-play`) or ALSA (`aplay`).
//!
//! Supports instant jump-to-timestamp (`play_from(path, is_video, dur, 44.0)`),
//! play/pause, seek, mute, live audio level bars, document visual preview
//! decoding (`pdf_page:`, `zip_entry:`, `local_img:`), and leak-free process
//! cleanup on stop/drop.

pub mod members;

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::ingest::archive::{extract_zip, sanitize_entry_name, MAX_ARCHIVE_TOTAL_BYTES};
use crate::ingest::media::{
    decode_bmp, decode_image, decode_image_preview, decode_png, decode_pnm, probe_media,
};
use crate::ml::vision_net::RgbImage;

const AUDIO_SAMPLE_RATE: u64 = 44_100;
const AUDIO_BYTES_PER_FRAME: u64 = 4; // stereo s16le
const AUDIO_BYTES_PER_SEC: f64 = (AUDIO_SAMPLE_RATE * AUDIO_BYTES_PER_FRAME) as f64;
const DEFAULT_VIDEO_FPS: f32 = 20.0;
const MAX_VIDEO_PREVIEW_W: usize = 560;
const MAX_VIDEO_PREVIEW_H: usize = 320;
const MAX_ZIP_READ_BYTES: u64 = MAX_ARCHIVE_TOTAL_BYTES as u64;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

/// Removes a temporary file on drop so errors and early returns never leave debris.
struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn unique_with_ext(prefix: &str, ext: &str) -> Self {
        Self {
            path: unique_temp_path(prefix, ext),
        }
    }

    fn from_path(path: PathBuf) -> Self {
        Self { path }
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn unique_temp_path(prefix: &str, ext: &str) -> PathBuf {
    let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let filename = if ext.is_empty() {
        format!("{prefix}_{pid}_{nanos}_{seq}")
    } else {
        format!("{prefix}_{pid}_{nanos}_{seq}.{ext}")
    };
    std::env::temp_dir().join(filename)
}

fn sanitize_sec(sec: f32) -> f32 {
    if sec.is_finite() {
        sec.max(0.0)
    } else {
        0.0
    }
}

fn rgb_to_bgra(img: &RgbImage) -> (Vec<u8>, usize, usize) {
    let w = img.width;
    let h = img.height;
    let mut bgra = Vec::with_capacity(w * h * 4);
    for px in img.data.chunks_exact(3) {
        bgra.push(px[2]);
        bgra.push(px[1]);
        bgra.push(px[0]);
        bgra.push(255);
    }
    (bgra, w, h)
}

/// Downscales an `RgbImage` to fit within `(max_w, max_h)` preserving aspect ratio,
/// using crisp area-averaging when shrinking and returning Cairo-native `BGRA`.
fn scale_rgb_to_bgra(img: &RgbImage, max_w: usize, max_h: usize) -> Option<(Vec<u8>, usize, usize)> {
    if img.width == 0 || img.height == 0 || max_w == 0 || max_h == 0 {
        return None;
    }
    if img.data.len() < img.width.saturating_mul(img.height).saturating_mul(3) {
        return None;
    }
    if img.width <= max_w && img.height <= max_h {
        return Some(rgb_to_bgra(img));
    }

    let scale = (max_w as f64 / img.width as f64).min(max_h as f64 / img.height as f64);
    let dst_w = ((img.width as f64 * scale).round() as usize).clamp(1, max_w);
    let dst_h = ((img.height as f64 * scale).round() as usize).clamp(1, max_h);
    let src_w = img.width;
    let src_h = img.height;
    let mut out = Vec::with_capacity(dst_w * dst_h * 4);

    // Area-average box filter keeps fine document text & diagrams sharp when shrinking.
    let x_ratio = src_w as f64 / dst_w as f64;
    let y_ratio = src_h as f64 / dst_h as f64;
    for dy in 0..dst_h {
        let sy0 = dy as f64 * y_ratio;
        let sy1 = ((dy + 1) as f64 * y_ratio).min(src_h as f64);
        let iy0 = sy0.floor() as usize;
        let iy1 = sy1.ceil().min(src_h as f64) as usize;

        for dx in 0..dst_w {
            let sx0 = dx as f64 * x_ratio;
            let sx1 = ((dx + 1) as f64 * x_ratio).min(src_w as f64);
            let ix0 = sx0.floor() as usize;
            let ix1 = sx1.ceil().min(src_w as f64) as usize;

            let mut r_sum = 0.0f64;
            let mut g_sum = 0.0f64;
            let mut b_sum = 0.0f64;
            let mut w_sum = 0.0f64;

            for sy in iy0..iy1 {
                let wy = (sy1.min((sy + 1) as f64) - sy0.max(sy as f64)).max(0.0);
                if wy == 0.0 {
                    continue;
                }
                let row_off = sy * src_w;
                for sx in ix0..ix1 {
                    let wx = (sx1.min((sx + 1) as f64) - sx0.max(sx as f64)).max(0.0);
                    let w = wx * wy;
                    if w == 0.0 {
                        continue;
                    }
                    let off = (row_off + sx) * 3;
                    r_sum += img.data[off] as f64 * w;
                    g_sum += img.data[off + 1] as f64 * w;
                    b_sum += img.data[off + 2] as f64 * w;
                    w_sum += w;
                }
            }

            if w_sum > 0.0 {
                let inv = 1.0 / w_sum;
                out.push((b_sum * inv).round().clamp(0.0, 255.0) as u8);
                out.push((g_sum * inv).round().clamp(0.0, 255.0) as u8);
                out.push((r_sum * inv).round().clamp(0.0, 255.0) as u8);
            } else {
                out.push(0);
                out.push(0);
                out.push(0);
            }
            out.push(255);
        }
    }

    Some((out, dst_w, dst_h))
}

fn decode_image_bytes_pure_rust(bytes: &[u8]) -> Option<RgbImage> {
    if bytes.len() >= 8 && bytes[0..8] == [137, 80, 78, 71, 13, 10, 26, 10] {
        return decode_png(bytes).ok();
    }
    if bytes.len() >= 54 && &bytes[0..2] == b"BM" {
        return decode_bmp(bytes).ok();
    }
    if bytes.len() >= 10 && (&bytes[0..2] == b"P6" || &bytes[0..2] == b"P5") {
        return decode_pnm(bytes).ok();
    }
    None
}

fn decode_bytes_to_bgra(bytes: &[u8], max_w: usize, max_h: usize) -> Option<(Vec<u8>, usize, usize)> {
    if bytes.is_empty() || max_w == 0 || max_h == 0 {
        return None;
    }
    if let Some(img) = decode_image_bytes_pure_rust(bytes) {
        return scale_rgb_to_bgra(&img, max_w, max_h);
    }

    // Fallback to ffmpeg via a unique atomic temp file (cleaned up by Drop guard).
    let tmp = TempFileGuard::unique_with_ext("askme_vis", "bin");
    std::fs::write(&tmp.path, bytes).ok()?;
    let img = decode_image_preview(&tmp.path, max_w, max_h)
        .or_else(|_| decode_image(bytes, Some(&tmp.path)))
        .ok()?;
    scale_rgb_to_bgra(&img, max_w, max_h)
}

/// Decodes a document visual preview reference into Cairo-native `(BGRA, width, height)`.
///
/// Supported `visual_ref` schemes:
/// - `pdf_page:<N>`: renders 1-indexed page `N` via `pdftoppm -png -r 130 -singlefile`.
/// - `zip_entry:<entry_name>`: extracts the sanitized entry from `source_path` via pure-Rust ZIP.
/// - `local_img:<path>`: decodes a local image file cleanly scaled to `(max_w, max_h)`.
pub fn load_document_visual_bgra(
    source_path: &str,
    visual_ref: &str,
    max_w: usize,
    max_h: usize,
) -> Option<(Vec<u8>, usize, usize)> {
    if max_w == 0 || max_h == 0 || visual_ref.is_empty() {
        return None;
    }

    if let Some(page_str) = visual_ref.strip_prefix("pdf_page:") {
        let page: usize = page_str.trim().parse().ok()?;
        if page == 0 || !Path::new(source_path).is_file() {
            return None;
        }
        let page_arg = page.to_string();
        let prefix = unique_temp_path("askme_pdf_page", "");
        let png_guard = TempFileGuard::from_path(prefix.with_extension("png"));

        let status = Command::new("pdftoppm")
            .args([
                "-png",
                "-r",
                "130",
                "-f",
                &page_arg,
                "-l",
                &page_arg,
                "-singlefile",
            ])
            .arg(source_path)
            .arg(&prefix)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .ok()?;

        if !status.success() {
            return None;
        }
        let png_bytes = std::fs::read(&png_guard.path).ok()?;
        let img = decode_png(&png_bytes)
            .or_else(|_| decode_image(&png_bytes, Some(&png_guard.path)))
            .ok()?;
        return scale_rgb_to_bgra(&img, max_w, max_h);
    }

    if let Some(raw_entry) = visual_ref.strip_prefix("zip_entry:") {
        let clean_name = sanitize_entry_name(raw_entry.trim())?;
        let meta = std::fs::metadata(source_path).ok()?;
        if !meta.is_file() || meta.len() > MAX_ZIP_READ_BYTES {
            return None;
        }
        let zip_bytes = std::fs::read(source_path).ok()?;
        let entries = extract_zip(&zip_bytes).ok()?;
        let entry = entries.into_iter().find(|e| e.name == clean_name)?;
        return decode_bytes_to_bgra(&entry.data, max_w, max_h);
    }

    if let Some(raw_path) = visual_ref.strip_prefix("local_img:") {
        let img_path_str = raw_path.trim();
        if img_path_str.is_empty() {
            return None;
        }
        let img_path = Path::new(img_path_str);
        if !img_path.is_file() {
            return None;
        }
        if let Ok(bytes) = std::fs::read(img_path) {
            if let Some(img) = decode_image_bytes_pure_rust(&bytes) {
                return scale_rgb_to_bgra(&img, max_w, max_h);
            }
        }
        let img = decode_image_preview(img_path, max_w, max_h).ok()?;
        return scale_rgb_to_bgra(&img, max_w, max_h);
    }

    None
}

/// Fast accurate single-frame seek via `ffmpeg -nostdin`, returning Cairo-native `(BGRA, w, h)`.
pub fn load_still_frame_bgra_exact(
    video_path: &str,
    sec: f32,
    max_w: usize,
    max_h: usize,
) -> Option<(Vec<u8>, usize, usize)> {
    if max_w == 0 || max_h == 0 || video_path.is_empty() {
        return None;
    }
    let path = Path::new(video_path);
    if !path.is_file() {
        return None;
    }

    let probe = probe_media(path);
    let (pw, ph) = (probe.width.max(320), probe.height.max(180));
    let scale = (max_w as f32 / pw as f32)
        .min(max_h as f32 / ph as f32)
        .min(1.0);
    let min_w = max_w.min(32);
    let min_h = max_h.min(32);
    let w = (((pw as f32 * scale).round() as usize).clamp(min_w, max_w)) & !1;
    let h = (((ph as f32 * scale).round() as usize).clamp(min_h, max_h)) & !1;
    if w == 0 || h == 0 {
        return None;
    }

    let ts = format!("{:.3}", sanitize_sec(sec));
    let vf = format!("scale={w}:{h}");
    let out = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-ss", &ts, "-i"])
        .arg(path)
        .args([
            "-frames:v",
            "1",
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgra",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;

    let expected = w.checked_mul(h)?.checked_mul(4)?;
    if !out.status.success() || out.stdout.len() < expected {
        return None;
    }
    Some((out.stdout[..expected].to_vec(), w, h))
}

/// One rendered video frame in Cairo-native little-endian `BGRA` layout.
#[derive(Clone)]
pub struct BgraFrame {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// Shared real-time playback state polled at 30 Hz by the GTK UI thread.
pub struct PlaybackShared {
    pub current_frame: Mutex<Option<BgraFrame>>,
    pub eq_levels: Mutex<[f32; 16]>,
    pub stop_flag: AtomicBool,
    pub finished: AtomicBool,
    audio_expected: AtomicBool,
    audio_clock_active: AtomicBool,
    audio_bytes_written: AtomicU64,
    audio_started_at: Mutex<Option<Instant>>,
    audio_finished: AtomicBool,
    video_expected: AtomicBool,
    video_finished: AtomicBool,
}

impl PlaybackShared {
    fn new() -> Self {
        Self {
            current_frame: Mutex::new(None),
            eq_levels: Mutex::new([0.0; 16]),
            stop_flag: AtomicBool::new(false),
            finished: AtomicBool::new(false),
            audio_expected: AtomicBool::new(false),
            audio_clock_active: AtomicBool::new(false),
            audio_bytes_written: AtomicU64::new(0),
            audio_started_at: Mutex::new(None),
            audio_finished: AtomicBool::new(false),
            video_expected: AtomicBool::new(false),
            video_finished: AtomicBool::new(false),
        }
    }

    /// Returns the best monotonic playback clock in seconds for A/V sync.
    ///
    /// Aligns video frames directly to the active audio sink timeline when audio
    /// is streaming, falling back smoothly to the video decoder's wall clock.
    fn sync_elapsed_sec(&self, video_t0: Instant) -> f64 {
        if self.audio_clock_active.load(Ordering::Acquire) {
            let written_sec =
                self.audio_bytes_written.load(Ordering::Acquire) as f64 / AUDIO_BYTES_PER_SEC;
            if let Ok(guard) = self.audio_started_at.lock() {
                if let Some(a0) = *guard {
                    let wall_sec = a0.elapsed().as_secs_f64();
                    // Allow small pipe-buffer lead (~0.20s) without drifting ahead on stalls.
                    return wall_sec.min(written_sec + 0.04).max((written_sec - 0.25).max(0.0));
                }
            }
            return written_sec;
        }
        video_t0.elapsed().as_secs_f64()
    }

    fn mark_video_finished(&self) {
        self.video_finished.store(true, Ordering::Release);
        if !self.audio_expected.load(Ordering::Acquire)
            || self.audio_finished.load(Ordering::Acquire)
            || !self.audio_clock_active.load(Ordering::Acquire)
        {
            self.finished.store(true, Ordering::Release);
        }
    }

    fn mark_audio_finished(&self) {
        self.audio_clock_active.store(false, Ordering::Release);
        self.audio_finished.store(true, Ordering::Release);
        if !self.video_expected.load(Ordering::Acquire)
            || self.video_finished.load(Ordering::Acquire)
        {
            self.finished.store(true, Ordering::Release);
        }
    }
}

/// Controller for AskMe's built-in inline Video & Audio player.
pub struct MediaPlayer {
    pub source_path: Option<PathBuf>,
    pub is_video: bool,
    pub duration_sec: f32,
    pub base_sec: f32,
    pub started_at: Option<Instant>,
    pub playing: bool,
    pub muted: bool,
    pub shared: Arc<PlaybackShared>,
    still_frame_path: Option<PathBuf>,
    threads: Vec<JoinHandle<()>>,
    children: Arc<Mutex<Vec<Child>>>,
}

impl MediaPlayer {
    /// Creates an idle media player.
    pub fn new() -> Self {
        Self {
            source_path: None,
            is_video: false,
            duration_sec: 0.0,
            base_sec: 0.0,
            started_at: None,
            playing: false,
            muted: false,
            shared: Arc::new(PlaybackShared::new()),
            still_frame_path: None,
            threads: Vec::new(),
            children: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Returns the current playback position in seconds.
    pub fn position_sec(&self) -> f32 {
        let pos = if self.playing {
            if let Some(t0) = self.started_at {
                self.base_sec + t0.elapsed().as_secs_f32()
            } else {
                self.base_sec
            }
        } else {
            self.base_sec
        };
        if self.duration_sec > 0.0 {
            pos.clamp(0.0, self.duration_sec)
        } else {
            pos.max(0.0)
        }
    }

    /// Pauses/stops active decoder and audio processes cleanly without discarding
    /// the current media reference or paused video frame (so resume and
    /// `open_external_mpv` keep working).
    pub fn stop(&mut self) {
        self.base_sec = self.position_sec();
        self.playing = false;
        self.started_at = None;
        // 1. Signal stop first so threads won't spawn or register new children.
        self.shared.stop_flag.store(true, Ordering::SeqCst);

        // 2. Kill any currently registered children to unblock pipe reads/writes.
        if let Ok(mut guard) = self.children.lock() {
            for child in guard.iter_mut() {
                let _ = child.kill();
            }
        }

        // 3. Join all worker threads BEFORE draining/waiting children.
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }

        // 4. Drain, kill, and wait every remaining child so zero zombies linger.
        if let Ok(mut guard) = self.children.lock() {
            for mut child in guard.drain(..) {
                let _ = child.kill();
                let _ = child.wait();
            }
        }

        if let Ok(mut eq) = self.shared.eq_levels.lock() {
            *eq = [0.0; 16];
        }
    }

    /// Stops playback and clears all loaded media state, frame buffers, and EQ bars.
    /// Use when switching from Video/Audio to Image or Text so nothing stale remains.
    pub fn clear_media(&mut self) {
        self.stop();
        self.source_path = None;
        self.still_frame_path = None;
        self.is_video = false;
        self.duration_sec = 0.0;
        self.base_sec = 0.0;
        self.started_at = None;
        self.playing = false;
        if let Ok(mut frame) = self.shared.current_frame.lock() {
            *frame = None;
        }
        if let Ok(mut eq) = self.shared.eq_levels.lock() {
            *eq = [0.0; 16];
        }
        self.shared.finished.store(false, Ordering::Release);
        self.shared = Arc::new(PlaybackShared::new());
        self.children = Arc::new(Mutex::new(Vec::new()));
    }

    /// Alias for [`MediaPlayer::clear_media`], fully resetting player state.
    pub fn reset(&mut self) {
        self.clear_media();
    }

    /// Loads and starts playing a video or audio file immediately from `start_sec`.
    pub fn play_from(&mut self, path: &Path, is_video: bool, duration_sec: f32, start_sec: f32) {
        self.stop();
        members::ensure_unpacked(path);

        // Preserve any pre-loaded still frame belonging to this same video so the
        // preview never flashes blank or stale between `show_still_frame` and `play_from`.
        let preserved_frame = if is_video
            && (self.still_frame_path.as_deref() == Some(path)
                || self.source_path.as_deref() == Some(path))
        {
            self.shared
                .current_frame
                .lock()
                .ok()
                .and_then(|mut g| g.take())
        } else {
            None
        };

        // Probe real duration FIRST, then clamp start_sec against it.
        let probe = probe_media(path);
        let fallback_dur = sanitize_sec(duration_sec);
        let real_duration = if probe.duration_sec.is_finite() && probe.duration_sec > 0.1 {
            probe.duration_sec
        } else {
            fallback_dur
        }
        .max(0.1);
        let clamped_start = sanitize_sec(start_sec).clamp(0.0, (real_duration - 0.1).max(0.0));

        let new_shared = Arc::new(PlaybackShared::new());
        if let Some(frame) = preserved_frame {
            if let Ok(mut g) = new_shared.current_frame.lock() {
                *g = Some(frame);
            }
            self.still_frame_path = Some(path.to_path_buf());
        } else {
            self.still_frame_path = None;
        }

        let spawn_audio = (!is_video || probe.has_audio) && !self.muted;
        new_shared.video_expected.store(is_video, Ordering::Release);
        new_shared.audio_expected.store(spawn_audio, Ordering::Release);

        self.source_path = Some(path.to_path_buf());
        self.is_video = is_video;
        self.duration_sec = real_duration;
        self.base_sec = clamped_start;
        self.shared = new_shared;
        self.children = Arc::new(Mutex::new(Vec::new()));
        self.playing = true;
        self.started_at = Some(Instant::now());

        // Spawn video frame streamer thread
        if is_video {
            let (pw, ph) = (probe.width.max(320), probe.height.max(180));
            let scale = (MAX_VIDEO_PREVIEW_W as f32 / pw as f32)
                .min(MAX_VIDEO_PREVIEW_H as f32 / ph as f32)
                .min(1.0);
            let vw = (((pw as f32 * scale).round() as usize).max(64)) & !1;
            let vh = (((ph as f32 * scale).round() as usize).max(64)) & !1;

            let p = path.to_path_buf();
            let ss = self.base_sec;
            let shared = Arc::clone(&self.shared);
            let children = Arc::clone(&self.children);

            let h = std::thread::spawn(move || {
                stream_video_frames(&p, ss, vw, vh, DEFAULT_VIDEO_FPS, shared, children);
            });
            self.threads.push(h);
        }

        // Spawn synchronized audio playback + live pixel-EQ visualizer thread
        if spawn_audio {
            let p = path.to_path_buf();
            let ss = self.base_sec;
            let shared = Arc::clone(&self.shared);
            let children = Arc::clone(&self.children);

            let h = std::thread::spawn(move || {
                stream_audio_playback(&p, ss, shared, children);
            });
            self.threads.push(h);
        }
    }

    /// Loads a static video preview frame at `sec` without starting audio (e.g. when paused).
    pub fn show_still_frame(&mut self, path: &Path, sec: f32) {
        let Some(path_str) = path.to_str() else {
            return;
        };
        if let Some((bgra, width, height)) =
            load_still_frame_bgra_exact(path_str, sec, MAX_VIDEO_PREVIEW_W, MAX_VIDEO_PREVIEW_H)
        {
            if let Ok(mut guard) = self.shared.current_frame.lock() {
                *guard = Some(BgraFrame {
                    width,
                    height,
                    data: bgra,
                });
            }
            self.still_frame_path = Some(path.to_path_buf());
        }
    }

    /// Toggles between playing and paused while preserving exact playhead timestamp.
    pub fn toggle_play_pause(&mut self) {
        if self.playing {
            self.stop();
        } else if let Some(path) = self.source_path.clone() {
            let pos = if self.duration_sec > 0.2 && self.base_sec >= self.duration_sec - 0.15 {
                0.0
            } else {
                self.base_sec
            };
            let is_v = self.is_video;
            let dur = self.duration_sec;
            self.play_from(&path, is_v, dur, pos);
        }
    }

    /// Seeks immediately to `target_sec`.
    pub fn seek_to(&mut self, target_sec: f32) {
        let clamped = sanitize_sec(target_sec).clamp(0.0, (self.duration_sec - 0.05).max(0.0));
        if let Some(path) = self.source_path.clone() {
            let was_playing = self.playing;
            let is_v = self.is_video;
            let dur = self.duration_sec;
            if was_playing {
                self.play_from(&path, is_v, dur, clamped);
            } else {
                self.base_sec = clamped;
                if is_v {
                    self.show_still_frame(&path, clamped);
                }
            }
        }
    }

    /// Toggles audio mute and seamlessly restarts stream if currently playing.
    pub fn toggle_mute(&mut self) {
        self.muted = !self.muted;
        if self.playing {
            let pos = self.position_sec();
            self.seek_to(pos);
        }
    }

    /// Opens the current media file in external `mpv` at the exact timestamp,
    /// reaping the detached child on a background thread so it never becomes a zombie.
    pub fn open_external_mpv(&self) {
        if let Some(ref path) = self.source_path {
            members::ensure_unpacked(path);
            let start_arg = format!("--start={:.2}", sanitize_sec(self.position_sec()));
            if let Ok(mut child) = Command::new("mpv")
                .arg(start_arg)
                .arg(path)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            {
                let _ = std::thread::Builder::new()
                    .name("askme-mpv-reaper".into())
                    .spawn(move || {
                        let _ = child.wait();
                    });
            }
        }
    }
}

impl Default for MediaPlayer {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for MediaPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn kill_and_wait(mut child: Child) {
    let _ = child.kill();
    let _ = child.wait();
}

/// Registers `child` if playback has not been stopped; otherwise kills and reaps it immediately.
fn register_child_or_kill(
    children: &Arc<Mutex<Vec<Child>>>,
    shared: &Arc<PlaybackShared>,
    child: Child,
) -> bool {
    if shared.stop_flag.load(Ordering::SeqCst) {
        kill_and_wait(child);
        return false;
    }
    match children.lock() {
        Ok(mut guard) => {
            if shared.stop_flag.load(Ordering::SeqCst) {
                drop(guard);
                kill_and_wait(child);
                false
            } else {
                guard.push(child);
                true
            }
        }
        Err(_) => {
            kill_and_wait(child);
            false
        }
    }
}

fn stream_video_frames(
    path: &Path,
    start_sec: f32,
    w: usize,
    h: usize,
    fps: f32,
    shared: Arc<PlaybackShared>,
    children: Arc<Mutex<Vec<Child>>>,
) {
    if shared.stop_flag.load(Ordering::SeqCst) {
        return;
    }

    let ss = format!("{:.3}", sanitize_sec(start_sec));
    let vf = format!("fps={fps},scale={w}:{h}");
    let Ok(mut child) = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-ss", &ss, "-i"])
        .arg(path)
        .args([
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgra",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        shared.mark_video_finished();
        return;
    };

    if shared.stop_flag.load(Ordering::SeqCst) {
        kill_and_wait(child);
        return;
    }

    let Some(mut stdout) = child.stdout.take() else {
        kill_and_wait(child);
        shared.mark_video_finished();
        return;
    };
    if !register_child_or_kill(&children, &shared, child) {
        return;
    }

    let frame_bytes = w * h * 4;
    let mut buf = vec![0u8; frame_bytes];
    let frame_interval = 1.0f64 / fps.max(1.0) as f64;
    let t0 = Instant::now();
    let mut frame_idx = 0u64;

    while !shared.stop_flag.load(Ordering::Relaxed) {
        if stdout.read_exact(&mut buf).is_err() {
            if !shared.stop_flag.load(Ordering::Relaxed) {
                shared.mark_video_finished();
            }
            break;
        }

        let pts_sec = frame_idx as f64 * frame_interval;
        frame_idx += 1;
        let clock_sec = shared.sync_elapsed_sec(t0);

        // If decoder fell behind by more than one frame interval, skip copying this
        // stale frame so video catches right back up to the audio/wall clock.
        if frame_idx > 1 && pts_sec + frame_interval * 1.25 < clock_sec {
            continue;
        }

        if let Ok(mut guard) = shared.current_frame.lock() {
            *guard = Some(BgraFrame {
                width: w,
                height: h,
                data: buf.clone(),
            });
        }

        // Wait cleanly in short intervals until the next frame's presentation time.
        let next_pts = frame_idx as f64 * frame_interval;
        while !shared.stop_flag.load(Ordering::Relaxed) {
            let now_sec = shared.sync_elapsed_sec(t0);
            let remaining = next_pts - now_sec;
            if remaining <= 0.002 {
                break;
            }
            std::thread::sleep(Duration::from_secs_f64(remaining.min(0.025)));
        }
    }
}

fn stream_audio_playback(
    path: &Path,
    start_sec: f32,
    shared: Arc<PlaybackShared>,
    children: Arc<Mutex<Vec<Child>>>,
) {
    if shared.stop_flag.load(Ordering::SeqCst) {
        return;
    }

    let ss = format!("{:.3}", sanitize_sec(start_sec));
    let Ok(mut dec) = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-ss", &ss, "-i"])
        .arg(path)
        .args([
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-f",
            "s16le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        shared.mark_audio_finished();
        return;
    };

    if shared.stop_flag.load(Ordering::SeqCst) {
        kill_and_wait(dec);
        return;
    }

    // Prefer PipeWire (`pw-play`) on modern Ubuntu, fallback to ALSA (`aplay`)
    let sink = Command::new("pw-play")
        .args(["--raw", "--rate", "44100", "--channels", "2", "--format", "s16", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .or_else(|_| {
            Command::new("aplay")
                .args(["-q", "-f", "S16_LE", "-r", "44100", "-c", "2"])
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
        });

    let Ok(mut player) = sink else {
        kill_and_wait(dec);
        shared.mark_audio_finished();
        return;
    };

    if shared.stop_flag.load(Ordering::SeqCst) {
        kill_and_wait(dec);
        kill_and_wait(player);
        return;
    }

    let Some(mut dec_out) = dec.stdout.take() else {
        kill_and_wait(dec);
        kill_and_wait(player);
        shared.mark_audio_finished();
        return;
    };
    let Some(mut play_in) = player.stdin.take() else {
        kill_and_wait(dec);
        kill_and_wait(player);
        shared.mark_audio_finished();
        return;
    };

    if !register_child_or_kill(&children, &shared, dec) {
        kill_and_wait(player);
        return;
    }
    if !register_child_or_kill(&children, &shared, player) {
        return;
    }

    // 4096 bytes ≈ 23 ms stereo 16-bit audio chunks: updates live 16-band EQ & A/V clock.
    let mut chunk = [0u8; 4096];
    let mut band_smooth = [0.0f32; 16];
    let mut bytes_written = 0u64;
    let mut clock_started = false;

    while !shared.stop_flag.load(Ordering::Relaxed) {
        let n = match dec_out.read(&mut chunk) {
            Ok(0) | Err(_) => {
                if !shared.stop_flag.load(Ordering::Relaxed) {
                    shared.mark_audio_finished();
                }
                break;
            }
            Ok(n) => n,
        };
        if play_in.write_all(&chunk[..n]).is_err() {
            if !shared.stop_flag.load(Ordering::Relaxed) {
                shared.mark_audio_finished();
            }
            break;
        }

        if !clock_started {
            if let Ok(mut g) = shared.audio_started_at.lock() {
                *g = Some(Instant::now());
            }
            shared.audio_clock_active.store(true, Ordering::Release);
            clock_started = true;
        }
        bytes_written += n as u64;
        shared
            .audio_bytes_written
            .store(bytes_written, Ordering::Release);

        // Lightweight pseudo-spectral EQ energy bars directly from PCM stereo chunk
        let samples = n / 4;
        if samples >= 16 {
            let seg = samples / 16;
            for (b, smooth) in band_smooth.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                let mut diff_acc = 0.0f32;
                let mut prev = 0.0f32;
                for s in 0..seg {
                    let off = (b * seg + s) * 4;
                    let v = i16::from_le_bytes([chunk[off], chunk[off + 1]]) as f32 / 32768.0;
                    acc += v.abs();
                    diff_acc += (v - prev).abs();
                    prev = v;
                }
                let raw_level = if b < 8 {
                    (acc / seg as f32) * 3.4
                } else {
                    (diff_acc / seg as f32) * 2.8
                }
                .clamp(0.0, 1.0);
                *smooth = *smooth * 0.55 + raw_level * 0.45;
            }
            if let Ok(mut eq) = shared.eq_levels.lock() {
                *eq = band_smooth;
            }
        }
    }

    shared.audio_clock_active.store(false, Ordering::Release);
}
