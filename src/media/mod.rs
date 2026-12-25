//! Inline Synchronized Video & Audio Playback Engine.
//!
//! Streams decoded video frames directly into AskMe's Cairo preview surface
//! (`BGRA32`, matching `CAIRO_FORMAT_RGB24`/`ARGB32` natively with zero swizzle!)
//! and pipes synchronized audio through PipeWire (`pw-play`) or ALSA (`aplay`).
//!
//! Supports instant jump-to-timestamp (`start_video(path, 44.0)` /
//! `start_audio(path, 18.0)`), play/pause, seek, mute, live audio level bars
//! for the cyberpunk pixel EQ visualizer, and leak-free process cleanup on drop.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::ingest::media::probe_media;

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
}

impl PlaybackShared {
    fn new() -> Self {
        Self {
            current_frame: Mutex::new(None),
            eq_levels: Mutex::new([0.0; 16]),
            stop_flag: AtomicBool::new(false),
            finished: AtomicBool::new(false),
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

    /// Stops all active decoder/audio processes cleanly and waits briefly for threads.
    pub fn stop(&mut self) {
        self.base_sec = self.position_sec();
        self.playing = false;
        self.started_at = None;
        self.shared.stop_flag.store(true, Ordering::SeqCst);

        if let Ok(mut guard) = self.children.lock() {
            for mut child in guard.drain(..) {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
        if let Ok(mut eq) = self.shared.eq_levels.lock() {
            *eq = [0.0; 16];
        }
    }

    /// Loads and starts playing a video or audio file immediately from `start_sec`.
    pub fn play_from(&mut self, path: &Path, is_video: bool, duration_sec: f32, start_sec: f32) {
        self.stop();

        self.source_path = Some(path.to_path_buf());
        self.is_video = is_video;
        self.duration_sec = duration_sec.max(0.1);
        self.base_sec = start_sec.clamp(0.0, (duration_sec - 0.1).max(0.0));
        self.shared = Arc::new(PlaybackShared::new());
        self.children = Arc::new(Mutex::new(Vec::new()));
        self.playing = true;
        self.started_at = Some(Instant::now());

        let probe = probe_media(path);
        if probe.duration_sec > 0.1 {
            self.duration_sec = probe.duration_sec;
        }

        // Spawn video frame streamer thread
        if is_video {
            let (pw, ph) = (probe.width.max(320), probe.height.max(180));
            let scale = (560.0 / pw as f32).min(320.0 / ph as f32).min(1.0);
            let vw = (((pw as f32 * scale).round() as usize).max(64)) & !1;
            let vh = (((ph as f32 * scale).round() as usize).max(64)) & !1;

            let p = path.to_path_buf();
            let ss = self.base_sec;
            let shared = Arc::clone(&self.shared);
            let children = Arc::clone(&self.children);

            let h = std::thread::spawn(move || {
                stream_video_frames(&p, ss, vw, vh, 20.0, shared, children);
            });
            self.threads.push(h);
        }

        // Spawn synchronized audio playback + live pixel-EQ visualizer thread
        if (!is_video || probe.has_audio) && !self.muted {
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
        if let Ok(rgb) = crate::ingest::media::extract_video_frame_at(path, sec, 560, 320) {
            let mut bgra = Vec::with_capacity(rgb.width * rgb.height * 4);
            for px in rgb.data.chunks_exact(3) {
                bgra.push(px[2]);
                bgra.push(px[1]);
                bgra.push(px[0]);
                bgra.push(255);
            }
            if let Ok(mut guard) = self.shared.current_frame.lock() {
                *guard = Some(BgraFrame {
                    width: rgb.width,
                    height: rgb.height,
                    data: bgra,
                });
            }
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
        let clamped = target_sec.clamp(0.0, (self.duration_sec - 0.05).max(0.0));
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

    /// Opens the current media file in external `mpv` at the exact timestamp.
    pub fn open_external_mpv(&self) {
        if let Some(ref path) = self.source_path {
            let start_arg = format!("--start={:.2}", self.position_sec());
            let _ = Command::new("mpv")
                .arg(start_arg)
                .arg(path)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();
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

fn stream_video_frames(
    path: &Path,
    start_sec: f32,
    w: usize,
    h: usize,
    fps: f32,
    shared: Arc<PlaybackShared>,
    children: Arc<Mutex<Vec<Child>>>,
) {
    let ss = format!("{:.2}", start_sec.max(0.0));
    let vf = format!("fps={fps},scale={w}:{h}");
    let Ok(mut child) = Command::new("ffmpeg")
        .args(["-v", "error", "-ss", &ss, "-i"])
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
        return;
    };

    let Some(mut stdout) = child.stdout.take() else {
        let _ = child.kill();
        return;
    };
    if let Ok(mut guard) = children.lock() {
        guard.push(child);
    }

    let frame_bytes = w * h * 4;
    let mut buf = vec![0u8; frame_bytes];
    let frame_interval = Duration::from_secs_f32(1.0 / fps);
    let t0 = Instant::now();
    let mut frame_idx = 0u64;

    while !shared.stop_flag.load(Ordering::Relaxed) {
        if stdout.read_exact(&mut buf).is_err() {
            shared.finished.store(true, Ordering::Relaxed);
            break;
        }
        if let Ok(mut guard) = shared.current_frame.lock() {
            *guard = Some(BgraFrame {
                width: w,
                height: h,
                data: buf.clone(),
            });
        }
        frame_idx += 1;
        let target_t = frame_interval.mul_f64(frame_idx as f64);
        let elapsed = t0.elapsed();
        if target_t > elapsed {
            let sleep_dur = (target_t - elapsed).min(Duration::from_millis(60));
            std::thread::sleep(sleep_dur);
        }
    }
}

fn stream_audio_playback(
    path: &Path,
    start_sec: f32,
    shared: Arc<PlaybackShared>,
    children: Arc<Mutex<Vec<Child>>>,
) {
    let ss = format!("{:.2}", start_sec.max(0.0));
    let Ok(mut dec) = Command::new("ffmpeg")
        .args(["-v", "error", "-ss", &ss, "-i"])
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
        return;
    };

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
        let _ = dec.kill();
        return;
    };

    let Some(mut dec_out) = dec.stdout.take() else {
        let _ = dec.kill();
        let _ = player.kill();
        return;
    };
    let Some(mut play_in) = player.stdin.take() else {
        let _ = dec.kill();
        let _ = player.kill();
        return;
    };

    if let Ok(mut guard) = children.lock() {
        guard.push(dec);
        guard.push(player);
    }

    // 4096 bytes ≈ 23 ms stereo 16-bit audio chunks: updates live 16-band pixel EQ!
    let mut chunk = [0u8; 4096];
    let mut band_smooth = [0.0f32; 16];

    while !shared.stop_flag.load(Ordering::Relaxed) {
        let n = match dec_out.read(&mut chunk) {
            Ok(0) | Err(_) => {
                shared.finished.store(true, Ordering::Relaxed);
                break;
            }
            Ok(n) => n,
        };
        if play_in.write_all(&chunk[..n]).is_err() {
            break;
        }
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
}
