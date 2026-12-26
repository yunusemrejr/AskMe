//! Universal File, Recursive Folder, and Nested Archive Ingestion Pipeline.
//!
//! Automatically detects over 65 file formats by extension and magic bytes,
//! recursively expands directories and archives (ZIP, TAR, TAR.GZ, 7Z, XZ,
//! ZST, BZ2, GZ), encodes every section / image / audio window / synchronized
//! video second through [`crate::ml::AskMeEncoder`], and runs across a bounded
//! multi-threaded worker pool using only Rust's `std::thread::scope`.

pub mod archive;
pub mod deflate;
pub mod documents;
pub mod media;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;

use crate::ingest::archive::{
    extract_external_archive, extract_single_gz, extract_tar, extract_tar_gz, extract_zip,
};
use crate::ingest::documents::{
    chunk_plain_text, extract_docx, extract_epub, extract_html_text, extract_odf, extract_pdf,
    extract_pptx, extract_rtf_text, extract_xlsx, DocSection,
};
use crate::ingest::media::{decode_audio, decode_image, extract_video};
use crate::ml::audio_net::{compute_waveform_envelope, AUDIO_SR};
use crate::ml::tensor::{fnv1a_64, Int8Vec};
use crate::objects::{
    color_name, describe_objects, estimate_color, position_bucket, DetectedObject, ObjectTracker,
    TrackSummary,
};
use crate::ml::{AskMeEncoder, Modality};

/// Live atomic ingestion progress shared with the GUI thread.
#[derive(Default, Debug)]
pub struct IngestProgress {
    pub total_files: AtomicUsize,
    pub done_files: AtomicUsize,
    pub total_chunks: AtomicUsize,
    pub current_label: Mutex<String>,
}

/// One encoded searchable unit (paragraph, slide, page, code block, image,
/// audio timestamp window, or video timestamp window).
#[derive(Clone, Debug)]
pub struct IngestedChunk {
    /// Human-readable location (`"00:44"`, `"Slide 3"`, `"Page 2"`, `"L18–L42"`).
    pub location: String,
    /// Full section text (for text/code/documents) or perceptual cue summary (for media).
    pub text: String,
    /// Exact start timestamp in seconds (for Audio & Video chunks).
    pub start_sec: f32,
    /// Exact end timestamp in seconds (for Audio & Video chunks).
    pub end_sec: f32,
    /// Normalized salient foreground bounding box `[x0, y0, x1, y1]` (for Images & Video).
    pub salient_box: [f32; 4],
    /// Tracked object detections for this video keyframe (empty for non-video).
    pub objects: Vec<DetectedObject>,
    /// Quantized 256-D unified multimodal embedding.
    pub embedding: Int8Vec,
}

/// Complete ingested representation of one source file (or archive member).
#[derive(Clone, Debug)]
pub struct IngestedFile {
    /// Display path shown in UI (e.g., `"notes.docx"` or `"bundle.zip › docs/birds.pdf"`).
    pub display_name: String,
    /// On-disk path (points to container archive for archive members, or actual file).
    pub source_path: String,
    /// Optional member path inside an archive container.
    pub archive_member: Option<String>,
    /// Primary modality of this file.
    pub modality: Modality,
    /// File size in bytes.
    pub file_size: u64,
    /// Modification timestamp (seconds since epoch) for fast incremental skip.
    pub mtime: u64,
    /// Fast content fingerprint.
    pub content_hash: u64,
    /// Total duration in seconds (for Audio & Video).
    pub duration_sec: f32,
    /// Compact 160-bar normalized waveform envelope (for Audio & Video timeline preview).
    pub waveform: Vec<u8>,
    /// All indexed chunks belonging to this file.
    pub chunks: Vec<IngestedChunk>,
    /// Tracked object summaries for video files (empty for other modalities).
    pub tracks: Vec<TrackSummary>,
}

/// Expands dropped paths (files and recursive folders) into a flat list of concrete files.
pub fn expand_input_paths(inputs: &[PathBuf]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for p in inputs {
        if p.is_file() {
            files.push(p.clone());
        } else if p.is_dir() {
            walk_dir_recursive(p, 0, &mut files);
        }
    }
    files.sort();
    files.dedup();
    files
}

fn walk_dir_recursive(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 12 || out.len() >= 4096 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_symlink() {
            continue;
        }
        let name = entry.file_name();
        let name_s = name.to_string_lossy();
        // Skip noisy VCS / build artifact directories inside dropped folders
        if p.is_dir() {
            if matches!(
                name_s.as_ref(),
                ".git" | "target" | "node_modules" | "__pycache__" | ".venv" | ".cache"
            ) {
                continue;
            }
            walk_dir_recursive(&p, depth + 1, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

/// Ingests all given files and folders in parallel using a bounded thread pool
/// (max 6 threads to keep laptop thermals and RAM comfortable).
pub fn ingest_paths_parallel(
    inputs: &[PathBuf],
    encoder: &AskMeEncoder,
    progress: Option<Arc<IngestProgress>>,
) -> Vec<IngestedFile> {
    let files = expand_input_paths(inputs);
    if let Some(ref p) = progress {
        p.total_files.store(files.len(), Ordering::Relaxed);
        p.done_files.store(0, Ordering::Relaxed);
    }
    if files.is_empty() {
        return Vec::new();
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(6)
        .min(files.len());

    let cursor = AtomicUsize::new(0);
    let results: Mutex<Vec<IngestedFile>> = Mutex::new(Vec::new());

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                if idx >= files.len() {
                    break;
                }
                let path = &files[idx];
                if let Some(ref p) = progress {
                    if let Ok(mut lbl) = p.current_label.lock() {
                        *lbl = path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("file")
                            .to_string();
                    }
                }
                let batch = ingest_single_path(path, encoder);
                let chunk_count: usize = batch.iter().map(|f| f.chunks.len()).sum();
                if let Ok(mut guard) = results.lock() {
                    guard.extend(batch);
                }
                if let Some(ref p) = progress {
                    p.done_files.fetch_add(1, Ordering::Relaxed);
                    p.total_chunks.fetch_add(chunk_count, Ordering::Relaxed);
                }
            });
        }
    });

    results.into_inner().unwrap_or_default()
}

/// Ingests one concrete file on disk (expanding archives into virtual member files).
pub fn ingest_single_path(path: &Path, encoder: &AskMeEncoder) -> Vec<IngestedFile> {
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(_) => return Vec::new(),
    };
    let file_size = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let lower = path.to_string_lossy().to_ascii_lowercase();
    let base_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file")
        .to_string();

    // Check archive containers first (note: .docx/.pptx/.xlsx/.odt/.epub are documents, not generic zips!)
    if is_generic_archive(&lower) {
        let extracted = if lower.ends_with(".zip") {
            std::fs::read(path).ok().and_then(|b| extract_zip(&b).ok())
        } else if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
            std::fs::read(path).ok().and_then(|b| extract_tar_gz(&b).ok())
        } else if lower.ends_with(".tar") {
            std::fs::read(path).ok().and_then(|b| extract_tar(&b).ok())
        } else if lower.ends_with(".gz") {
            std::fs::read(path)
                .ok()
                .and_then(|b| extract_single_gz(path, &b).ok())
        } else {
            extract_external_archive(path).ok()
        };

        if let Some(entries) = extracted {
            let mut out = Vec::new();
            for entry in entries {
                let display = format!("{base_name} › {}", entry.name);
                if let Some(item) = ingest_bytes_or_disk(
                    &display,
                    &path.to_string_lossy(),
                    Some(entry.name.clone()),
                    &entry.name,
                    &entry.data,
                    None,
                    mtime,
                    encoder,
                ) {
                    out.push(item);
                }
            }
            return out;
        }
    }

    // Video files stay streamed from disk via ffmpeg (never load a 2 GB MP4 into RAM!)
    if is_video_ext(&lower) {
        if let Some(vf) = ingest_video_file(path, &base_name, file_size, mtime, encoder) {
            return vec![vf];
        }
        return Vec::new();
    }

    // Audio files larger than 32 MB stream directly via ffmpeg from disk
    if is_audio_ext(&lower) && file_size > 32 * 1024 * 1024 {
        if let Some(af) = ingest_audio_file(&base_name, &path.to_string_lossy(), None, &[], Some(path), file_size, mtime, encoder) {
            return vec![af];
        }
        return Vec::new();
    }

    // Regular files (cap raw memory read to 64 MB)
    if file_size > 64 * 1024 * 1024 {
        return Vec::new();
    }
    let Ok(bytes) = std::fs::read(path) else {
        return Vec::new();
    };
    ingest_bytes_or_disk(
        &base_name,
        &path.to_string_lossy(),
        None,
        &base_name,
        &bytes,
        Some(path),
        mtime,
        encoder,
    )
    .into_iter()
    .collect()
}

#[allow(clippy::too_many_arguments)]
fn ingest_bytes_or_disk(
    display_name: &str,
    source_path: &str,
    archive_member: Option<String>,
    file_name_for_type: &str,
    bytes: &[u8],
    disk_path: Option<&Path>,
    mtime: u64,
    encoder: &AskMeEncoder,
) -> Option<IngestedFile> {
    let lower = file_name_for_type.to_ascii_lowercase();
    let file_size = bytes.len() as u64;
    let content_hash = fnv1a_64(&bytes[..bytes.len().min(65_536)]) ^ file_size;

    // 1. Video inside an archive: spill briefly to temp file, extract, clean up
    if is_video_ext(&lower) {
        let tmp = std::env::temp_dir().join(format!(
            "askme_avid_{}_{}.mp4",
            std::process::id(),
            content_hash
        ));
        if std::fs::write(&tmp, bytes).is_ok() {
            let mut vf = ingest_video_file(&tmp, display_name, file_size, mtime, encoder);
            let _ = std::fs::remove_file(&tmp);
            if let Some(ref mut f) = vf {
                f.source_path = source_path.to_string();
                f.archive_member = archive_member;
            }
            return vf;
        }
        return None;
    }

    // 2. Images
    if is_image_ext(&lower) {
        let img = decode_image(bytes, disk_path).ok()?;
        let (emb, _, summary) = encoder.encode_image(&img);
        let objects: Vec<DetectedObject> = encoder
            .detect_objects(&img)
            .into_iter()
            .map(|d| DetectedObject {
                class_id: d.class_id,
                score: d.score,
                bbox: d.bbox,
                track_id: 0,
                color: estimate_color(&img, d.bbox),
                position: position_bucket(d.bbox),
            })
            .collect();
        let tags_str = if summary.tags.is_empty() {
            "visual image".to_string()
        } else {
            summary.tags.join(" · ")
        };
        let obj_desc = describe_objects(&objects);
        let chunk_text = if obj_desc.is_empty() {
            format!("Visual cues: {tags_str}")
        } else {
            let tokens: String = objects
                .iter()
                .map(|o| {
                    format!(
                        "{} {} {}",
                        crate::ml::detect::class_name(o.class_id),
                        color_name(o.color),
                        position_word(o.bbox)
                    )
                })
                .collect::<Vec<_>>()
                .join(" ");
            format!("Visual cues: {tags_str} · Objects: {obj_desc} [{tokens}]")
        };
        let chunk = IngestedChunk {
            location: format!("Image {}×{}", img.width, img.height),
            text: chunk_text,
            start_sec: 0.0,
            end_sec: 0.0,
            salient_box: summary.salient_box,
            objects,
            embedding: Int8Vec::quantize(&emb),
        };
        return Some(IngestedFile {
            display_name: display_name.to_string(),
            source_path: source_path.to_string(),
            archive_member,
            modality: Modality::Image,
            file_size,
            mtime,
            content_hash,
            duration_sec: 0.0,
            waveform: Vec::new(),
            chunks: vec![chunk],
            tracks: Vec::new(),
        });
    }

    // 3. Audio
    if is_audio_ext(&lower) {
        return ingest_audio_file(
            display_name,
            source_path,
            archive_member,
            bytes,
            disk_path,
            file_size,
            mtime,
            encoder,
        );
    }

    // 4. Structured Office / PDF / EPUB / Web Documents
    let (modality, sections): (Modality, Vec<DocSection>) = if lower.ends_with(".docx") {
        (Modality::Document, extract_docx(bytes).unwrap_or_default())
    } else if lower.ends_with(".pptx") {
        (Modality::Document, extract_pptx(bytes).unwrap_or_default())
    } else if lower.ends_with(".xlsx") {
        (Modality::Document, extract_xlsx(bytes).unwrap_or_default())
    } else if lower.ends_with(".odt") || lower.ends_with(".odp") || lower.ends_with(".ods") {
        (Modality::Document, extract_odf(bytes).unwrap_or_default())
    } else if lower.ends_with(".epub") {
        (Modality::Document, extract_epub(bytes).unwrap_or_default())
    } else if lower.ends_with(".pdf") || bytes.starts_with(b"%PDF-") {
        (Modality::Document, extract_pdf(bytes, disk_path))
    } else if lower.ends_with(".html") || lower.ends_with(".htm") || lower.ends_with(".svg") {
        let text = extract_html_text(&String::from_utf8_lossy(bytes));
        (Modality::Document, chunk_plain_text(&text, false))
    } else if lower.ends_with(".rtf") {
        let text = extract_rtf_text(&String::from_utf8_lossy(bytes));
        (Modality::Document, chunk_plain_text(&text, false))
    } else if is_code_ext(&lower) {
        let text = String::from_utf8_lossy(bytes);
        (Modality::Code, chunk_plain_text(&text, true))
    } else if is_text_ext(&lower) || looks_like_text(bytes) {
        let text = String::from_utf8_lossy(bytes);
        (Modality::Text, chunk_plain_text(&text, false))
    } else {
        // Fallback for unrecognized binary formats: extract printable strings
        let strings = extract_printable_strings(bytes);
        if strings.len() < 24 {
            return None;
        }
        (Modality::Text, chunk_plain_text(&strings, false))
    };

    if sections.is_empty() {
        return None;
    }

    let mut chunks = Vec::with_capacity(sections.len());
    for sec in sections {
        let (emb, _) = encoder.encode_text(&sec.text);
        chunks.push(IngestedChunk {
            location: sec.label,
            text: sec.text,
            start_sec: 0.0,
            end_sec: 0.0,
            salient_box: [0.0; 4],
            objects: Vec::new(),
            embedding: Int8Vec::quantize(&emb),
        });
    }

    Some(IngestedFile {
        display_name: display_name.to_string(),
        source_path: source_path.to_string(),
        archive_member,
        modality,
        file_size,
        mtime,
        content_hash,
        duration_sec: 0.0,
        waveform: Vec::new(),
        chunks,
        tracks: Vec::new(),
    })
}

#[allow(clippy::too_many_arguments)]
fn ingest_audio_file(
    display_name: &str,
    source_path: &str,
    archive_member: Option<String>,
    bytes: &[u8],
    disk_path: Option<&Path>,
    file_size: u64,
    mtime: u64,
    encoder: &AskMeEncoder,
) -> Option<IngestedFile> {
    let pcm = decode_audio(bytes, disk_path).ok()?;
    if pcm.len() < 1024 {
        return None;
    }
    let duration_sec = (pcm.len() as f32) / (AUDIO_SR as f32);
    let waveform = compute_waveform_envelope(&pcm, 160);

    // Slice into overlapping 2.0-second windows with 1.0-second hop (0.5s hop for short clips)
    let win_len = (AUDIO_SR as usize) * 2;
    let hop_len = if duration_sec <= 24.0 {
        (AUDIO_SR as usize) / 2
    } else {
        AUDIO_SR as usize
    };

    let mut chunks = Vec::new();
    let mut start_sample = 0usize;
    loop {
        let end_sample = (start_sample + win_len).min(pcm.len());
        if end_sample.saturating_sub(start_sample) < 1024 {
            break;
        }
        let start_sec = (start_sample as f32) / (AUDIO_SR as f32);
        let end_sec = (end_sample as f32) / (AUDIO_SR as f32);
        let (emb, _, summary) = encoder.encode_audio(&pcm[start_sample..end_sample]);
        let tags_str = if summary.tags.is_empty() {
            "audio signal".to_string()
        } else {
            summary.tags.join(" · ")
        };
        chunks.push(IngestedChunk {
            location: format_timestamp(start_sec),
            text: format!("Acoustic cues @ {}: {tags_str}", format_timestamp(start_sec)),
            start_sec,
            end_sec,
            salient_box: [0.0; 4],
            objects: Vec::new(),
            embedding: Int8Vec::quantize(&emb),
        });
        if end_sample >= pcm.len() {
            break;
        }
        start_sample += hop_len;
    }

    let content_hash = fnv1a_64(&bytes[..bytes.len().min(65_536)]) ^ file_size;
    Some(IngestedFile {
        display_name: display_name.to_string(),
        source_path: source_path.to_string(),
        archive_member,
        modality: Modality::Audio,
        file_size,
        mtime,
        content_hash,
        duration_sec,
        waveform,
        chunks,
        tracks: Vec::new(),
    })
}

fn ingest_video_file(
    path: &Path,
    display_name: &str,
    file_size: u64,
    mtime: u64,
    encoder: &AskMeEncoder,
) -> Option<IngestedFile> {
    let extracted = extract_video(path).ok()?;
    let duration_sec = extracted.probe.duration_sec;
    let waveform = if !extracted.audio_pcm.is_empty() {
        compute_waveform_envelope(&extracted.audio_pcm, 160)
    } else {
        vec![0; 160]
    };

    let mut tracker = ObjectTracker::new(2.5);
    let mut chunks = Vec::with_capacity(extracted.frames.len());
    for (idx, vf) in extracted.frames.iter().enumerate() {
        let t = vf.t;
        let frame = &vf.image;
        let motion = vf.motion;

        // Object detection + lightweight tracking on the letterboxed keyframe.
        let detections = encoder.detect_objects(frame);
        let mut objects = tracker.update(t, &detections);
        for o in objects.iter_mut() {
            o.color = estimate_color(frame, o.bbox);
        }

        // Synchronized 2.0-second audio window centered around frame timestamp `t`
        let audio_win = if !extracted.audio_pcm.is_empty() {
            let center = (t * (AUDIO_SR as f32)) as usize;
            let half = AUDIO_SR as usize;
            let a0 = center.saturating_sub(half / 2);
            let a1 = (a0 + AUDIO_SR as usize * 2).min(extracted.audio_pcm.len());
            if a1.saturating_sub(a0) >= 1024 {
                Some(&extracted.audio_pcm[a0..a1])
            } else {
                None
            }
        } else {
            None
        };

        // Time-aligned subtitle text if present
        let sub_text: String = extracted
            .subtitles
            .iter()
            .filter(|(s, e, _)| t >= *s - 0.5 && t <= *e + 0.5)
            .map(|(_, _, txt)| txt.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let sub_opt = if sub_text.is_empty() {
            None
        } else {
            Some(sub_text.as_str())
        };

        let (emb, vis_sum, aud_sum) = encoder.encode_video_segment(frame, motion, audio_win, sub_opt);

        let mut cues = vis_sum.tags;
        if let Some(a) = aud_sum {
            for tag in a.tags {
                if !cues.contains(&tag) && cues.len() < 6 {
                    cues.push(tag);
                }
            }
        }
        let obj_desc = describe_objects(&objects);
        let obj_tokens: String = objects
            .iter()
            .map(|o| {
                format!(
                    "{} {} {}",
                    crate::ml::detect::class_name(o.class_id),
                    color_name(o.color),
                    position_word(o.bbox)
                )
            })
            .collect::<Vec<_>>()
            .join(" ");
        let desc = if !sub_text.is_empty() {
            format!("{} · \"{}\"", cues.join(" · "), sub_text)
        } else {
            format!("Scene cues @ {}: {}", format_timestamp(t), cues.join(" · "))
        };
        let desc = if obj_desc.is_empty() {
            desc
        } else if obj_tokens.is_empty() {
            format!("{desc} · Objects: {obj_desc}")
        } else {
            format!("{desc} · Objects: {obj_desc} [{obj_tokens}]")
        };

        let next_t = extracted
            .frames
            .get(idx + 1)
            .map(|nf| nf.t)
            .unwrap_or((t + 1.5).min(duration_sec.max(t + 1.0)));

        chunks.push(IngestedChunk {
            location: format_timestamp(t),
            text: desc,
            start_sec: t,
            end_sec: next_t,
            salient_box: vis_sum.salient_box,
            objects,
            embedding: Int8Vec::quantize(&emb),
        });
    }

    let tracks = tracker.summaries();
    let content_hash = fnv1a_64(display_name.as_bytes()) ^ file_size ^ mtime;
    Some(IngestedFile {
        display_name: display_name.to_string(),
        source_path: path.to_string_lossy().to_string(),
        archive_member: None,
        modality: Modality::Video,
        file_size,
        mtime,
        content_hash,
        duration_sec,
        waveform,
        chunks,
        tracks,
    })
}

/// Coarse positional word for caption search text.
fn position_word(bbox: [f32; 4]) -> &'static str {
    let cx = (bbox[0] + bbox[2]) * 0.5;
    let cy = (bbox[1] + bbox[3]) * 0.5;
    if cx < 0.38 {
        if cy < 0.38 { "top-left" } else if cy > 0.62 { "bottom-left" } else { "left" }
    } else if cx > 0.62 {
        if cy < 0.38 { "top-right" } else if cy > 0.62 { "bottom-right" } else { "right" }
    } else if cy < 0.38 {
        "top"
    } else if cy > 0.62 {
        "bottom"
    } else {
        "center"
    }
}

/// Formats seconds into `MM:SS` (or `H:MM:SS` for media >= 1 hour).
pub fn format_timestamp(sec: f32) -> String {
    let total = sec.max(0.0).round() as u32;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

fn is_generic_archive(lower: &str) -> bool {
    const EXTS: &[&str] = &[
        ".zip", ".tar", ".tar.gz", ".tgz", ".tar.xz", ".txz", ".tar.bz2", ".tbz2", ".tar.zst",
        ".7z", ".rar", ".gz", ".xz", ".bz2", ".zst",
    ];
    EXTS.iter().any(|e| lower.ends_with(e))
}

fn is_image_ext(lower: &str) -> bool {
    const EXTS: &[&str] = &[
        ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".ppm", ".pgm", ".tif", ".tiff",
        ".heic", ".avif", ".ico",
    ];
    EXTS.iter().any(|e| lower.ends_with(e))
}

fn is_audio_ext(lower: &str) -> bool {
    const EXTS: &[&str] = &[
        ".wav", ".mp3", ".ogg", ".oga", ".flac", ".m4a", ".aac", ".opus", ".wma", ".aiff",
    ];
    EXTS.iter().any(|e| lower.ends_with(e))
}

fn is_video_ext(lower: &str) -> bool {
    const EXTS: &[&str] = &[
        ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".flv", ".wmv", ".mpg", ".mpeg", ".ts",
    ];
    EXTS.iter().any(|e| lower.ends_with(e))
}

fn is_code_ext(lower: &str) -> bool {
    const EXTS: &[&str] = &[
        ".rs", ".py", ".c", ".h", ".cc", ".cpp", ".hpp", ".js", ".mjs", ".cjs", ".ts", ".tsx",
        ".jsx", ".go", ".java", ".kt", ".swift", ".rb", ".php", ".cs", ".sh", ".bash", ".zsh",
        ".sql", ".css", ".scss", ".lua", ".zig", ".nim", ".r", ".jl", ".ex", ".exs", ".hs",
        ".ml", ".scala", ".dart", ".vue", ".svelte", ".dockerfile", ".makefile",
    ];
    EXTS.iter().any(|e| lower.ends_with(e))
        || lower.ends_with("/makefile")
        || lower == "makefile"
        || lower == "dockerfile"
}

fn is_text_ext(lower: &str) -> bool {
    const EXTS: &[&str] = &[
        ".txt", ".md", ".markdown", ".rst", ".org", ".json", ".yaml", ".yml", ".toml", ".ini",
        ".cfg", ".conf", ".csv", ".tsv", ".log", ".env", ".tex", ".bib", ".srt", ".vtt", ".xml",
    ];
    EXTS.iter().any(|e| lower.ends_with(e))
}

fn looks_like_text(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let sample = &bytes[..bytes.len().min(4096)];
    if sample.contains(&0) {
        return false;
    }
    let printable = sample
        .iter()
        .filter(|&&b| b >= 32 || matches!(b, b'\n' | b'\r' | b'\t'))
        .count();
    (printable as f32 / sample.len() as f32) > 0.85
}

fn extract_printable_strings(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut run = String::new();
    for &b in bytes.iter().take(256 * 1024) {
        if (32..127).contains(&b) {
            run.push(b as char);
        } else {
            if run.len() >= 6 {
                out.push_str(&run);
                out.push('\n');
            }
            run.clear();
        }
    }
    if run.len() >= 6 {
        out.push_str(&run);
    }
    out
}
