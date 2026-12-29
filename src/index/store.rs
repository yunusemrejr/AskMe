//! Compact Binary Index Persistence (`AKM3` format, backwards-compatible with `AKM2` and `AKM1`).
//!
//! Serializes all indexed files, Int8 quantized 256-D embeddings (260 bytes/chunk),
//! section text, timestamps, salient bounding boxes, tracked objects, localized
//! `VisualRegion` descriptors (`PatchNet` 32 attrs), `visual_ref`, and audio
//! waveforms with zero serde/JSON overhead.

use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use crate::index::{AskMeIndex, FileEntry, IndexedChunk};
use crate::ml::patch_net::PATCH_ATTRS;
use crate::ml::regions::VisualRegion;
use crate::ml::tensor::{Int8Vec, EMBED_DIM};
use crate::ml::Modality;
use crate::objects::{DetectedObject, TrackSummary};

const MAGIC: &[u8; 4] = b"AKM3";
const VERSION: u32 = 3;
const AKM2_MAGIC: &[u8; 4] = b"AKM2";
const AKM2_VERSION: u32 = 2;
const LEGACY_MAGIC: &[u8; 4] = b"AKM1";
const LEGACY_VERSION: u32 = 1;

const MAX_FILES: usize = 1_000_000;
const MAX_CHUNKS: usize = 5_000_000;
const MAX_TRACKS_PER_FILE: usize = 65_536;
const MAX_OBJECTS_PER_CHUNK: usize = 1_024;
const MAX_REGIONS_PER_CHUNK: usize = 256;
/// A section can be as large as the largest file read into memory (64 MB), and up to
/// three times that when invalid bytes are replaced.
const MAX_STR_BYTES: usize = 256 * 1024 * 1024;
const MAX_WAVEFORM_BARS: usize = 65_536;
const MAX_STEMS_PER_CHUNK: usize = 50_000_000;
/// Cluster ids are distinct `u16` values.
const MAX_CLUSTERS_PER_CHUNK: usize = 65_536;

/// Returns the default user-level index storage path (`~/.local/share/askme/index.akm`).
pub fn default_index_path() -> PathBuf {
    if let Ok(custom) = std::env::var("ASKME_INDEX") {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    let base = std::env::var("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
            PathBuf::from(home).join(".local/share")
        });
    base.join("askme").join("index.akm")
}

/// An index opened by [`load_or_recover`].
pub struct OpenedIndex {
    pub index: AskMeIndex,
    /// Explains what happened when the existing file could not be read. The file is
    /// kept under another name, so saving `index` never destroys it.
    pub notice: Option<String>,
}

/// Opens the index at `path`, starting empty when there is none yet.
///
/// A file that exists but cannot be read (damaged, truncated, or written by a newer
/// version) is moved aside first. Callers save to the same path right after indexing,
/// which would otherwise silently replace everything the user had indexed.
pub fn load_or_recover(path: &Path) -> Result<OpenedIndex, String> {
    if matches!(fs::symlink_metadata(path), Err(e) if e.kind() == ErrorKind::NotFound) {
        return Ok(OpenedIndex {
            index: AskMeIndex::new(),
            notice: None,
        });
    }
    let reason = match load_index(path) {
        Ok(index) => return Ok(OpenedIndex { index, notice: None }),
        Err(e) => e,
    };
    let kept = unused_sibling(path, "unreadable");
    fs::rename(path, &kept).map_err(|e| {
        format!(
            "the index at {} could not be read ({reason}) or set aside ({e})",
            path.display()
        )
    })?;
    Ok(OpenedIndex {
        index: AskMeIndex::new(),
        notice: Some(format!(
            "The index could not be read ({reason}). It was kept as {}. Add your files again to build a new one.",
            kept.display()
        )),
    })
}

/// Returns `<path>.<tag>`, or `<path>.<tag>-2`, `-3`, ... if that name is taken.
fn unused_sibling(path: &Path, tag: &str) -> PathBuf {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    (1..)
        .map(|n| {
            path.with_file_name(if n == 1 {
                format!("{name}.{tag}")
            } else {
                format!("{name}.{tag}-{n}")
            })
        })
        .find(|p| fs::symlink_metadata(p).is_err())
        .expect("unbounded range")
}

/// Removes a half-written temporary index unless the save completed.
struct TempIndex(Option<PathBuf>);
impl Drop for TempIndex {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = fs::remove_file(p);
        }
    }
}

/// Saves an [`AskMeIndex`] atomically and durably (write temp, sync, rename) to `path`.
///
/// The file holds the text of everything indexed, so only its owner may read it.
pub fn save_index(index: &AskMeIndex, path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create index dir failed: {e}"))?;
    }
    // Per-process name: the app and a CLI run may save at the same moment.
    let tmp = path.with_extension(format!("{}.akm.tmp", std::process::id()));
    let mut guard = TempIndex(Some(tmp.clone()));
    {
        let _ = fs::remove_file(&tmp);
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)
            .map_err(|e| format!("create temp index failed: {e}"))?;
        let mut w = BufWriter::new(file);

        w.write_all(MAGIC).map_err(io_err)?;
        write_u32(&mut w, VERSION)?;
        write_u32(&mut w, index.files.len() as u32)?;
        write_u32(&mut w, index.chunks.len() as u32)?;

        for f in &index.files {
            write_str(&mut w, &f.display_name)?;
            write_str(&mut w, &f.source_path)?;
            match &f.archive_member {
                Some(m) => {
                    write_u8(&mut w, 1)?;
                    write_str(&mut w, m)?;
                }
                None => write_u8(&mut w, 0)?,
            }
            write_u8(&mut w, f.modality as u8)?;
            write_u64(&mut w, f.file_size)?;
            write_u64(&mut w, f.mtime)?;
            write_u64(&mut w, f.content_hash)?;
            write_f32(&mut w, f.duration_sec)?;
            write_u32(&mut w, f.waveform.len() as u32)?;
            w.write_all(&f.waveform).map_err(io_err)?;
            // AKM2: compact file-level track summaries (t0/t1 span in seconds).
            write_u32(&mut w, f.tracks.len() as u32)?;
            for tr in &f.tracks {
                write_u16(&mut w, tr.track_id)?;
                write_u8(&mut w, tr.class_id)?;
                write_f32(&mut w, tr.first_sec)?;
                write_f32(&mut w, tr.last_sec)?;
                write_u16(&mut w, tr.hits)?;
                write_f32(&mut w, tr.max_score)?;
            }
        }

        for c in &index.chunks {
            write_u32(&mut w, c.file_id as u32)?;
            write_u8(&mut w, c.modality as u8)?;
            write_str(&mut w, &c.location)?;
            write_str(&mut w, &c.text)?;
            write_f32(&mut w, c.start_sec)?;
            write_f32(&mut w, c.end_sec)?;
            for &b in &c.salient_box {
                write_f32(&mut w, b)?;
            }
            write_f32(&mut w, c.embedding.scale)?;
            let raw_i8: [u8; EMBED_DIM] = c.embedding.data.map(|v| v as u8);
            w.write_all(&raw_i8).map_err(io_err)?;

            write_u32(&mut w, c.stems.len() as u32)?;
            for s in &c.stems {
                write_str(&mut w, s)?;
            }
            write_u32(&mut w, c.clusters.len() as u32)?;
            for &cl in &c.clusters {
                write_u16(&mut w, cl)?;
            }
            // AKM3: compact tracked object detections with u32 count
            // (class u8, conf u8, box 4x u16, track u16, color u8, position u8 = 14 B).
            write_u32(&mut w, c.objects.len().min(MAX_OBJECTS_PER_CHUNK) as u32)?;
            for o in c.objects.iter().take(MAX_OBJECTS_PER_CHUNK) {
                write_u8(&mut w, o.class_id)?;
                write_u8(&mut w, (o.score.clamp(0.0, 1.0) * 255.0).round() as u8)?;
                for &b in &o.bbox {
                    let v = if b.is_finite() { b.clamp(0.0, 1.0) } else { 0.0 };
                    write_u16(&mut w, (v * 65535.0).round() as u16)?;
                }
                write_u16(&mut w, o.track_id)?;
                write_u8(&mut w, o.color)?;
                write_u8(&mut w, o.position)?;
            }
            // AKM3: optional visual_ref string
            match &c.visual_ref {
                Some(vr) => {
                    write_u8(&mut w, 1)?;
                    write_str(&mut w, vr)?;
                }
                None => write_u8(&mut w, 0)?,
            }
            // AKM3: localized VisualRegion descriptors with u32 count
            write_u32(&mut w, c.regions.len().min(MAX_REGIONS_PER_CHUNK) as u32)?;
            for reg in c.regions.iter().take(MAX_REGIONS_PER_CHUNK) {
                for &b in &reg.bbox {
                    let v = if b.is_finite() { b.clamp(0.0, 1.0) } else { 0.0 };
                    write_u16(&mut w, (v * 65535.0).round() as u16)?;
                }
                w.write_all(&reg.attrs).map_err(io_err)?;
                write_u8(&mut w, reg.color)?;
                write_u8(&mut w, reg.position)?;
                write_u8(&mut w, reg.class_id)?;
                write_u8(&mut w, reg.confidence)?;
                write_str(&mut w, &reg.label)?;
            }
        }
        w.flush().map_err(io_err)?;
        // Without this, a power cut after the rename can leave an empty index behind.
        w.get_ref().sync_all().map_err(io_err)?;
    }
    fs::rename(&tmp, path).map_err(|e| format!("atomic index rename failed: {e}"))?;
    guard.0 = None;
    if let Some(dir) = path.parent().and_then(|p| File::open(p).ok()) {
        let _ = dir.sync_all();
    }
    Ok(())
}

/// Loads an [`AskMeIndex`] from `path` and rebuilds fast online BM25+/PPMI stats.
pub fn load_index(path: &Path) -> Result<AskMeIndex, String> {
    let file = File::open(path).map_err(|e| format!("open index failed: {e}"))?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(io_err)?;
    let ver = read_u32(&mut r)?;
    let format_ver: u32 = if &magic == MAGIC && ver == VERSION {
        3
    } else if &magic == AKM2_MAGIC && ver == AKM2_VERSION {
        2
    } else if &magic == LEGACY_MAGIC && ver == LEGACY_VERSION {
        1
    } else {
        return Err(format!("invalid or unsupported index format {:?} v{ver}", magic));
    };

    let num_files = read_u32(&mut r)? as usize;
    let num_chunks = read_u32(&mut r)? as usize;
    if num_files > MAX_FILES || num_chunks > MAX_CHUNKS {
        return Err(format!("index exceeds safety limits ({num_files} files, {num_chunks} chunks)"));
    }

    let mut index = AskMeIndex::new();
    index.files.reserve(num_files.min(4096));
    index.chunks.reserve(num_chunks.min(16_384));

    for id in 0..num_files {
        let display_name = read_str(&mut r)?;
        let source_path = read_str(&mut r)?;
        let has_member = read_u8(&mut r)? != 0;
        let archive_member = if has_member {
            Some(read_str(&mut r)?)
        } else {
            None
        };
        let modality = Modality::from_u8(read_u8(&mut r)?);
        let file_size = read_u64(&mut r)?;
        let mtime = read_u64(&mut r)?;
        let content_hash = read_u64(&mut r)?;
        let duration_sec = read_finite_f32(&mut r, "duration_sec")?;
        if duration_sec < 0.0 {
            return Err("negative duration_sec in index".into());
        }
        let wf_len = read_u32(&mut r)? as usize;
        if wf_len > MAX_WAVEFORM_BARS {
            return Err(format!("waveform length {wf_len} exceeds cap"));
        }
        let mut waveform = vec![0u8; wf_len];
        r.read_exact(&mut waveform).map_err(io_err)?;
        let mut tracks = Vec::new();
        if format_ver >= 2 {
            let tr_cnt = read_u32(&mut r)? as usize;
            if tr_cnt > MAX_TRACKS_PER_FILE {
                return Err(format!("track count {tr_cnt} exceeds cap"));
            }
            tracks.reserve(tr_cnt.min(1024));
            for _ in 0..tr_cnt {
                let track_id = read_u16(&mut r)?;
                let class_id = read_u8(&mut r)?;
                let first_sec = read_finite_f32(&mut r, "track.first_sec")?;
                let last_sec = read_finite_f32(&mut r, "track.last_sec")?;
                let hits = read_u16(&mut r)?;
                let max_score = read_finite_f32(&mut r, "track.max_score")?.clamp(0.0, 1.0);
                tracks.push(TrackSummary {
                    track_id,
                    class_id,
                    first_sec,
                    last_sec,
                    hits,
                    max_score,
                });
            }
        }

        index.files.push(FileEntry {
            id,
            display_name,
            source_path,
            archive_member,
            modality,
            file_size,
            mtime,
            content_hash,
            duration_sec,
            waveform,
            tracks,
        });
    }

    for id in 0..num_chunks {
        let file_id = read_u32(&mut r)? as usize;
        if file_id >= num_files {
            return Err(format!("chunk {id} has out-of-range file_id {file_id} >= {num_files}"));
        }
        let modality = Modality::from_u8(read_u8(&mut r)?);
        let location = read_str(&mut r)?;
        let text = read_str(&mut r)?;
        let start_sec = read_finite_f32(&mut r, "chunk.start_sec")?;
        let end_sec = read_finite_f32(&mut r, "chunk.end_sec")?;
        let mut salient_box = [0.0f32; 4];
        for b in &mut salient_box {
            *b = read_finite_f32(&mut r, "chunk.salient_box")?.clamp(0.0, 1.0);
        }
        let scale = read_finite_f32(&mut r, "embedding.scale")?;
        let mut raw_u8 = [0u8; EMBED_DIM];
        r.read_exact(&mut raw_u8).map_err(io_err)?;
        let data = raw_u8.map(|b| b as i8);

        // Every count read here must match what `save_index` wrote: reading fewer items
        // than were stored would shift everything after them.
        let stem_cnt = read_u32(&mut r)? as usize;
        if stem_cnt > MAX_STEMS_PER_CHUNK {
            return Err(format!("stem count {stem_cnt} exceeds cap"));
        }
        let mut stems = Vec::with_capacity(stem_cnt.min(512));
        for _ in 0..stem_cnt {
            stems.push(read_str(&mut r)?);
        }
        let cl_cnt = read_u32(&mut r)? as usize;
        if cl_cnt > MAX_CLUSTERS_PER_CHUNK {
            return Err(format!("cluster count {cl_cnt} exceeds cap"));
        }
        let mut clusters = Vec::with_capacity(cl_cnt);
        for _ in 0..cl_cnt {
            clusters.push(read_u16(&mut r)?);
        }
        let mut objects = Vec::new();
        if format_ver >= 2 {
            let obj_cnt = if format_ver >= 3 {
                read_u32(&mut r)? as usize
            } else {
                read_u16(&mut r)? as usize
            };
            if obj_cnt > MAX_OBJECTS_PER_CHUNK {
                return Err(format!("object count {obj_cnt} exceeds cap"));
            }
            objects.reserve(obj_cnt);
            for _ in 0..obj_cnt {
                let class_id = read_u8(&mut r)?;
                let score = (read_u8(&mut r)? as f32) / 255.0;
                let mut bbox = [0.0f32; 4];
                for b in &mut bbox {
                    *b = (read_u16(&mut r)? as f32) / 65535.0;
                }
                let track_id = read_u16(&mut r)?;
                let color = read_u8(&mut r)?;
                let position = read_u8(&mut r)?;
                objects.push(DetectedObject {
                    class_id,
                    score,
                    bbox,
                    track_id,
                    color,
                    position,
                });
            }
        }
        let mut visual_ref = None;
        let mut regions = Vec::new();
        if format_ver >= 3 {
            let has_vr = read_u8(&mut r)? != 0;
            if has_vr {
                visual_ref = Some(read_str(&mut r)?);
            }
            let reg_cnt = read_u32(&mut r)? as usize;
            if reg_cnt > MAX_REGIONS_PER_CHUNK {
                return Err(format!("region count {reg_cnt} exceeds cap"));
            }
            regions.reserve(reg_cnt);
            for _ in 0..reg_cnt {
                let mut bbox = [0.0f32; 4];
                for b in &mut bbox {
                    *b = (read_u16(&mut r)? as f32) / 65535.0;
                }
                let mut attrs = [0u8; PATCH_ATTRS];
                r.read_exact(&mut attrs).map_err(io_err)?;
                let color = read_u8(&mut r)?;
                let position = read_u8(&mut r)?;
                let class_id = read_u8(&mut r)?;
                let confidence = read_u8(&mut r)?;
                let label = read_str(&mut r)?;
                regions.push(VisualRegion {
                    bbox,
                    attrs,
                    color,
                    position,
                    class_id,
                    confidence,
                    label,
                });
            }
        }

        index.chunks.push(IndexedChunk {
            id,
            file_id,
            modality,
            location,
            text,
            start_sec,
            end_sec,
            salient_box,
            objects,
            regions,
            visual_ref,
            embedding: Int8Vec { data, scale },
            stems,
            clusters,
        });
    }

    index.rebuild_online_stats();
    Ok(index)
}

fn io_err(e: std::io::Error) -> String {
    format!("index IO error: {e}")
}

fn write_u8<W: Write>(w: &mut W, v: u8) -> Result<(), String> {
    w.write_all(&[v]).map_err(io_err)
}
fn write_u16<W: Write>(w: &mut W, v: u16) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(io_err)
}
fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(io_err)
}
fn write_u64<W: Write>(w: &mut W, v: u64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(io_err)
}
fn write_f32<W: Write>(w: &mut W, v: f32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(io_err)
}
fn write_str<W: Write>(w: &mut W, s: &str) -> Result<(), String> {
    let b = s.as_bytes();
    write_u32(w, b.len() as u32)?;
    w.write_all(b).map_err(io_err)
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(io_err)?;
    Ok(b[0])
}
fn read_u16<R: Read>(r: &mut R) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(io_err)?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(io_err)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(io_err)?;
    Ok(u64::from_le_bytes(b))
}
fn read_finite_f32<R: Read>(r: &mut R, field: &str) -> Result<f32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(io_err)?;
    let v = f32::from_le_bytes(b);
    if !v.is_finite() {
        return Err(format!("non-finite float in index field {field}"));
    }
    Ok(v)
}
fn read_str<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u32(r)? as usize;
    if len > MAX_STR_BYTES {
        return Err(format!("string length {len} exceeds safety cap"));
    }
    // Grows as data arrives, so a damaged length cannot allocate memory by itself.
    let mut buf = Vec::with_capacity(len.min(4096));
    r.take(len as u64).read_to_end(&mut buf).map_err(io_err)?;
    if buf.len() != len {
        return Err("index ends in the middle of a text".into());
    }
    Ok(String::from_utf8_lossy(&buf).to_string())
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::DetectedObject;
    use std::io::Write;

    fn sample_index() -> AskMeIndex {
        use crate::index::{FileEntry, IndexedChunk};
        use crate::objects::TrackSummary;
        let mut idx = AskMeIndex::new();
        idx.files.push(FileEntry {
            id: 0,
            display_name: "clip.mp4".into(),
            source_path: "/tmp/clip.mp4".into(),
            archive_member: None,
            modality: Modality::Video,
            file_size: 1234,
            mtime: 42,
            content_hash: 7,
            duration_sec: 12.0,
            waveform: vec![1, 2, 3, 4],
            tracks: vec![TrackSummary {
                track_id: 3,
                class_id: 0,
                first_sec: 0.25,
                last_sec: 4.5,
                hits: 4,
                max_score: 0.9,
            }],
        });
        idx.chunks.push(IndexedChunk {
            id: 0,
            file_id: 0,
            modality: Modality::Video,
            location: "00:01".into(),
            text: "scene".into(),
            start_sec: 1.0,
            end_sec: 2.0,
            salient_box: [0.1, 0.2, 0.3, 0.4],
            objects: vec![DetectedObject {
                class_id: 2,
                score: 0.876,
                bbox: [0.1, 0.2, 0.5, 0.7],
                track_id: 3,
                color: 0,
                position: 1,
            }],
            regions: vec![VisualRegion {
                bbox: [0.2, 0.1, 0.4, 0.3],
                attrs: {
                    let mut a = [0u8; PATCH_ATTRS];
                    a[0] = 240;
                    a[10] = 220;
                    a
                },
                color: 8,
                position: 1,
                class_id: 255,
                confidence: 210,
                label: "metallic foil icon".into(),
            }],
            visual_ref: Some("video_time:1.00".into()),
            embedding: Int8Vec {
                data: [3i8; EMBED_DIM],
                scale: 0.01,
            },
            stems: vec!["scene".into()],
            clusters: vec![5],
        });
        idx
    }

    #[test]
    fn akm3_roundtrip_preserves_tracks_objects_regions_and_visual_ref() {
        let idx = sample_index();
        let dir = std::env::temp_dir().join(format!("askme_store_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("idx.akm");
        save_index(&idx, &path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..4], b"AKM3");
        let loaded = load_index(&path).unwrap();
        assert_eq!(loaded.files.len(), 1);
        assert_eq!(loaded.files[0].tracks.len(), 1);
        assert_eq!(loaded.files[0].tracks[0].track_id, 3);
        assert!((loaded.files[0].tracks[0].last_sec - 4.5).abs() < 1e-5);
        assert_eq!(loaded.chunks.len(), 1);
        let o = &loaded.chunks[0].objects[0];
        assert_eq!(o.class_id, 2);
        assert_eq!(o.track_id, 3);
        assert_eq!(o.color, 0);
        assert_eq!(o.position, 1);
        assert!((o.score - 0.876).abs() < 0.01);
        assert!((o.bbox[2] - 0.5).abs() < 1e-3);
        assert!((o.bbox[3] - 0.7).abs() < 1e-3);
        assert_eq!(loaded.chunks[0].visual_ref.as_deref(), Some("video_time:1.00"));
        assert_eq!(loaded.chunks[0].regions.len(), 1);
        let reg = &loaded.chunks[0].regions[0];
        assert_eq!(reg.attrs[0], 240);
        assert_eq!(reg.attrs[10], 220);
        assert_eq!(reg.label, "metallic foil icon");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("askme_store_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn unreadable_index_is_kept_and_never_overwritten() {
        let dir = temp_dir("recover");
        let path = dir.join("idx.akm");
        assert!(load_or_recover(&path).unwrap().notice.is_none(), "no index yet is normal");

        save_index(&sample_index(), &path).unwrap();
        assert_eq!(load_or_recover(&path).unwrap().index.files.len(), 1);

        // Damage it twice: each unreadable file must survive under its own name.
        let mut damaged = std::fs::read(&path).unwrap();
        damaged.truncate(damaged.len() / 2);
        for kept in ["idx.akm.unreadable", "idx.akm.unreadable-2"] {
            std::fs::write(&path, &damaged).unwrap();
            let opened = load_or_recover(&path).unwrap();
            assert!(opened.index.files.is_empty());
            assert!(opened.notice.unwrap().contains(kept));
            save_index(&opened.index, &path).unwrap();
            assert_eq!(std::fs::read(dir.join(kept)).unwrap(), damaged);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sections_with_many_words_do_not_corrupt_what_follows() {
        // One minified JSON file is enough to get a section like this.
        let mut idx = sample_index();
        idx.files[0].waveform = vec![7; 5000];
        let mut big = idx.chunks[0].clone();
        big.stems = (0..20_000).map(|i| format!("word{i}")).collect();
        big.clusters = (0..2_000).collect();
        big.text = "x".repeat(17 * 1024 * 1024);
        idx.chunks.insert(0, big);

        let dir = temp_dir("many_words");
        let path = dir.join("idx.akm");
        save_index(&idx, &path).unwrap();
        let loaded = load_index(&path).unwrap();
        assert_eq!(loaded.files[0].waveform.len(), 5000);
        assert_eq!(loaded.chunks[0].stems.len(), 20_000);
        assert_eq!(loaded.chunks[0].clusters.len(), 2_000);
        assert_eq!(loaded.chunks[1].text, "scene");
        assert_eq!(loaded.chunks[1].regions[0].label, "metallic foil icon");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn saved_index_is_private_and_leaves_no_temp_files() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("private");
        let path = dir.join("idx.akm");
        save_index(&sample_index(), &path).unwrap();
        // An index written by an earlier version tightens on the next save.
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        save_index(&sample_index(), &path).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);

        // A failed save must clean up and keep the previous index.
        let blocked = dir.join("dir.akm");
        std::fs::create_dir_all(blocked.join("x")).unwrap();
        assert!(save_index(&sample_index(), &blocked).is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_akm2_file_loads_cleanly() {
        let dir = std::env::temp_dir().join(format!("askme_store_akm2_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("legacy2.akm");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(b"AKM2").unwrap();
            f.write_all(&2u32.to_le_bytes()).unwrap();
            f.write_all(&1u32.to_le_bytes()).unwrap(); // files
            f.write_all(&1u32.to_le_bytes()).unwrap(); // chunks
            let s = b"v2.mp4";
            f.write_all(&(s.len() as u32).to_le_bytes()).unwrap();
            f.write_all(s).unwrap();
            let sp = b"/tmp/v2.mp4";
            f.write_all(&(sp.len() as u32).to_le_bytes()).unwrap();
            f.write_all(sp).unwrap();
            f.write_all(&[0u8, 5u8]).unwrap(); // no member, Video
            f.write_all(&10u64.to_le_bytes()).unwrap();
            f.write_all(&20u64.to_le_bytes()).unwrap();
            f.write_all(&30u64.to_le_bytes()).unwrap();
            f.write_all(&5.0f32.to_le_bytes()).unwrap();
            f.write_all(&0u32.to_le_bytes()).unwrap(); // waveform
            f.write_all(&0u32.to_le_bytes()).unwrap(); // tracks
            // chunk
            f.write_all(&0u32.to_le_bytes()).unwrap(); // file_id
            f.write_all(&[5u8]).unwrap(); // Video
            let loc = b"00:01";
            f.write_all(&(loc.len() as u32).to_le_bytes()).unwrap();
            f.write_all(loc).unwrap();
            let txt = b"clip";
            f.write_all(&(txt.len() as u32).to_le_bytes()).unwrap();
            f.write_all(txt).unwrap();
            f.write_all(&1.0f32.to_le_bytes()).unwrap();
            f.write_all(&2.0f32.to_le_bytes()).unwrap();
            for _ in 0..4 {
                f.write_all(&0.0f32.to_le_bytes()).unwrap();
            }
            f.write_all(&0.01f32.to_le_bytes()).unwrap();
            f.write_all(&[0u8; EMBED_DIM]).unwrap();
            f.write_all(&0u32.to_le_bytes()).unwrap();
            f.write_all(&0u32.to_le_bytes()).unwrap();
            f.write_all(&0u16.to_le_bytes()).unwrap(); // u16 object count in AKM2
        }
        let loaded = load_index(&path).unwrap();
        assert_eq!(loaded.files.len(), 1);
        assert_eq!(loaded.chunks.len(), 1);
        assert!(loaded.chunks[0].regions.is_empty());
        assert!(loaded.chunks[0].visual_ref.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_akm1_file_loads_with_empty_objects_and_tracks() {
        // Build a minimal AKM1 file by hand using the old layout.
        let dir = std::env::temp_dir().join(format!("askme_store_legacy_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("legacy.akm");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(b"AKM1").unwrap();
            f.write_all(&1u32.to_le_bytes()).unwrap();
            f.write_all(&1u32.to_le_bytes()).unwrap(); // files
            f.write_all(&1u32.to_le_bytes()).unwrap(); // chunks
            // file
            let s = b"old.txt";
            f.write_all(&(s.len() as u32).to_le_bytes()).unwrap();
            f.write_all(s).unwrap();
            let sp = b"/tmp/old.txt";
            f.write_all(&(sp.len() as u32).to_le_bytes()).unwrap();
            f.write_all(sp).unwrap();
            f.write_all(&[0u8]).unwrap(); // no archive member
            f.write_all(&[0u8]).unwrap(); // Text modality
            f.write_all(&0u64.to_le_bytes()).unwrap();
            f.write_all(&0u64.to_le_bytes()).unwrap();
            f.write_all(&0u64.to_le_bytes()).unwrap();
            f.write_all(&0f32.to_le_bytes()).unwrap();
            f.write_all(&0u32.to_le_bytes()).unwrap(); // waveform len 0
            // chunk
            f.write_all(&0u32.to_le_bytes()).unwrap(); // file_id
            f.write_all(&[0u8]).unwrap(); // modality
            let loc = b"p1";
            f.write_all(&(loc.len() as u32).to_le_bytes()).unwrap();
            f.write_all(loc).unwrap();
            let txt = b"hello";
            f.write_all(&(txt.len() as u32).to_le_bytes()).unwrap();
            f.write_all(txt).unwrap();
            f.write_all(&0f32.to_le_bytes()).unwrap();
            f.write_all(&0f32.to_le_bytes()).unwrap();
            for _ in 0..4 {
                f.write_all(&0f32.to_le_bytes()).unwrap();
            }
            f.write_all(&0f32.to_le_bytes()).unwrap(); // scale
            let vec = [0u8; EMBED_DIM];
            f.write_all(&vec).unwrap();
            f.write_all(&0u32.to_le_bytes()).unwrap(); // stems
            f.write_all(&0u32.to_le_bytes()).unwrap(); // clusters
        }
        let loaded = load_index(&path).unwrap();
        assert_eq!(loaded.files.len(), 1);
        assert_eq!(loaded.chunks.len(), 1);
        assert!(loaded.files[0].tracks.is_empty());
        assert!(loaded.chunks[0].objects.is_empty());
        assert_eq!(loaded.chunks[0].text, "hello");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
