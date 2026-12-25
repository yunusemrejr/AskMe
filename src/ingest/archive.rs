//! Universal Archive Extractor (Pure-Rust ZIP, TAR, GZIP + Safe Bounded
//! Subprocess Bridge for 7z, XZ, ZST, BZ2, RAR).
//!
//! Enforces strict path sanitization (blocking Zip-Slip `../` traversal) and
//! bounded memory/entry limits so malicious or huge archives never exhaust RAM.

use std::path::Path;
use std::process::Command;

use crate::ingest::deflate::{inflate_gzip, inflate_raw};

/// Maximum decompressed bytes extracted from a single archive entry (32 MB).
pub const MAX_ENTRY_BYTES: usize = 32 * 1024 * 1024;
/// Maximum total decompressed bytes extracted across one archive (96 MB).
pub const MAX_ARCHIVE_TOTAL_BYTES: usize = 96 * 1024 * 1024;
/// Maximum number of inner entries inspected per archive.
pub const MAX_ARCHIVE_ENTRIES: usize = 512;

/// A single extracted member file from an archive.
#[derive(Clone, Debug)]
pub struct ArchiveEntry {
    /// Sanitized relative path inside the archive (forward slashes).
    pub name: String,
    /// Raw file bytes.
    pub data: Vec<u8>,
}

/// Sanitizes an archive entry path to prevent Zip-Slip directory traversal.
pub fn sanitize_entry_name(raw: &str) -> Option<String> {
    let normalized = raw.replace('\\', "/");
    let mut parts = Vec::new();
    for seg in normalized.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            continue;
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

/// Pure-Rust ZIP archive extractor supporting Stored (`0`) and Deflate (`8`).
///
/// Used both for user-dropped `.zip` archives and for OpenXML/ODF/EPUB office
/// document containers (`.docx`, `.pptx`, `.xlsx`, `.odt`, `.odp`, `.epub`).
pub fn extract_zip(bytes: &[u8]) -> Result<Vec<ArchiveEntry>, String> {
    // Find End of Central Directory signature `PK\x05\x06` scanning backwards from EOF
    if bytes.len() < 22 {
        return Err("zip file too small".into());
    }
    let search_start = bytes.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    for i in (search_start..=bytes.len() - 22).rev() {
        if bytes[i..i + 4] == [0x50, 0x4B, 0x05, 0x06] {
            eocd_pos = Some(i);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| "ZIP EOCD signature not found".to_string())?;
    let total_entries = u16::from_le_bytes([bytes[eocd + 10], bytes[eocd + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        bytes[eocd + 16],
        bytes[eocd + 17],
        bytes[eocd + 18],
        bytes[eocd + 19],
    ]) as usize;

    let mut pos = cd_offset;
    let mut entries = Vec::new();
    let mut total_bytes = 0usize;

    for _ in 0..total_entries.min(MAX_ARCHIVE_ENTRIES) {
        if pos + 46 > bytes.len() || bytes[pos..pos + 4] != [0x50, 0x4B, 0x01, 0x02] {
            break;
        }
        let method = u16::from_le_bytes([bytes[pos + 10], bytes[pos + 11]]);
        let comp_size = u32::from_le_bytes([
            bytes[pos + 20],
            bytes[pos + 21],
            bytes[pos + 22],
            bytes[pos + 23],
        ]) as usize;
        let name_len = u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([bytes[pos + 30], bytes[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([bytes[pos + 32], bytes[pos + 33]]) as usize;
        let local_off = u32::from_le_bytes([
            bytes[pos + 42],
            bytes[pos + 43],
            bytes[pos + 44],
            bytes[pos + 45],
        ]) as usize;

        if pos + 46 + name_len > bytes.len() {
            break;
        }
        let raw_name = String::from_utf8_lossy(&bytes[pos + 46..pos + 46 + name_len]).to_string();
        pos += 46 + name_len + extra_len + comment_len;

        // Skip directories and macOS resource forks
        if raw_name.ends_with('/') || raw_name.starts_with("__MACOSX/") {
            continue;
        }
        let Some(clean_name) = sanitize_entry_name(&raw_name) else {
            continue;
        };

        // Locate local file header
        if local_off + 30 > bytes.len() || bytes[local_off..local_off + 4] != [0x50, 0x4B, 0x03, 0x04]
        {
            continue;
        }
        let l_name_len = u16::from_le_bytes([bytes[local_off + 26], bytes[local_off + 27]]) as usize;
        let l_extra_len = u16::from_le_bytes([bytes[local_off + 28], bytes[local_off + 29]]) as usize;
        let data_start = local_off + 30 + l_name_len + l_extra_len;
        let data_end = data_start.saturating_add(comp_size);
        if data_end > bytes.len() {
            continue;
        }
        let raw_data = &bytes[data_start..data_end];

        let remaining = MAX_ARCHIVE_TOTAL_BYTES.saturating_sub(total_bytes);
        let cap = remaining.min(MAX_ENTRY_BYTES);
        if cap == 0 {
            break;
        }

        let decoded = match method {
            0 => {
                if raw_data.len() > cap {
                    continue;
                }
                Ok(raw_data.to_vec())
            }
            8 => inflate_raw(raw_data, cap),
            _ => continue,
        };

        if let Ok(data) = decoded {
            total_bytes += data.len();
            entries.push(ArchiveEntry {
                name: clean_name,
                data,
            });
        }
    }

    Ok(entries)
}

/// Pure-Rust TAR archive extractor (USTAR + GNU LongLink support).
pub fn extract_tar(bytes: &[u8]) -> Result<Vec<ArchiveEntry>, String> {
    let mut pos = 0usize;
    let mut entries = Vec::new();
    let mut total_bytes = 0usize;
    let mut long_name: Option<String> = None;

    while pos + 512 <= bytes.len() && entries.len() < MAX_ARCHIVE_ENTRIES {
        let header = &bytes[pos..pos + 512];
        pos += 512;
        if header.iter().all(|&b| b == 0) {
            break;
        }
        let typeflag = header[156];
        let size = parse_tar_octal(&header[124..136]);
        let padded = (size + 511) & !511;
        if pos + size > bytes.len() {
            break;
        }
        let payload = &bytes[pos..pos + size];
        pos = (pos + padded).min(bytes.len());

        // GNU long filename block
        if typeflag == b'L' {
            let s = String::from_utf8_lossy(payload)
                .trim_end_matches('\0')
                .to_string();
            long_name = Some(s);
            continue;
        }

        // Only regular files (typeflag '0' or '\0')
        if typeflag != b'0' && typeflag != 0 {
            long_name = None;
            continue;
        }

        let name = if let Some(ln) = long_name.take() {
            ln
        } else {
            let prefix = trim_nul(&header[345..500]);
            let base = trim_nul(&header[0..100]);
            if prefix.is_empty() {
                base
            } else {
                format!("{prefix}/{base}")
            }
        };

        let Some(clean_name) = sanitize_entry_name(&name) else {
            continue;
        };
        if size > MAX_ENTRY_BYTES || total_bytes + size > MAX_ARCHIVE_TOTAL_BYTES {
            continue;
        }
        total_bytes += size;
        entries.push(ArchiveEntry {
            name: clean_name,
            data: payload.to_vec(),
        });
    }
    Ok(entries)
}

/// Extracts `.tar.gz` / `.tgz` using pure-Rust GZIP + TAR.
pub fn extract_tar_gz(bytes: &[u8]) -> Result<Vec<ArchiveEntry>, String> {
    let tar_bytes = inflate_gzip(bytes, MAX_ARCHIVE_TOTAL_BYTES)?;
    extract_tar(&tar_bytes)
}

/// Extracts a standalone `.gz` file using pure-Rust GZIP.
pub fn extract_single_gz(path: &Path, bytes: &[u8]) -> Result<Vec<ArchiveEntry>, String> {
    let data = inflate_gzip(bytes, MAX_ENTRY_BYTES)?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("decompressed.txt")
        .to_string();
    Ok(vec![ArchiveEntry { name: stem, data }])
}

/// Safe bounded extraction for exotic archives (`.7z`, `.rar`, `.tar.xz`, `.tar.zst`,
/// `.tar.bz2`, `.xz`, `.zst`, `.bz2`) via host `tar` or `7z` into a private temporary
/// directory that is deleted before returning.
pub fn extract_external_archive(path: &Path) -> Result<Vec<ArchiveEntry>, String> {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    let unique = format!(
        "askme_arc_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let tmp_dir = std::env::temp_dir().join(unique);
    std::fs::create_dir_all(&tmp_dir).map_err(|e| format!("temp dir failed: {e}"))?;

    let ok = if lower.ends_with(".tar.xz")
        || lower.ends_with(".txz")
        || lower.ends_with(".tar.bz2")
        || lower.ends_with(".tbz2")
        || lower.ends_with(".tar.zst")
    {
        Command::new("tar")
            .arg("-xf")
            .arg(path)
            .arg("-C")
            .arg(&tmp_dir)
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    } else if lower.ends_with(".7z") || lower.ends_with(".rar") {
        let out_arg = format!("-o{}", tmp_dir.display());
        Command::new("7z")
            .arg("x")
            .arg("-y")
            .arg("-bd")
            .arg(out_arg)
            .arg(path)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    } else if lower.ends_with(".xz") || lower.ends_with(".bz2") || lower.ends_with(".zst") {
        let tool = if lower.ends_with(".xz") {
            "xz"
        } else if lower.ends_with(".bz2") {
            "bzip2"
        } else {
            "zstd"
        };
        if let Ok(out) = Command::new(tool).arg("-dc").arg(path).output() {
            if out.status.success() && out.stdout.len() <= MAX_ENTRY_BYTES {
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("content")
                    .to_string();
                let _ = std::fs::remove_dir_all(&tmp_dir);
                return Ok(vec![ArchiveEntry {
                    name: stem,
                    data: out.stdout,
                }]);
            }
        }
        false
    } else {
        false
    };

    let mut entries = Vec::new();
    let mut total_bytes = 0usize;
    if ok {
        collect_dir_entries(&tmp_dir, &tmp_dir, &mut entries, &mut total_bytes);
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);

    if !ok && entries.is_empty() {
        return Err(format!("could not extract archive {}", path.display()));
    }
    Ok(entries)
}

fn collect_dir_entries(
    root: &Path,
    cur: &Path,
    out: &mut Vec<ArchiveEntry>,
    total_bytes: &mut usize,
) {
    let Ok(rd) = std::fs::read_dir(cur) else {
        return;
    };
    for entry in rd.flatten() {
        if out.len() >= MAX_ARCHIVE_ENTRIES || *total_bytes >= MAX_ARCHIVE_TOTAL_BYTES {
            break;
        }
        let p = entry.path();
        if p.is_symlink() {
            continue;
        }
        if p.is_dir() {
            collect_dir_entries(root, &p, out, total_bytes);
        } else if p.is_file() {
            if let Ok(meta) = p.metadata() {
                let len = meta.len() as usize;
                if len <= MAX_ENTRY_BYTES && *total_bytes + len <= MAX_ARCHIVE_TOTAL_BYTES {
                    if let Ok(data) = std::fs::read(&p) {
                        if let Ok(rel) = p.strip_prefix(root) {
                            if let Some(clean) = sanitize_entry_name(&rel.to_string_lossy()) {
                                *total_bytes += data.len();
                                out.push(ArchiveEntry { name: clean, data });
                            }
                        }
                    }
                }
            }
        }
    }
}

fn parse_tar_octal(field: &[u8]) -> usize {
    let s = String::from_utf8_lossy(field);
    let trimmed = s.trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace());
    usize::from_str_radix(trimmed, 8).unwrap_or(0)
}

fn trim_nul(field: &[u8]) -> String {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    String::from_utf8_lossy(&field[..end]).to_string()
}
