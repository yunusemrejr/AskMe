//! Universal Archive Extractor (Pure-Rust ZIP, TAR, GZIP + Safe Bounded
//! Subprocess Bridge for 7z, XZ, ZST, BZ2, RAR).
//!
//! Enforces strict path sanitization (blocking Zip-Slip `../` traversal) and
//! bounded memory/entry limits so malicious or huge archives never exhaust RAM.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::ingest::deflate::{inflate_gzip, inflate_raw};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn is_unsafe_raw_archive_path(raw: &str) -> bool {
    if raw.is_empty() || raw.contains('\0') {
        return true;
    }
    let normalized = raw.replace('\\', "/");
    if normalized.starts_with('/') {
        return true;
    }
    // Reject Windows drive prefixes like "C:"
    let b = normalized.as_bytes();
    if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
        return true;
    }
    normalized.split('/').any(|seg| seg == "..")
}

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

/// Extracts any supported archive, choosing the extractor by file extension.
pub fn extract_archive(path: &Path) -> Option<Vec<ArchiveEntry>> {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    let read = || std::fs::read(path).ok();
    if lower.ends_with(".zip") {
        extract_zip(&read()?).ok()
    } else if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        extract_tar_gz(&read()?).ok()
    } else if lower.ends_with(".tar") {
        extract_tar(&read()?).ok()
    } else if lower.ends_with(".gz") {
        extract_single_gz(path, &read()?).ok()
    } else {
        extract_external_archive(path).ok()
    }
}

/// Safe bounded extraction for exotic archives (`.7z`, `.rar`, `.tar.xz`, `.tar.zst`,
/// `.tar.bz2`, `.xz`, `.zst`, `.bz2`) via host `tar` or `7z` into a private temporary
/// directory that is deleted before returning.
pub fn extract_external_archive(path: &Path) -> Result<Vec<ArchiveEntry>, String> {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let unique = format!("askme_arc_{}_{}_{}", std::process::id(), seq, nanos);
    let tmp_dir = std::env::temp_dir().join(unique);
    std::fs::create_dir_all(&tmp_dir).map_err(|e| format!("temp dir failed: {e}"))?;
    let _guard = TempDirGuard(tmp_dir.clone());

    let ok = if lower.ends_with(".tar.xz")
        || lower.ends_with(".txz")
        || lower.ends_with(".tar.bz2")
        || lower.ends_with(".tbz2")
        || lower.ends_with(".tar.zst")
    {
        // Pre-scan archive listing with streaming caps before extracting.
        let safe_names = list_safe_tar_entries(path)?;
        if safe_names.is_empty() {
            return Ok(Vec::new());
        }
        extract_tar_selected(path, &tmp_dir, &safe_names)
    } else if lower.ends_with(".7z") || lower.ends_with(".rar") {
        // Pre-scan 7z listing enforcing entry, per-file, and total byte caps,
        // and rejecting symlinks, path traversal (`..`), and absolute paths.
        let safe_names = list_safe_7z_entries(path)?;
        if safe_names.is_empty() {
            return Ok(Vec::new());
        }
        extract_7z_selected(path, &tmp_dir, &safe_names)
    } else if lower.ends_with(".xz") || lower.ends_with(".bz2") || lower.ends_with(".zst") {
        let tool = if lower.ends_with(".xz") {
            "xz"
        } else if lower.ends_with(".bz2") {
            "bzip2"
        } else {
            "zstd"
        };
        let data = run_stdout_capped(tool, &["-dc"], path, MAX_ENTRY_BYTES)?;
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("content")
            .to_string();
        return Ok(vec![ArchiveEntry { name: stem, data }]);
    } else {
        false
    };

    let mut entries = Vec::new();
    let mut total_bytes = 0usize;
    if ok {
        collect_dir_entries(&tmp_dir, &tmp_dir, &mut entries, &mut total_bytes);
    }

    if !ok && entries.is_empty() {
        return Err(format!("could not extract archive {}", path.display()));
    }
    Ok(entries)
}

fn run_stdout_capped(tool: &str, args: &[&str], path: &Path, max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut child = Command::new(tool)
        .args(args)
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("{tool} spawn failed: {e}"))?;
    let mut data = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        let limit = (max_bytes as u64).saturating_add(1);
        stdout
            .take(limit)
            .read_to_end(&mut data)
            .map_err(|e| format!("{tool} read failed: {e}"))?;
    }
    if data.len() > max_bytes {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!("{tool} output exceeds {max_bytes} byte safety limit"));
    }
    let status = child.wait().map_err(|e| format!("{tool} wait failed: {e}"))?;
    if !status.success() {
        return Err(format!("{tool} failed on {}", path.display()));
    }
    Ok(data)
}

fn list_safe_tar_entries(path: &Path) -> Result<Vec<String>, String> {
    let mut child = Command::new("tar")
        .args(["-tvf"])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("tar list failed: {e}"))?;

    let mut names = Vec::new();
    let mut total_bytes = 0usize;
    if let Some(stdout) = child.stdout.take() {
        let reader = BufReader::new(stdout);
        for line_res in reader.lines().take(MAX_ARCHIVE_ENTRIES * 8) {
            let Ok(line) = line_res else { break };
            let trimmed = line.trim_start();
            // Regular files in `tar -tvf` begin with '-'. Skip dirs ('d'), symlinks ('l'), hardlinks ('h'), devices.
            if !trimmed.starts_with('-') {
                continue;
            }
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() < 6 {
                continue;
            }
            let size = parts[2].parse::<usize>().unwrap_or(usize::MAX);
            // Extract path after the timestamp token (YYYY-MM-DD HH:MM <path>)
            let Some(name_start) = find_tar_tvf_name(&line) else {
                continue;
            };
            let raw_name = name_start.to_string();
            if is_unsafe_raw_archive_path(&raw_name) {
                continue;
            }
            if size > MAX_ENTRY_BYTES || total_bytes.saturating_add(size) > MAX_ARCHIVE_TOTAL_BYTES {
                continue;
            }
            total_bytes += size;
            names.push(raw_name);
            if names.len() >= MAX_ARCHIVE_ENTRIES {
                break;
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    Ok(names)
}

fn find_tar_tvf_name(line: &str) -> Option<&str> {
    // Typical GNU/BSD format: "-rw-r--r-- user/group   1234 2025-01-01 12:34 path/to/file"
    let mut ws = false;
    let mut col = 0usize;
    for (idx, ch) in line.char_indices() {
        if ch.is_whitespace() {
            ws = true;
        } else if ws {
            col += 1;
            ws = false;
            if col == 5 {
                return Some(&line[idx..]);
            }
        }
    }
    None
}

fn extract_tar_selected(path: &Path, tmp_dir: &Path, safe_names: &[String]) -> bool {
    let mut child = match Command::new("tar")
        .args([
            "--no-same-owner",
            "--no-same-permissions",
            "--verbatim-files-from",
            "-T",
            "-",
            "-xf",
        ])
        .arg(path)
        .arg("-C")
        .arg(tmp_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return false,
    };
    if let Some(mut stdin) = child.stdin.take() {
        for name in safe_names {
            let _ = writeln!(stdin, "{name}");
        }
    }
    child.wait().map(|s| s.success()).unwrap_or(false)
}

fn list_safe_7z_entries(path: &Path) -> Result<Vec<String>, String> {
    let mut child = Command::new("7z")
        .args(["l", "-slt", "-bd", "--"])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("7z list failed: {e}"))?;

    let mut names = Vec::new();
    let mut total_bytes = 0usize;
    let mut in_entries = false;
    let mut cur_path: Option<String> = None;
    let mut cur_size: usize = 0;
    let mut cur_is_dir = false;
    let mut cur_is_symlink = false;

    let flush = |cur_path: &mut Option<String>,
                 cur_size: &mut usize,
                 cur_is_dir: &mut bool,
                 cur_is_symlink: &mut bool,
                 total_bytes: &mut usize,
                 names: &mut Vec<String>| {
        if let Some(p) = cur_path.take() {
            if !*cur_is_dir
                && !*cur_is_symlink
                && !is_unsafe_raw_archive_path(&p)
                && *cur_size <= MAX_ENTRY_BYTES
                && total_bytes.saturating_add(*cur_size) <= MAX_ARCHIVE_TOTAL_BYTES
                && names.len() < MAX_ARCHIVE_ENTRIES
            {
                *total_bytes += *cur_size;
                names.push(p);
            }
        }
        *cur_size = 0;
        *cur_is_dir = false;
        *cur_is_symlink = false;
    };

    if let Some(stdout) = child.stdout.take() {
        let reader = BufReader::new(stdout);
        for line_res in reader.lines().take(MAX_ARCHIVE_ENTRIES * 32) {
            let Ok(line) = line_res else { break };
            if line.starts_with("----------") {
                in_entries = true;
                continue;
            }
            if !in_entries {
                continue;
            }
            if line.trim().is_empty() {
                flush(
                    &mut cur_path,
                    &mut cur_size,
                    &mut cur_is_dir,
                    &mut cur_is_symlink,
                    &mut total_bytes,
                    &mut names,
                );
                if names.len() >= MAX_ARCHIVE_ENTRIES {
                    break;
                }
                continue;
            }
            if let Some(v) = line.strip_prefix("Path = ") {
                cur_path = Some(v.to_string());
            } else if let Some(v) = line.strip_prefix("Size = ") {
                cur_size = v.trim().parse::<usize>().unwrap_or(usize::MAX);
            } else if let Some(v) = line.strip_prefix("Folder = ") {
                cur_is_dir = v.trim() == "+";
            } else if let Some(v) = line.strip_prefix("Attributes = ") {
                let t = v.trim();
                if t.starts_with('l') || t.contains('D') || t.contains('l') {
                    // Check Unix symlink bit (starts with 'l') or dir ('D')
                    if t.starts_with('l') || t.starts_with('d') || t.contains(" D") {
                        cur_is_symlink = t.starts_with('l');
                        if t.starts_with('d') {
                            cur_is_dir = true;
                        }
                    }
                }
            } else if let Some(v) = line.strip_prefix("Symbolic Link = ") {
                if !v.trim().is_empty() {
                    cur_is_symlink = true;
                }
            }
        }
        flush(
            &mut cur_path,
            &mut cur_size,
            &mut cur_is_dir,
            &mut cur_is_symlink,
            &mut total_bytes,
            &mut names,
        );
    }
    let _ = child.kill();
    let _ = child.wait();
    Ok(names)
}

fn extract_7z_selected(path: &Path, tmp_dir: &Path, safe_names: &[String]) -> bool {
    let list_path = tmp_dir.with_extension("list");
    let content = safe_names.join("\n");
    if std::fs::write(&list_path, content).is_err() {
        return false;
    }
    let out_arg = format!("-o{}", tmp_dir.display());
    let list_arg = format!("@{}", list_path.display());
    let ok = Command::new("7z")
        .args(["x", "-y", "-bd", "-snl", &out_arg, "--"])
        .arg(path)
        .arg(&list_arg)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    let _ = std::fs::remove_file(&list_path);
    ok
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
        let Ok(sym_meta) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        if sym_meta.file_type().is_symlink() {
            continue;
        }
        if sym_meta.is_dir() {
            collect_dir_entries(root, &p, out, total_bytes);
        } else if sym_meta.is_file() {
            let len = sym_meta.len() as usize;
            if len <= MAX_ENTRY_BYTES && total_bytes.saturating_add(len) <= MAX_ARCHIVE_TOTAL_BYTES {
                if let Ok(rel) = p.strip_prefix(root) {
                    let rel_str = rel.to_string_lossy();
                    if is_unsafe_raw_archive_path(&rel_str) {
                        continue;
                    }
                    if let Some(clean) = sanitize_entry_name(&rel_str) {
                        if let Ok(data) = std::fs::read(&p) {
                            if data.len() <= MAX_ENTRY_BYTES
                                && total_bytes.saturating_add(data.len()) <= MAX_ARCHIVE_TOTAL_BYTES
                            {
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
