//! Universal Document & Source Code Parsers with Semantic Section Chunking.
//!
//! Natively extracts structured sections (paragraphs, pages, slides, sheets,
//! functions/blocks) with zero external Rust crates:
//! - **Office OpenXML**: `.docx` (Word), `.pptx` (PowerPoint + speaker notes), `.xlsx` (Excel)
//! - **OpenDocument**: `.odt`, `.odp`, `.ods`
//! - **E-Books & Web**: `.epub`, `.html`, `.htm`, `.xml`, `.svg`, `.rtf`
//! - **PDF**: Pure-Rust `FlateDecode` + `BT/ET` text-operator parser with
//!   automatic `pdftotext -layout` fallback for CID/CMap-encoded PDFs
//! - **Markdown, Plain Text, Logs, CSV, JSON, YAML, TOML**
//! - **35+ Programming Languages** split at function/class/struct/impl boundaries

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::ingest::archive::{extract_zip, sanitize_entry_name};
use crate::ingest::deflate::inflate_zlib;
use crate::ingest::media::{decode_image_bytes, run_tesseract_file};
use crate::ml::vision_net::RgbImage;

static DOC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_doc_temp(prefix: &str, ext: &str) -> PathBuf {
    let seq = DOC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    if ext.is_empty() {
        std::env::temp_dir().join(format!("{prefix}_{}_{seq}_{nanos}", std::process::id()))
    } else {
        std::env::temp_dir().join(format!("{prefix}_{}_{seq}_{nanos}.{ext}", std::process::id()))
    }
}

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// An embedded image or rendered page visual extracted from a document.
#[derive(Clone, Debug)]
pub struct DocumentVisual {
    /// Human-readable location (`"Page 2 (Visual)"`, `"Slide Image · image1.png"`).
    pub location: String,
    /// Stable reference to the source asset (`"pdf_page:2"`, `"zip_entry:ppt/media/image1.png"`, `"local_img:/path"`).
    pub visual_ref: String,
    /// Decoded RGB visual ready for `VisionNet`, `TinyDet`, and `PatchNet`.
    pub image: RgbImage,
    /// Optional caption / alt-text / filename hint.
    pub caption_hint: String,
}

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// A logical, user-navigable section extracted from a document or code file.
#[derive(Clone, Debug)]
pub struct DocSection {
    /// Human-readable location label (`"Slide 3"`, `"Page 2"`, `"L42–L78"`, `"§4"`).
    pub label: String,
    /// Section text content.
    pub text: String,
    /// 1-based start line (for source code / text navigation).
    pub line_start: usize,
    /// 1-based end line.
    pub line_end: usize,
}

/// Extracts structured sections from a `.docx` file (ZIP + `word/document.xml`).
pub fn extract_docx(bytes: &[u8]) -> Result<Vec<DocSection>, String> {
    let entries = extract_zip(bytes)?;
    let doc_xml = entries
        .iter()
        .find(|e| e.name == "word/document.xml")
        .ok_or_else(|| "DOCX missing word/document.xml".to_string())?;
    let xml = String::from_utf8_lossy(&doc_xml.data);
    let paragraphs = extract_xml_paragraphs(&xml, "w:p", "w:t");
    Ok(group_paragraphs_into_sections(&paragraphs, "Section"))
}

/// Extracts slide-by-slide sections (plus speaker notes!) from a `.pptx` file.
pub fn extract_pptx(bytes: &[u8]) -> Result<Vec<DocSection>, String> {
    let entries = extract_zip(bytes)?;
    let mut slides: Vec<(usize, String)> = Vec::new();
    let mut notes: HashMap<usize, String> = HashMap::new();

    for e in &entries {
        if let Some(num) = parse_numbered_xml(&e.name, "ppt/slides/slide", ".xml") {
            let xml = String::from_utf8_lossy(&e.data);
            let paras = extract_xml_paragraphs(&xml, "a:p", "a:t");
            let text = paras.join("\n");
            if !text.trim().is_empty() {
                slides.push((num, text));
            }
        } else if let Some(num) = parse_numbered_xml(&e.name, "ppt/notesSlides/notesSlide", ".xml") {
            let xml = String::from_utf8_lossy(&e.data);
            let paras = extract_xml_paragraphs(&xml, "a:p", "a:t");
            let text = paras.join("\n");
            if !text.trim().is_empty() {
                notes.insert(num, text);
            }
        }
    }

    slides.sort_by_key(|(n, _)| *n);
    let mut sections = Vec::new();
    for (num, mut text) in slides {
        if let Some(note) = notes.get(&num) {
            text.push_str("\n\n[Speaker Notes]\n");
            text.push_str(note);
        }
        let line_cnt = text.lines().count().max(1);
        sections.push(DocSection {
            label: format!("Slide {num}"),
            text,
            line_start: 1,
            line_end: line_cnt,
        });
    }
    Ok(sections)
}

/// Extracts sheet-by-sheet tabular rows from an `.xlsx` workbook.
pub fn extract_xlsx(bytes: &[u8]) -> Result<Vec<DocSection>, String> {
    let entries = extract_zip(bytes)?;
    let mut shared_strings = Vec::new();
    if let Some(ss) = entries.iter().find(|e| e.name == "xl/sharedStrings.xml") {
        let xml = String::from_utf8_lossy(&ss.data);
        shared_strings = extract_xlsx_shared_strings(&xml);
    }

    let mut sheets: Vec<(usize, &crate::ingest::archive::ArchiveEntry)> = entries
        .iter()
        .filter_map(|e| {
            parse_numbered_xml(&e.name, "xl/worksheets/sheet", ".xml").map(|n| (n, e))
        })
        .collect();
    sheets.sort_by_key(|(n, _)| *n);

    let mut sections = Vec::new();
    for (num, entry) in sheets {
        let xml = String::from_utf8_lossy(&entry.data);
        let mut rows = Vec::new();
        for row_xml in iter_xml_elements(&xml, "row") {
            let mut cells = Vec::new();
            for c_xml in iter_xml_elements(row_xml, "c") {
                let c_open = c_xml.find('>').map(|p| &c_xml[..=p]).unwrap_or("");
                let is_shared = c_open.contains("t=\"s\"") || c_open.contains("t='s'");
                if let Some(v) = extract_tag_inner(c_xml, "v") {
                    if is_shared {
                        if let Ok(idx) = v.trim().parse::<usize>() {
                            if let Some(s) = shared_strings.get(idx) {
                                if !s.is_empty() {
                                    cells.push(s.clone());
                                }
                            }
                        }
                    } else {
                        cells.push(decode_xml_entities(&v));
                    }
                } else if let Some(t) = extract_tag_inner(c_xml, "t") {
                    cells.push(decode_xml_entities(&t));
                }
            }
            if !cells.is_empty() {
                rows.push(cells.join(" | "));
            }
        }
        // Group rows into ~25-row sections for crisp section jumping
        for (chunk_idx, chunk) in rows.chunks(25).enumerate() {
            let start_row = chunk_idx * 25 + 1;
            let end_row = start_row + chunk.len() - 1;
            sections.push(DocSection {
                label: format!("Sheet {num} · Rows {start_row}-{end_row}"),
                text: chunk.join("\n"),
                line_start: start_row,
                line_end: end_row,
            });
        }
    }
    Ok(sections)
}

/// Extracts paragraphs/slides from OpenDocument formats (`.odt`, `.odp`, `.ods`).
pub fn extract_odf(bytes: &[u8]) -> Result<Vec<DocSection>, String> {
    let entries = extract_zip(bytes)?;
    let content = entries
        .iter()
        .find(|e| e.name == "content.xml")
        .ok_or_else(|| "ODF missing content.xml".to_string())?;
    let xml = String::from_utf8_lossy(&content.data);
    let mut paras = Vec::new();
    for seg in iter_xml_elements(&xml, "text:p") {
        if let Some(gt) = seg.find('>') {
            let rest = &seg[gt + 1..];
            let end = rest.rfind("</text:p>").unwrap_or(rest.len());
            let clean = strip_xml_tags(&rest[..end]);
            if !clean.is_empty() {
                paras.push(clean);
            }
        }
    }
    Ok(group_paragraphs_into_sections(&paras, "Section"))
}

/// Extracts chapters from an `.epub` e-book archive in OPF `<spine>` reading order.
pub fn extract_epub(bytes: &[u8]) -> Result<Vec<DocSection>, String> {
    let entries = extract_zip(bytes)?;
    let entry_map: HashMap<&str, &crate::ingest::archive::ArchiveEntry> =
        entries.iter().map(|e| (e.name.as_str(), e)).collect();

    let mut ordered_htmls: Vec<&crate::ingest::archive::ArchiveEntry> =
        extract_epub_spine_entries(&entries, &entry_map);

    if ordered_htmls.is_empty() {
        ordered_htmls = entries
            .iter()
            .filter(|e| {
                let l = e.name.to_ascii_lowercase();
                l.ends_with(".xhtml") || l.ends_with(".html") || l.ends_with(".htm")
            })
            .collect();
        ordered_htmls.sort_by(|a, b| a.name.cmp(&b.name));
    }

    let mut sections = Vec::new();
    for (idx, e) in ordered_htmls.into_iter().enumerate() {
        let html = String::from_utf8_lossy(&e.data);
        let text = extract_html_text(&html);
        if !text.trim().is_empty() {
            for (sub_i, sec) in chunk_plain_text(&text, false).into_iter().enumerate() {
                sections.push(DocSection {
                    label: format!("Ch.{} §{}", idx + 1, sub_i + 1),
                    text: sec.text,
                    line_start: sec.line_start,
                    line_end: sec.line_end,
                });
            }
        }
    }
    Ok(sections)
}

fn extract_epub_spine_entries<'a>(
    entries: &'a [crate::ingest::archive::ArchiveEntry],
    entry_map: &HashMap<&'a str, &'a crate::ingest::archive::ArchiveEntry>,
) -> Vec<&'a crate::ingest::archive::ArchiveEntry> {
    let opf_path = entry_map
        .get("META-INF/container.xml")
        .and_then(|c| {
            let xml = String::from_utf8_lossy(&c.data);
            for el in iter_xml_elements(&xml, "rootfile") {
                if let Some(fp) = extract_xml_attr(el, "full-path") {
                    if let Some(clean) = sanitize_entry_name(&percent_decode(&fp)) {
                        return Some(clean);
                    }
                }
            }
            None
        })
        .or_else(|| {
            entries
                .iter()
                .find(|e| e.name.to_ascii_lowercase().ends_with(".opf"))
                .map(|e| e.name.clone())
        });

    let Some(opf_name) = opf_path else {
        return Vec::new();
    };
    let Some(opf_entry) = entry_map.get(opf_name.as_str()) else {
        return Vec::new();
    };
    let opf_dir = opf_name
        .rfind('/')
        .map(|i| &opf_name[..i])
        .unwrap_or("");
    let opf_xml = String::from_utf8_lossy(&opf_entry.data);

    let mut manifest: HashMap<String, String> = HashMap::new();
    for item in iter_xml_elements(&opf_xml, "item") {
        let Some(id) = extract_xml_attr(item, "id") else {
            continue;
        };
        let Some(href) = extract_xml_attr(item, "href") else {
            continue;
        };
        manifest.insert(id, percent_decode(&href));
    }

    let mut out = Vec::new();
    let mut seen = HashMap::<&str, ()>::new();
    for itemref in iter_xml_elements(&opf_xml, "itemref") {
        let Some(idref) = extract_xml_attr(itemref, "idref") else {
            continue;
        };
        let Some(href) = manifest.get(&idref) else {
            continue;
        };
        let href_no_frag = href.split('#').next().unwrap_or(href);
        let joined = resolve_zip_relative(opf_dir, href_no_frag);
        if let Some(clean) = joined {
            if let Some(entry) = entry_map.get(clean.as_str()) {
                let l = entry.name.to_ascii_lowercase();
                if (l.ends_with(".xhtml") || l.ends_with(".html") || l.ends_with(".htm"))
                    && !seen.contains_key(entry.name.as_str())
                {
                    seen.insert(entry.name.as_str(), ());
                    out.push(*entry);
                }
            }
        }
    }
    out
}

fn resolve_zip_relative(base_dir: &str, rel: &str) -> Option<String> {
    let mut parts: Vec<&str> = if base_dir.is_empty() {
        Vec::new()
    } else {
        base_dir.split('/').filter(|s| !s.is_empty()).collect()
    };
    let normalized = rel.replace('\\', "/");
    for seg in normalized.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex_str) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex_str, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

/// Extracts page-by-page text from a PDF using our pure-Rust PDF parser first,
/// falling back to host `pdftotext` when CID/ToUnicode font compression is used.
pub fn extract_pdf(bytes: &[u8], disk_path: Option<&Path>) -> Vec<DocSection> {
    let native = extract_pdf_pure_rust(bytes);
    let native_chars: usize = native.iter().map(|s| s.text.len()).sum();
    if native_chars >= 40 {
        return native;
    }

    // Fallback to `pdftotext -layout` (handles CID fonts, XRef streams, Type0 CMaps)
    let _tmp_guard;
    let pdf_path = if let Some(p) = disk_path {
        _tmp_guard = None;
        p.to_path_buf()
    } else {
        let p = unique_doc_temp("askme_pdf", "pdf");
        if std::fs::write(&p, bytes).is_err() {
            return native;
        }
        _tmp_guard = Some(TempFileGuard(p.clone()));
        p
    };

    let result = Command::new("pdftotext")
        .stdin(Stdio::null())
        .arg("-layout")
        .arg(&pdf_path)
        .arg("-")
        .output();

    if let Ok(out) = result {
        if out.status.success() {
            let full = String::from_utf8_lossy(&out.stdout);
            let mut pages = Vec::new();
            for (idx, page) in full.split('\x0c').enumerate() {
                let cleaned = normalize_whitespace_preserve_lines(page);
                if !cleaned.is_empty() {
                    let lines = cleaned.lines().count().max(1);
                    pages.push(DocSection {
                        label: format!("Page {}", idx + 1),
                        text: cleaned,
                        line_start: 1,
                        line_end: lines,
                    });
                }
            }
            if !pages.is_empty() {
                return pages;
            }
        }
    }
    native
}

/// Pure-Rust PDF content-stream text extractor (`FlateDecode` + `Tj`/`TJ` operators).
fn extract_pdf_pure_rust(bytes: &[u8]) -> Vec<DocSection> {
    let mut pages = Vec::new();
    let mut pos = 0usize;
    let mut page_num = 0usize;

    while let Some(s_off) = find_subslice(&bytes[pos..], b"stream") {
        let mut stream_start = pos + s_off + 6;
        if stream_start < bytes.len() && bytes[stream_start] == b'\r' {
            stream_start += 1;
        }
        if stream_start < bytes.len() && bytes[stream_start] == b'\n' {
            stream_start += 1;
        }
        let Some(e_off) = find_subslice(&bytes[stream_start..], b"endstream") else {
            break;
        };
        let stream_end = stream_start + e_off;
        let dict_start = (pos + s_off).saturating_sub(256);
        let dict_slice = &bytes[dict_start..pos + s_off];
        let is_flate = find_subslice(dict_slice, b"FlateDecode").is_some();

        let raw_stream = &bytes[stream_start..stream_end];
        let decoded = if is_flate {
            inflate_zlib(raw_stream, 8 * 1024 * 1024).ok()
        } else {
            Some(raw_stream.to_vec())
        };

        if let Some(content) = decoded {
            let text = parse_pdf_text_operators(&content);
            if text.len() >= 8 {
                page_num += 1;
                let lines = text.lines().count().max(1);
                pages.push(DocSection {
                    label: format!("Page {page_num}"),
                    text,
                    line_start: 1,
                    line_end: lines,
                });
            }
        }
        pos = stream_end + 9;
    }

    pages
}

/// Extracts literal `(text)` and hex `<4142>` operands inside PDF `BT ... ET` blocks.
fn parse_pdf_text_operators(content: &[u8]) -> String {
    let mut out = String::new();
    let mut i = 0usize;
    let mut in_bt = false;
    while i < content.len() {
        if !in_bt {
            if i + 2 <= content.len()
                && content[i] == b'B'
                && content[i + 1] == b'T'
                && (i == 0 || content[i - 1].is_ascii_whitespace())
                && (i + 2 == content.len() || content[i + 2].is_ascii_whitespace())
            {
                in_bt = true;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if i + 2 <= content.len()
            && content[i] == b'E'
            && content[i + 1] == b'T'
            && (i == 0 || content[i - 1].is_ascii_whitespace())
            && (i + 2 == content.len() || content[i + 2].is_ascii_whitespace())
        {
            in_bt = false;
            if !out.ends_with('\n') && !out.is_empty() {
                out.push('\n');
            }
            i += 2;
            continue;
        }
        if content[i] == b'(' {
            i += 1;
            let mut depth = 1i32;
            while i < content.len() && depth > 0 {
                let b = content[i];
                if b == b'\\' && i + 1 < content.len() {
                    i += 1;
                    let esc = content[i];
                    match esc {
                        b'n' => out.push('\n'),
                        b'r' => {}
                        b't' => out.push(' '),
                        b'(' | b')' | b'\\' => out.push(esc as char),
                        b'0'..=b'7' => {
                            let mut val = (esc - b'0') as u32;
                            for _ in 0..2 {
                                if i + 1 < content.len() && (b'0'..=b'7').contains(&content[i + 1]) {
                                    i += 1;
                                    val = val * 8 + (content[i] - b'0') as u32;
                                }
                            }
                            if let Some(ch) = char::from_u32(val) {
                                if ch.is_ascii_graphic() || ch == ' ' {
                                    out.push(ch);
                                }
                            }
                        }
                        _ => out.push(esc as char),
                    }
                } else if b == b'(' {
                    depth += 1;
                    out.push('(');
                } else if b == b')' {
                    depth -= 1;
                    if depth > 0 {
                        out.push(')');
                    }
                } else if (32..127).contains(&b) {
                    out.push(b as char);
                } else if b == b'\n' || b == b'\r' || b == b'\t' {
                    out.push(' ');
                }
                i += 1;
            }
            out.push(' ');
            continue;
        }
        if content[i] == b'<' {
            // Skip dictionary opener `<<`
            if i + 1 < content.len() && content[i + 1] == b'<' {
                i += 2;
                continue;
            }
            i += 1;
            let mut hex_bytes: Vec<u8> = Vec::new();
            let mut high_nibble: Option<u8> = None;
            while i < content.len() && content[i] != b'>' {
                let b = content[i];
                if let Some(nib) = hex_nibble(b) {
                    if let Some(hi) = high_nibble.take() {
                        hex_bytes.push((hi << 4) | nib);
                    } else {
                        high_nibble = Some(nib);
                    }
                }
                i += 1;
            }
            if let Some(hi) = high_nibble {
                hex_bytes.push(hi << 4);
            }
            if i < content.len() && content[i] == b'>' {
                i += 1;
            }
            decode_pdf_hex_bytes(&hex_bytes, &mut out);
            out.push(' ');
            continue;
        }
        // Line break operators Td / TD / T*
        if content[i] == b'T'
            && i + 1 < content.len()
            && matches!(content[i + 1], b'd' | b'D' | b'*')
            && !out.ends_with('\n')
            && !out.is_empty()
        {
            out.push('\n');
            i += 2;
            continue;
        }
        i += 1;
    }
    normalize_whitespace_preserve_lines(&out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(10 + b - b'a'),
        b'A'..=b'F' => Some(10 + b - b'A'),
        _ => None,
    }
}

fn decode_pdf_hex_bytes(bytes: &[u8], out: &mut String) {
    if bytes.is_empty() {
        return;
    }
    // UTF-16BE with BOM
    if bytes.len() >= 2 && bytes[0] == 0xFE && bytes[1] == 0xFF {
        let mut units = Vec::with_capacity((bytes.len() - 2) / 2);
        for pair in bytes[2..].chunks_exact(2) {
            units.push(u16::from_be_bytes([pair[0], pair[1]]));
        }
        for ch in char::decode_utf16(units).flatten() {
            if !ch.is_control() || ch == '\n' || ch == '\t' {
                out.push(ch);
            }
        }
        return;
    }
    for &b in bytes {
        if (32..127).contains(&b) {
            out.push(b as char);
        } else if b == b'\n' || b == b'\r' || b == b'\t' {
            out.push(' ');
        } else if b >= 0xC0 {
            out.push(b as char);
        }
    }
}

/// Strips HTML/SVG tags, `<script>`/`<style>` blocks in a single linear pass,
/// preserves `<img alt>`, `<title>`, and `<svg>` text labels, and decodes entities.
pub fn extract_html_text(html: &str) -> String {
    let mut cleaned = String::with_capacity(html.len() / 2);
    let bytes = html.as_bytes();
    let mut i = 0usize;
    let mut skip_until: Option<&[u8]> = None;

    while i < bytes.len() {
        if let Some(end_tag) = skip_until {
            if let Some(pos) = find_ascii_ci(bytes, i, end_tag) {
                i = pos + end_tag.len();
                skip_until = None;
                continue;
            } else {
                break;
            }
        }
        if bytes[i] == b'<' {
            // Skip HTML comments <!-- ... -->
            if bytes[i..].starts_with(b"<!--") {
                if let Some(end) = find_subslice(&bytes[i + 4..], b"-->") {
                    i += 4 + end + 3;
                    continue;
                } else {
                    break;
                }
            }
            let tag_end = find_subslice(&bytes[i..], b">")
                .map(|p| i + p + 1)
                .unwrap_or(bytes.len());
            let raw_tag = &html[i..tag_end];
            let (is_closing, tag_name) = parse_html_tag_name(raw_tag);

            if !is_closing {
                match tag_name.as_str() {
                    "script" => skip_until = Some(b"</script>"),
                    "style" => skip_until = Some(b"</style>"),
                    "img" => {
                        if let Some(alt) = extract_xml_attr(raw_tag, "alt") {
                            let trimmed = alt.trim();
                            if !trimmed.is_empty() {
                                cleaned.push(' ');
                                cleaned.push_str(trimmed);
                                cleaned.push(' ');
                            }
                        }
                    }
                    "p" | "div" | "br" | "li" | "tr" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6"
                    | "title" | "section" | "article" | "header" | "footer" | "text" | "desc" => {
                        cleaned.push('\n');
                    }
                    "tspan" | "td" | "th" => cleaned.push(' '),
                    _ => {}
                }
            } else if matches!(
                tag_name.as_str(),
                "title" | "p" | "div" | "li" | "tr" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6"
                    | "text" | "desc"
            ) {
                cleaned.push('\n');
            }
            i = tag_end;
        } else {
            let next_lt = find_subslice(&bytes[i..], b"<")
                .map(|p| i + p)
                .unwrap_or(bytes.len());
            cleaned.push_str(&decode_xml_entities(&html[i..next_lt]));
            i = next_lt;
        }
    }
    normalize_whitespace_preserve_lines(&cleaned)
}

fn find_ascii_ci(haystack: &[u8], start: usize, needle_lower: &[u8]) -> Option<usize> {
    if needle_lower.is_empty() || start + needle_lower.len() > haystack.len() {
        return None;
    }
    let end = haystack.len() - needle_lower.len();
    for i in start..=end {
        if haystack[i..i + needle_lower.len()]
            .iter()
            .zip(needle_lower.iter())
            .all(|(h, n)| h.to_ascii_lowercase() == *n)
        {
            return Some(i);
        }
    }
    None
}

fn parse_html_tag_name(raw_tag: &str) -> (bool, String) {
    let inner = raw_tag.trim_start_matches('<').trim_end_matches('>');
    let (closing, rest) = if let Some(r) = inner.strip_prefix('/') {
        (true, r)
    } else {
        (false, inner)
    };
    let name: String = rest
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == ':' || *c == '-' || *c == '_')
        .map(|c| c.to_ascii_lowercase())
        .collect();
    (closing, name)
}

/// Extracts readable text from an RTF document, including text outside ASCII written as
/// `\'e9` (bytes in the document's code page) or `\u351` (Unicode).
pub fn extract_rtf_text(rtf: &str) -> String {
    let mut out = String::new();
    let bytes = rtf.as_bytes();
    let mut i = 0usize;
    let mut skip_group = 0i32;
    let mut code_page = 1252i32;
    // `\ucN`: how many fallback characters follow each `\u`, for readers without Unicode.
    let mut fallback_len = 1i32;
    let mut skip_chars = 0i32;
    let mut surrogate: Option<u16> = None;

    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                if rtf[i..].starts_with("{\\fonttbl")
                    || rtf[i..].starts_with("{\\colortbl")
                    || rtf[i..].starts_with("{\\stylesheet")
                    || rtf[i..].starts_with("{\\info")
                    || rtf[i..].starts_with("{\\pict")
                    || rtf[i..].starts_with("{\\*")
                    || skip_group > 0
                {
                    skip_group += 1;
                }
                skip_chars = 0;
                i += 1;
            }
            b'}' => {
                if skip_group > 0 {
                    skip_group -= 1;
                }
                skip_chars = 0;
                i += 1;
            }
            b'\\' => {
                i += 1;
                let Some(&next) = bytes.get(i) else {
                    break;
                };
                if next == b'\'' {
                    // Damaged files can have anything here, so never slice the text itself.
                    let hex = match (bytes.get(i + 1), bytes.get(i + 2)) {
                        (Some(&hi), Some(&lo)) => hex_nibble(hi).zip(hex_nibble(lo)),
                        _ => None,
                    };
                    i += 1;
                    if let Some((hi, lo)) = hex {
                        i += 2;
                        if skip_chars > 0 {
                            skip_chars -= 1;
                        } else if skip_group == 0 {
                            out.extend(decode_code_page((hi << 4) | lo, code_page));
                        }
                    }
                } else if next.is_ascii_alphabetic() {
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    let word = &rtf[start..i];
                    // Optional numeric parameter
                    let num_start = i;
                    if i < bytes.len() && (bytes[i] == b'-' || bytes[i].is_ascii_digit()) {
                        i += 1;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                    let param = rtf[num_start..i].parse::<i32>().ok();
                    if i < bytes.len() && bytes[i] == b' ' {
                        i += 1;
                    }
                    match (word, param) {
                        ("ansicpg", Some(cp)) => code_page = cp,
                        ("uc", Some(n)) => fallback_len = n.clamp(0, 16),
                        ("u", Some(n)) => {
                            skip_chars = fallback_len;
                            // Values above 32767 are written as negative numbers.
                            let unit = n as u16;
                            let decoded = match surrogate.take() {
                                Some(high) => char::decode_utf16([high, unit]).next(),
                                None if (0xD800..0xDC00).contains(&unit) => {
                                    surrogate = Some(unit);
                                    None
                                }
                                None => char::decode_utf16([unit]).next(),
                            };
                            if skip_group == 0 {
                                out.extend(decoded.and_then(Result::ok));
                            }
                        }
                        ("par" | "line" | "row" | "sect" | "page", _) if skip_group == 0 => {
                            out.push('\n')
                        }
                        ("tab" | "cell", _) if skip_group == 0 => out.push(' '),
                        _ => {}
                    }
                } else {
                    // Escaped character: `\{`, `\}`, `\\`, `\~` (no-break space), `\_`, ...
                    if skip_group == 0 {
                        match next {
                            b'{' | b'}' | b'\\' => out.push(next as char),
                            b'~' => out.push(' '),
                            b'_' => out.push('-'),
                            b'\r' | b'\n' => out.push('\n'),
                            _ => {}
                        }
                    }
                    // Step over a whole character, whatever its length.
                    i += rtf[i..].chars().next().map_or(1, char::len_utf8);
                }
            }
            b'\r' | b'\n' => i += 1,
            _ => {
                let ch = rtf[i..].chars().next().unwrap_or(' ');
                if skip_chars > 0 {
                    skip_chars -= 1;
                } else if skip_group == 0 && !ch.is_control() {
                    out.push(ch);
                }
                i += ch.len_utf8();
            }
        }
    }
    normalize_whitespace_preserve_lines(&out)
}

/// Decodes one byte of the Windows code pages common in RTF files.
fn decode_code_page(byte: u8, code_page: i32) -> Option<char> {
    const PUNCTUATION: [char; 32] = [
        '€', ' ', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', ' ', 'Ž', ' ', ' ', '‘',
        '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', ' ', 'ž', 'Ÿ',
    ];
    match (code_page, byte) {
        (_, 0..=31) => None,
        (_, 32..=126) => Some(byte as char),
        (1251, 0xC0..=0xFF) => char::from_u32(0x0410 + (byte - 0xC0) as u32),
        (1251, 0xA8) => Some('Ё'),
        (1251, 0xB8) => Some('ё'),
        (1254, 0xD0) => Some('Ğ'),
        (1254, 0xDD) => Some('İ'),
        (1254, 0xDE) => Some('Ş'),
        (1254, 0xF0) => Some('ğ'),
        (1254, 0xFD) => Some('ı'),
        (1254, 0xFE) => Some('ş'),
        (_, 0x80..=0x9F) => Some(PUNCTUATION[(byte - 0x80) as usize]),
        _ => Some(byte as char),
    }
}

/// Splits `text` into lines with their 1-based numbers, breaking lines that alone exceed
/// a section (minified code, one-line JSON, exported logs) into section-sized pieces.
fn numbered_lines(text: &str, max_bytes: usize) -> (Vec<&str>, Vec<usize>) {
    let (mut pieces, mut numbers) = (Vec::new(), Vec::new());
    for (idx, mut line) in text.lines().enumerate() {
        while line.len() > max_bytes * 2 {
            let window = truncate_utf8(line, max_bytes);
            // Prefer to break after a separator, so words and values stay whole.
            let cut = window
                .rfind([' ', ',', ';', '}', '>', '\t'])
                .map(|p| p + 1)
                .filter(|&p| p > max_bytes / 2)
                .unwrap_or(window.len());
            pieces.push(&line[..cut]);
            numbers.push(idx + 1);
            line = &line[cut..];
        }
        pieces.push(line);
        numbers.push(idx + 1);
    }
    (pieces, numbers)
}

/// Semantically chunks plain text, Markdown, or source code into navigable
/// sections with exact 1-based line numbers.
pub fn chunk_plain_text(text: &str, is_code: bool) -> Vec<DocSection> {
    let max_lines = if is_code { 42 } else { 24 };
    let max_chars = if is_code { 1600 } else { 1100 };
    let (lines, numbers) = numbered_lines(text, max_chars);
    if lines.is_empty() {
        return Vec::new();
    }

    let mut sections = Vec::new();

    let mut start = 0usize;
    let mut cur_chars = 0usize;
    let mut current_heading: Option<String> = None;

    for (idx, &line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        let is_boundary = if is_code {
            idx > start + 4 && is_code_symbol_boundary(trimmed)
        } else {
            (trimmed.starts_with('#') && idx > start)
                || (trimmed.is_empty() && cur_chars >= 360)
        };

        let too_large = (idx - start) >= max_lines || cur_chars >= max_chars;
        let continues_line = idx > start && numbers[idx] == numbers[idx - 1];

        if (is_boundary || too_large || continues_line) && idx > start {
            let (first, last) = (numbers[start], numbers[idx - 1]);
            push_text_chunk(&lines[start..idx], first, last, is_code, &current_heading, &mut sections);
            start = idx;
            cur_chars = 0;
        }

        if !is_code && trimmed.starts_with('#') {
            current_heading = Some(trimmed.trim_start_matches('#').trim().to_string());
        } else if is_code && is_code_symbol_boundary(trimmed) {
            current_heading = Some(extract_symbol_hint(trimmed));
        }

        cur_chars += line.len() + 1;
    }

    if start < lines.len() {
        push_text_chunk(
            &lines[start..],
            numbers[start],
            numbers[numbers.len() - 1],
            is_code,
            &current_heading,
            &mut sections,
        );
    }

    sections
}

fn push_text_chunk(
    slice: &[&str],
    line_start: usize,
    line_end: usize,
    is_code: bool,
    heading: &Option<String>,
    out: &mut Vec<DocSection>,
) {
    let text = slice.join("\n");
    if text.trim().is_empty() {
        return;
    }
    let label = if is_code {
        if let Some(sym) = heading {
            if !sym.is_empty() {
                format!("L{line_start}–L{line_end} · {sym}")
            } else {
                format!("L{line_start}–L{line_end}")
            }
        } else {
            format!("L{line_start}–L{line_end}")
        }
    } else if let Some(h) = heading {
        if !h.is_empty() {
            let short = truncate_utf8(h, 28);
            format!("{short} · L{line_start}")
        } else {
            format!("L{line_start}–L{line_end}")
        }
    } else {
        format!("L{line_start}–L{line_end}")
    };
    out.push(DocSection {
        label,
        text,
        line_start,
        line_end,
    });
}

fn is_code_symbol_boundary(trimmed: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "pub fn ", "fn ", "pub async fn ", "async fn ", "pub struct ", "struct ",
        "pub enum ", "enum ", "impl ", "impl<", "trait ", "pub trait ", "mod ",
        "def ", "async def ", "class ", "function ", "export function ",
        "export default ", "export class ", "func ", "public class ",
        "private ", "protected ", "interface ", "type ",
    ];
    PREFIXES.iter().any(|p| trimmed.starts_with(p))
}

fn extract_symbol_hint(line: &str) -> String {
    let cleaned = line
        .trim_start_matches("pub(crate) ")
        .trim_start_matches("pub ")
        .trim_start_matches("async ")
        .trim_start_matches("export ")
        .trim_start_matches("default ");
    let mut parts = cleaned.split(['(', '{', '<', ':']);
    let head = parts.next().unwrap_or("").trim();
    truncate_utf8(head, 32).to_string()
}

fn group_paragraphs_into_sections(paragraphs: &[String], prefix: &str) -> Vec<DocSection> {
    let mut sections = Vec::new();
    let mut buf = Vec::new();
    let mut char_cnt = 0usize;
    let mut sec_idx = 0usize;

    for p in paragraphs {
        if p.trim().is_empty() {
            continue;
        }
        if char_cnt > 420 && !buf.is_empty() {
            sec_idx += 1;
            let text = buf.join("\n\n");
            let lines = text.lines().count().max(1);
            sections.push(DocSection {
                label: format!("{prefix} {sec_idx}"),
                text,
                line_start: 1,
                line_end: lines,
            });
            buf.clear();
            char_cnt = 0;
        }
        char_cnt += p.len();
        buf.push(p.clone());
    }
    if !buf.is_empty() {
        sec_idx += 1;
        let text = buf.join("\n\n");
        let lines = text.lines().count().max(1);
        sections.push(DocSection {
            label: format!("{prefix} {sec_idx}"),
            text,
            line_start: 1,
            line_end: lines,
        });
    }
    sections
}

/// Returns `true` if `b` is a valid XML tag-name delimiter immediately after a tag name.
#[inline]
fn is_xml_tag_delim(b: u8) -> bool {
    matches!(b, b'>' | b' ' | b'/' | b'\t' | b'\n' | b'\r')
}

/// Finds the byte offset of an opening `<tag` (requiring a delimiter immediately after `tag`).
fn find_tag_open(xml: &str, tag: &str, start: usize) -> Option<usize> {
    let bytes = xml.as_bytes();
    let needle = tag.as_bytes();
    let mut pos = start;
    while pos < bytes.len() {
        let rel = find_subslice(&bytes[pos..], b"<")?;
        let i = pos + rel;
        let name_start = i + 1;
        let name_end = name_start + needle.len();
        if name_end <= bytes.len()
            && &bytes[name_start..name_end] == needle
            && (name_end == bytes.len() || is_xml_tag_delim(bytes[name_end]))
        {
            return Some(i);
        }
        pos = i + 1;
    }
    None
}

/// Iterates over complete XML elements `<tag ...>...</tag>` (and self-closing `<tag .../>`)
/// in document order, avoiding prefix collisions like `<w:p` matching `<w:pPr`.
fn iter_xml_elements<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let close_pat = format!("</{tag}>");
    let mut out = Vec::new();
    let mut pos = 0usize;
    // Once no closing tag is left, later elements need not search the rest again.
    let mut has_close = true;
    while let Some(open_start) = find_tag_open(xml, tag, pos) {
        let Some(gt_rel) = xml[open_start..].find('>') else {
            break;
        };
        let gt_pos = open_start + gt_rel;
        let open_tag = &xml[open_start..=gt_pos];
        if open_tag.ends_with("/>") {
            out.push(open_tag);
            pos = gt_pos + 1;
            continue;
        }
        let close = has_close.then(|| xml[gt_pos + 1..].find(&close_pat)).flatten();
        if let Some(close_rel) = close {
            let elem_end = gt_pos + 1 + close_rel + close_pat.len();
            out.push(&xml[open_start..elem_end]);
            pos = elem_end;
        } else {
            has_close = false;
            pos = gt_pos + 1;
        }
    }
    out
}

/// Extracts XLSX shared strings preserving indices even for empty `<si/>` entries.
fn extract_xlsx_shared_strings(xml: &str) -> Vec<String> {
    let mut out = Vec::new();
    for si in iter_xml_elements(xml, "si") {
        let mut s = String::new();
        for t_el in iter_xml_elements(si, "t") {
            if let Some(gt) = t_el.find('>') {
                if !t_el[..=gt].ends_with("/>") {
                    let inner = &t_el[gt + 1..];
                    if let Some(te) = inner.rfind("</t>") {
                        s.push_str(&decode_xml_entities(&inner[..te]));
                    }
                }
            }
        }
        out.push(s);
    }
    out
}

/// Extracts an XML attribute value (supports double or single quotes, case-insensitive attr name).
fn extract_xml_attr(tag: &str, attr_name: &str) -> Option<String> {
    let bytes = tag.as_bytes();
    let target = attr_name.to_ascii_lowercase();
    let tbytes = target.as_bytes();
    let mut i = 0usize;
    while i + tbytes.len() + 1 < bytes.len() {
        let prev_ok = i == 0 || bytes[i - 1].is_ascii_whitespace();
        if prev_ok
            && bytes[i..i + tbytes.len()]
                .iter()
                .zip(tbytes.iter())
                .all(|(h, n)| h.to_ascii_lowercase() == *n)
        {
            let mut j = i + tbytes.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'=' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && (bytes[j] == b'"' || bytes[j] == b'\'') {
                    let q = bytes[j];
                    let vstart = j + 1;
                    if let Some(vend_rel) = bytes[vstart..].iter().position(|&b| b == q) {
                        let raw = &tag[vstart..vstart + vend_rel];
                        return Some(decode_xml_entities(raw));
                    }
                }
            }
        }
        i += 1;
    }
    None
}

/// Extracts paragraph text from OpenXML (`w:p`/`w:t` for DOCX, `a:p`/`a:t` for PPTX).
fn extract_xml_paragraphs(xml: &str, p_tag: &str, t_tag: &str) -> Vec<String> {
    let t_close = format!("</{t_tag}>");
    let mut out = Vec::new();
    for p_el in iter_xml_elements(xml, p_tag) {
        let mut line = String::new();
        for t_el in iter_xml_elements(p_el, t_tag) {
            if let Some(gt) = t_el.find('>') {
                if t_el[..=gt].ends_with("/>") {
                    continue;
                }
                let rest = &t_el[gt + 1..];
                if let Some(te) = rest.rfind(&t_close) {
                    line.push_str(&decode_xml_entities(&rest[..te]));
                }
            }
        }
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn extract_tag_inner(xml: &str, tag: &str) -> Option<String> {
    let open = find_tag_open(xml, tag, 0)?;
    let gt_rel = xml[open..].find('>')?;
    let gt_pos = open + gt_rel;
    if xml[open..=gt_pos].ends_with("/>") {
        return Some(String::new());
    }
    let close = format!("</{tag}>");
    let body = &xml[gt_pos + 1..];
    let end = body.find(&close)?;
    Some(body[..end].to_string())
}

fn strip_xml_tags(xml: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for ch in xml.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    decode_xml_entities(out.trim())
}

fn decode_xml_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        if ch == '&' {
            // No entity is longer than this; a stray `&` must not scan the whole document.
            if let Some(semi) = s.as_bytes()[idx..].iter().take(12).position(|&b| b == b';') {
                let ent = &s[idx + 1..idx + semi];
                let decoded = match ent {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    "nbsp" => Some(' '),
                    _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                        u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32)
                    }
                    _ if ent.starts_with('#') => ent[1..].parse::<u32>().ok().and_then(char::from_u32),
                    _ => None,
                };
                if let Some(d) = decoded {
                    out.push(d);
                    let target = idx + semi;
                    while let Some(&(ni, _)) = chars.peek() {
                        chars.next();
                        if ni >= target {
                            break;
                        }
                    }
                    continue;
                }
            }
        }
        out.push(ch);
    }
    out
}

fn parse_numbered_xml(name: &str, prefix: &str, suffix: &str) -> Option<usize> {
    let mid = name.strip_prefix(prefix)?.strip_suffix(suffix)?;
    mid.parse::<usize>().ok()
}

fn normalize_whitespace_preserve_lines(s: &str) -> String {
    let mut out = Vec::new();
    let mut blank_run = 0usize;
    for line in s.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !out.is_empty() {
                out.push(String::new());
            }
        } else {
            blank_run = 0;
            out.push(trimmed.to_string());
        }
    }
    out.join("\n").trim().to_string()
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Extracts embedded document visuals (Office/ODF/EPUB media, rendered PDF pages
/// including vector art, and local HTML/Markdown `<img>` assets).
pub fn extract_document_visuals(path: &Path, bytes: &[u8], ext: &str) -> Vec<DocumentVisual> {
    let (visuals, _) = extract_document_visuals_and_ocr(path, bytes, ext, &HashMap::new());
    visuals
}

/// Single-pass extractor returning both [`DocumentVisual`] assets and bounded OCR
/// sections for low-text PDF pages (`< 20` chars of extracted text).
pub fn extract_document_visuals_and_ocr(
    path: &Path,
    bytes: &[u8],
    ext: &str,
    existing_page_chars: &HashMap<usize, usize>,
) -> (Vec<DocumentVisual>, Vec<DocSection>) {
    let e = ext.trim_start_matches('.').to_ascii_lowercase();
    match e.as_str() {
        "docx" | "pptx" | "xlsx" | "odt" | "odp" | "ods" | "epub" => {
            (extract_zip_document_visuals(bytes, &e), Vec::new())
        }
        "pdf" => extract_pdf_visuals_and_ocr(path, bytes, existing_page_chars),
        "html" | "htm" => (extract_html_local_visuals(path, bytes), Vec::new()),
        "md" | "markdown" => (extract_markdown_local_visuals(path, bytes), Vec::new()),
        _ => (Vec::new(), Vec::new()),
    }
}

fn is_embedded_visual_path(lower_name: &str) -> bool {
    const IMG_EXTS: &[&str] = &[".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif"];
    if !IMG_EXTS.iter().any(|ext| lower_name.ends_with(ext)) {
        return false;
    }
    lower_name.starts_with("word/media/")
        || lower_name.starts_with("ppt/media/")
        || lower_name.starts_with("xl/media/")
        || lower_name.starts_with("pictures/")
        || lower_name.starts_with("oebps/images/")
        || lower_name.starts_with("images/")
        || lower_name.starts_with("media/")
        || lower_name.contains("/images/")
        || lower_name.contains("/media/")
        || lower_name.contains("/pictures/")
}

fn extract_zip_document_visuals(bytes: &[u8], ext: &str) -> Vec<DocumentVisual> {
    const MAX_ZIP_IMAGES: usize = 24;
    const MAX_ZIP_IMAGE_BYTES: usize = 8 * 1024 * 1024;
    let Ok(entries) = extract_zip(bytes) else {
        return Vec::new();
    };
    let mut visuals = Vec::new();
    for entry in entries {
        if visuals.len() >= MAX_ZIP_IMAGES {
            break;
        }
        if entry.data.len() > MAX_ZIP_IMAGE_BYTES || entry.data.is_empty() {
            continue;
        }
        let lower = entry.name.to_ascii_lowercase();
        if !is_embedded_visual_path(&lower) {
            continue;
        }
        let Ok(image) = decode_image_bytes(&entry.data) else {
            continue;
        };
        let fname = entry.name.rsplit('/').next().unwrap_or(&entry.name);
        let prefix = match ext {
            "pptx" | "odp" => "Slide Image",
            "xlsx" | "ods" => "Sheet Image",
            "epub" => "Book Image",
            _ => "Embedded Image",
        };
        visuals.push(DocumentVisual {
            location: format!("{prefix} · {fname}"),
            visual_ref: format!("zip_entry:{}", entry.name),
            image,
            caption_hint: fname.to_string(),
        });
    }
    visuals
}

fn extract_pdf_visuals_and_ocr(
    path: &Path,
    bytes: &[u8],
    existing_page_chars: &HashMap<usize, usize>,
) -> (Vec<DocumentVisual>, Vec<DocSection>) {
    const MAX_PDF_PAGES: usize = 16;
    const MAX_OCR_PAGES: usize = 8;

    let tmp_dir = unique_doc_temp("askme_pdfvis", "");
    if std::fs::create_dir_all(&tmp_dir).is_err() {
        return (Vec::new(), Vec::new());
    }
    let _dir_guard = TempDirGuard(tmp_dir.clone());

    let _pdf_guard;
    let pdf_path = if path.is_file() {
        _pdf_guard = None;
        path.to_path_buf()
    } else {
        let tmp_pdf = tmp_dir.join("input.pdf");
        if std::fs::write(&tmp_pdf, bytes).is_err() {
            return (Vec::new(), Vec::new());
        }
        _pdf_guard = Some(TempFileGuard(tmp_pdf.clone()));
        tmp_pdf
    };

    let out_prefix = tmp_dir.join("page");
    let mut child = match Command::new("pdftoppm")
        .args(["-png", "-r", "100", "-l"])
        .arg(MAX_PDF_PAGES.to_string())
        .arg(&pdf_path)
        .arg(&out_prefix)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return (Vec::new(), Vec::new()),
    };

    let start = Instant::now();
    let timeout = Duration::from_secs(15);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break;
            }
        }
    }

    let mut page_files: Vec<(usize, PathBuf)> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&tmp_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("png") {
                continue;
            }
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if let Some(num_s) = stem.strip_prefix("page-") {
                if let Ok(num) = num_s.parse::<usize>() {
                    page_files.push((num, p));
                }
            }
        }
    }
    page_files.sort_by_key(|(n, _)| *n);
    page_files.truncate(MAX_PDF_PAGES);

    let mut visuals = Vec::new();
    let mut ocr_sections = Vec::new();
    let mut ocr_used = 0usize;

    for (page_num, png_path) in page_files {
        let Ok(png_bytes) = std::fs::read(&png_path) else {
            continue;
        };
        if let Ok(image) = decode_image_bytes(&png_bytes) {
            visuals.push(DocumentVisual {
                location: format!("Page {page_num} (Visual)"),
                visual_ref: format!("pdf_page:{page_num}"),
                image,
                caption_hint: format!("PDF page {page_num} rendered visual"),
            });
        }
        let existing_chars = existing_page_chars.get(&page_num).copied().unwrap_or(0);
        if existing_chars < 20 && ocr_used < MAX_OCR_PAGES {
            ocr_used += 1;
            if let Some(ocr_text) = run_tesseract_file(&png_path, Duration::from_secs(4)) {
                let lines = ocr_text.lines().count().max(1);
                ocr_sections.push(DocSection {
                    label: format!("Page {page_num}"),
                    text: ocr_text,
                    line_start: 1,
                    line_end: lines,
                });
            }
        }
    }

    (visuals, ocr_sections)
}

fn load_safe_local_visual(base_dir: &Path, raw_ref: &str, caption: &str) -> Option<DocumentVisual> {
    let trimmed = raw_ref.trim().split('#').next()?.split('?').next()?.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("data:")
        || lower.starts_with("file:")
        || trimmed.starts_with('/')
    {
        return None;
    }
    let decoded = percent_decode(trimmed);
    if decoded.contains("..") || decoded.contains('\0') {
        return None;
    }
    let canonical_base = base_dir.canonicalize().ok()?;
    let candidate = base_dir.join(&decoded);
    let canonical_target = candidate.canonicalize().ok()?;
    if !canonical_target.starts_with(&canonical_base) {
        return None;
    }
    let meta = std::fs::metadata(&canonical_target).ok()?;
    if !meta.is_file() || meta.len() > 8 * 1024 * 1024 {
        return None;
    }
    let data = std::fs::read(&canonical_target).ok()?;
    let image = decode_image_bytes(&data).ok()?;
    let fname = canonical_target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("image");
    Some(DocumentVisual {
        location: format!("Image · {fname}"),
        visual_ref: format!("local_img:{}", canonical_target.display()),
        image,
        caption_hint: if caption.is_empty() {
            fname.to_string()
        } else {
            caption.to_string()
        },
    })
}

fn extract_html_local_visuals(path: &Path, bytes: &[u8]) -> Vec<DocumentVisual> {
    const MAX_LOCAL: usize = 12;
    let Some(base_dir) = path.parent() else {
        return Vec::new();
    };
    let html = String::from_utf8_lossy(bytes);
    let mut visuals = Vec::new();
    let mut seen = HashMap::<String, ()>::new();
    for img_tag in iter_html_img_tags(&html) {
        if visuals.len() >= MAX_LOCAL {
            break;
        }
        let Some(src) = extract_xml_attr(img_tag, "src") else {
            continue;
        };
        if seen.contains_key(&src) {
            continue;
        }
        let alt = extract_xml_attr(img_tag, "alt").unwrap_or_default();
        if let Some(vis) = load_safe_local_visual(base_dir, &src, &alt) {
            seen.insert(src, ());
            visuals.push(vis);
        }
    }
    visuals
}

fn iter_html_img_tags(html: &str) -> Vec<&str> {
    let bytes = html.as_bytes();
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some(i) = find_ascii_ci(bytes, pos, b"<img") {
        let after = i + 4;
        if after < bytes.len() && is_xml_tag_delim(bytes[after]) {
            if let Some(gt_rel) = find_subslice(&bytes[i..], b">") {
                out.push(&html[i..i + gt_rel + 1]);
                pos = i + gt_rel + 1;
                continue;
            }
        }
        pos = after;
    }
    out
}

fn extract_markdown_local_visuals(path: &Path, bytes: &[u8]) -> Vec<DocumentVisual> {
    const MAX_LOCAL: usize = 12;
    let Some(base_dir) = path.parent() else {
        return Vec::new();
    };
    let md = String::from_utf8_lossy(bytes);
    let mut visuals = Vec::new();
    let mut seen = HashMap::<String, ()>::new();
    let mut pos = 0usize;
    while let Some(bang) = md[pos..].find("![") {
        if visuals.len() >= MAX_LOCAL {
            break;
        }
        let alt_start = pos + bang + 2;
        // Bounded, so text full of unfinished `![` is not scanned over and over.
        let Some(alt_end_rel) = truncate_utf8(&md[alt_start..], 1024).find("](") else {
            pos = alt_start;
            continue;
        };
        let alt_end = alt_start + alt_end_rel;
        let url_start = alt_end + 2;
        let Some(url_end_rel) = truncate_utf8(&md[url_start..], 4096).find(')') else {
            pos = url_start;
            continue;
        };
        let alt = md[alt_start..alt_end].trim();
        let raw_url = md[url_start..url_start + url_end_rel]
            .split_whitespace()
            .next()
            .unwrap_or("");
        if !seen.contains_key(raw_url) {
            if let Some(vis) = load_safe_local_visual(base_dir, raw_url, alt) {
                seen.insert(raw_url.to_string(), ());
                visuals.push(vis);
            }
        }
        pos = url_start + url_end_rel + 1;
    }
    visuals
}
