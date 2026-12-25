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
use std::path::Path;
use std::process::Command;

use crate::ingest::archive::extract_zip;
use crate::ingest::deflate::inflate_zlib;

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
        shared_strings = extract_xml_paragraphs(&xml, "si", "t");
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
        for row_chunk in xml.split("<row").skip(1) {
            let row_end = row_chunk.find("</row>").unwrap_or(row_chunk.len());
            let row_xml = &row_chunk[..row_end];
            let mut cells = Vec::new();
            for cell in row_xml.split("<c ").skip(1) {
                let c_end = cell.find("</c>").unwrap_or(cell.len());
                let c_xml = &cell[..c_end];
                let is_shared = c_xml.contains("t=\"s\"");
                if let Some(v) = extract_tag_inner(c_xml, "v") {
                    if is_shared {
                        if let Ok(idx) = v.trim().parse::<usize>() {
                            if let Some(s) = shared_strings.get(idx) {
                                cells.push(s.clone());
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
    for seg in xml.split("<text:p").skip(1) {
        if let Some(gt) = seg.find('>') {
            let rest = &seg[gt + 1..];
            let end = rest.find("</text:p>").unwrap_or(rest.len());
            let clean = strip_xml_tags(&rest[..end]);
            if !clean.is_empty() {
                paras.push(clean);
            }
        }
    }
    Ok(group_paragraphs_into_sections(&paras, "Section"))
}

/// Extracts chapters from an `.epub` e-book archive.
pub fn extract_epub(bytes: &[u8]) -> Result<Vec<DocSection>, String> {
    let entries = extract_zip(bytes)?;
    let mut htmls: Vec<&crate::ingest::archive::ArchiveEntry> = entries
        .iter()
        .filter(|e| {
            let l = e.name.to_ascii_lowercase();
            l.ends_with(".xhtml") || l.ends_with(".html") || l.ends_with(".htm")
        })
        .collect();
    htmls.sort_by(|a, b| a.name.cmp(&b.name));

    let mut sections = Vec::new();
    for (idx, e) in htmls.into_iter().enumerate() {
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

/// Extracts page-by-page text from a PDF using our pure-Rust PDF parser first,
/// falling back to host `pdftotext` when CID/ToUnicode font compression is used.
pub fn extract_pdf(bytes: &[u8], disk_path: Option<&Path>) -> Vec<DocSection> {
    let native = extract_pdf_pure_rust(bytes);
    let native_chars: usize = native.iter().map(|s| s.text.len()).sum();
    if native_chars >= 40 {
        return native;
    }

    // Fallback to `pdftotext -layout` (handles CID fonts, XRef streams, Type0 CMaps)
    let tmp_guard;
    let pdf_path = if let Some(p) = disk_path {
        p.to_path_buf()
    } else {
        let p = std::env::temp_dir().join(format!("askme_pdf_{}.pdf", std::process::id()));
        if std::fs::write(&p, bytes).is_err() {
            return native;
        }
        tmp_guard = Some(p.clone());
        let _ = &tmp_guard;
        p
    };

    let result = Command::new("pdftotext")
        .arg("-layout")
        .arg(&pdf_path)
        .arg("-")
        .output();

    if disk_path.is_none() {
        let _ = std::fs::remove_file(&pdf_path);
    }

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

/// Strips HTML/SVG tags, `<script>`/`<style>` blocks, and decodes entities.
pub fn extract_html_text(html: &str) -> String {
    let mut cleaned = String::with_capacity(html.len() / 2);
    let bytes = html.as_bytes();
    let mut i = 0usize;
    let mut skip_until: Option<&str> = None;

    while i < bytes.len() {
        if let Some(end_tag) = skip_until {
            let lower_rem = html[i..].to_ascii_lowercase();
            if let Some(pos) = lower_rem.find(end_tag) {
                i += pos + end_tag.len();
                skip_until = None;
                continue;
            } else {
                break;
            }
        }
        if bytes[i] == b'<' {
            let tag_end = html[i..].find('>').map(|p| i + p + 1).unwrap_or(bytes.len());
            let tag = html[i..tag_end].to_ascii_lowercase();
            if tag.starts_with("<script") {
                skip_until = Some("</script>");
            } else if tag.starts_with("<style") {
                skip_until = Some("</style>");
            } else if tag.starts_with("<p")
                || tag.starts_with("<div")
                || tag.starts_with("<br")
                || tag.starts_with("<li")
                || tag.starts_with("<h")
                || tag.starts_with("<tr")
            {
                cleaned.push('\n');
            }
            i = tag_end;
        } else {
            let next_lt = html[i..].find('<').map(|p| i + p).unwrap_or(bytes.len());
            cleaned.push_str(&decode_xml_entities(&html[i..next_lt]));
            i = next_lt;
        }
    }
    normalize_whitespace_preserve_lines(&cleaned)
}

/// Extracts readable text from a basic RTF document.
pub fn extract_rtf_text(rtf: &str) -> String {
    let mut out = String::new();
    let bytes = rtf.as_bytes();
    let mut i = 0usize;
    let mut skip_group = 0i32;

    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                if rtf[i..].starts_with("{\\fonttbl")
                    || rtf[i..].starts_with("{\\colortbl")
                    || rtf[i..].starts_with("{\\stylesheet")
                    || rtf[i..].starts_with("{\\*")
                    || skip_group > 0
                {
                    skip_group += 1;
                }
                i += 1;
            }
            b'}' => {
                if skip_group > 0 {
                    skip_group -= 1;
                }
                i += 1;
            }
            b'\\' => {
                i += 1;
                if i >= bytes.len() {
                    break;
                }
                if bytes[i] == b'\'' && i + 2 < bytes.len() {
                    if let Ok(hex) = u8::from_str_radix(&rtf[i + 1..i + 3], 16) {
                        if skip_group == 0 && hex >= 32 {
                            out.push(hex as char);
                        }
                    }
                    i += 3;
                } else {
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    let word = &rtf[start..i];
                    // Optional numeric parameter
                    if i < bytes.len() && (bytes[i] == b'-' || bytes[i].is_ascii_digit()) {
                        i += 1;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                    if i < bytes.len() && bytes[i] == b' ' {
                        i += 1;
                    }
                    if skip_group == 0 && (word == "par" || word == "line") {
                        out.push('\n');
                    }
                }
            }
            b'\r' | b'\n' => i += 1,
            c => {
                if skip_group == 0 && c >= 32 {
                    out.push(c as char);
                }
                i += 1;
            }
        }
    }
    normalize_whitespace_preserve_lines(&out)
}

/// Semantically chunks plain text, Markdown, or source code into navigable
/// sections with exact 1-based line numbers.
pub fn chunk_plain_text(text: &str, is_code: bool) -> Vec<DocSection> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut sections = Vec::new();
    let max_lines = if is_code { 42 } else { 24 };
    let max_chars = if is_code { 1600 } else { 1100 };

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

        if (is_boundary || too_large) && idx > start {
            push_text_chunk(&lines[start..idx], start + 1, idx, is_code, &current_heading, &mut sections);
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
            start + 1,
            lines.len(),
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
            let short = if h.len() > 28 { &h[..28] } else { h.as_str() };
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
    if head.len() > 32 {
        head[..32].to_string()
    } else {
        head.to_string()
    }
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

/// Extracts paragraph text from OpenXML (`w:p`/`w:t` for DOCX, `a:p`/`a:t` for PPTX).
fn extract_xml_paragraphs(xml: &str, p_tag: &str, t_tag: &str) -> Vec<String> {
    let p_open = format!("<{p_tag}");
    let p_close = format!("</{p_tag}>");
    let t_open = format!("<{t_tag}");
    let t_close = format!("</{t_tag}>");

    let mut out = Vec::new();
    for p_seg in xml.split(&p_open).skip(1) {
        let Some(p_end) = p_seg.find(&p_close) else {
            continue;
        };
        let body = &p_seg[..p_end];
        let mut line = String::new();
        for t_seg in body.split(&t_open).skip(1) {
            if let Some(gt) = t_seg.find('>') {
                let rest = &t_seg[gt + 1..];
                if let Some(te) = rest.find(&t_close) {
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
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let pos = xml.find(&open)?;
    let after = &xml[pos + open.len()..];
    let gt = after.find('>')?;
    let body = &after[gt + 1..];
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
            if let Some(semi) = s[idx..].find(';') {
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
