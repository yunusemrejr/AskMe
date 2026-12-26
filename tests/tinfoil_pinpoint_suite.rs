//! End-to-end verification & latency suite for AskMe's visual region pinpoint,
//! multi-timestamp video search, embedded document visual extraction, `.ts`
//! modality disambiguation, zero-false-positive gating, and HNSW/AKM3 scale.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use askme::index::store::{load_index, save_index};
use askme::index::AskMeIndex;
use askme::ingest::deflate::{adler32, crc32};
use askme::ingest::{ingest_paths_parallel, IngestedChunk, IngestedFile};
use askme::ml::patch_net::PATCH_ATTRS;
use askme::ml::regions::VisualRegion;
use askme::ml::tensor::{l2_normalize_in_place, Int8Vec, Rng, EMBED_DIM};
use askme::ml::{AskMeEncoder, Modality};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "askme_tinfoil_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fill_solid_rgb(w: usize, h: usize, rgb: [u8; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 3);
    for _ in 0..(w * h) {
        out.extend_from_slice(&rgb);
    }
    out
}

/// Renders a dark kitchen-counter style backdrop with subtle horizontal tonal bands.
fn make_dark_blue_backdrop(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let fy = y as f32 / h.max(1) as f32;
        let r = (14.0 + fy * 10.0) as u8;
        let g = (22.0 + fy * 14.0) as u8;
        let b = (38.0 + fy * 18.0) as u8;
        for x in 0..w {
            let off = (y * w + x) * 3;
            rgb[off] = r;
            rgb[off + 1] = g;
            rgb[off + 2] = b;
        }
    }
    rgb
}

/// Renders a warm wood/red kitchen backdrop containing zero metallic foil.
fn make_warm_wood_backdrop(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let grain = ((y as f32 * 0.45 + (x as f32 * 0.08).sin() * 2.5).sin() * 14.0) as i32;
            let off = (y * w + x) * 3;
            rgb[off] = (148 + grain).clamp(0, 255) as u8;
            rgb[off + 1] = (72 + grain / 2).clamp(0, 255) as u8;
            rgb[off + 2] = (34 + grain / 3).clamp(0, 255) as u8;
        }
    }
    rgb
}

/// Draws a realistic crinkled metallic silver tinfoil icon centered at normalized
/// `(cx, cy)` with normalized diameter `size` (relative to `min(w, h)`).
fn draw_tinfoil_icon(rgb: &mut [u8], w: usize, h: usize, cx: f32, cy: f32, size: f32) {
    let cx_px = cx * w as f32;
    let cy_px = cy * h as f32;
    let radius = size * (w.min(h) as f32) * 0.5;
    let r2 = radius * radius;

    let x0 = (cx_px - radius - 2.0).floor().max(0.0) as usize;
    let x1 = (cx_px + radius + 2.0).ceil().min(w as f32) as usize;
    let y0 = (cy_px - radius - 2.0).floor().max(0.0) as usize;
    let y1 = (cy_px + radius + 2.0).ceil().min(h as f32) as usize;

    for y in y0..y1 {
        for x in x0..x1 {
            let dx = x as f32 - cx_px;
            let dy = y as f32 - cy_px;
            let d2 = dx * dx + dy * dy;
            if d2 > r2 {
                continue;
            }
            let dist_norm = (d2 / r2).sqrt();
            // Multi-orientation faceted crinkle pattern producing sharp specular
            // highlights adjacent to dark creases — typical of aluminum tinfoil.
            let lx = dx + 13.0;
            let ly = dy - 7.0;
            let f1 = (lx * 0.62 + ly * 0.44).sin() * 0.5 + 0.5;
            let f2 = (lx * 0.41 - ly * 0.77).cos() * 0.5 + 0.5;
            let f3 = ((lx - ly) * 0.53).sin() * 0.5 + 0.5;
            let facet = ((f1 * f2 * 2.7 + f3 * 0.55) * 1.35).fract();
            let base_luma = if facet > 0.66 {
                244.0
            } else if facet < 0.24 {
                84.0
            } else {
                148.0 + facet * 88.0
            };
            // Crisp specular metallic rim contour along the icon boundary.
            let luma = if dist_norm > 0.90 {
                (base_luma * 0.72 + 232.0 * 0.28).min(252.0)
            } else {
                base_luma
            };
            let v = luma.clamp(0.0, 255.0) as u8;
            let off = (y * w + x) * 3;
            rgb[off] = v;
            rgb[off + 1] = v;
            rgb[off + 2] = v.saturating_add(4);
        }
    }
}

fn encode_png_bytes(w: usize, h: usize, rgb: &[u8]) -> Vec<u8> {
    let mut raw_scanlines = Vec::with_capacity(h * (w * 3 + 1));
    for y in 0..h {
        raw_scanlines.push(0u8);
        raw_scanlines.extend_from_slice(&rgb[y * w * 3..(y + 1) * w * 3]);
    }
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
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

fn write_png(path: &Path, w: usize, h: usize, rgb: &[u8]) {
    fs::write(path, encode_png_bytes(w, h, rgb)).expect("write png");
}

fn build_stored_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();

    for &(name, data) in files {
        let local_off = out.len() as u32;
        let crc = crc32(data);
        let size = data.len() as u32;
        let nb = name.as_bytes();

        out.extend_from_slice(&[0x50, 0x4B, 0x03, 0x04]);
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(data);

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

/// Builds a minimal valid PDF 1.4 containing one uncompressed 24-bit RGB XObject image.
fn build_pdf_with_rgb_image(img_w: usize, img_h: usize, rgb: &[u8]) -> Vec<u8> {
    let mut pdf = Vec::new();
    let mut offsets = vec![0usize];
    pdf.extend_from_slice(b"%PDF-1.4\n");

    let push_obj = |buf: &mut Vec<u8>, offs: &mut Vec<usize>, num: usize, body: &[u8]| {
        offs.push(buf.len());
        buf.extend_from_slice(format!("{num} 0 obj\n").as_bytes());
        buf.extend_from_slice(body);
        buf.extend_from_slice(b"\nendobj\n");
    };

    push_obj(&mut pdf, &mut offsets, 1, b"<< /Type /Catalog /Pages 2 0 R >>");
    push_obj(&mut pdf, &mut offsets, 2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    push_obj(
        &mut pdf,
        &mut offsets,
        3,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 256 256] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>",
    );

    let mut img_obj = format!(
        "<< /Type /XObject /Subtype /Image /Width {img_w} /Height {img_h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length {} >>\nstream\n",
        rgb.len()
    )
    .into_bytes();
    img_obj.extend_from_slice(rgb);
    img_obj.extend_from_slice(b"\nendstream");
    push_obj(&mut pdf, &mut offsets, 4, &img_obj);

    let content = b"q 256 0 0 256 0 0 cm /Im0 Do Q";
    let content_obj = format!(
        "<< /Length {} >>\nstream\n{}\nendstream",
        content.len(),
        std::str::from_utf8(content).unwrap()
    );
    push_obj(&mut pdf, &mut offsets, 5, content_obj.as_bytes());

    let xref_off = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes());
    for &off in &offsets[1..] {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n",
            offsets.len()
        )
        .as_bytes(),
    );
    pdf
}

fn bbox_center(b: [f32; 4]) -> (f32, f32) {
    ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)
}

fn has_pdftoppm() -> bool {
    Command::new("pdftoppm")
        .arg("-v")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok()
}

#[test]
fn tinfoil_icon_pinpointed_multi_location_image() {
    let dir = TempDirGuard::new("multi_loc_img");
    let w = 320usize;
    let h = 240usize;
    let mut rgb = make_dark_blue_backdrop(w, h);
    // Two separate tinfoil icons: top-left and bottom-right.
    draw_tinfoil_icon(&mut rgb, w, h, 0.20, 0.25, 0.30);
    draw_tinfoil_icon(&mut rgb, w, h, 0.80, 0.73, 0.30);

    let img_path = dir.path().join("IMG_KITCHEN_99.png");
    write_png(&img_path, w, h, &rgb);

    let encoder = AskMeEncoder::new();
    let ingested = ingest_paths_parallel(&[dir.path().to_path_buf()], &encoder, None);
    let mut index = AskMeIndex::new();
    index.upsert_files(ingested);

    let resp = index.search_matches("a tinfoil icon", &encoder, None, 10);
    let img_hits: Vec<_> = resp
        .matches
        .iter()
        .filter(|m| m.display_name == "IMG_KITCHEN_99.png")
        .collect();
    println!("\n=== Test 1: multi-location image hits ({} elapsed_us) ===", resp.elapsed_us);
    for m in &img_hits {
        println!(
            "  score={:.3} bbox={:?} label={:?} reasons={:?}",
            m.score, m.hit.matched_bbox, m.hit.region_label, m.hit.reasons
        );
    }

    assert!(
        img_hits.len() >= 2,
        "expected >= 2 distinct tinfoil icon hits in the same image, got {}",
        img_hits.len()
    );
    let top_left = img_hits.iter().find(|m| {
        m.hit.matched_bbox.is_some_and(|b| {
            let (cx, cy) = bbox_center(b);
            cx < 0.42 && cy < 0.48
        })
    });
    let bottom_right = img_hits.iter().find(|m| {
        m.hit.matched_bbox.is_some_and(|b| {
            let (cx, cy) = bbox_center(b);
            cx > 0.58 && cy > 0.52
        })
    });
    assert!(
        top_left.is_some(),
        "missing top-left tinfoil bbox in hits: {:?}",
        img_hits.iter().map(|m| m.hit.matched_bbox).collect::<Vec<_>>()
    );
    assert!(
        bottom_right.is_some(),
        "missing bottom-right tinfoil bbox in hits: {:?}",
        img_hits.iter().map(|m| m.hit.matched_bbox).collect::<Vec<_>>()
    );
    assert!(
        top_left.unwrap().score > 0.35 && bottom_right.unwrap().score > 0.35,
        "expected both foil hits > 0.35, got tl={:.3} br={:.3}",
        top_left.unwrap().score,
        bottom_right.unwrap().score
    );
}

#[test]
fn tinfoil_icon_pinpointed_multiple_timestamps_in_video() {
    let dir = TempDirGuard::new("multi_ts_vid");
    let w = 256usize;
    let h = 192usize;
    let fps = 5usize;
    let duration_sec = 10usize;
    let total_frames = fps * duration_sec;

    let blue_card = fill_solid_rgb(w, h, [20, 68, 188]);
    let mut tl_foil = make_dark_blue_backdrop(w, h);
    draw_tinfoil_icon(&mut tl_foil, w, h, 0.22, 0.26, 0.32);
    let wood_scene = make_warm_wood_backdrop(w, h);
    let mut br_foil = make_dark_blue_backdrop(w, h);
    draw_tinfoil_icon(&mut br_foil, w, h, 0.78, 0.72, 0.32);

    let raw_path = dir.path().join("frames.rgb");
    let mut raw = Vec::with_capacity(total_frames * w * h * 3);
    for fi in 0..total_frames {
        let sec = fi / fps;
        let frame = match sec {
            0..=1 => &blue_card,
            2..=3 => &tl_foil,
            4..=5 => &wood_scene,
            6..=7 => &br_foil,
            _ => &blue_card,
        };
        raw.extend_from_slice(frame);
    }
    fs::write(&raw_path, &raw).expect("write raw frames");

    let mp4_path = dir.path().join("VID_OPAQUE_512.mp4");
    let status = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{w}x{h}"),
            "-r",
            &fps.to_string(),
            "-i",
        ])
        .arg(&raw_path)
        .args([
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&mp4_path)
        .status()
        .expect("ffmpeg must be installed");
    assert!(status.success(), "ffmpeg failed to encode tinfoil video");
    let _ = fs::remove_file(&raw_path);

    let encoder = AskMeEncoder::new();
    let ingested = ingest_paths_parallel(&[mp4_path], &encoder, None);
    let mut index = AskMeIndex::new();
    index.upsert_files(ingested);

    let resp = index.search_matches("a tinfoil icon", &encoder, None, 16);
    println!("\n=== Test 2: multi-timestamp video hits ({} elapsed_us) ===", resp.elapsed_us);
    for m in &resp.matches {
        println!(
            "  t={:4.2}s..{:4.2}s loc={} score={:.3} bbox={:?} label={:?}",
            m.hit.start_sec, m.hit.end_sec, m.hit.location, m.score, m.hit.matched_bbox, m.hit.region_label
        );
    }

    let vid_hits: Vec<_> = resp
        .matches
        .iter()
        .filter(|m| m.display_name == "VID_OPAQUE_512.mp4")
        .collect();
    assert!(
        vid_hits.len() >= 2,
        "expected >= 2 distinct video hits for tinfoil icon, got {}",
        vid_hits.len()
    );

    let first_seg = vid_hits.iter().find(|m| {
        m.hit.start_sec >= 1.5
            && m.hit.start_sec <= 4.5
            && m.hit.matched_bbox.is_some_and(|b| bbox_center(b).0 < 0.50)
    });
    let second_seg = vid_hits.iter().find(|m| {
        m.hit.start_sec >= 5.5
            && m.hit.start_sec <= 8.5
            && m.hit.matched_bbox.is_some_and(|b| bbox_center(b).0 > 0.50)
    });
    assert!(
        first_seg.is_some(),
        "expected hit in 2s-4s segment with left-side bbox; hits={:?}",
        vid_hits.iter().map(|m| (m.hit.start_sec, m.hit.matched_bbox, m.score)).collect::<Vec<_>>()
    );
    assert!(
        second_seg.is_some(),
        "expected hit in 6s-8s segment with right-side bbox; hits={:?}",
        vid_hits.iter().map(|m| (m.hit.start_sec, m.hit.matched_bbox, m.score)).collect::<Vec<_>>()
    );
    // Top 2 matches must not come from the plain blue 0.0s intro.
    for m in vid_hits.iter().take(2) {
        assert!(
            m.hit.start_sec >= 1.5,
            "plain blue intro at t={:.2}s must not rank in top 2 (score={:.3})",
            m.hit.start_sec,
            m.score
        );
    }
}

#[test]
fn tinfoil_icon_found_inside_documents_docx_pptx_and_pdf() {
    let dir = TempDirGuard::new("doc_visuals");
    let w = 256usize;
    let h = 256usize;
    let mut foil_rgb = make_dark_blue_backdrop(w, h);
    draw_tinfoil_icon(&mut foil_rgb, w, h, 0.50, 0.50, 0.36);
    let foil_png = encode_png_bytes(w, h, &foil_rgb);

    let sunset_rgb = make_warm_wood_backdrop(w, h);
    let sunset_png = encode_png_bytes(w, h, &sunset_rgb);

    // DOCX with unrelated text + embedded tinfoil icon + unrelated photo.
    let docx_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
  <w:p><w:r><w:t>Quarterly supply chain logistics memorandum covering warehouse schedules and freight billing.</w:t></w:r></w:p>
  <w:p><w:r><w:t>Financial variance commentary for distribution hubs across northern territories.</w:t></w:r></w:p>
</w:body></w:document>"#;
    let docx_bytes = build_stored_zip(&[
        ("word/document.xml", docx_xml.as_bytes()),
        ("word/media/tinfoil_icon.png", &foil_png),
        ("word/media/sunset_photo.png", &sunset_png),
    ]);
    fs::write(dir.path().join("OPS_MEMO_12.docx"), docx_bytes).unwrap();

    // PPTX with 2 unrelated text slides + embedded foil badge.
    let s1 = r#"<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Annual Budget Summary and Headcount Plan</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#;
    let s2 = r#"<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Regional Compliance Audit Timeline</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#;
    let pptx_bytes = build_stored_zip(&[
        ("ppt/slides/slide1.xml", s1.as_bytes()),
        ("ppt/slides/slide2.xml", s2.as_bytes()),
        ("ppt/media/foil_badge.png", &foil_png),
    ]);
    fs::write(dir.path().join("BOARD_DECK_07.pptx"), pptx_bytes).unwrap();

    // PDF with an embedded RGB XObject image rendering the same foil icon.
    let pdf_bytes = build_pdf_with_rgb_image(w, h, &foil_rgb);
    fs::write(dir.path().join("SCAN_ARCHIVE_03.pdf"), pdf_bytes).unwrap();

    let encoder = AskMeEncoder::new();
    let ingested = ingest_paths_parallel(&[dir.path().to_path_buf()], &encoder, None);
    let mut index = AskMeIndex::new();
    index.upsert_files(ingested);

    let resp = index.search_matches("a tinfoil icon", &encoder, None, 15);
    println!("\n=== Test 3: document visual hits ({} elapsed_us) ===", resp.elapsed_us);
    for m in &resp.matches {
        println!(
            "  {} loc={} ref={:?} score={:.3} bbox={:?} label={:?}",
            m.display_name, m.hit.location, m.hit.visual_ref, m.score, m.hit.matched_bbox, m.hit.region_label
        );
    }

    let docx_hit = resp.matches.iter().find(|m| {
        m.display_name == "OPS_MEMO_12.docx"
            && m.hit
                .visual_ref
                .as_deref()
                .is_some_and(|r| r.starts_with("zip_entry:word/media/tinfoil_icon.png"))
    });
    let pptx_hit = resp.matches.iter().find(|m| {
        m.display_name == "BOARD_DECK_07.pptx"
            && m.hit
                .visual_ref
                .as_deref()
                .is_some_and(|r| r.starts_with("zip_entry:ppt/media/foil_badge.png"))
    });

    let docx_hit = docx_hit.expect("DOCX embedded tinfoil_icon.png must match");
    assert!(docx_hit.hit.matched_bbox.is_some(), "DOCX hit must include matched_bbox");
    assert!(docx_hit.score > 0.35, "DOCX hit score too low: {:.3}", docx_hit.score);

    let pptx_hit = pptx_hit.expect("PPTX embedded foil_badge.png must match");
    assert!(pptx_hit.hit.matched_bbox.is_some(), "PPTX hit must include matched_bbox");
    assert!(pptx_hit.score > 0.35, "PPTX hit score too low: {:.3}", pptx_hit.score);

    if has_pdftoppm() {
        let pdf_hit = resp.matches.iter().find(|m| {
            m.display_name == "SCAN_ARCHIVE_03.pdf"
                && m.hit
                    .visual_ref
                    .as_deref()
                    .is_some_and(|r| r.starts_with("pdf_page:"))
        });
        let pdf_hit = pdf_hit.expect("PDF rendered page visual must match when pdftoppm is installed");
        assert!(pdf_hit.hit.matched_bbox.is_some(), "PDF hit must include matched_bbox");
        assert!(pdf_hit.score > 0.30, "PDF hit score too low: {:.3}", pdf_hit.score);
    } else {
        eprintln!("NOTE: pdftoppm not installed; PDF visual render check skipped.");
    }
}

#[test]
fn typescript_ts_file_not_misclassified_as_video_and_no_bogus_zero_matches() {
    let dir = TempDirGuard::new("ts_and_empty");
    let ts_code = r#"export interface CartItem {
  sku: string;
  unitPrice: number;
  quantity: number;
}

export function calculatePrice(items: CartItem[], taxRate: number): number {
  const subtotal = items.reduce((sum, item) => sum + item.unitPrice * item.quantity, 0);
  return Math.round(subtotal * (1 + taxRate) * 100) / 100;
}
"#;
    fs::write(dir.path().join("pricing.ts"), ts_code).unwrap();
    fs::write(
        dir.path().join("notes.txt"),
        "Quarterly budget forecast for office supplies, server racks, and travel reimbursements.",
    )
    .unwrap();
    let solid_blue = fill_solid_rgb(160, 120, [20, 72, 195]);
    write_png(&dir.path().join("solid_blue.png"), 160, 120, &solid_blue);

    let encoder = AskMeEncoder::new();
    let ingested = ingest_paths_parallel(&[dir.path().to_path_buf()], &encoder, None);
    let ts_file = ingested
        .iter()
        .find(|f| f.display_name == "pricing.ts")
        .expect("pricing.ts must be ingested");
    assert_eq!(
        ts_file.modality,
        Modality::Code,
        "TypeScript .ts file must be classified as Code, got {:?}",
        ts_file.modality
    );

    let mut index = AskMeIndex::new();
    index.upsert_files(ingested);

    let code_hits = index.search_matches("calculatePrice", &encoder, None, 5);
    assert!(
        code_hits.matches.iter().any(|m| m.display_name == "pricing.ts"),
        "pricing.ts must be searchable by 'calculatePrice': {:?}",
        code_hits.matches.iter().map(|m| (&m.display_name, m.score)).collect::<Vec<_>>()
    );

    let foil_hits = index.search_matches("a tinfoil icon", &encoder, None, 10);
    println!("\n=== Test 4: negative corpus hits for 'a tinfoil icon' ===");
    for m in &foil_hits.matches {
        println!(
            "  {} score={:.4} bbox={:?} label={:?}",
            m.display_name, m.score, m.hit.matched_bbox, m.hit.region_label
        );
    }
    assert!(
        foil_hits.matches.is_empty(),
        "corpus with only solid-blue image + unrelated text must return 0 bogus matches, got {:?}",
        foil_hits.matches.iter().map(|m| (&m.display_name, m.score)).collect::<Vec<_>>()
    );
}

#[test]
fn blazing_fast_search_latency_and_hnsw_scale() {
    let dir = TempDirGuard::new("latency_2k");
    let mut rng = Rng::new(0x5EED_CAFE_1234_5678);
    let encoder = AskMeEncoder::new();

    let corpus_texts = [
        "Distributed Rust async parser using zero-copy buffers and state machines",
        "Quarterly database replication latency metrics across storage nodes",
        "Kitchen pantry aluminum baking sheet and foil wrap inventory checklist",
        "Urban traffic footage showing a red car parked on the left curb",
        "Nocturnal wildlife camera captured an angry bird flapping at night",
        "Frontend accessibility audit for keyboard focus traps and dialog roles",
        "Compiled SIMD matrix dot product benchmark with AVX2 lanes",
        "Hydroponic greenhouse irrigation schedule and soil moisture telemetry",
    ];
    let (foil_emb, _) = encoder.encode_text("metallic silver crinkled tinfoil icon emblem");
    let (car_emb, _) = encoder.encode_text("red car parked on the left side");
    let (rust_emb, _) = encoder.encode_text("rust async parser zero copy");
    let (bird_emb, _) = encoder.encode_text("angry bird at night");
    let prototypes = [foil_emb, car_emb, rust_emb, bird_emb];

    let total_files = 200usize;
    let chunks_per_file = 10usize; // 2,000 chunks total
    let mut files = Vec::with_capacity(total_files);

    for fi in 0..total_files {
        let mut chunks = Vec::with_capacity(chunks_per_file);
        let modality = match fi % 4 {
            0 => Modality::Image,
            1 => Modality::Video,
            2 => Modality::Code,
            _ => Modality::Document,
        };
        for ci in 0..chunks_per_file {
            let gid = fi * chunks_per_file + ci;
            let base = &prototypes[gid % prototypes.len()];
            let mut v = [0.0f32; EMBED_DIM];
            for (d, out) in v.iter_mut().enumerate() {
                *out = base[d] * 0.65 + rng.next_normal() * 0.18;
            }
            // Make one dedicated golden target stand out sharply.
            if gid == 42 {
                v = foil_emb;
            }
            l2_normalize_in_place(&mut v);
            let text = if gid == 42 {
                "embedded crinkled metallic silver tinfoil icon emblem".to_string()
            } else {
                format!("{} #{gid}", corpus_texts[gid % corpus_texts.len()])
            };
            chunks.push(IngestedChunk {
                location: if modality == Modality::Video {
                    format!("00:{:02}", (ci * 5) % 60)
                } else {
                    format!("Sec {}", ci + 1)
                },
                text,
                start_sec: (ci * 5) as f32,
                end_sec: (ci * 5 + 4) as f32,
                salient_box: [0.1, 0.1, 0.4, 0.4],
                objects: Vec::new(),
                embedding: Int8Vec::quantize(&v),
            });
        }
        files.push(IngestedFile {
            display_name: format!("item_{fi:03}.dat"),
            source_path: format!("/virtual/item_{fi:03}.dat"),
            archive_member: None,
            modality,
            file_size: 4096,
            mtime: 1_700_000_000 + fi as u64,
            content_hash: 0x1000 + fi as u64,
            duration_sec: if modality == Modality::Video { 50.0 } else { 0.0 },
            waveform: Vec::new(),
            chunks,
            tracks: Vec::new(),
        });
    }

    let mut index = AskMeIndex::new();
    index.upsert_files(files);
    assert_eq!(index.counts(), (total_files, total_files * chunks_per_file));

    // Attach localized PatchNet visual regions + visual_ref across chunks to mirror real workloads.
    for (ci, ch) in index.chunks.iter_mut().enumerate() {
        if ci == 42 {
            let mut attrs = [12u8; PATCH_ATTRS];
            attrs[0] = 238; // metallic_foil
            attrs[10] = 215; // icon_emblem
            attrs[20] = 205; // crinkled_faceted
            attrs[31] = 210; // cool_achromatic
            ch.regions.push(VisualRegion {
                bbox: [0.14, 0.18, 0.38, 0.44],
                attrs,
                color: 9,
                position: 0,
                class_id: 255,
                confidence: 240,
                label: "metallic foil icon".to_string(),
            });
            ch.visual_ref = Some("zip_entry:word/media/foil_icon.png".to_string());
        } else if ci % 5 == 0 {
            let mut attrs = [20u8; PATCH_ATTRS];
            attrs[27] = 160; // photorealistic
            ch.regions.push(VisualRegion {
                bbox: [0.30, 0.25, 0.70, 0.75],
                attrs,
                color: (ci % 8) as u8,
                position: 4,
                class_id: 255,
                confidence: 140,
                label: "visual region".to_string(),
            });
        }
    }
    index.rebuild_online_stats();

    let queries = [
        "a tinfoil icon",
        "red car on the left",
        "rust async parser",
        "angry bird at night",
    ];
    let mut times_ms = Vec::with_capacity(20);
    for i in 0..20 {
        let q = queries[i % queries.len()];
        let t0 = Instant::now();
        let resp = index.search_matches(q, &encoder, None, 10);
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert!(!resp.matches.is_empty(), "expected matches for query {q:?}");
    }
    times_ms.sort_by(|a, b| a.total_cmp(b));
    let median_ms = times_ms[times_ms.len() / 2];
    let p95_ms = times_ms[(times_ms.len() * 19) / 20];
    let max_ms = *times_ms.last().unwrap();
    println!(
        "\n=== Test 5: 2,000-chunk search latency (20 queries) ===\n  median={median_ms:.3} ms  p95={p95_ms:.3} ms  max={max_ms:.3} ms"
    );
    assert!(
        median_ms < 8.0,
        "median search latency exceeded 8 ms budget: {median_ms:.3} ms"
    );

    // AKM3 save/load round-trip preserves regions, visual_ref, and top match.
    let akm_path = dir.path().join("scale_2k.akm");
    save_index(&index, &akm_path).expect("save AKM3 index");
    let raw_bytes = fs::read(&akm_path).expect("read saved AKM3");
    assert_eq!(&raw_bytes[..4], b"AKM3", "expected AKM3 magic header");

    let loaded = load_index(&akm_path).expect("load AKM3 index");
    assert_eq!(loaded.counts(), index.counts());
    assert_eq!(loaded.chunks[42].regions.len(), 1);
    assert_eq!(loaded.chunks[42].regions[0].label, "metallic foil icon");
    assert_eq!(
        loaded.chunks[42].visual_ref.as_deref(),
        Some("zip_entry:word/media/foil_icon.png")
    );
    let before = index.search_matches("a tinfoil icon", &encoder, None, 5);
    let after = loaded.search_matches("a tinfoil icon", &encoder, None, 5);
    assert_eq!(before.matches[0].display_name, after.matches[0].display_name);
    assert_eq!(after.matches[0].display_name, "item_004.dat");
    assert_eq!(
        after.matches[0].hit.visual_ref.as_deref(),
        Some("zip_entry:word/media/foil_icon.png")
    );
    assert!(after.matches[0].hit.matched_bbox.is_some());
}
