//! Crisp Anti-Aliased Vector Cairo Renderer for the Optical Pinpoint Bench.
//!
//! Renders:
//! - **AskMe Optical Owl** geometric mark (`draw_mascot`, `draw_optical_owl`) matching `assets/askme.svg`
//! - **Geometric Modality Icons** (`draw_modality_glyph`) tinted by palette
//! - **Architectural Drop Zone Bench** (`draw_drop_stage`), responsive down to `320×220`
//! - **Precision Optical Bounding-Box Overlay + 2× Loupe Zoom Inset** (`draw_pinpoint_overlays`)
//! - **Multi-Match Pin Scrubber** (`draw_timeline_canvas`) with unified `TIMELINE_PAD_X`
//! - **Document Match Minimap** (`draw_doc_minimap`) beside `GtkTextView`

#![allow(unsafe_code)]

use std::f64::consts::PI;

use crate::ingest::format_timestamp;
use crate::ml::Modality;
use crate::objects::TrackSummary;
use crate::ui::ffi::{
    cairo_arc, cairo_close_path, cairo_draw_bgra_crop_scaled, cairo_fill, cairo_fill_preserve,
    cairo_line_to, cairo_measure_text, cairo_move_to, cairo_new_path, cairo_rectangle,
    cairo_restore, cairo_rounded_rect, cairo_save, cairo_scale, cairo_set_dash,
    cairo_set_line_cap, cairo_set_line_join, cairo_set_line_width, cairo_set_source_rgba,
    cairo_stroke, cairo_t, cairo_text, cairo_text_centered, cairo_translate, CAIRO_LINE_CAP_ROUND,
    CAIRO_LINE_JOIN_ROUND,
};
use crate::ui::theme::{Rgb, ThemePalette};

/// Unified horizontal padding shared between timeline drawing and click seeking.
pub const TIMELINE_PAD_X: f64 = 16.0;

const UI_FONT: &str = "Nunito Sans";
const MONO_FONT: &str = "DejaVu Sans Mono";

/// Visual state driving the header Optical Owl mark.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MascotState {
    Idle,
    Indexing,
    DragHover,
    SearchPulse,
}

/// Interactive region/object bounding box drawn on the visual inspection stage.
#[derive(Clone, Debug)]
pub struct OverlayBox {
    pub bbox: [f32; 4],
    pub label: String,
    pub score: f32,
    pub is_primary: bool,
}

#[inline]
fn set_rgb(cr: *mut cairo_t, c: Rgb, a: f64) {
    // SAFETY: `cr` is a valid Cairo drawing context supplied by GTK.
    unsafe { cairo_set_source_rgba(cr, c.0, c.1, c.2, a) }
}

/// Renders the crisp anti-aliased geometric AskMe Optical Owl matching `assets/askme.svg`.
/// Drawn in normalized 64×64 SVG coordinates scaled to `size`.
pub fn draw_optical_owl(
    cr: *mut cairo_t,
    cx: f64,
    cy: f64,
    size: f64,
    pal: &ThemePalette,
    tick: u64,
    state: MascotState,
) {
    let s = (size / 64.0).max(0.1);
    let blink = state == MascotState::Idle && (tick % 120) > 115;
    let scan_x = match state {
        MascotState::Indexing => ((tick as f64) * 0.25).sin() * 1.8,
        MascotState::SearchPulse => ((tick as f64) * 0.5).sin() * 0.6,
        _ => 0.0,
    };

    let plate_fill: Rgb = (0.075, 0.098, 0.141); // #131924
    let plate_rim: Rgb = match state {
        MascotState::DragHover => pal.pinpoint,
        MascotState::Indexing => pal.amber,
        _ => (0.176, 0.290, 0.549), // #2D4A8C
    };
    let housing: Rgb = match state {
        MascotState::DragHover => pal.pinpoint,
        _ => (0.114, 0.306, 0.847), // #1D4ED8
    };
    let pinpoint_dot: Rgb = match state {
        MascotState::Indexing if (tick / 6).is_multiple_of(2) => pal.amber,
        _ => (0.851, 0.220, 0.118), // #D9381E
    };

    // SAFETY: balanced `cairo_save`/`cairo_restore` on valid GTK Cairo context.
    unsafe {
        cairo_save(cr);
        cairo_translate(cr, cx - 32.0 * s, cy - 32.0 * s);
        cairo_scale(cr, s, s);
        cairo_set_line_join(cr, CAIRO_LINE_JOIN_ROUND);
        cairo_set_line_cap(cr, CAIRO_LINE_CAP_ROUND);

        // App plate
        cairo_rounded_rect(cr, 2.0, 2.0, 60.0, 60.0, 14.0);
        set_rgb(cr, plate_fill, 1.0);
        cairo_fill_preserve(cr);
        set_rgb(cr, plate_rim, 1.0);
        cairo_set_line_width(cr, 1.8);
        cairo_stroke(cr);

        // Outer owl optical housing silhouette
        cairo_new_path(cr);
        cairo_move_to(cr, 12.0, 14.0);
        cairo_line_to(cr, 23.0, 21.0);
        cairo_line_to(cr, 41.0, 21.0);
        cairo_line_to(cr, 52.0, 14.0);
        cairo_line_to(cr, 54.0, 15.3);
        cairo_line_to(cr, 54.0, 31.0);
        cairo_arc(cr, 41.5, 31.0, 12.5, 0.0, 0.44 * PI);
        cairo_line_to(cr, 36.2, 49.4);
        cairo_line_to(cr, 32.0, 54.0);
        cairo_line_to(cr, 27.8, 49.4);
        cairo_arc(cr, 22.5, 31.0, 12.5, 0.56 * PI, PI);
        cairo_line_to(cr, 10.0, 15.3);
        cairo_close_path(cr);
        set_rgb(cr, housing, 1.0);
        cairo_fill(cr);

        // Recessed binocular mask
        cairo_rounded_rect(cr, 13.5, 22.0, 37.0, 20.0, 10.0);
        set_rgb(cr, plate_fill, 1.0);
        cairo_fill(cr);

        // Twin white optical loupe lenses
        for &lx in &[22.5, 41.5] {
            cairo_new_path(cr);
            if blink {
                cairo_rounded_rect(cr, lx - 8.4, 30.2, 16.8, 2.8, 1.4);
            } else {
                cairo_arc(cr, lx, 31.5, 8.8, 0.0, 2.0 * PI);
            }
            set_rgb(cr, (1.0, 1.0, 1.0), 1.0);
            cairo_fill(cr);

            if !blink {
                // Aperture
                cairo_new_path(cr);
                cairo_arc(cr, lx + scan_x, 31.5, 4.2, 0.0, 2.0 * PI);
                set_rgb(cr, plate_fill, 1.0);
                cairo_fill(cr);

                // Specular highlight
                cairo_new_path(cr);
                cairo_arc(cr, lx - 1.8 + scan_x * 0.4, 29.7, 1.4, 0.0, 2.0 * PI);
                set_rgb(cr, (1.0, 1.0, 1.0), 1.0);
                cairo_fill(cr);
            }
        }

        // Precision beak chevron
        cairo_new_path(cr);
        cairo_move_to(cr, 28.2, 42.5);
        cairo_line_to(cr, 35.8, 42.5);
        cairo_line_to(cr, 32.0, 49.2);
        cairo_close_path(cr);
        set_rgb(cr, (1.0, 1.0, 1.0), 1.0);
        cairo_fill(cr);

        // Vermilion pinpoint focus dot
        cairo_new_path(cr);
        cairo_arc(cr, 32.0, 31.5, 2.3, 0.0, 2.0 * PI);
        set_rgb(cr, pinpoint_dot, 1.0);
        cairo_fill(cr);

        cairo_restore(cr);
    }
}

/// Header mascot wrapper matching `.askme-topbar` rail fill.
pub fn draw_mascot(
    cr: *mut cairo_t,
    w: f64,
    h: f64,
    tick: u64,
    state: MascotState,
    pal: &ThemePalette,
) {
    set_rgb(cr, pal.rail, 1.0);
    // SAFETY: valid Cairo context.
    unsafe {
        cairo_rectangle(cr, 0.0, 0.0, w, h);
        cairo_fill(cr);
    }
    let size = w.min(h).max(20.0);
    draw_optical_owl(cr, w * 0.5, h * 0.5, size, pal, tick, state);
}

/// Renders a crisp geometric vector icon for each AskMe modality.
pub fn draw_modality_glyph(
    cr: *mut cairo_t,
    w: f64,
    h: f64,
    modality: Modality,
    pal: &ThemePalette,
) {
    let s = w.min(h).max(14.0);
    let ox = (w - s) * 0.5;
    let oy = (h - s) * 0.5;

    let (tint, bg_alpha): (Rgb, f64) = match modality {
        Modality::Video => (pal.pinpoint, 0.12),
        Modality::Audio => (pal.accent, 0.12),
        Modality::Image => (pal.amber, 0.14),
        Modality::Code => (pal.accent, 0.10),
        Modality::Document => (pal.ink_secondary, 0.10),
        Modality::Text => (pal.ink_muted, 0.10),
    };

    // SAFETY: valid Cairo context with balanced save/restore.
    unsafe {
        cairo_save(cr);
        cairo_translate(cr, ox, oy);
        cairo_scale(cr, s / 20.0, s / 20.0);
        cairo_set_line_join(cr, CAIRO_LINE_JOIN_ROUND);
        cairo_set_line_cap(cr, CAIRO_LINE_CAP_ROUND);

        // Quiet rounded tile
        cairo_rounded_rect(cr, 0.5, 0.5, 19.0, 19.0, 4.0);
        set_rgb(cr, tint, bg_alpha);
        cairo_fill_preserve(cr);
        set_rgb(cr, tint, 0.35);
        cairo_set_line_width(cr, 1.0);
        cairo_stroke(cr);

        set_rgb(cr, tint, 0.96);
        cairo_set_line_width(cr, 1.5);

        match modality {
            Modality::Document => {
                // Folded page sheet
                cairo_new_path(cr);
                cairo_move_to(cr, 6.0, 4.2);
                cairo_line_to(cr, 11.8, 4.2);
                cairo_line_to(cr, 14.5, 7.0);
                cairo_line_to(cr, 14.5, 15.8);
                cairo_line_to(cr, 6.0, 15.8);
                cairo_close_path(cr);
                cairo_stroke(cr);
                cairo_new_path(cr);
                cairo_move_to(cr, 8.0, 9.6);
                cairo_line_to(cr, 12.6, 9.6);
                cairo_move_to(cr, 8.0, 12.6);
                cairo_line_to(cr, 12.6, 12.6);
                cairo_stroke(cr);
            }
            Modality::Code => {
                // Clean `< / >` chevrons
                cairo_new_path(cr);
                cairo_move_to(cr, 7.5, 6.5);
                cairo_line_to(cr, 4.4, 10.0);
                cairo_line_to(cr, 7.5, 13.5);
                cairo_move_to(cr, 12.5, 6.5);
                cairo_line_to(cr, 15.6, 10.0);
                cairo_line_to(cr, 12.5, 13.5);
                cairo_move_to(cr, 11.0, 5.8);
                cairo_line_to(cr, 9.0, 14.2);
                cairo_stroke(cr);
            }
            Modality::Image => {
                // Framed mountain + sun
                cairo_rounded_rect(cr, 4.0, 5.0, 12.0, 10.0, 1.6);
                cairo_stroke(cr);
                cairo_new_path(cr);
                cairo_arc(cr, 7.5, 8.2, 1.2, 0.0, 2.0 * PI);
                cairo_fill(cr);
                cairo_new_path(cr);
                cairo_move_to(cr, 5.2, 13.8);
                cairo_line_to(cr, 9.2, 9.8);
                cairo_line_to(cr, 11.5, 12.0);
                cairo_line_to(cr, 13.2, 10.4);
                cairo_line_to(cr, 14.9, 13.8);
                cairo_stroke(cr);
            }
            Modality::Audio => {
                // 4 clean equalizer bars
                let bars = [(6.0, 8.0, 12.0), (8.7, 5.0, 15.0), (11.4, 7.0, 13.0), (14.1, 9.0, 11.0)];
                cairo_set_line_width(cr, 1.7);
                for (bx, y0, y1) in bars {
                    cairo_new_path(cr);
                    cairo_move_to(cr, bx, y0);
                    cairo_line_to(cr, bx, y1);
                    cairo_stroke(cr);
                }
            }
            Modality::Video => {
                // Crisp play frame
                cairo_rounded_rect(cr, 3.8, 5.0, 12.4, 10.0, 1.8);
                cairo_stroke(cr);
                cairo_new_path(cr);
                cairo_move_to(cr, 8.5, 7.4);
                cairo_line_to(cr, 13.0, 10.0);
                cairo_line_to(cr, 8.5, 12.6);
                cairo_close_path(cr);
                cairo_fill(cr);
            }
            Modality::Text => {
                // Three clean lines
                cairo_new_path(cr);
                cairo_move_to(cr, 5.2, 7.0);
                cairo_line_to(cr, 14.8, 7.0);
                cairo_move_to(cr, 5.2, 10.2);
                cairo_line_to(cr, 14.8, 10.2);
                cairo_move_to(cr, 5.2, 13.4);
                cairo_line_to(cr, 11.4, 13.4);
                cairo_stroke(cr);
            }
        }
        cairo_restore(cr);
    }
}

/// Draws a crisp rounded cropped visual thumbnail inside a result-list row slot.
pub fn draw_thumbnail_tile(
    cr: *mut cairo_t,
    w: f64,
    h: f64,
    bgra: &[u8],
    fw: usize,
    fh: usize,
    pal: &ThemePalette,
) {
    let pad_x = ((w - 32.0) * 0.5).max(0.0);
    let pad_y = ((h - 24.0) * 0.5).max(0.0);
    let tw = (w - 2.0 * pad_x).max(8.0);
    let th = (h - 2.0 * pad_y).max(8.0);
    unsafe {
        cairo_rounded_rect(cr, pad_x, pad_y, tw, th, 3.0);
        set_rgb(cr, pal.matte, 1.0);
        cairo_fill(cr);
    }
    cairo_draw_bgra_crop_scaled(cr, bgra, fw, fh, [0.0, 0.0, 1.0, 1.0], pad_x, pad_y, tw, th, 3.0);
    unsafe {
        cairo_rounded_rect(cr, pad_x + 0.5, pad_y + 0.5, tw - 1.0, th - 1.0, 3.0);
        set_rgb(cr, pal.border_strong, if pal.dark { 0.72 } else { 0.85 });
        cairo_set_line_width(cr, 1.0);
        cairo_stroke(cr);
    }
}

/// Renders the architectural Drop Zone Bench canvas (gracefully responsive down to 320×220).
pub fn draw_drop_stage(
    cr: *mut cairo_t,
    w: f64,
    h: f64,
    tick: u64,
    drag_hover: bool,
    pal: &ThemePalette,
) {
    let _ = tick;
    set_rgb(cr, pal.ground, 1.0);
    // SAFETY: valid Cairo context.
    unsafe {
        cairo_rectangle(cr, 0.0, 0.0, w, h);
        cairo_fill(cr);
    }

    let box_w = (w * 0.62).clamp(260.0, 560.0).min((w - 28.0).max(180.0));
    let box_h = (h * 0.44).clamp(156.0, 212.0).min((h - 28.0).max(120.0));
    let bx = ((w - box_w) * 0.5).round();
    let by = ((h - box_h) * 0.5).round();
    let cx = w * 0.5;
    let compact = box_w < 430.0 || box_h < 168.0;

    unsafe {
        cairo_rounded_rect(cr, bx, by, box_w, box_h, 10.0);
        set_rgb(cr, pal.elevated, 1.0);
        cairo_fill_preserve(cr);
        if drag_hover {
            cairo_set_line_width(cr, 1.5);
            set_rgb(cr, pal.pinpoint, 0.95);
        } else {
            cairo_set_line_width(cr, 1.0);
            set_rgb(cr, pal.border, 1.0);
        }
        cairo_stroke(cr);
    }

    let headline = if drag_hover {
        "Release to index into AskMe"
    } else if compact {
        "Drop files to search"
    } else {
        "Drop files to search moments, objects, and passages"
    };
    set_rgb(cr, pal.ink, 1.0);
    cairo_text_centered(
        cr,
        UI_FONT,
        if compact { 14.5 } else { 16.5 },
        true,
        cx,
        by + box_h * if compact { 0.30 } else { 0.34 },
        headline,
    );

    if compact {
        set_rgb(cr, pal.ink_secondary, 1.0);
        cairo_text_centered(
            cr,
            UI_FONT,
            11.0,
            false,
            cx,
            by + box_h * 0.50,
            "Pinpoints visual elements, timestamps, and text",
        );
        cairo_text_centered(
            cr,
            UI_FONT,
            11.0,
            false,
            cx,
            by + box_h * 0.62,
            "inside videos, documents, images, and code.",
        );
    } else {
        set_rgb(cr, pal.ink_secondary, 1.0);
        cairo_text_centered(
            cr,
            UI_FONT,
            12.0,
            false,
            cx,
            by + box_h * 0.53,
            "Pinpoints visual elements, timestamps, and text inside videos, documents, images, and code.",
        );
    }

    let div_w = (box_w - 64.0).max(80.0);
    let div_y = (by + box_h * if compact { 0.72 } else { 0.67 }).round();
    unsafe {
        set_rgb(cr, pal.border, 0.85);
        cairo_rectangle(cr, cx - div_w * 0.5, div_y, div_w, 1.0);
        cairo_fill(cr);
    }

    let sub = if compact {
        "PDF · DOCX · Code · Image · Audio · Video"
    } else {
        "PDF · DOCX · PPTX · XLSX · Code · ZIP/TAR · Images · Audio · Video"
    };
    set_rgb(cr, pal.ink_muted, 1.0);
    cairo_text_centered(
        cr,
        UI_FONT,
        if compact { 10.0 } else { 11.0 },
        false,
        cx,
        by + box_h * if compact { 0.85 } else { 0.82 },
        sub,
    );
}

/// Converts a normalized `[x0, y0, x1, y1]` box into pixel coords clamped inside `img_rect`.
fn box_to_px(img_rect: (f64, f64, f64, f64), bbox: [f32; 4]) -> (f64, f64, f64, f64) {
    let (dx, dy, dw, dh) = img_rect;
    let x0 = (bbox[0] as f64).clamp(0.0, 0.98);
    let y0 = (bbox[1] as f64).clamp(0.0, 0.98);
    let x1 = (bbox[2] as f64).clamp(x0 + 0.02, 1.0);
    let y1 = (bbox[3] as f64).clamp(y0 + 0.02, 1.0);
    (dx + x0 * dw, dy + y0 * dh, (x1 - x0) * dw, (y1 - y0) * dh)
}

/// Hit-tests which overlay box contains `(x, y)`, preferring the smallest matching box.
pub fn hit_test_overlay_box(
    img_rect: (f64, f64, f64, f64),
    boxes: &[OverlayBox],
    x: f64,
    y: f64,
) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (i, b) in boxes.iter().enumerate() {
        let (bx, by, bw, bh) = box_to_px(img_rect, b.bbox);
        if x >= bx - 3.0 && x <= bx + bw + 3.0 && y >= by - 3.0 && y <= by + bh + 3.0 {
            let area = bw * bh;
            if best.is_none_or(|(_, ba)| area < ba) {
                best = Some((i, area));
            }
        }
    }
    best.map(|(i, _)| i)
}

/// Checks whether two `(x, y, w, h)` rectangles overlap.
#[inline]
fn rects_intersect(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> bool {
    a.0 < b.0 + b.2 && a.0 + a.2 > b.0 && a.1 < b.1 + b.3 && a.1 + a.3 > b.1
}

/// Draws precision optical bounding boxes, a floating tag strictly clamped inside
/// `img_rect` for the focused/primary hit only, and a 2× Optical Loupe Zoom Inset
/// when the focused region is genuinely small and a corner has zero overlap with any box.
pub fn draw_pinpoint_overlays(
    cr: *mut cairo_t,
    img_rect: (f64, f64, f64, f64),
    frame_bgra: Option<(&[u8], usize, usize)>,
    boxes: &[OverlayBox],
    active_idx: Option<usize>,
    pal: &ThemePalette,
) {
    let (dx, dy, dw, dh) = img_rect;
    if dw < 32.0 || dh < 32.0 || boxes.is_empty() {
        return;
    }

    let primary_idx = active_idx
        .filter(|&i| i < boxes.len())
        .or_else(|| boxes.iter().position(|b| b.is_primary))
        .unwrap_or(0);

    // 1. Secondary matched boxes on the same frame/image (quiet 1.5px Cobalt outline, NO text pill)
    for (i, b) in boxes.iter().enumerate() {
        if i == primary_idx {
            continue;
        }
        let (bx, by, bw, bh) = box_to_px(img_rect, b.bbox);
        if bw > dw * 0.96 && bh > dh * 0.96 {
            continue;
        }
        unsafe {
            set_rgb(cr, pal.subtle_box, 0.55);
            cairo_set_line_width(cr, 1.5);
            cairo_rectangle(cr, bx, by, bw, bh);
            cairo_stroke(cr);
        }
    }

    // 2. Primary matched region (consistent Vermilion #DC2626 precision brackets + 1.5px frame + clamped tag)
    const VERMILION: Rgb = (0.863, 0.149, 0.149); // #DC2626
    let prim = &boxes[primary_idx];
    let (px, py, pw, ph) = box_to_px(img_rect, prim.bbox);
    let is_full_frame = pw > dw * 0.95 && ph > dh * 0.95;
    if !is_full_frame {
        let cl = (pw.min(ph) * 0.24).clamp(9.0, 22.0);
        unsafe {
            set_rgb(cr, VERMILION, 0.08);
            cairo_rectangle(cr, px, py, pw, ph);
            cairo_fill(cr);

            set_rgb(cr, VERMILION, 0.95);
            cairo_set_line_width(cr, 1.5);
            cairo_rectangle(cr, px, py, pw, ph);
            cairo_stroke(cr);

            // Crisp 2px Vermilion corner brackets in both Light and Dark modes
            cairo_set_line_width(cr, 2.0);
            cairo_new_path(cr);
            // TL
            cairo_move_to(cr, px + cl, py);
            cairo_line_to(cr, px, py);
            cairo_line_to(cr, px, py + cl);
            // TR
            cairo_move_to(cr, px + pw - cl, py);
            cairo_line_to(cr, px + pw, py);
            cairo_line_to(cr, px + pw, py + cl);
            // BL
            cairo_move_to(cr, px + cl, py + ph);
            cairo_line_to(cr, px, py + ph);
            cairo_line_to(cr, px, py + ph - cl);
            // BR
            cairo_move_to(cr, px + pw - cl, py + ph);
            cairo_line_to(cr, px + pw, py + ph);
            cairo_line_to(cr, px + pw, py + ph - cl);
            cairo_stroke(cr);
        }
    }

    // Floating tag clamped strictly inside img_rect
    if !prim.label.is_empty() {
        let tag = if prim.score > 0.01 {
            format!("{} · {}%", prim.label, (prim.score * 100.0).round() as i32)
        } else {
            prim.label.clone()
        };
        let tw = (cairo_measure_text(cr, UI_FONT, 11.0, true, &tag) + 12.0).min((dw - 8.0).max(24.0));
        let th = 19.0;
        let tx = px.min((dx + dw - tw - 2.0).max(dx + 2.0)).max(dx + 2.0);
        let ty = if py - th - 4.0 >= dy + 2.0 {
            py - th - 4.0
        } else if py + ph + th + 4.0 <= dy + dh - 2.0 && !is_full_frame {
            py + ph + 4.0
        } else {
            (py + 4.0).min((dy + dh - th - 2.0).max(dy + 2.0))
        };
        unsafe {
            // Deep Optical Vermilion (#B91C1C) guarantees ~6.4:1 contrast with white text
            // in both Light and Dark themes (matching the #DC2626 corner brackets).
            cairo_rounded_rect(cr, tx, ty, tw, th, 4.0);
            set_rgb(cr, (0.725, 0.110, 0.110), 0.96);
            cairo_fill(cr);
        }
        set_rgb(cr, (1.0, 1.0, 1.0), 1.0);
        cairo_text(cr, UI_FONT, 11.0, true, tx + 6.0, ty + 13.0, &tag);
    }

    // 3. 2× Optical Loupe Zoom Inset only for genuinely small targets and a clear corner
    let norm_w = (prim.bbox[2] - prim.bbox[0]).clamp(0.0, 1.0);
    let norm_h = (prim.bbox[3] - prim.bbox[1]).clamp(0.0, 1.0);
    let norm_area = norm_w * norm_h;
    let target_is_small = norm_area > 0.0 && norm_w < 0.30 && norm_h < 0.30 && norm_area < 0.12;
    if target_is_small && dw >= 260.0 && dh >= 210.0 {
        if let Some((bgra, fw, fh)) = frame_bgra {
            let cap_h = 18.0;
            let loupe_size = (116.0f64).min(dw * 0.30).min((dh - cap_h - 24.0) * 0.42).floor();
            let loupe_h = loupe_size + cap_h;
            let margin = 12.0;
            let bcx = (prim.bbox[0] + prim.bbox[2]) * 0.5;
            let bcy = (prim.bbox[1] + prim.bbox[3]) * 0.5;
            let corners = [
                (dx + margin, dy + margin),                                    // top-left
                (dx + dw - loupe_size - margin, dy + margin),                  // top-right
                (dx + margin, dy + dh - loupe_h - margin),                     // bottom-left
                (dx + dw - loupe_size - margin, dy + dh - loupe_h - margin),   // bottom-right
            ];
            // Prefer the corner farthest from the primary target center, then any clear corner
            let mut order = [0usize, 1, 2, 3];
            order.sort_by(|&ia, &ib| {
                let (ax, ay) = corners[ia];
                let (bx, by) = corners[ib];
                let pcx = dx + bcx as f64 * dw;
                let pcy = dy + bcy as f64 * dh;
                let da = (ax + loupe_size * 0.5 - pcx).powi(2) + (ay + loupe_h * 0.5 - pcy).powi(2);
                let db = (bx + loupe_size * 0.5 - pcx).powi(2) + (by + loupe_h * 0.5 - pcy).powi(2);
                db.total_cmp(&da)
            });

            let clear_corner = order.into_iter().map(|i| corners[i]).find(|&(cx, cy)| {
                let lrect = (cx - 3.0, cy - 3.0, loupe_size + 6.0, loupe_h + 6.0);
                !boxes
                    .iter()
                    .any(|b| rects_intersect(lrect, box_to_px(img_rect, b.bbox)))
            });

            if let Some((lx, ly)) = clear_corner {
                // Neutral optical-lens bezel colors (distinct from Vermilion detection box)
                let bezel_outer: Rgb = (0.886, 0.910, 0.941); // #E2E8F0
                let bezel_inner: Rgb = (0.059, 0.090, 0.165); // #0F172A
                let leader_slate: Rgb = (0.580, 0.639, 0.722); // #94A3B8

                // Add modest context padding around the matched bbox
                let pad_w = norm_w * 0.16;
                let pad_h = norm_h * 0.16;
                let crop = [
                    (prim.bbox[0] - pad_w).clamp(0.0, 0.96),
                    (prim.bbox[1] - pad_h).clamp(0.0, 0.96),
                    (prim.bbox[2] + pad_w).clamp(0.04, 1.0),
                    (prim.bbox[3] + pad_h).clamp(0.04, 1.0),
                ];

                // Dashed neutral optical leader line from primary box edge to nearest loupe corner
                let lcx = lx + loupe_size * 0.5;
                let lcy = ly + loupe_h * 0.5;
                let pcx = px + pw * 0.5;
                let pcy = py + ph * 0.5;
                let p_conn_x = if lcx < pcx { px } else { px + pw };
                let p_conn_y = if lcy < pcy { py } else { py + ph };
                let l_conn_x = if lcx < pcx { lx + loupe_size } else { lx };
                let l_conn_y = if lcy < pcy { ly + loupe_h } else { ly };
                unsafe {
                    let dashes = [4.0f64, 3.0f64];
                    cairo_set_dash(cr, dashes.as_ptr(), 2, 0.0);
                    set_rgb(cr, leader_slate, 0.78);
                    cairo_set_line_width(cr, 1.25);
                    cairo_new_path(cr);
                    cairo_move_to(cr, p_conn_x, p_conn_y);
                    cairo_line_to(cr, l_conn_x, l_conn_y);
                    cairo_stroke(cr);
                    cairo_set_dash(cr, std::ptr::null(), 0, 0.0);

                    // Outer dark bezel backing covering image + dedicated 18px footer strip
                    cairo_rounded_rect(cr, lx - 1.0, ly - 1.0, loupe_size + 2.0, loupe_h + 2.0, 7.0);
                    set_rgb(cr, bezel_inner, 1.0);
                    cairo_fill(cr);
                }

                // Draw cropped image strictly inside top `lx..lx+loupe_size, ly..ly+loupe_size`
                // so the footer strip below NEVER covers a single pixel of the zoomed crop.
                cairo_draw_bgra_crop_scaled(
                    cr,
                    bgra,
                    fw,
                    fh,
                    crop,
                    lx,
                    ly,
                    loupe_size,
                    loupe_size,
                    5.0,
                );

                // Dedicated 18px dark footer strip strictly BELOW the cropped image
                unsafe {
                    cairo_rounded_rect(cr, lx, ly + loupe_size - 2.0, loupe_size, cap_h + 2.0, 5.0);
                    set_rgb(cr, bezel_inner, 1.0);
                    cairo_fill(cr);
                    // Square off top edge of footer strip so it joins cleanly under the crop
                    cairo_rectangle(cr, lx, ly + loupe_size, loupe_size, 6.0);
                    set_rgb(cr, bezel_inner, 1.0);
                    cairo_fill(cr);
                    // Hairline separator between crop and footer strip
                    cairo_rectangle(cr, lx, ly + loupe_size, loupe_size, 1.0);
                    set_rgb(cr, (0.200, 0.255, 0.333), 0.90);
                    cairo_fill(cr);

                    // Inner 1px #0F172A border
                    cairo_rounded_rect(cr, lx + 0.5, ly + 0.5, loupe_size - 1.0, loupe_h - 1.0, 6.0);
                    cairo_set_line_width(cr, 1.0);
                    set_rgb(cr, bezel_inner, 1.0);
                    cairo_stroke(cr);

                    // Outer 2px #E2E8F0 neutral optical-lens bezel ring
                    cairo_rounded_rect(cr, lx - 1.5, ly - 1.5, loupe_size + 3.0, loupe_h + 3.0, 7.5);
                    cairo_set_line_width(cr, 2.0);
                    set_rgb(cr, bezel_outer, 0.96);
                    cairo_stroke(cr);
                }
                set_rgb(cr, bezel_outer, 0.98);
                cairo_text_centered(
                    cr,
                    MONO_FONT,
                    9.5,
                    true,
                    lx + loupe_size * 0.5,
                    ly + loupe_size + 12.5,
                    "2× LOUPE",
                );
            }
        }
    }
}

/// Maps a canvas X coordinate to a timestamp using the unified `TIMELINE_PAD_X`.
#[inline]
pub fn timeline_x_to_sec(w: f64, duration_sec: f32, x: f64) -> f32 {
    if duration_sec <= 0.05 {
        return 0.0;
    }
    let usable_w = (w - 2.0 * TIMELINE_PAD_X).max(1.0);
    let frac = ((x - TIMELINE_PAD_X) / usable_w).clamp(0.0, 1.0) as f32;
    frac * duration_sec
}

/// Returns the index in `match_times` if `(x, y)` hits one of the clickable pinpoint markers.
pub fn hit_test_timeline_pin(
    w: f64,
    duration_sec: f32,
    match_times: &[f32],
    x: f64,
    y: f64,
    max_pin_y: f64,
) -> Option<usize> {
    if duration_sec <= 0.05 || match_times.is_empty() || y > max_pin_y {
        return None;
    }
    let usable_w = (w - 2.0 * TIMELINE_PAD_X).max(1.0);
    let mut best: Option<(usize, f64)> = None;
    for (i, &t) in match_times.iter().enumerate() {
        let px = TIMELINE_PAD_X + (t / duration_sec).clamp(0.0, 1.0) as f64 * usable_w;
        let dist = (x - px).abs();
        if dist <= 10.0 && best.is_none_or(|(_, bd)| dist < bd) {
            best = Some((i, dist));
        }
    }
    best.map(|(i, _)| i)
}

/// Renders the multi-match pin scrubber for Video (compact bar) or Audio (hero + 16-band EQ).
#[allow(clippy::too_many_arguments)]
pub fn draw_timeline_canvas(
    cr: *mut cairo_t,
    w: f64,
    h: f64,
    waveform: &[u8],
    heatmap: &[f32],
    tracks: &[TrackSummary],
    duration_sec: f32,
    pos_sec: f32,
    match_sec: f32,
    file_match_times: &[f32],
    eq_levels: &[f32; 16],
    audio_hero: bool,
    tick: u64,
    pal: &ThemePalette,
) {
    set_rgb(cr, pal.elevated, 1.0);
    unsafe {
        cairo_rectangle(cr, 0.0, 0.0, w, h);
        cairo_fill(cr);
    }

    let _ = tracks;
    let usable_w = (w - 2.0 * TIMELINE_PAD_X).max(20.0);
    let axis_band_h = if audio_hero { 22.0 } else { 0.0 };
    let pin_band_h = 26.0;

    let (wave_top, wave_h) = if audio_hero && h >= 160.0 {
        let eq_top: f64 = 18.0;
        let eq_h: f64 = 84.0;
        let bar_area_w = (usable_w * 0.56).min(380.0);
        let eq_ox = (w - bar_area_w) * 0.5;
        let gap: f64 = 5.0;
        let bar_w = ((bar_area_w / 16.0) - gap).max(6.0);
        let cell_h: f64 = 5.0;
        let max_cells = ((eq_h - 10.0) / (cell_h + 2.0)).floor().max(4.0) as usize;

        for (i, &lvl) in eq_levels.iter().enumerate() {
            let idle_ripple =
                ((tick as f64 * 0.06 + i as f64 * 0.55).sin() * 0.5 + 0.5) as f32 * 0.08;
            let active = lvl.max(idle_ripple);
            let cells = ((active * max_cells as f32).round() as usize).clamp(1, max_cells);
            let bx = eq_ox + i as f64 * (bar_w + gap);
            for c in 0..cells {
                let by = eq_top + eq_h - (c as f64 + 1.0) * (cell_h + 2.0);
                let col = if c as f32 > max_cells as f32 * 0.72 {
                    pal.pinpoint
                } else {
                    pal.accent
                };
                set_rgb(cr, col, 0.90);
                unsafe {
                    cairo_rounded_rect(cr, bx, by, bar_w, cell_h, 1.5);
                    cairo_fill(cr);
                }
            }
        }
        set_rgb(cr, pal.border, 1.0);
        unsafe {
            cairo_rectangle(cr, eq_ox, eq_top + eq_h + 2.0, bar_area_w, 1.0);
            cairo_fill(cr);
        }

        let wt = eq_top + eq_h + 22.0 + pin_band_h;
        let wh = (h - wt - axis_band_h - 8.0).clamp(64.0, 220.0);
        (wt, wh)
    } else {
        let wt = pin_band_h + 2.0;
        let wh = (h - wt - 4.0).max(20.0);
        (wt, wh)
    };

    let mid_y = wave_top + wave_h * 0.5;
    set_rgb(cr, pal.border, 0.9);
    unsafe {
        cairo_rectangle(cr, TIMELINE_PAD_X, mid_y, usable_w, 1.0);
        cairo_fill(cr);
    }

    // Waveform silhouette + relevance density envelope
    let bars = waveform.len().max(heatmap.len()).max(72);
    let step = usable_w / bars as f64;
    let bar_w = (step - 1.0).max(1.5);

    for i in 0..bars {
        let frac = i as f64 / bars as f64;
        let wf_val = if !waveform.is_empty() {
            let wi = ((frac * waveform.len() as f64) as usize).min(waveform.len() - 1);
            (waveform[wi] as f64 / 255.0).max(0.08)
        } else {
            0.22
        };
        let heat = if !heatmap.is_empty() {
            let hi = ((frac * heatmap.len() as f64) as usize).min(heatmap.len() - 1);
            heatmap[hi] as f64
        } else {
            0.0
        };

        let x = TIMELINE_PAD_X + i as f64 * step;
        let half_h = (wf_val * wave_h * 0.44).max(2.0);
        if heat > 0.52 {
            set_rgb(cr, pal.amber_tint, if pal.dark { 0.85 } else { 0.95 });
            unsafe {
                cairo_rectangle(cr, x, mid_y - half_h - 3.0, step.ceil(), half_h * 2.0 + 6.0);
                cairo_fill(cr);
            }
            set_rgb(cr, pal.amber, 0.92);
        } else {
            set_rgb(cr, pal.border_strong, if pal.dark { 0.82 } else { 0.88 });
        }
        unsafe {
            cairo_rectangle(cr, x, mid_y - half_h, bar_w, half_h * 2.0);
            cairo_fill(cr);
        }
    }

    // Clickable match pins: Active = Vermilion (#DC2626), Inactive = Slate/Cobalt (#3B82F6 / #60A5FA)
    // with non-overlapping tabular timestamp labels right beneath each pin head.
    if duration_sec > 0.05 {
        let pin_y = wave_top - 19.0;
        let label_y = wave_top - 4.0;
        let active_pin_color: Rgb = (0.863, 0.149, 0.149); // #DC2626
        let inactive_pin_color: Rgb = if pal.dark {
            (0.376, 0.647, 0.980) // #60A5FA
        } else {
            (0.231, 0.510, 0.965) // #3B82F6
        };

        let mut pins: Vec<(f64, f32, bool)> = file_match_times
            .iter()
            .map(|&mt| {
                let mf = (mt / duration_sec).clamp(0.0, 1.0) as f64;
                let mx = TIMELINE_PAD_X + mf * usable_w;
                let is_active = (mt - match_sec).abs() < 0.35;
                (mx, mt, is_active)
            })
            .collect();

        // Draw inactive pins first so active Vermilion pin sits crisply on top
        pins.sort_by_key(|p| p.2);
        for &(mx, _mt, is_active) in &pins {
            let r = if is_active { 5.0 } else { 3.5 };
            let pin_col = if is_active {
                active_pin_color
            } else {
                inactive_pin_color
            };

            // Stem line
            set_rgb(cr, pin_col, if is_active { 0.95 } else { 0.55 });
            unsafe {
                cairo_rectangle(cr, mx - 0.75, pin_y + r, 1.5, wave_h + 19.0 - r);
                cairo_fill(cr);

                // Diamond head
                cairo_new_path(cr);
                cairo_move_to(cr, mx, pin_y - r);
                cairo_line_to(cr, mx + r, pin_y);
                cairo_line_to(cr, mx, pin_y + r);
                cairo_line_to(cr, mx - r, pin_y);
                cairo_close_path(cr);
                set_rgb(cr, pin_col, 1.0);
                if is_active {
                    cairo_fill_preserve(cr);
                    set_rgb(cr, pal.elevated, 1.0);
                    cairo_set_line_width(cr, 1.4);
                    cairo_stroke(cr);
                } else {
                    cairo_fill(cr);
                }
            }
        }

        // Render pin timestamp labels prioritizing active pin, skipping overlaps within 44px
        let mut label_order = pins.clone();
        label_order.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.total_cmp(&b.0)));
        let mut placed_xs: Vec<f64> = Vec::with_capacity(label_order.len());
        for (mx, mt, is_active) in label_order {
            if placed_xs.iter().any(|&px| (px - mx).abs() < 44.0) {
                continue;
            }
            let ts = format_timestamp(mt);
            let tw = cairo_measure_text(cr, MONO_FONT, 9.5, is_active, &ts);
            let tx = (mx - tw * 0.5).clamp(TIMELINE_PAD_X, (w - TIMELINE_PAD_X - tw).max(TIMELINE_PAD_X));
            set_rgb(
                cr,
                if is_active {
                    active_pin_color
                } else {
                    pal.ink_muted
                },
                1.0,
            );
            cairo_text(cr, MONO_FONT, 9.5, is_active, tx, label_y, &ts);
            placed_xs.push(mx);
        }

        // Playhead cursor (Cobalt vertical hairline + crisp cap)
        let pf = (pos_sec / duration_sec).clamp(0.0, 1.0) as f64;
        let px = TIMELINE_PAD_X + pf * usable_w;
        set_rgb(cr, pal.accent, 1.0);
        unsafe {
            cairo_rectangle(cr, px - 1.0, wave_top - 2.0, 2.0, wave_h + 4.0);
            cairo_fill(cr);
            cairo_new_path(cr);
            cairo_move_to(cr, px - 4.0, wave_top - 5.0);
            cairo_line_to(cr, px + 4.0, wave_top - 5.0);
            cairo_line_to(cr, px, wave_top);
            cairo_close_path(cr);
            cairo_fill(cr);
        }
    }

    // Time axis labels (only in spacious audio hero canvas)
    if audio_hero && duration_sec > 0.5 {
        set_rgb(cr, pal.ink_muted, 1.0);
        let y_lbl = h - 7.0;
        cairo_text(cr, MONO_FONT, 10.0, false, TIMELINE_PAD_X, y_lbl, "00:00");
        cairo_text_centered(
            cr,
            MONO_FONT,
            10.0,
            false,
            w * 0.5,
            y_lbl,
            &format_timestamp(duration_sec * 0.5),
        );
        let end_s = format_timestamp(duration_sec);
        let end_w = cairo_measure_text(cr, MONO_FONT, 10.0, false, &end_s);
        cairo_text(
            cr,
            MONO_FONT,
            10.0,
            false,
            w - TIMELINE_PAD_X - end_w,
            y_lbl,
            &end_s,
        );
    }

    // Top hairline divider
    set_rgb(cr, pal.border, 1.0);
    unsafe {
        cairo_rectangle(cr, 0.0, 0.0, w, 1.0);
        cairo_fill(cr);
    }
}

/// Renders the slender 24px vertical Document Match Minimap beside `GtkTextView`.
/// Each entry in `ticks` is `(normalized_y_frac, is_active_match)`.
pub fn draw_doc_minimap(
    cr: *mut cairo_t,
    w: f64,
    h: f64,
    ticks: &[(f32, bool)],
    view_start: f32,
    view_len: f32,
    pal: &ThemePalette,
) {
    set_rgb(cr, pal.rail, 1.0);
    unsafe {
        cairo_rectangle(cr, 0.0, 0.0, w, h);
        cairo_fill(cr);
    }

    // Subtle viewport lens
    let pad_y = 6.0;
    let usable_h = (h - 2.0 * pad_y).max(16.0);
    let vy = pad_y + (view_start.clamp(0.0, 1.0) as f64) * usable_h;
    let vh = ((view_len.clamp(0.06, 1.0) as f64) * usable_h).min(usable_h - (vy - pad_y)).max(12.0);
    unsafe {
        cairo_rounded_rect(cr, 3.0, vy, (w - 6.0).max(6.0), vh, 2.0);
        set_rgb(cr, pal.accent, if pal.dark { 0.16 } else { 0.12 });
        cairo_fill_preserve(cr);
        set_rgb(cr, pal.accent, 0.45);
        cairo_set_line_width(cr, 1.0);
        cairo_stroke(cr);
    }

    // Match ticks
    for &(frac, active) in ticks {
        let ty = pad_y + (frac.clamp(0.0, 1.0) as f64) * usable_h;
        if active {
            set_rgb(cr, pal.pinpoint, 1.0);
            unsafe {
                cairo_rounded_rect(cr, 2.0, ty - 2.0, (w - 4.0).max(6.0), 4.5, 1.5);
                cairo_fill(cr);
            }
        } else {
            set_rgb(cr, pal.amber, 0.85);
            unsafe {
                cairo_rounded_rect(cr, 4.0, ty - 1.5, (w - 8.0).max(4.0), 3.0, 1.0);
                cairo_fill(cr);
            }
        }
    }

    // Left hairline border
    set_rgb(cr, pal.border, 1.0);
    unsafe {
        cairo_rectangle(cr, 0.0, 0.0, 1.0, h);
        cairo_fill(cr);
    }
}

/// Returns the matching tick index if clicking near a match tick on the document minimap.
pub fn hit_test_minimap_match(h: f64, ticks: &[(f32, bool)], y: f64) -> Option<usize> {
    if ticks.is_empty() || h <= 12.0 {
        return None;
    }
    let pad_y = 6.0;
    let usable_h = (h - 2.0 * pad_y).max(16.0);
    let mut best: Option<(usize, f64)> = None;
    for (i, &(frac, _)) in ticks.iter().enumerate() {
        let ty = pad_y + (frac.clamp(0.0, 1.0) as f64) * usable_h;
        let d = (y - ty).abs();
        if d <= 10.0 && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((i, d));
        }
    }
    best.map(|(i, _)| i)
}

/// Converts a Y coordinate on the document minimap into a normalized scroll fraction.
#[inline]
pub fn minimap_y_to_frac(h: f64, y: f64) -> f32 {
    let pad_y = 6.0;
    let usable_h = (h - 2.0 * pad_y).max(1.0);
    ((y - pad_y) / usable_h).clamp(0.0, 1.0) as f32
}
