//! Crisp Integer-Scaled Pixel-Art Animation & Telemetry Canvas Renderer.
//!
//! Draws every pixel sprite aligned strictly to integer pixel coordinates on
//! Cairo so animations look razor-sharp and authentic (zero muddy anti-aliasing):
//! - **Cyber-Owl Neural Mascot (`draw_mascot`)**: reacts smoothly to Idle,
//!   Indexing, Drag-Hover Lock-On, and Search-Hit states!
//! - **Modality 12×12 Pixel Glyphs (`draw_modality_glyph`)**: custom crisp pixel
//!   icons for TXT, CODE, DOC, IMG, AUD, VID (zero emoji!).
//! - **Empty Drop Stage (`draw_drop_stage`)**: animated cyberpunk pixel corner
//!   reticle, orbiting data-stream pixels, and neural crystal core.
//! - **Audio/Video Waveform & Relevance Heatmap (`draw_timeline_canvas`)**:
//!   real waveform bars + glowing magenta neural relevance spikes + interactive
//!   cyan playhead + live 16-band pixel EQ visualizer!

#![allow(unsafe_code)]

use crate::ingest::format_timestamp;
use crate::ml::Modality;
use crate::objects::{DetectedObject, TrackSummary, color_name};
use crate::ui::ffi::{
    cairo_fill, cairo_line_to, cairo_measure_text, cairo_move_to, cairo_rectangle,
    cairo_set_line_width, cairo_set_source_rgba, cairo_stroke, cairo_t, cairo_text,
    cairo_text_centered,
};
use crate::ui::theme::{
    BG_GROUND, BG_PANEL, BG_SURFACE, BORDER_DIM, INK_MAIN, INK_MUTED, NEON_AMBER, NEON_CYAN,
    NEON_MAGENTA,
};

/// Visual state driving the cyber-owl header mascot animation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MascotState {
    Idle,
    Indexing,
    DragHover,
    SearchPulse,
}

#[inline]
fn set_rgb(cr: *mut cairo_t, c: (f64, f64, f64), a: f64) {
    unsafe { cairo_set_source_rgba(cr, c.0, c.1, c.2, a) }
}

#[inline]
fn fill_px(cr: *mut cairo_t, x: f64, y: f64, w: f64, h: f64) {
    unsafe {
        cairo_rectangle(cr, x.floor(), y.floor(), w.floor(), h.floor());
        cairo_fill(cr);
    }
}

/// Renders the animated 16×14 pixel-art Cyber-Owl neural scanner mascot.
pub fn draw_mascot(cr: *mut cairo_t, w: f64, h: f64, tick: u64, state: MascotState) {
    // Clear transparent-over-topbar background
    set_rgb(cr, (0.047, 0.063, 0.094), 1.0);
    fill_px(cr, 0.0, 0.0, w, h);

    // 14 rows × 16 cols pixel sprite:
    // '.' empty, '#' dark slate body, 'o' bright rim, 'c' cyan eye/visor, 'm' magenta core
    const OWL_OPEN: [&str; 14] = [
        "..##........##..",
        ".#oo#......#oo#.",
        ".#oooooooooooo#.",
        "#oo##########oo#",
        "#o#..######..#o#",
        "#o#.cc.##.cc.#o#",
        "#o#.cc.##.cc.#o#",
        "#o#....mm....#o#",
        "#oo####mm####oo#",
        ".#oo########oo#.",
        "..#oo#oooo#oo#..",
        "..#o#......#o#..",
        "...#........#...",
        "................",
    ];
    const OWL_BLINK: [&str; 14] = [
        "..##........##..",
        ".#oo#......#oo#.",
        ".#oooooooooooo#.",
        "#oo##########oo#",
        "#o#..######..#o#",
        "#o#....##....#o#",
        "#o#.cc.##.cc.#o#",
        "#o#....mm....#o#",
        "#oo####mm####oo#",
        ".#oo########oo#.",
        "..#oo#oooo#oo#..",
        "..#o#......#o#..",
        "...#........#...",
        "................",
    ];

    let px = ((w / 16.0).min(h / 14.0)).floor().max(1.0);
    let ox = ((w - 16.0 * px) * 0.5).floor();
    // Subtle 1px breathing bob in idle or energetic bob while indexing
    let bob = match state {
        MascotState::Idle => if (tick / 28).is_multiple_of(2) { 0.0 } else { 1.0 },
        MascotState::Indexing => ((tick / 4) % 2) as f64,
        MascotState::DragHover => ((tick / 3) % 2) as f64,
        MascotState::SearchPulse => 0.0,
    };
    let oy = ((h - 14.0 * px) * 0.5 + bob).floor();

    let is_blink = state == MascotState::Idle && (tick % 110) > 104;
    let sprite = if is_blink { &OWL_BLINK } else { &OWL_OPEN };

    let eye_col = match state {
        MascotState::DragHover => NEON_MAGENTA,
        MascotState::Indexing => {
            if (tick / 5).is_multiple_of(2) { NEON_CYAN } else { NEON_AMBER }
        }
        MascotState::SearchPulse => NEON_CYAN,
        MascotState::Idle => NEON_CYAN,
    };

    // Eye scan shift while indexing
    let scan_dx: isize = if state == MascotState::Indexing {
        match (tick / 4) % 4 {
            0 => -1,
            1 => 0,
            2 => 1,
            _ => 0,
        }
    } else {
        0
    };

    for (ry, row) in sprite.iter().enumerate() {
        for (rx, ch) in row.bytes().enumerate() {
            match ch {
                b'#' => {
                    set_rgb(cr, BG_SURFACE, 1.0);
                    fill_px(cr, ox + rx as f64 * px, oy + ry as f64 * px, px, px);
                }
                b'o' => {
                    let rim = if state == MascotState::DragHover {
                        NEON_MAGENTA
                    } else if state == MascotState::SearchPulse {
                        NEON_CYAN
                    } else {
                        (0.24, 0.34, 0.50)
                    };
                    set_rgb(cr, rim, 1.0);
                    fill_px(cr, ox + rx as f64 * px, oy + ry as f64 * px, px, px);
                }
                b'c' => {
                    let sx = (rx as isize + scan_dx).clamp(3, 12) as f64;
                    set_rgb(cr, eye_col, 1.0);
                    fill_px(cr, ox + sx * px, oy + ry as f64 * px, px, px);
                }
                b'm' => {
                    set_rgb(cr, NEON_AMBER, 1.0);
                    fill_px(cr, ox + rx as f64 * px, oy + ry as f64 * px, px, px);
                }
                _ => {}
            }
        }
    }
}

/// Renders a crisp 10×10 integer pixel-art modality glyph (ZERO emoji!).
pub fn draw_modality_glyph(cr: *mut cairo_t, w: f64, h: f64, modality: Modality) {
    let (sprite, color): ([&str; 10], (f64, f64, f64)) = match modality {
        Modality::Video => (
            [
                "..........",
                ".########.",
                ".#..#...#.",
                ".#..##..#.",
                ".#..###.#.",
                ".#..##..#.",
                ".#..#...#.",
                ".########.",
                "..........",
                "..........",
            ],
            NEON_MAGENTA,
        ),
        Modality::Audio => (
            [
                "..........",
                "....#.....",
                "....#..#..",
                ".#..#..#..",
                ".#..#..#..",
                ".#..#..#..",
                ".#..#..#..",
                "....#.....",
                "..........",
                "..........",
            ],
            NEON_CYAN,
        ),
        Modality::Image => (
            [
                "..........",
                ".########.",
                ".#......#.",
                ".#.##...#.",
                ".#....#.#.",
                ".#...##.#.",
                ".#.####.#.",
                ".########.",
                "..........",
                "..........",
            ],
            (0.45, 0.85, 1.0),
        ),
        Modality::Code => (
            [
                "..........",
                "..........",
                "..#....#..",
                ".#......#.",
                "#...##...#",
                ".#......#.",
                "..#....#..",
                "..........",
                "..........",
                "..........",
            ],
            NEON_AMBER,
        ),
        Modality::Document => (
            [
                "..#####...",
                "..#...##..",
                "..#....#..",
                "..#.###...",
                "..#....#..",
                "..#.###...",
                "..#....#..",
                "..######..",
                "..........",
                "..........",
            ],
            (0.75, 0.86, 1.0),
        ),
        Modality::Text => (
            [
                "..........",
                ".########.",
                "..........",
                ".######...",
                "..........",
                ".########.",
                "..........",
                ".####.....",
                "..........",
                "..........",
            ],
            INK_MUTED,
        ),
    };

    let px = ((w / 10.0).min(h / 10.0)).floor().max(1.0);
    let ox = ((w - 10.0 * px) * 0.5).floor();
    let oy = ((h - 10.0 * px) * 0.5).floor();

    set_rgb(cr, color, 0.95);
    for (ry, row) in sprite.iter().enumerate() {
        for (rx, ch) in row.bytes().enumerate() {
            if ch == b'#' {
                fill_px(cr, ox + rx as f64 * px, oy + ry as f64 * px, px, px);
            }
        }
    }
}

/// Renders the minimalist cyberpunk animated pixel Drop Stage when the index is empty.
pub fn draw_drop_stage(cr: *mut cairo_t, w: f64, h: f64, tick: u64, drag_hover: bool) {
    set_rgb(cr, BG_GROUND, 1.0);
    fill_px(cr, 0.0, 0.0, w, h);

    // Subtle dot matrix grid (4px pitch, very quiet so content breathes)
    set_rgb(cr, BORDER_DIM, 0.28);
    let step = 28.0;
    let mut gy = 14.0;
    while gy < h {
        let mut gx = 14.0;
        while gx < w {
            fill_px(cr, gx, gy, 1.0, 1.0);
            gx += step;
        }
        gy += step;
    }

    // Centered reticle drop frame
    let box_w = (w * 0.62).clamp(320.0, 560.0).floor();
    let box_h = (h * 0.54).clamp(220.0, 310.0).floor();
    let bx = ((w - box_w) * 0.5).floor();
    let by = ((h - box_h) * 0.5).floor();

    // Inner panel fill
    set_rgb(cr, BG_PANEL, 0.96);
    fill_px(cr, bx, by, box_w, box_h);

    let accent = if drag_hover { NEON_MAGENTA } else { NEON_CYAN };

    // Animated marching pixel dashes along the perimeter
    let dash = 6.0;
    let gap = 10.0;
    let stride = dash + gap;
    let phase = ((tick as f64) * if drag_hover { 1.4 } else { 0.45 }) % stride;

    set_rgb(cr, accent, if drag_hover { 0.95 } else { 0.42 });
    let mut x = bx + phase;
    while x < bx + box_w - dash {
        fill_px(cr, x, by, dash, 2.0);
        fill_px(cr, bx + box_w - (x - bx) - dash, by + box_h - 2.0, dash, 2.0);
        x += stride;
    }
    let mut y = by + phase;
    while y < by + box_h - dash {
        fill_px(cr, bx + box_w - 2.0, y, 2.0, dash);
        fill_px(cr, bx, by + box_h - (y - by) - dash, 2.0, dash);
        y += stride;
    }

    // Crisp cyberpunk pixel corner brackets
    let cl = 18.0;
    set_rgb(cr, accent, 1.0);
    // Top-left
    fill_px(cr, bx - 1.0, by - 1.0, cl, 3.0);
    fill_px(cr, bx - 1.0, by - 1.0, 3.0, cl);
    // Top-right
    fill_px(cr, bx + box_w - cl + 1.0, by - 1.0, cl, 3.0);
    fill_px(cr, bx + box_w - 2.0, by - 1.0, 3.0, cl);
    // Bottom-left
    fill_px(cr, bx - 1.0, by + box_h - 2.0, cl, 3.0);
    fill_px(cr, bx - 1.0, by + box_h - cl + 1.0, 3.0, cl);
    // Bottom-right
    fill_px(cr, bx + box_w - cl + 1.0, by + box_h - 2.0, cl, 3.0);
    fill_px(cr, bx + box_w - 2.0, by + box_h - cl + 1.0, 3.0, cl);

    // Animated pixel neural diamond + drifting data bits in upper center
    let cx = (bx + box_w * 0.5).floor();
    let cy = (by + box_h * 0.34).floor();
    let p = 4.0;
    let pulse = ((tick / 8) % 6) as i32;

    // 4 incoming pixel packets converging into the core
    for dir in 0..4 {
        let dist = 10 - (pulse + dir * 2) % 8;
        let (dx, dy) = match dir {
            0 => (-dist as f64 * p, 0.0),
            1 => (dist as f64 * p, 0.0),
            2 => (0.0, -dist as f64 * p * 0.7),
            _ => (0.0, dist as f64 * p * 0.7),
        };
        let col = if dir % 2 == 0 { NEON_CYAN } else { NEON_MAGENTA };
        set_rgb(cr, col, 0.85);
        fill_px(cr, cx + dx - 2.0, cy + dy - 2.0, p, p);
    }

    // Central pixel diamond (core neural matrix)
    const DIAMOND: [&str; 7] = [
        "...#...",
        "..#o#..",
        ".#ooo#.",
        "#oo#oo#",
        ".#ooo#.",
        "..#o#..",
        "...#...",
    ];
    let dox = cx - 3.5 * p;
    let doy = cy - 3.5 * p;
    for (ry, row) in DIAMOND.iter().enumerate() {
        for (rx, ch) in row.bytes().enumerate() {
            match ch {
                b'#' => {
                    set_rgb(cr, accent, 1.0);
                    fill_px(cr, dox + rx as f64 * p, doy + ry as f64 * p, p, p);
                }
                b'o' => {
                    set_rgb(cr, BG_SURFACE, 1.0);
                    fill_px(cr, dox + rx as f64 * p, doy + ry as f64 * p, p, p);
                }
                _ => {}
            }
        }
    }

    // Clean, mathematically centered typography (zero marketing clutter!)
    set_rgb(cr, INK_MAIN, 0.96);
    let headline = if drag_hover {
        "Release to index into AskMe"
    } else {
        "Drop files, folders, or archives here"
    };
    cairo_text_centered(cr, "Noto Sans", 16.0, true, cx, by + box_h * 0.64, headline);

    set_rgb(cr, INK_MUTED, 0.90);
    let sub = "PDF · DOCX · PPTX · Code · ZIP/TAR · Images · Audio · Video";
    cairo_text_centered(cr, "JetBrains Mono", 11.0, false, cx, by + box_h * 0.76, sub);

    set_rgb(cr, NEON_CYAN, 0.88);
    let hint = "Press Ctrl+O to browse files  ·  Ctrl+Shift+O for folders";
    cairo_text_centered(cr, "Noto Sans", 11.5, false, cx, by + box_h * 0.88, hint);
}

/// Renders the interactive cyberpunk Audio/Video Timeline with:
/// - Real decoded waveform silhouette
/// - Neural relevance heatmap peaks (neon magenta!) showing exact matched moments
/// - Matched target marker arrow
/// - Interactive cyan playhead
/// - Optional live 16-band pixel EQ spectrum bars when playing Audio-only!
#[allow(clippy::too_many_arguments)]
pub fn draw_timeline_canvas(
    cr: *mut cairo_t,
    w: f64,
    h: f64,
    waveform: &[u8],
    heatmap: &[f32],
    duration_sec: f32,
    pos_sec: f32,
    match_sec: f32,
    eq_levels: &[f32; 16],
    audio_hero: bool,
    tick: u64,
) {
    set_rgb(cr, BG_GROUND, 1.0);
    fill_px(cr, 0.0, 0.0, w, h);

    let pad_x = 14.0;
    let usable_w = (w - 2.0 * pad_x).max(20.0);

    // If full Audio Hero preview (tall canvas), anchor live 16-band pixel EQ cleanly at the top
    let (wave_top, wave_h) = if audio_hero && h >= 140.0 {
        let eq_top = 18.0f64;
        let eq_h = 84.0f64;
        let bar_area_w = (usable_w * 0.56).min(360.0);
        let eq_ox = ((w - bar_area_w) * 0.5).floor();
        let bar_w = ((bar_area_w / 16.0) - 4.0).floor().max(6.0);
        let cell_h = 4.0;
        let max_cells = ((eq_h - 14.0) / (cell_h + 2.0)).floor().max(4.0) as usize;

        for (i, &lvl) in eq_levels.iter().enumerate() {
            let idle_ripple = ((tick as f64 * 0.08 + i as f64 * 0.55).sin() * 0.5 + 0.5) as f32 * 0.14;
            let active = lvl.max(idle_ripple);
            let cells = ((active * max_cells as f32).round() as usize).clamp(1, max_cells);
            let bx = eq_ox + i as f64 * (bar_w + 4.0);
            for c in 0..cells {
                let by = eq_top + eq_h - (c as f64 + 1.0) * (cell_h + 2.0);
                let col = if c as f32 > max_cells as f32 * 0.72 {
                    NEON_MAGENTA
                } else {
                    NEON_CYAN
                };
                set_rgb(cr, col, 0.92);
                fill_px(cr, bx, by, bar_w, cell_h);
            }
        }
        // Subtle baseline under EQ strip
        set_rgb(cr, BORDER_DIM, 0.65);
        fill_px(cr, eq_ox, eq_top + eq_h + 2.0, bar_area_w, 1.0);

        let wt = eq_top + eq_h + 28.0;
        let wh = (h - wt - 32.0).clamp(96.0, 220.0);
        (wt, wh)
    } else {
        (6.0, (h - 12.0).max(24.0))
    };

    let mid_y = (wave_top + wave_h * 0.5).floor();
    // Subtle waveform zero-crossing axis line strictly inside the waveform band
    set_rgb(cr, BORDER_DIM, 0.55);
    fill_px(cr, pad_x, mid_y, usable_w, 1.0);

    let bars = waveform.len().max(heatmap.len()).max(64);
    let step = usable_w / (bars as f64);
    let bar_w = (step - 1.0).max(1.5).floor();

    // Draw waveform bars using strictly the locked two-neon palette (slate-blue + magenta match)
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

        let x = pad_x + i as f64 * step;
        let half_h = (wf_val * wave_h * 0.44).max(2.0);

        if heat > 0.55 {
            // Constrain subtle magenta match band tightly to the waveform amplitude envelope
            set_rgb(cr, NEON_MAGENTA, 0.14 + 0.16 * heat);
            fill_px(cr, x, mid_y - half_h - 4.0, step.ceil(), half_h * 2.0 + 8.0);
            set_rgb(cr, NEON_MAGENTA, 0.96);
        } else {
            set_rgb(cr, (0.24, 0.35, 0.53), 0.92);
        }
        fill_px(cr, x, mid_y - half_h, bar_w, half_h * 2.0);
    }

    // Subtle time axis labels along bottom of audio hero canvas
    if audio_hero && duration_sec > 0.5 {
        set_rgb(cr, INK_MUTED, 0.96);
        let y_lbl = h - 7.0;
        cairo_text(cr, "JetBrains Mono", 10.0, false, pad_x, y_lbl, "00:00");
        cairo_text_centered(
            cr,
            "JetBrains Mono",
            10.0,
            false,
            w * 0.5,
            y_lbl,
            &format_timestamp(duration_sec * 0.5),
        );
        let end_s = format_timestamp(duration_sec);
        let end_w = cairo_measure_text(cr, "JetBrains Mono", 10.0, false, &end_s);
        cairo_text(cr, "JetBrains Mono", 10.0, false, w - pad_x - end_w, y_lbl, &end_s);
    }

    // Draw matched peak timestamp marker (magenta diamond tick)
    if duration_sec > 0.05 {
        let mf = (match_sec / duration_sec).clamp(0.0, 1.0) as f64;
        let mx = (pad_x + mf * usable_w).floor();
        set_rgb(cr, NEON_MAGENTA, 1.0);
        fill_px(cr, mx - 1.0, wave_top, 2.0, wave_h);
        fill_px(cr, mx - 4.0, wave_top, 8.0, 3.0);

        // Draw live playhead (electric cyan)
        let pf = (pos_sec / duration_sec).clamp(0.0, 1.0) as f64;
        let px = (pad_x + pf * usable_w).floor();
        set_rgb(cr, NEON_CYAN, 1.0);
        fill_px(cr, px - 1.0, wave_top - 2.0, 2.0, wave_h + 4.0);
        fill_px(cr, px - 3.0, wave_top - 2.0, 6.0, 4.0);
    }

    // Crisp outer hairline frame
    set_rgb(cr, BORDER_DIM, 0.9);
    unsafe {
        cairo_set_line_width(cr, 1.0);
        cairo_move_to(cr, 0.5, 0.5);
        cairo_line_to(cr, w - 0.5, 0.5);
        cairo_line_to(cr, w - 0.5, h - 0.5);
        cairo_line_to(cr, 0.5, h - 0.5);
        cairo_line_to(cr, 0.5, 0.5);
        cairo_stroke(cr);
    }
}

/// Draws cyberpunk targeting corner brackets around a normalized `[x0, y0, x1, y1]`
/// salient region on an image or video frame.
pub fn draw_salient_reticle(
    cr: *mut cairo_t,
    img_rect: (f64, f64, f64, f64),
    salient_box: [f32; 4],
) {
    let (dx, dy, dw, dh) = img_rect;
    if dw < 24.0 || dh < 24.0 {
        return;
    }
    let rx = dx + (salient_box[0] as f64).clamp(0.0, 0.95) * dw;
    let ry = dy + (salient_box[1] as f64).clamp(0.0, 0.95) * dh;
    let rw = ((salient_box[2] - salient_box[0]) as f64).clamp(0.05, 1.0) * dw;
    let rh = ((salient_box[3] - salient_box[1]) as f64).clamp(0.05, 1.0) * dh;
    if rw < 14.0 || rh < 14.0 || (rw > dw * 0.95 && rh > dh * 0.95) {
        return;
    }

    let cl = (rw.min(rh) * 0.22).clamp(8.0, 20.0).floor();
    set_rgb(cr, NEON_CYAN, 0.92);
    // TL
    fill_px(cr, rx, ry, cl, 2.0);
    fill_px(cr, rx, ry, 2.0, cl);
    // TR
    fill_px(cr, rx + rw - cl, ry, cl, 2.0);
    fill_px(cr, rx + rw - 2.0, ry, 2.0, cl);
    // BL
    fill_px(cr, rx, ry + rh - 2.0, cl, 2.0);
    fill_px(cr, rx, ry + rh - cl, 2.0, cl);
    // BR
    fill_px(cr, rx + rw - cl, ry + rh - 2.0, cl, 2.0);
    fill_px(cr, rx + rw - 2.0, ry + rh - cl, 2.0, cl);
}


fn class_color(class_id: u8) -> (f64, f64, f64) {
    match class_id % 6 {
        0 => NEON_CYAN,
        1 => NEON_MAGENTA,
        2 => NEON_AMBER,
        3 => (0.36, 0.95, 0.55),
        4 => (0.56, 0.64, 1.0),
        _ => (1.0, 0.52, 0.36),
    }
}

/// Draws detected object bounding boxes with compact class/confidence/color/track
/// chips directly on the displayed image or paused video frame.
pub fn draw_object_boxes(
    cr: *mut cairo_t,
    img_rect: (f64, f64, f64, f64),
    objects: &[DetectedObject],
) {
    let (dx, dy, dw, dh) = img_rect;
    if dw < 24.0 || dh < 24.0 {
        return;
    }
    for obj in objects.iter().take(24) {
        let x = dx + (obj.bbox[0] as f64).clamp(0.0, 1.0) * dw;
        let y = dy + (obj.bbox[1] as f64).clamp(0.0, 1.0) * dh;
        let w = ((obj.bbox[2] - obj.bbox[0]) as f64).clamp(0.02, 1.0) * dw;
        let h = ((obj.bbox[3] - obj.bbox[1]) as f64).clamp(0.02, 1.0) * dh;
        let col = class_color(obj.class_id);
        set_rgb(cr, col, 0.95);
        unsafe {
            cairo_set_line_width(cr, 1.5);
            cairo_rectangle(cr, x, y, w, h);
            cairo_stroke(cr);
        }
        let label = format!(
            "{} {:.0}% {} #{}",
            crate::ml::detect::class_name(obj.class_id),
            obj.score * 100.0,
            color_name(obj.color),
            obj.track_id
        );
        let tw = cairo_measure_text(cr, "JetBrains Mono", 9.0, true, &label);
        let ly = (y - 11.0).max(dy).floor();
        let lx = x.min(dx + dw - tw - 2.0).max(dx);
        set_rgb(cr, (0.02, 0.03, 0.06), 0.82);
        fill_px(cr, lx - 1.0, ly - 1.0, tw + 4.0, 11.0);
        set_rgb(cr, col, 1.0);
        cairo_text(cr, "JetBrains Mono", 9.0, true, lx + 1.0, ly + 8.0, &label);
    }
}

/// Draws compact per-track temporal stripes along the bottom of a video
/// timeline; each lane is a tracked object spanning `first_sec..last_sec`.
pub fn draw_track_stripes(
    cr: *mut cairo_t,
    w: f64,
    h: f64,
    tracks: &[TrackSummary],
    duration_sec: f32,
    match_sec: f32,
) {
    if tracks.is_empty() || duration_sec <= 0.05 || w < 40.0 {
        return;
    }
    let pad_x = 14.0f64;
    let usable_w = (w - 2.0 * pad_x).max(10.0);
    let lanes = tracks.len().min(4);
    let base_y = (h - 3.0 - lanes as f64 * 3.0).max(2.0);
    set_rgb(cr, (0.02, 0.03, 0.06), 0.72);
    fill_px(cr, pad_x, base_y - 1.0, usable_w, lanes as f64 * 3.0 + 2.0);
    for (i, tr) in tracks.iter().take(lanes).enumerate() {
        let t0 = (tr.first_sec / duration_sec).clamp(0.0, 1.0) as f64;
        let t1 = (tr.last_sec / duration_sec).clamp(0.0, 1.0) as f64;
        let x0 = (pad_x + t0 * usable_w).floor();
        let x1 = (pad_x + t1 * usable_w).ceil().max(x0 + 2.0);
        set_rgb(cr, class_color(tr.class_id), 0.9);
        fill_px(cr, x0, base_y + i as f64 * 3.0, x1 - x0, 2.0);
    }
    let mf = (match_sec / duration_sec).clamp(0.0, 1.0) as f64;
    let mx = (pad_x + mf * usable_w).floor();
    set_rgb(cr, NEON_CYAN, 0.95);
    fill_px(cr, mx, base_y - 1.0, 1.0, lanes as f64 * 3.0 + 2.0);
}
