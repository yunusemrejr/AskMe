//! Lightweight object tracking and per-object visual attributes for video.
//!
//! Pure Rust, zero dependencies. Each detection keyframe is associated to
//! existing tracks by class + IoU / center distance with a constant-velocity
//! prediction, yielding stable track IDs, or a new track is spawned. Attributes
//! (dominant color, frame position) are derived from the video crop and stored
//! compactly alongside detections so queries such as "red car on the left"
//! can be evaluated against a single bound object.

use crate::ml::detect::Detection;
use crate::ml::vision_net::RgbImage;

/// A tracked object inside one video keyframe (normalized letterbox coords).
#[derive(Clone, Debug, PartialEq)]
pub struct DetectedObject {
    pub class_id: u8,
    pub score: f32,
    pub bbox: [f32; 4],
    pub track_id: u16,
    /// Dominant color bucket (see [`color_name`]); 255 = unknown.
    pub color: u8,
    /// 3x3 grid position: row*3+col? Kept for future use; search derives
    /// left/right/top/bottom directly from `bbox`.
    pub position: u8,
}

/// Dominant color labels indexed by `color_id`.
pub const COLOR_NAMES: [&str; 11] = [
    "red", "orange", "yellow", "green", "blue", "purple", "pink", "white", "gray", "black",
    "brown",
];

/// Returns display name for a color bucket (`"unknown"` for 255).
pub fn color_name(id: u8) -> &'static str {
    if id == 255 {
        return "unknown";
    }
    COLOR_NAMES
        .get(id as usize)
        .copied()
        .unwrap_or("unknown")
}

/// Converts a color bucket id to its search token.
#[allow(dead_code)]
pub fn color_token(id: u8) -> &'static str {
    color_name(id)
}

/// Quantizes dominant color of the image crop covered by normalized `bbox`,
/// weighting center-foreground pixels over border background pixels.
pub fn estimate_color(img: &RgbImage, bbox: [f32; 4]) -> u8 {
    let w = img.width.max(1);
    let h = img.height.max(1);
    let x0 = ((bbox[0].clamp(0.0, 1.0) * w as f32).floor() as usize).min(w - 1);
    let y0 = ((bbox[1].clamp(0.0, 1.0) * h as f32).floor() as usize).min(h - 1);
    let x1 = ((bbox[2].clamp(0.0, 1.0) * w as f32).ceil() as usize).clamp(x0 + 1, w);
    let y1 = ((bbox[3].clamp(0.0, 1.0) * h as f32).ceil() as usize).clamp(y0 + 1, h);
    if img.data.len() < w * h * 3 {
        return 255;
    }
    let bw = (x1 - x0) as f32;
    let bh = (y1 - y0) as f32;
    let cx = x0 as f32 + bw * 0.5;
    let cy = y0 as f32 + bh * 0.5;
    let step_y = ((y1 - y0) / 24).max(1);
    let step_x = ((x1 - x0) / 24).max(1);

    // Estimate background color from the bbox perimeter ring.
    let mut br = 0.0f32;
    let mut bg = 0.0f32;
    let mut bb = 0.0f32;
    let mut bn = 0.0f32;
    let mut y = y0;
    while y < y1 {
        let mut x = x0;
        while x < x1 {
            let on_border = y < y0 + step_y || y + step_y >= y1 || x < x0 + step_x || x + step_x >= x1;
            if on_border {
                let off = (y * w + x) * 3;
                br += img.data[off] as f32;
                bg += img.data[off + 1] as f32;
                bb += img.data[off + 2] as f32;
                bn += 1.0;
            }
            x += step_x;
        }
        y += step_y;
    }
    let (has_bg, bg_r, bg_g, bg_b) = if bn > 0.0 {
        (true, br / bn, bg / bn, bb / bn)
    } else {
        (false, 0.0, 0.0, 0.0)
    };

    let mut r_sum = 0.0f64;
    let mut g_sum = 0.0f64;
    let mut b_sum = 0.0f64;
    let mut w_sum = 0.0f64;
    let mut y = y0;
    while y < y1 {
        let dy = ((y as f32 + 0.5) - cy) / (bh * 0.5).max(1.0);
        let mut x = x0;
        while x < x1 {
            let dx = ((x as f32 + 0.5) - cx) / (bw * 0.5).max(1.0);
            let off = (y * w + x) * 3;
            let r = img.data[off] as f32;
            let g = img.data[off + 1] as f32;
            let b = img.data[off + 2] as f32;
            // Center Gaussian prior + strong foreground-vs-border color separation
            // so border background doesn't blend opposite hues (e.g. red+blue -> pink).
            let center_w = (-1.8 * (dx * dx + dy * dy)).exp().max(0.05);
            let fg_boost = if has_bg {
                let d = ((r - bg_r).powi(2) + (g - bg_g).powi(2) + (b - bg_b).powi(2)).sqrt();
                if d > 36.0 {
                    2.5 + (d / 40.0).clamp(0.0, 5.0)
                } else {
                    0.06
                }
            } else {
                1.0
            };
            let wt = (center_w * fg_boost) as f64;
            r_sum += r as f64 * wt;
            g_sum += g as f64 * wt;
            b_sum += b as f64 * wt;
            w_sum += wt;
            x += step_x;
        }
        y += step_y;
    }
    if w_sum <= 1e-6 {
        return 255;
    }
    classify_rgb(
        (r_sum / w_sum) as f32,
        (g_sum / w_sum) as f32,
        (b_sum / w_sum) as f32,
    )
}

/// Maps mean sRGB to a compact color bucket (0..=10, 255 if very dark/unknown).
pub fn classify_rgb(r: f32, g: f32, b: f32) -> u8 {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let sat = if max > 1.0 { (max - min) / max } else { 0.0 };
    let value = max / 255.0;
    if value < 0.12 {
        return 9; // black
    }
    if sat < 0.16 {
        return if value > 0.78 {
            7 // white
        } else if value > 0.42 {
            8 // gray
        } else {
            9 // black
        };
    }
    let c = max - min;
    let mut hue = if c <= 1e-5 {
        0.0
    } else if max == r {
        60.0 * (((g - b) / c).rem_euclid(6.0))
    } else if max == g {
        60.0 * ((b - r) / c + 2.0)
    } else {
        60.0 * ((r - g) / c + 4.0)
    };
    if hue < 0.0 {
        hue += 360.0;
    }
    // Brown is dark orange/yellow.
    if (15.0..50.0).contains(&hue) && value < 0.55 {
        return 10;
    }
    match hue {
        h if !(15.0..345.0).contains(&h) => 0, // red
        h if h < 40.0 => 1,              // orange
        h if h < 70.0 => 2,              // yellow
        h if h < 170.0 => 3,             // green
        h if h < 255.0 => 4,             // blue
        h if h < 290.0 => 5,             // purple
        h if h < 345.0 => 6,             // pink
        _ => 8,
    }
}

/// Computes the 3-position horizontal bucket (0 left, 1 center, 2 right).
pub fn horizontal_position(bbox: [f32; 4]) -> u8 {
    let cx = (bbox[0] + bbox[2]) * 0.5;
    if cx < 0.38 {
        0
    } else if cx > 0.62 {
        2
    } else {
        1
    }
}

/// Computes the 3-position vertical bucket (0 top, 1 middle, 2 bottom).
pub fn vertical_position(bbox: [f32; 4]) -> u8 {
    let cy = (bbox[1] + bbox[3]) * 0.5;
    if cy < 0.38 {
        0
    } else if cy > 0.62 {
        2
    } else {
        1
    }
}

/// Position grid bucket (row*3+col) encoded for storage.
pub fn position_bucket(bbox: [f32; 4]) -> u8 {
    vertical_position(bbox) * 3 + horizontal_position(bbox)
}

#[derive(Clone, Debug)]
struct TrackState {
    track_id: u16,
    class_id: u8,
    bbox: [f32; 4],
    vx: f32,
    vy: f32,
    last_t: f32,
    first_t: f32,
    hits: u16,
    missed: u8,
    max_score: f32,
}

/// File-level temporal summary of one tracked object.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackSummary {
    pub track_id: u16,
    pub class_id: u8,
    pub first_sec: f32,
    pub last_sec: f32,
    pub hits: u16,
    pub max_score: f32,
}

/// Greedy IoU/center-distance tracker with constant-velocity prediction.
#[derive(Clone, Debug, Default)]
pub struct ObjectTracker {
    tracks: Vec<TrackState>,
    completed: Vec<TrackSummary>,
    next_id: u16,
    max_age_sec: f32,
}

impl ObjectTracker {
    pub fn new(max_age_sec: f32) -> Self {
        Self {
            tracks: Vec::new(),
            completed: Vec::new(),
            next_id: 1,
            max_age_sec: max_age_sec.max(0.5),
        }
    }

    fn center(b: [f32; 4]) -> (f32, f32) {
        ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)
    }

    fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
        crate::ml::detect::iou_xyxy(a, b)
    }

    fn predict(&self, tr: &TrackState, t: f32) -> [f32; 4] {
        let dt = (t - tr.last_t).clamp(0.0, 3.0);
        let dx = tr.vx * dt;
        let dy = tr.vy * dt;
        [tr.bbox[0] + dx, tr.bbox[1] + dy, tr.bbox[2] + dx, tr.bbox[3] + dy]
    }

    /// Associates detections at timestamp `t` and returns tracked objects.
    pub fn update(&mut self, t: f32, detections: &[Detection]) -> Vec<DetectedObject> {
        // Move expired/stale tracks into `completed` so summaries() retains full history.
        let max_age = self.max_age_sec;
        let mut kept = Vec::with_capacity(self.tracks.len());
        for tr in self.tracks.drain(..) {
            if t - tr.last_t <= max_age && tr.missed <= 6 {
                kept.push(tr);
            } else {
                self.completed.push(TrackSummary {
                    track_id: tr.track_id,
                    class_id: tr.class_id,
                    first_sec: tr.first_t,
                    last_sec: tr.last_t,
                    hits: tr.hits,
                    max_score: tr.max_score,
                });
            }
        }
        self.tracks = kept;
        let mut used_tracks = vec![false; self.tracks.len()];
        let mut out: Vec<Option<DetectedObject>> = vec![None; detections.len()];

        // Score all plausible pairs (same class, IoU or close center), greedy best-first.
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for (di, det) in detections.iter().enumerate() {
            for (ti, tr) in self.tracks.iter().enumerate() {
                if tr.class_id != det.class_id {
                    continue;
                }
                let pred = self.predict(tr, t);
                let iou = Self::iou(pred, det.bbox);
                let (px, py) = Self::center(pred);
                let (dx, dy) = Self::center(det.bbox);
                let diag = ((det.bbox[2] - det.bbox[0]).powi(2)
                    + (det.bbox[3] - det.bbox[1]).powi(2))
                .sqrt()
                .max(0.05);
                let dist = ((px - dx).powi(2) + (py - dy).powi(2)).sqrt() / diag;
                let score = if iou > 0.15 {
                    iou
                } else if dist < 1.0 {
                    0.15 + 0.1 * (1.0 - dist)
                } else {
                    continue;
                };
                pairs.push((score, di, ti));
            }
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(_, di, ti) in &pairs {
            if out[di].is_some() || used_tracks[ti] {
                continue;
            }
            used_tracks[ti] = true;
            let det = &detections[di];
            let pred = self.predict(&self.tracks[ti], t);
            let (pcx, pcy) = Self::center(pred);
            let tr = &mut self.tracks[ti];
            let dt = (t - tr.last_t).max(0.05);
            let (dcx, dcy) = Self::center(det.bbox);
            let nvx = (dcx - pcx) / dt;
            let nvy = (dcy - pcy) / dt;
            tr.vx = 0.5 * tr.vx + 0.5 * nvx;
            tr.vy = 0.5 * tr.vy + 0.5 * nvy;
            tr.bbox = det.bbox;
            tr.last_t = t;
            tr.hits = tr.hits.saturating_add(1);
            tr.missed = 0;
            tr.max_score = tr.max_score.max(det.score);
            out[di] = Some(DetectedObject {
                class_id: det.class_id,
                score: det.score,
                bbox: det.bbox,
                track_id: tr.track_id,
                color: 255,
                position: position_bucket(det.bbox),
            });
        }
        for tr in self.tracks.iter_mut() {
            tr.missed = tr.missed.saturating_add(1);
        }
        for (di, det) in detections.iter().enumerate() {
            if out[di].is_some() {
                continue;
            }
            let track_id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1);
            if self.next_id == 0 {
                self.next_id = 1;
            }
            self.tracks.push(TrackState {
                track_id,
                class_id: det.class_id,
                bbox: det.bbox,
                vx: 0.0,
                vy: 0.0,
                last_t: t,
                first_t: t,
                hits: 1,
                missed: 0,
                max_score: det.score,
            });
            out[di] = Some(DetectedObject {
                class_id: det.class_id,
                score: det.score,
                bbox: det.bbox,
                track_id,
                color: 255,
                position: position_bucket(det.bbox),
            });
        }
        out.into_iter().flatten().collect()
    }

    /// Returns summaries for all tracks seen at least once (active + completed).
    pub fn summaries(&self) -> Vec<TrackSummary> {
        let mut v: Vec<TrackSummary> = self.completed.clone();
        v.extend(self.tracks.iter().map(|tr| TrackSummary {
            track_id: tr.track_id,
            class_id: tr.class_id,
            first_sec: tr.first_t,
            last_sec: tr.last_t,
            hits: tr.hits,
            max_score: tr.max_score,
        }));
        v.sort_by_key(|s| s.track_id);
        v
    }

    /// Exposes active track count for diagnostics/tests.
    pub fn track_count(&self) -> usize {
        self.tracks.len()
    }
}

/// Formats a compact human-readable object list for chunk captions/UI chips.
pub fn describe_objects(objs: &[DetectedObject]) -> String {
    if objs.is_empty() {
        return String::new();
    }
    let mut counts: Vec<(u8, usize, f32)> = Vec::new();
    for o in objs {
        if let Some(entry) = counts.iter_mut().find(|e| e.0 == o.class_id) {
            entry.1 += 1;
            entry.2 = entry.2.max(o.score);
        } else {
            counts.push((o.class_id, 1, o.score));
        }
    }
    counts.sort_by(|a, b| b.2.total_cmp(&a.2));
    counts
        .iter()
        .map(|(c, n, s)| {
            if *n > 1 {
                format!("{} x{} ({:.0}%)", crate::ml::detect::class_name(*c), n, s * 100.0)
            } else {
                format!("{} ({:.0}%)", crate::ml::detect::class_name(*c), s * 100.0)
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_classification_covers_primary_buckets() {
        assert_eq!(classify_rgb(220.0, 30.0, 25.0), 0);
        assert_eq!(classify_rgb(240.0, 240.0, 240.0), 7);
        assert_eq!(classify_rgb(10.0, 10.0, 12.0), 9);
        assert_eq!(classify_rgb(30.0, 90.0, 220.0), 4);
        assert_eq!(color_name(8), "gray");
        assert_eq!(color_name(255), "unknown");
    }

    #[test]
    fn tracker_keeps_id_across_consistent_frames() {
        let mut tracker = ObjectTracker::new(2.5);
        let det1 = Detection { class_id: 0, score: 0.9, bbox: [0.1, 0.2, 0.3, 0.6] };
        let det2 = Detection { class_id: 0, score: 0.85, bbox: [0.12, 0.2, 0.32, 0.6] };
        let o1 = tracker.update(0.0, &[det1]);
        let o2 = tracker.update(0.25, &[det2]);
        assert_eq!(o1[0].track_id, o2[0].track_id);
        assert_eq!(tracker.summaries().len(), 1);
    }

    #[test]
    fn tracker_separates_different_classes_and_ages_out() {
        let mut tracker = ObjectTracker::new(1.0);
        let a = Detection { class_id: 0, score: 0.9, bbox: [0.1, 0.1, 0.3, 0.4] };
        let b = Detection { class_id: 2, score: 0.8, bbox: [0.1, 0.1, 0.3, 0.4] };
        let out = tracker.update(0.0, &[a.clone(), b]);
        assert_ne!(out[0].track_id, out[1].track_id);
        let _ = tracker.update(2.0, &[]);
        assert_eq!(tracker.track_count(), 0);
    }

    #[test]
    fn position_buckets_follow_bbox_center() {
        assert_eq!(horizontal_position([0.0, 0.0, 0.2, 0.2]), 0);
        assert_eq!(horizontal_position([0.4, 0.0, 0.6, 0.2]), 1);
        assert_eq!(horizontal_position([0.8, 0.0, 1.0, 0.2]), 2);
        assert_eq!(vertical_position([0.0, 0.0, 0.2, 0.2]), 0);
        assert_eq!(vertical_position([0.0, 0.8, 0.2, 1.0]), 2);
    }

    #[test]
    fn tracker_retains_completed_summaries_and_wraps_id_skipping_zero() {
        let mut tracker = ObjectTracker::new(1.0);
        tracker.next_id = u16::MAX;
        let a = Detection { class_id: 0, score: 0.9, bbox: [0.1, 0.1, 0.3, 0.4] };
        let b = Detection { class_id: 2, score: 0.8, bbox: [0.6, 0.1, 0.8, 0.4] };
        let out = tracker.update(0.0, &[a, b]);
        assert_eq!(out[0].track_id, u16::MAX);
        assert_eq!(out[1].track_id, 1);
        let _ = tracker.update(2.5, &[]);
        assert_eq!(tracker.track_count(), 0);
        assert_eq!(tracker.summaries().len(), 2);
    }

    #[test]
    fn estimate_color_weights_center_foreground_over_border_background() {
        let w = 32usize;
        let h = 32usize;
        let mut data = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 3;
                if (10..22).contains(&x) && (10..22).contains(&y) {
                    data[off] = 225;
                    data[off + 1] = 25;
                    data[off + 2] = 25;
                } else {
                    data[off] = 20;
                    data[off + 1] = 60;
                    data[off + 2] = 210;
                }
            }
        }
        let img = RgbImage { width: w, height: h, data };
        assert_eq!(estimate_color(&img, [0.0, 0.0, 1.0, 1.0]), 0); // red
    }
}
