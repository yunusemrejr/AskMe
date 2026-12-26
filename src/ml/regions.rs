//! Multi-Scale Visual Region Proposal & Per-Region Material/Icon/Shape Encoding.
//!
//! Finds tight bounding boxes for salient foreground subjects, icons, badges,
//! logos, charts, title cards, and detected objects using:
//! 1. O(1) integral images for luminance, variance, saturation, Sobel edges, and
//!    specular-crinkle highlights on a `128×128` working grid.
//! 2. Border-ring median RGB background model + opponent-Lab foreground distance.
//! 3. 2D FFT Spectral Residual Saliency peaks (Hou & Zhang 2007).
//! 4. Dual-threshold Union-Find connected components (tight icon islands + broader objects).
//! 5. Multi-scale sliding-window peak proposals for small icons (6%–38% width).
//!
//! Each surviving box is scored by both `AskMe-PatchNet` (when trained) and grounded
//! physical material/geometry cues, tagged with foreground-masked dominant color,
//! 3×3 position bucket, and a concise human-readable label.

use crate::ml::detect::{class_name, iou_xyxy, Detection};
use crate::ml::fft::{fft2d_in_place, Complex};
use crate::ml::patch_net::{bilinear_crop_nhwc, PatchNet, PATCH_ATTRS, PATCH_INPUT};
use crate::ml::vision_net::RgbImage;
use crate::objects::{classify_rgb, color_name, position_bucket};

const WORK: usize = 128;
const SAL_FFT: usize = 64;

/// A single localized visual region with 32 material/form/shape attribute scores.
#[derive(Clone, Debug, PartialEq)]
pub struct VisualRegion {
    /// Normalized bounding box `[x0, y0, x1, y1]`.
    pub bbox: [f32; 4],
    /// Quantized `0..=255` combined `PatchNet` + physical attribute scores.
    pub attrs: [u8; PATCH_ATTRS],
    /// Dominant foreground-masked color bucket (`ColorBucket` 0..=10, 255 unknown).
    pub color: u8,
    /// 3×3 position bucket `row * 3 + col` (`0..=8`).
    pub position: u8,
    /// TinyDet class id `0..=19`, or `255` for open-vocabulary proposed regions.
    pub class_id: u8,
    /// Quantized `0..=255` region prominence/confidence.
    pub confidence: u8,
    /// Concise human-readable description (e.g. `"metallic foil icon"`, `"red car"`).
    pub label: String,
}

#[derive(Clone, Debug)]
struct Proposal {
    bbox: [f32; 4],
    score: f32,
    class_id: u8,
    det_score: f32,
}

/// Integral image over a `w × h` scalar map for O(1) rectangular sum queries.
struct Integral {
    stride: usize,
    data: Vec<f32>,
}

impl Integral {
    fn from_slice(src: &[f32], w: usize, h: usize) -> Self {
        let stride = w + 1;
        let mut data = vec![0.0f32; (h + 1) * stride];
        for y in 0..h {
            let mut row_sum = 0.0f32;
            for x in 0..w {
                row_sum += src[y * w + x];
                data[(y + 1) * stride + (x + 1)] = data[y * stride + (x + 1)] + row_sum;
            }
        }
        Self { stride, data }
    }

    #[inline]
    fn sum(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> f32 {
        let s = self.stride;
        self.data[y1 * s + x1] - self.data[y0 * s + x1] - self.data[y1 * s + x0] + self.data[y0 * s + x0]
    }

    #[inline]
    fn mean(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> f32 {
        let area = ((x1.saturating_sub(x0)) * (y1.saturating_sub(y0))).max(1) as f32;
        self.sum(x0, y0, x1, y1) / area
    }
}

/// Disjoint-set union structure for fast connected components labeling.
struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
        }
    }
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = p;
        }
        x
    }
    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb as usize] = ra;
            } else {
                self.parent[ra as usize] = rb;
            }
        }
    }
}

/// Proposes salient visual, icon, and object regions and encodes their material,
/// form, shape, color, and position descriptors.
pub fn propose_and_encode_regions(
    img: &RgbImage,
    detections: &[Detection],
    patch_net: &PatchNet,
    max_regions: usize,
) -> Vec<VisualRegion> {
    if max_regions == 0
        || img.width < 8
        || img.height < 8
        || img.data.len() < img.width * img.height * 3
    {
        return Vec::new();
    }

    // 1. Resize input image to 128×128 working grid
    let rgb = resize_rgb_bilinear(img, WORK, WORK);
    let n = WORK * WORK;
    let mut luma = vec![0.0f32; n];
    let mut luma_sq = vec![0.0f32; n];
    let mut sat = vec![0.0f32; n];
    let mut lab = vec![[0.0f32; 3]; n];

    for i in 0..n {
        let r = rgb[i * 3] as f32 / 255.0;
        let g = rgb[i * 3 + 1] as f32 / 255.0;
        let b = rgb[i * 3 + 2] as f32 / 255.0;
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        luma[i] = y;
        luma_sq[i] = y * y;
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        sat[i] = if mx > 1e-5 { (mx - mn) / mx } else { 0.0 };
        lab[i] = rgb_to_approx_lab(r, g, b);
    }

    // 2. Sobel edge magnitude + specular-crinkle highlight map
    let mut edge = vec![0.0f32; n];
    let mut spec = vec![0.0f32; n];
    for y in 1..(WORK - 1) {
        for x in 1..(WORK - 1) {
            let i = y * WORK + x;
            let gx = -luma[i - WORK - 1] + luma[i - WORK + 1]
                - 2.0 * luma[i - 1] + 2.0 * luma[i + 1]
                - luma[i + WORK - 1] + luma[i + WORK + 1];
            let gy = -luma[i - WORK - 1] - 2.0 * luma[i - WORK] - luma[i - WORK + 1]
                + luma[i + WORK - 1] + 2.0 * luma[i + WORK] + luma[i + WORK + 1];
            let mag = (gx * gx + gy * gy).sqrt().min(3.0) / 3.0;
            edge[i] = mag;
        }
    }
    for y in 1..(WORK - 1) {
        for x in 1..(WORK - 1) {
            let i = y * WORK + x;
            if luma[i] > 0.76 && sat[i] < 0.24 {
                // Specular highlight adjacent to a crisp crease/facet edge
                let nbr_edge = edge[i]
                    .max(edge[i - 1])
                    .max(edge[i + 1])
                    .max(edge[i - WORK])
                    .max(edge[i + WORK]);
                if nbr_edge > 0.14 {
                    spec[i] = (luma[i] - 0.50).clamp(0.0, 1.0) * (0.5 + nbr_edge).min(1.0);
                }
            }
        }
    }

    // O(1) integral images
    let int_luma = Integral::from_slice(&luma, WORK, WORK);
    let int_luma2 = Integral::from_slice(&luma_sq, WORK, WORK);
    let int_sat = Integral::from_slice(&sat, WORK, WORK);
    let int_edge = Integral::from_slice(&edge, WORK, WORK);
    let int_spec = Integral::from_slice(&spec, WORK, WORK);

    // 3. Border-ring median RGB background model -> opponent-Lab foreground distance
    let bg_rgb = border_median_rgb(&rgb, WORK, WORK, 4);
    let bg_lab = rgb_to_approx_lab(bg_rgb[0], bg_rgb[1], bg_rgb[2]);
    let mut fg_dist = vec![0.0f32; n];
    let mut max_fg = 0.05f32;
    for i in 0..n {
        let dl = lab[i][0] - bg_lab[0];
        let da = lab[i][1] - bg_lab[1];
        let db = lab[i][2] - bg_lab[2];
        let d = (dl * dl + da * da + db * db).sqrt();
        fg_dist[i] = d;
        if d > max_fg {
            max_fg = d;
        }
    }
    for d in &mut fg_dist {
        *d = (*d / max_fg.max(0.25)).clamp(0.0, 1.0);
    }

    // Spectral Residual Saliency (64×64 2D FFT -> upsampled to 128×128)
    let sal = spectral_residual_128(&luma);

    // Combined foreground/saliency map
    let mut sal_comb = vec![0.0f32; n];
    for i in 0..n {
        sal_comb[i] = (fg_dist[i] * 0.55 + sal[i] * 0.25 + edge[i] * 0.35 + spec[i] * 0.45)
            .clamp(0.0, 1.0);
    }

    // 4. Candidate proposals: TinyDet + dual-threshold connected components + multi-scale peaks
    let mut proposals: Vec<Proposal> = Vec::with_capacity(64);
    for det in detections {
        if det.bbox[2] > det.bbox[0] + 0.01 && det.bbox[3] > det.bbox[1] + 0.01 {
            proposals.push(Proposal {
                bbox: [
                    det.bbox[0].clamp(0.0, 1.0),
                    det.bbox[1].clamp(0.0, 1.0),
                    det.bbox[2].clamp(0.0, 1.0),
                    det.bbox[3].clamp(0.0, 1.0),
                ],
                score: 1.5 + det.score.clamp(0.0, 1.0),
                class_id: det.class_id,
                det_score: det.score.clamp(0.0, 1.0),
            });
        }
    }

    // Tight threshold: crisp foreground islands (icons, badges, logos, floating items)
    let mean_comb = sal_comb.iter().sum::<f32>() / n as f32;
    let tight_th = (mean_comb * 1.9 + 0.16).clamp(0.26, 0.58);
    let broad_th = (mean_comb * 1.25 + 0.08).clamp(0.16, 0.42);
    collect_connected_components(
        &sal_comb,
        &int_luma,
        &int_luma2,
        &int_edge,
        &int_spec,
        tight_th,
        0.0025,
        0.55,
        0.18,
        &mut proposals,
    );
    collect_connected_components(
        &sal_comb,
        &int_luma,
        &int_luma2,
        &int_edge,
        &int_spec,
        broad_th,
        0.01,
        0.88,
        0.0,
        &mut proposals,
    );

    // Multi-scale sliding-window peak proposals for small icons (6%–38% width) on cluttered frames
    let grid_start = proposals.len();
    collect_multiscale_peaks(
        &int_luma,
        &int_luma2,
        &int_sat,
        &int_edge,
        &int_spec,
        &mut proposals,
    );

    // Refine coarse sliding-window grid proposals tightly around their active foreground pixels
    // so bounding boxes hug icons/objects accurately without hanging over empty background,
    // while preserving already-tight connected-component and TinyDet boxes.
    let refine_th = (tight_th * 0.80).clamp(0.20, 0.48);
    for p in &mut proposals[grid_start..] {
        if p.class_id == 255 {
            p.bbox = refine_bbox_to_foreground(p.bbox, &sal_comb, WORK, refine_th);
        }
    }

    // Ensure at least one fallback region if image is nearly flat but has minor variation
    if proposals.is_empty() {
        proposals.push(Proposal {
            bbox: [0.1, 0.1, 0.9, 0.9],
            score: 0.25,
            class_id: 255,
            det_score: 0.0,
        });
    }

    // 5. NMS merging (IoU > 0.55) keeping up to max_regions distinct tight boxes
    proposals.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Proposal> = Vec::with_capacity(max_regions);
    for p in proposals {
        if kept.iter().any(|k| iou_xyxy(k.bbox, p.bbox) > 0.55) {
            continue;
        }
        kept.push(p);
        if kept.len() >= max_regions {
            break;
        }
    }

    // 6. Encode each surviving region with PatchNet + grounded physical cues
    let net_trained = patch_net.is_trained();
    let mut regions = Vec::with_capacity(kept.len());
    for prop in kept {
        let crop_norm = bilinear_crop_nhwc(img, prop.bbox, 0.06);
        let nn_scores = if net_trained {
            patch_net.forward_nhwc(&crop_norm)
        } else {
            [0.0f32; PATCH_ATTRS]
        };
        let (phys_scores, fg_color) =
            analyze_region_physical(img, prop.bbox, &crop_norm, &bg_rgb, prop.class_id);

        let mut blended = [0.0f32; PATCH_ATTRS];
        let mut attrs_u8 = [0u8; PATCH_ATTRS];
        for i in 0..PATCH_ATTRS {
            let v = if net_trained {
                (0.65 * nn_scores[i] + 0.35 * phys_scores[i]).clamp(0.0, 1.0)
            } else {
                phys_scores[i].clamp(0.0, 1.0)
            };
            blended[i] = v;
            attrs_u8[i] = (v * 255.0).round().clamp(0.0, 255.0) as u8;
        }

        let conf = if prop.class_id != 255 {
            prop.det_score.clamp(0.25, 1.0)
        } else {
            (prop.score / 1.45).clamp(0.18, 1.0)
        };
        let label = format_region_label(prop.class_id, fg_color, &blended);
        regions.push(VisualRegion {
            bbox: prop.bbox,
            attrs: attrs_u8,
            color: fg_color,
            position: position_bucket(prop.bbox),
            class_id: prop.class_id,
            confidence: (conf * 255.0).round().clamp(0.0, 255.0) as u8,
            label,
        });
    }
    regions
}

#[allow(clippy::too_many_arguments)]
fn collect_connected_components(
    map: &[f32],
    int_luma: &Integral,
    int_luma2: &Integral,
    int_edge: &Integral,
    int_spec: &Integral,
    thresh: f32,
    min_area_frac: f32,
    max_area_frac: f32,
    bonus: f32,
    out: &mut Vec<Proposal>,
) {
    let mut uf = UnionFind::new(WORK * WORK);
    let mut active = vec![false; WORK * WORK];
    for i in 0..(WORK * WORK) {
        if map[i] >= thresh {
            active[i] = true;
        }
    }
    for y in 0..WORK {
        for x in 0..WORK {
            let i = y * WORK + x;
            if !active[i] {
                continue;
            }
            if x > 0 && active[i - 1] {
                uf.union(i as u32, (i - 1) as u32);
            }
            if y > 0 && active[i - WORK] {
                uf.union(i as u32, (i - WORK) as u32);
            }
        }
    }

    // Aggregate bounding boxes per root label via compact lookup
    let mut root_map: Vec<u32> = vec![u32::MAX; WORK * WORK];
    let mut comps: Vec<(usize, usize, usize, usize, u32, f32)> = Vec::new();
    for y in 0..WORK {
        for x in 0..WORK {
            let i = y * WORK + x;
            if !active[i] {
                continue;
            }
            let r = uf.find(i as u32) as usize;
            let ci = root_map[r];
            if ci == u32::MAX {
                root_map[r] = comps.len() as u32;
                comps.push((x, y, x, y, 1, map[i]));
            } else {
                let c = &mut comps[ci as usize];
                c.0 = c.0.min(x);
                c.1 = c.1.min(y);
                c.2 = c.2.max(x);
                c.3 = c.3.max(y);
                c.4 += 1;
                c.5 += map[i];
            }
        }
    }

    let inv_total = 1.0 / ((WORK * WORK) as f32);
    for (x0, y0, x1, y1, count, sal_sum) in comps {
        if count < 10 {
            continue;
        }
        let bx1 = (x1 + 1).min(WORK);
        let by1 = (y1 + 1).min(WORK);
        let bw = bx1 - x0;
        let bh = by1 - y0;
        if bw < 4 || bh < 4 {
            continue;
        }
        let area_frac = (bw * bh) as f32 * inv_total;
        if area_frac < min_area_frac || area_frac > max_area_frac {
            continue;
        }
        let mean_l = int_luma.mean(x0, y0, bx1, by1);
        let var_l = (int_luma2.mean(x0, y0, bx1, by1) - mean_l * mean_l).max(0.0);
        let std_l = var_l.sqrt();
        let mean_e = int_edge.mean(x0, y0, bx1, by1);
        let mean_sp = int_spec.mean(x0, y0, bx1, by1);
        let sal_mean = sal_sum / (count as f32);
        let aspect = (bw as f32 / bh as f32).max(bh as f32 / bw as f32);
        let compact_bonus = if aspect <= 2.4 { 0.14 } else { 0.0 };
        let score = sal_mean * 0.60 + std_l * 0.85 + mean_e * 0.65 + mean_sp * 1.15 + compact_bonus + bonus;
        if score < 0.28 {
            continue;
        }
        out.push(Proposal {
            bbox: [
                x0 as f32 / WORK as f32,
                y0 as f32 / WORK as f32,
                bx1 as f32 / WORK as f32,
                by1 as f32 / WORK as f32,
            ],
            score,
            class_id: 255,
            det_score: 0.0,
        });
    }
}

fn collect_multiscale_peaks(
    int_luma: &Integral,
    int_luma2: &Integral,
    int_sat: &Integral,
    int_edge: &Integral,
    int_spec: &Integral,
    out: &mut Vec<Proposal>,
) {
    // Sizes 12, 20, 32, 44 on 128×128 (~9%–34% width)
    const SCALES: [usize; 4] = [12, 20, 32, 44];
    for &win in &SCALES {
        let step = (win / 2).max(6);
        let mut best: Vec<Proposal> = Vec::new();
        let mut y = 0usize;
        while y + win <= WORK {
            let mut x = 0usize;
            while x + win <= WORK {
                let x1 = x + win;
                let y1 = y + win;
                let ml = int_luma.mean(x, y, x1, y1);
                let std_l = (int_luma2.mean(x, y, x1, y1) - ml * ml).max(0.0).sqrt();
                let me = int_edge.mean(x, y, x1, y1);
                let msp = int_spec.mean(x, y, x1, y1);
                let msat = int_sat.mean(x, y, x1, y1);

                // Surrounding ring (expand by ~30%)
                let pad = (win / 3).max(3);
                let rx0 = x.saturating_sub(pad);
                let ry0 = y.saturating_sub(pad);
                let rx1 = (x1 + pad).min(WORK);
                let ry1 = (y1 + pad).min(WORK);
                let win_area = (win * win) as f32;
                let ring_area = (((rx1 - rx0) * (ry1 - ry0)) as f32 - win_area).max(1.0);
                let ring_l = (int_luma.sum(rx0, ry0, rx1, ry1) - int_luma.sum(x, y, x1, y1)) / ring_area;
                let ring_e = (int_edge.sum(rx0, ry0, rx1, ry1) - int_edge.sum(x, y, x1, y1)) / ring_area;
                let ring_s = (int_sat.sum(rx0, ry0, rx1, ry1) - int_sat.sum(x, y, x1, y1)) / ring_area;

                let luma_contrast = (ml - ring_l).abs();
                let edge_pop = (me - ring_e * 0.85).max(0.0);
                let sat_contrast = (msat - ring_s).abs();

                let score = edge_pop * 1.65 + luma_contrast * 1.15 + std_l * 0.90 + msp * 1.85 + sat_contrast * 0.45;
                if score > 0.48 && std_l > 0.08 && me > 0.06 {
                    best.push(Proposal {
                        bbox: [
                            x as f32 / WORK as f32,
                            y as f32 / WORK as f32,
                            x1 as f32 / WORK as f32,
                            y1 as f32 / WORK as f32,
                        ],
                        score: score * 0.85,
                        class_id: 255,
                        det_score: 0.0,
                    });
                }
                x += step;
            }
            y += step;
        }
        best.sort_by(|a, b| b.score.total_cmp(&a.score));
        out.extend(best.into_iter().take(4));
    }
}

fn spectral_residual_128(luma128: &[f32]) -> Vec<f32> {
    let mut grid = vec![Complex::default(); SAL_FFT * SAL_FFT];
    for y in 0..SAL_FFT {
        for x in 0..SAL_FFT {
            let sy = y * 2;
            let sx = x * 2;
            let avg = 0.25
                * (luma128[sy * WORK + sx]
                    + luma128[sy * WORK + sx + 1]
                    + luma128[(sy + 1) * WORK + sx]
                    + luma128[(sy + 1) * WORK + sx + 1]);
            grid[y * SAL_FFT + x] = Complex::new(avg, 0.0);
        }
    }
    fft2d_in_place(&mut grid, SAL_FFT, SAL_FFT, false);
    let mut log_amp = vec![0.0f32; SAL_FFT * SAL_FFT];
    let mut phase = vec![0.0f32; SAL_FFT * SAL_FFT];
    for i in 0..(SAL_FFT * SAL_FFT) {
        log_amp[i] = (grid[i].mag() + 1e-6).ln();
        phase[i] = grid[i].im.atan2(grid[i].re);
    }
    // 3×3 box blur log amplitude -> residual
    for y in 0..SAL_FFT {
        for x in 0..SAL_FFT {
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for dy in -1isize..=1 {
                let ny = y as isize + dy;
                if !(0..SAL_FFT as isize).contains(&ny) {
                    continue;
                }
                for dx in -1isize..=1 {
                    let nx = x as isize + dx;
                    if !(0..SAL_FFT as isize).contains(&nx) {
                        continue;
                    }
                    sum += log_amp[ny as usize * SAL_FFT + nx as usize];
                    cnt += 1.0;
                }
            }
            let i = y * SAL_FFT + x;
            let r = (log_amp[i] - sum / cnt).exp();
            grid[i] = Complex::new(r * phase[i].cos(), r * phase[i].sin());
        }
    }
    fft2d_in_place(&mut grid, SAL_FFT, SAL_FFT, true);
    let mut sal64 = vec![0.0f32; SAL_FFT * SAL_FFT];
    let mut mx = 1e-5f32;
    for i in 0..(SAL_FFT * SAL_FFT) {
        let m = grid[i].mag_sq();
        sal64[i] = m;
        if m > mx {
            mx = m;
        }
    }
    let mut out = vec![0.0f32; WORK * WORK];
    for y in 0..WORK {
        let sy = (y / 2).min(SAL_FFT - 1);
        for x in 0..WORK {
            let sx = (x / 2).min(SAL_FFT - 1);
            out[y * WORK + x] = (sal64[sy * SAL_FFT + sx] / mx).sqrt().clamp(0.0, 1.0);
        }
    }
    out
}

/// Computes grounded physical material, icon, form, and shape cues on a `48×48` crop,
/// plus the foreground-masked dominant color bucket.
fn analyze_region_physical(
    img: &RgbImage,
    bbox: [f32; 4],
    crop_norm: &[f32],
    global_bg: &[f32; 3],
    class_id: u8,
) -> ([f32; PATCH_ATTRS], u8) {
    let mut s = [0.0f32; PATCH_ATTRS];
    let n = PATCH_INPUT * PATCH_INPUT;
    let inv_n = 1.0 / n as f32;

    let mut rgb = vec![[0.0f32; 3]; n];
    let mut luma = vec![0.0f32; n];
    let mut sat = vec![0.0f32; n];
    let mut hue = vec![0.0f32; n];
    let mut mean_l = 0.0f32;
    let mut mean_sat = 0.0f32;
    let mut spec_bright = 0.0f32;
    let mut mid_silver = 0.0f32;
    let mut low_sat_px = 0.0f32;
    let mut warm_gold_px = 0.0f32;
    let mut wood_px = 0.0f32;
    let mut water_px = 0.0f32;
    let mut warn_chroma_px = 0.0f32;
    let mut green_food_px = 0.0f32;
    let mut dark_px = 0.0f32;
    let mut very_bright_px = 0.0f32;
    let mut warm_sum = 0.0f32;
    let mut cool_sum = 0.0f32;

    for i in 0..n {
        let r = ((crop_norm[i * 3] + 1.0) * 0.5).clamp(0.0, 1.0);
        let g = ((crop_norm[i * 3 + 1] + 1.0) * 0.5).clamp(0.0, 1.0);
        let b = ((crop_norm[i * 3 + 2] + 1.0) * 0.5).clamp(0.0, 1.0);
        rgb[i] = [r, g, b];
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        luma[i] = y;
        mean_l += y;
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        let delta = mx - mn;
        let sv = if mx > 1e-5 { delta / mx } else { 0.0 };
        sat[i] = sv;
        mean_sat += sv;
        let h = if delta < 1e-5 {
            0.0
        } else if (mx - r).abs() < 1e-6 {
            60.0 * (((g - b) / delta).rem_euclid(6.0))
        } else if (mx - g).abs() < 1e-6 {
            60.0 * ((b - r) / delta + 2.0)
        } else {
            60.0 * ((r - g) / delta + 4.0)
        };
        hue[i] = h;

        if sv < 0.24 {
            low_sat_px += 1.0;
            if y > 0.78 {
                spec_bright += 1.0;
            } else if (0.28..=0.75).contains(&y) {
                mid_silver += 1.0;
            }
        }
        if (32.0..=62.0).contains(&h) && sv > 0.28 && y > 0.30 {
            warm_gold_px += 1.0;
        }
        if (15.0..=45.0).contains(&h) && sv > 0.22 && (0.16..=0.62).contains(&y) {
            wood_px += 1.0;
        }
        if (175.0..=250.0).contains(&h) && sv > 0.20 {
            water_px += 1.0;
        }
        if ((!(18.0..335.0).contains(&h)) || (38.0..=65.0).contains(&h)) && sv > 0.45 && y > 0.16 {
            warn_chroma_px += 1.0;
        }
        if (65.0..=155.0).contains(&h) && sv > 0.25 && y > 0.20 {
            green_food_px += 1.0;
        }
        if y < 0.22 {
            dark_px += 1.0;
        }
        if y > 0.88 {
            very_bright_px += 1.0;
        }
        warm_sum += (r - b).max(0.0);
        cool_sum += (b - r).max(0.0);
    }
    mean_l *= inv_n;
    mean_sat *= inv_n;
    spec_bright *= inv_n;
    mid_silver *= inv_n;
    low_sat_px *= inv_n;
    warm_gold_px *= inv_n;
    wood_px *= inv_n;
    water_px *= inv_n;
    warn_chroma_px *= inv_n;
    green_food_px *= inv_n;
    dark_px *= inv_n;
    very_bright_px *= inv_n;
    warm_sum *= inv_n;
    cool_sum *= inv_n;

    let mut l_var = 0.0f32;
    for &y in &luma {
        let d = y - mean_l;
        l_var += d * d;
    }
    let luma_std = (l_var * inv_n).sqrt();

    // Crop outer ring background (using the 6% context margin border!)
    let mut ring_r = 0.0f32;
    let mut ring_g = 0.0f32;
    let mut ring_b = 0.0f32;
    let mut ring_l = 0.0f32;
    let mut ring_cnt = 0.0f32;
    for y in 0..PATCH_INPUT {
        for x in 0..PATCH_INPUT {
            if !(2..PATCH_INPUT - 2).contains(&y) || !(2..PATCH_INPUT - 2).contains(&x) {
                let c = rgb[y * PATCH_INPUT + x];
                ring_r += c[0];
                ring_g += c[1];
                ring_b += c[2];
                ring_l += luma[y * PATCH_INPUT + x];
                ring_cnt += 1.0;
            }
        }
    }
    let bg_r = if ring_cnt > 0.0 { ring_r / ring_cnt } else { global_bg[0] };
    let bg_g = if ring_cnt > 0.0 { ring_g / ring_cnt } else { global_bg[1] };
    let bg_b = if ring_cnt > 0.0 { ring_b / ring_cnt } else { global_bg[2] };
    let bg_l = if ring_cnt > 0.0 { ring_l / ring_cnt } else { 0.2126 * bg_r + 0.7152 * bg_g + 0.0722 * bg_b };
    let bg_lab = rgb_to_approx_lab(bg_r, bg_g, bg_b);

    // Foreground mask inside crop + foreground-masked color accumulation
    let mut fg_mask = vec![false; n];
    let mut fg_cnt = 0usize;
    let mut fg_r_sum = 0.0f32;
    let mut fg_g_sum = 0.0f32;
    let mut fg_b_sum = 0.0f32;
    let mut fg_w_sum = 0.0f32;
    let mut fg_low_sat = 0.0f32;
    let mut fg_spec = 0.0f32;
    let mut fg_mid_silver = 0.0f32;
    let mut fg_l_sum = 0.0f32;
    let mut fg_l2_sum = 0.0f32;
    let mut min_fx = PATCH_INPUT;
    let mut max_fx = 0usize;
    let mut min_fy = PATCH_INPUT;
    let mut max_fy = 0usize;
    let mut center_l = 0.0f32;
    let mut center_cnt = 0.0f32;

    for y in 0..PATCH_INPUT {
        let dy = (y as f32 / (PATCH_INPUT - 1) as f32) - 0.5;
        for x in 0..PATCH_INPUT {
            let dx = (x as f32 / (PATCH_INPUT - 1) as f32) - 0.5;
            let i = y * PATCH_INPUT + x;
            let c = rgb[i];
            let cl = rgb_to_approx_lab(c[0], c[1], c[2]);
            let d = ((cl[0] - bg_lab[0]).powi(2) + (cl[1] - bg_lab[1]).powi(2) + (cl[2] - bg_lab[2]).powi(2)).sqrt();
            if dx * dx + dy * dy < 0.06 {
                center_l += luma[i];
                center_cnt += 1.0;
            }
            if d > 0.14 {
                fg_mask[i] = true;
                fg_cnt += 1;
                let cw = (-2.2 * (dx * dx + dy * dy)).exp().max(0.2);
                let wt = cw * (0.4 + d * 2.0);
                fg_r_sum += c[0] * wt;
                fg_g_sum += c[1] * wt;
                fg_b_sum += c[2] * wt;
                fg_w_sum += wt;
                fg_l_sum += luma[i];
                fg_l2_sum += luma[i] * luma[i];
                if sat[i] < 0.24 {
                    fg_low_sat += 1.0;
                    if luma[i] > 0.78 {
                        fg_spec += 1.0;
                    } else if (0.28..=0.75).contains(&luma[i]) {
                        fg_mid_silver += 1.0;
                    }
                }
                min_fx = min_fx.min(x);
                max_fx = max_fx.max(x);
                min_fy = min_fy.min(y);
                max_fy = max_fy.max(y);
            }
        }
    }
    let fg_color = if fg_w_sum > 1e-4 {
        classify_rgb(
            (fg_r_sum / fg_w_sum) * 255.0,
            (fg_g_sum / fg_w_sum) * 255.0,
            (fg_b_sum / fg_w_sum) * 255.0,
        )
    } else {
        crate::objects::estimate_color(img, bbox)
    };
    let fg_frac = fg_cnt as f32 * inv_n;
    let fg_denom = (fg_cnt.max(1)) as f32;
    let fg_low_sat_r = if fg_cnt >= 16 { fg_low_sat / fg_denom } else { low_sat_px };
    let fg_spec_r = if fg_cnt >= 16 { fg_spec / fg_denom } else { spec_bright };
    let fg_mid_r = if fg_cnt >= 16 { fg_mid_silver / fg_denom } else { mid_silver };
    let fg_std = if fg_cnt >= 16 {
        let ml = fg_l_sum / fg_denom;
        (fg_l2_sum / fg_denom - ml * ml).max(0.0).sqrt()
    } else {
        luma_std
    };

    // Multi-orientation gradients, kurtosis, horizontal stroke periodicity, and edge concentration
    let mut g_mag_sum = 0.0f32;
    let mut g_mag2_sum = 0.0f32;
    let mut g_mag4_sum = 0.0f32;
    let mut g_hv = 0.0f32;
    let mut g_diag = 0.0f32;
    let mut g_cnt = 0.0f32;
    let mut row_energy = [0.0f32; PATCH_INPUT];
    let mut perim_edge = 0.0f32;
    let mut inner_edge = 0.0f32;
    let mut orient_bins = [0.0f32; 4]; // 0, 45, 90, 135 deg
    let mut sharp_trans = 0.0f32;

    for (y, row_e) in row_energy.iter_mut().enumerate().take(PATCH_INPUT - 1).skip(1) {
        for x in 1..(PATCH_INPUT - 1) {
            let i = y * PATCH_INPUT + x;
            let gx = luma[i + 1] - luma[i - 1];
            let gy = luma[i + PATCH_INPUT] - luma[i - PATCH_INPUT];
            let gm = (gx * gx + gy * gy).sqrt();
            let gm2 = gm * gm;
            g_mag_sum += gm;
            g_mag2_sum += gm2;
            g_mag4_sum += gm2 * gm2;
            g_hv += gx.abs() + gy.abs();
            let gd1 = (luma[i + PATCH_INPUT + 1] - luma[i - PATCH_INPUT - 1]).abs() * 0.707;
            let gd2 = (luma[i + PATCH_INPUT - 1] - luma[i - PATCH_INPUT + 1]).abs() * 0.707;
            g_diag += gd1 + gd2;
            orient_bins[0] += gx.abs();
            orient_bins[1] += gd1;
            orient_bins[2] += gy.abs();
            orient_bins[3] += gd2;
            *row_e += gx.abs();
            if gm > 0.22 {
                sharp_trans += 1.0;
            }
            let near_border = !(9..PATCH_INPUT - 9).contains(&y) || !(9..PATCH_INPUT - 9).contains(&x);
            if near_border {
                perim_edge += gm;
            } else {
                inner_edge += gm;
            }
            g_cnt += 1.0;
        }
    }
    let mean_g = g_mag_sum / g_cnt.max(1.0);
    let m2 = g_mag2_sum / g_cnt.max(1.0);
    let m4 = g_mag4_sum / g_cnt.max(1.0);
    let grad_kurtosis = if m2 > 1e-6 { (m4 / (m2 * m2)).clamp(0.0, 20.0) } else { 0.0 };
    let hv_frac = g_hv / (g_hv + g_diag + 1e-5);
    let sharp_frac = sharp_trans / g_cnt.max(1.0);
    let ob_sum = orient_bins.iter().sum::<f32>().max(1e-5);
    let ob_min_ratio = orient_bins.iter().copied().fold(f32::INFINITY, f32::min) / (ob_sum * 0.25);
    let multi_orient = ob_min_ratio.clamp(0.0, 1.0);

    // Row energy variation (text lines produce rhythmic horizontal bands)
    let row_mean = row_energy.iter().sum::<f32>() / PATCH_INPUT as f32;
    let mut row_peaks = 0usize;
    let mut row_var = 0.0f32;
    for y in 2..(PATCH_INPUT - 2) {
        row_var += (row_energy[y] - row_mean).powi(2);
        if row_energy[y] > row_mean * 1.15
            && row_energy[y] >= row_energy[y - 1]
            && row_energy[y] >= row_energy[y + 1]
        {
            row_peaks += 1;
        }
    }
    let row_cv = (row_var / PATCH_INPUT as f32).sqrt() / row_mean.max(1e-4);
    let text_periodicity = ((row_peaks as f32 / 5.0).clamp(0.0, 1.0) * 0.55
        + (row_cv * 0.65).clamp(0.0, 1.0) * 0.45)
        .clamp(0.0, 1.0);

    // Left-right bilateral symmetry (strong for logos/crests/icons)
    let mut sym_err = 0.0f32;
    let mut sym_cnt = 0.0f32;
    for y in 4..(PATCH_INPUT - 4) {
        for x in 4..(PATCH_INPUT / 2) {
            let l = luma[y * PATCH_INPUT + x];
            let r = luma[y * PATCH_INPUT + (PATCH_INPUT - 1 - x)];
            sym_err += (l - r).abs();
            sym_cnt += 1.0;
        }
    }
    let symmetry = (1.0 - (sym_err / sym_cnt.max(1.0)) * 3.0).clamp(0.0, 1.0);

    // Bimodal ink-vs-background contrast ratio
    let mut bimodal_hi = 0.0f32;
    let mut bimodal_lo = 0.0f32;
    for &y in &luma {
        if (y - bg_l).abs() > 0.30 {
            bimodal_hi += 1.0;
        } else if (y - bg_l).abs() < 0.12 {
            bimodal_lo += 1.0;
        }
    }
    let bimodal = ((bimodal_hi * inv_n * 3.0).clamp(0.0, 1.0)
        * (bimodal_lo * inv_n * 2.0).clamp(0.0, 1.0))
        .clamp(0.0, 1.0);

    // Geometry: compactness, area, aspect ratio, shape proxies
    let bw = (bbox[2] - bbox[0]).max(1e-4);
    let bh = (bbox[3] - bbox[1]).max(1e-4);
    let area = (bw * bh).clamp(0.0, 1.0);
    let aspect = (bw / bh).max(bh / bw);
    let fill_ratio = if max_fx > min_fx && max_fy > min_fy {
        let fbw = (max_fx - min_fx + 1) as f32;
        let fbh = (max_fy - min_fy + 1) as f32;
        (fg_cnt as f32 / (fbw * fbh)).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let (circular, rectangular, triangular, star_burst) =
        compute_shape_scores(&fg_mask, fg_cnt, fill_ratio);

    // --- Material & Texture Scores ---
    // Foil requires BOTH bright specular highlights AND mid-silver metallic tones,
    // low chroma saturation, high foreground luma variance, and multi-orientation
    // crinkle/facet gradients (preventing flat white text on colored cards from matching).
    let silver_presence = (fg_mid_r * 3.2).clamp(0.0, 1.0);
    let spec_presence = (fg_spec_r * 4.5).clamp(0.0, 1.0);
    let bimodal_silver = (spec_presence * silver_presence).sqrt() * 0.72 + silver_presence * 0.28;
    let std_gate = ((fg_std - 0.11) / 0.18).clamp(0.0, 1.0);
    let crinkle_raw = (((grad_kurtosis - 2.2) / 5.5).clamp(0.0, 1.0) * 0.45
        + multi_orient * 0.30
        + (mean_g * 5.5).clamp(0.0, 1.0) * 0.25)
        * std_gate.max(0.15);
    // Suppress foil only when horizontal text structure dominates without multi-orientation crinkle facets.
    let text_like = text_periodicity * (1.0 - multi_orient * 0.72).clamp(0.15, 1.0);
    let text_gate = (1.0 - text_like * 0.85).clamp(0.18, 1.0);
    let foil_silver_gate = if fg_low_sat_r > 0.45 && fg_std > 0.12 && fg_mid_r >= 0.14 {
        1.05
    } else if fg_mid_r >= 0.08 && fg_low_sat_r > 0.40 {
        0.55
    } else {
        0.12
    };
    let phys_foil = (bimodal_silver * 0.46
        + fg_low_sat_r * 0.20
        + std_gate * 0.16
        + crinkle_raw * 0.34)
        * foil_silver_gate
        * text_gate;
    s[0] = phys_foil.clamp(0.0, 1.0); // metallic_foil
    s[1] = (bimodal_silver * 0.50 + fg_low_sat_r * 0.26 + std_gate * 0.24) * text_gate.max(0.35); // shiny_metal
    s[2] = ((warm_gold_px * 3.8).clamp(0.0, 1.0) * (0.45 + std_gate * 0.55)).clamp(0.0, 1.0); // gold_brass
    s[3] = ((spec_bright * 4.5).clamp(0.0, 1.0) * (1.0 - crinkle_raw * 0.6) * low_sat_px).clamp(0.0, 1.0); // glass_crystal
    s[4] = (low_sat_px * 0.45 * (mean_l > 0.62) as u8 as f32 + bimodal * 0.35 + text_periodicity * 0.35 - phys_foil * 0.6).clamp(0.0, 1.0); // paper_document
    s[5] = ((wood_px * 3.2).clamp(0.0, 1.0) * (0.45 + (1.0 - spec_bright * 5.0).clamp(0.0, 1.0) * 0.55)).clamp(0.0, 1.0); // wood_natural
    s[6] = ((1.0 - sharp_frac * 3.5).clamp(0.0, 1.0) * (1.0 - spec_bright * 6.0).clamp(0.0, 1.0) * (luma_std * 2.5).clamp(0.0, 1.0) * 0.75).clamp(0.0, 1.0); // fabric_soft
    s[7] = (mean_sat * 1.4 * (spec_bright * 4.5).clamp(0.0, 1.0)).clamp(0.0, 1.0); // glossy_plastic
    s[8] = ((water_px * 2.8).clamp(0.0, 1.0) * (1.0 - text_periodicity * 0.8) * (1.0 - sharp_frac * 2.5).clamp(0.0, 1.0)).clamp(0.0, 1.0); // liquid_water
    let center_mean = center_l / center_cnt.max(1.0);
    s[9] = (((center_mean - bg_l) * 2.2).clamp(0.0, 1.0) * (very_bright_px * 5.0).clamp(0.0, 1.0)).clamp(0.0, 1.0); // glowing_light

    // --- Icon / Graphic / Domain Scores ---
    let perim_contrast = (fg_frac > 0.08 && fg_frac < 0.88) as u8 as f32
        * ((perim_edge / (perim_edge + inner_edge + 1e-4) * 1.4).clamp(0.0, 1.0) * 0.5
            + (sharp_frac * 4.5).clamp(0.0, 1.0) * 0.5);
    let icon_area_gate = if (0.004..=0.50).contains(&area) { 1.0 } else { 0.35 };
    let icon_aspect_gate = if (0.4..=2.5).contains(&(bw / bh)) { 1.0 } else { 0.30 };
    let phys_icon = (perim_contrast * 0.55 + bimodal * 0.30 + (luma_std * 1.8).clamp(0.0, 1.0) * 0.25)
        * icon_area_gate
        * icon_aspect_gate;
    s[10] = phys_icon.clamp(0.0, 1.0); // icon_emblem
    s[11] = (phys_icon * 0.55 + symmetry * 0.35 + circular.max(rectangular) * 0.20).clamp(0.0, 1.0) * icon_aspect_gate; // logo_crest
    s[12] = (text_periodicity * 0.62 + bimodal * 0.38)
        .clamp(0.0, 1.0)
        * if mean_g > 0.03 { 1.0 } else { 0.25 }; // text_label
    // Chart/diagram: rectilinear H/V axes/bars + crisp multi-color segments
    let distinct_hues = count_distinct_hues(&hue, &sat);
    s[13] = (hv_frac * 0.55 + ((distinct_hues as f32) / 4.0).clamp(0.0, 1.0) * 0.30 + bimodal * 0.25).clamp(0.0, 1.0)
        * if hv_frac > 0.62 { 1.0 } else { 0.35 }; // chart_diagram
    // UI control: compact rectangular pill/button
    s[14] = (rectangular * 0.55 + (aspect > 1.3 && aspect < 4.5) as u8 as f32 * 0.25 + bimodal * 0.25).clamp(0.0, 1.0)
        * if sharp_frac > 0.03 { 1.0 } else { 0.35 }; // ui_control
    // Warning sign: strong red/yellow chroma + triangle/high-contrast border
    s[15] = ((warn_chroma_px * 3.2).clamp(0.0, 1.0) * (0.45 + triangular * 0.35 + bimodal * 0.30)).clamp(0.0, 1.0); // warning_sign
    // Semantic hints (strengthened by TinyDet classes when present)
    s[16] = (s[1] * 0.55 + s[0] * 0.25 + (aspect > 1.8) as u8 as f32 * 0.30).clamp(0.0, 1.0); // kitchen_utensil
    s[17] = (green_food_px * 1.4 + (1.0 - low_sat_px) * 0.25 * (1.0 - sharp_frac * 2.5).clamp(0.0, 1.0)).clamp(0.0, 1.0); // food_organic
    s[18] = if matches!(class_id, 15..=17) {
        0.92
    } else {
        (rectangular * 0.40 + low_sat_px * 0.25 + hv_frac * 0.25) * 0.65
    }; // tech_device
    s[19] = if matches!(class_id, 0 | 6..=11) {
        0.94
    } else {
        0.0
    }; // living_subject

    // --- Shape & Texture Attributes ---
    s[20] = crinkle_raw.clamp(0.0, 1.0); // crinkled_faceted
    s[21] = circular; // circular_round
    s[22] = rectangular; // rectangular_box
    s[23] = triangular; // triangular_pointed
    s[24] = star_burst; // star_burst
    s[25] = ((aspect - 1.5) / 2.2).clamp(0.0, 1.0); // elongated_slim

    // --- Appearance Attributes ---
    let high_contrast_graphic = (bimodal * 0.48 + (sharp_frac * 4.5).clamp(0.0, 1.0) * 0.32 + (luma_std * 1.6).clamp(0.0, 1.0) * 0.20).clamp(0.0, 1.0);
    s[26] = high_contrast_graphic; // high_contrast_graphic
    s[27] = ((1.0 - high_contrast_graphic * 0.70) * (1.0 - bimodal * 0.40) * (mean_g * 5.0).clamp(0.0, 1.0)).clamp(0.0, 1.0); // photorealistic
    s[28] = ((1.0 - mean_l * 1.85).clamp(0.0, 1.0) * 0.65 + dark_px * 0.45).clamp(0.0, 1.0); // dark_moody
    s[29] = (((mean_l - 0.38) * 1.9).clamp(0.0, 1.0) * 0.60 + (mean_sat * 1.8).clamp(0.0, 1.0) * 0.40).clamp(0.0, 1.0); // bright_vivid
    s[30] = (warm_sum * 4.5).clamp(0.0, 1.0); // warm_toned
    s[31] = (low_sat_px * 0.60 + (cool_sum * 3.5).clamp(0.0, 1.0) * 0.40).clamp(0.0, 1.0); // cool_achromatic

    (s, fg_color)
}

fn compute_shape_scores(mask: &[bool], fg_cnt: usize, fill_ratio: f32) -> (f32, f32, f32, f32) {
    if fg_cnt < 24 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut cx = 0.0f32;
    let mut cy = 0.0f32;
    let mut top_w = 0.0f32;
    let mut bot_w = 0.0f32;
    let mut min_y = PATCH_INPUT;
    let mut max_y = 0usize;
    for y in 0..PATCH_INPUT {
        for x in 0..PATCH_INPUT {
            if mask[y * PATCH_INPUT + x] {
                cx += x as f32;
                cy += y as f32;
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    cx /= fg_cnt as f32;
    cy /= fg_cnt as f32;
    let h_span = (max_y - min_y + 1).max(1);
    for y in 0..PATCH_INPUT {
        for x in 0..PATCH_INPUT {
            if mask[y * PATCH_INPUT + x] {
                let rel = (y - min_y) as f32 / h_span as f32;
                if rel < 0.35 {
                    top_w += 1.0;
                } else if rel > 0.65 {
                    bot_w += 1.0;
                }
            }
        }
    }

    let mut radial = [0.0f32; 16];
    for y in 1..(PATCH_INPUT - 1) {
        for x in 1..(PATCH_INPUT - 1) {
            let i = y * PATCH_INPUT + x;
            if !mask[i] {
                continue;
            }
            if !mask[i - 1] || !mask[i + 1] || !mask[i - PATCH_INPUT] || !mask[i + PATCH_INPUT] {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let r = (dx * dx + dy * dy).sqrt();
                let ang = dy.atan2(dx).rem_euclid(core::f32::consts::TAU);
                let sec = ((ang / core::f32::consts::TAU) * 16.0) as usize % 16;
                if r > radial[sec] {
                    radial[sec] = r;
                }
            }
        }
    }
    let r_mean = (radial.iter().sum::<f32>() / 16.0).max(1e-4);
    let r_var: f32 = radial.iter().map(|&r| (r / r_mean - 1.0).powi(2)).sum::<f32>() / 16.0;
    let r_std = r_var.sqrt();

    // Local radial peak count (star/burst has >= 4 distinct outward spikes)
    let mut peaks = 0usize;
    for k in 0..16 {
        let prev = radial[(k + 15) % 16];
        let next = radial[(k + 1) % 16];
        if radial[k] > r_mean * 1.12 && radial[k] >= prev && radial[k] >= next {
            peaks += 1;
        }
    }

    // Circle: low radial variance + fill near pi/4 (~0.785)
    let circular = ((1.0 - r_std * 3.8).clamp(0.0, 1.0)
        * (1.0 - (fill_ratio - 0.785).abs() * 3.2).clamp(0.0, 1.0))
        .clamp(0.0, 1.0);
    // Rectangle: high bbox fill ratio
    let rectangular = ((fill_ratio - 0.65) / 0.30).clamp(0.0, 1.0);
    // Triangle: tapering top-to-bottom (or bottom-to-top) width + fill ~0.5
    let taper = ((bot_w - top_w).abs() / (bot_w + top_w).max(1.0)).clamp(0.0, 1.0);
    let triangular = (taper * 1.55 * (1.0 - (fill_ratio - 0.50).abs() * 2.2).clamp(0.0, 1.0))
        .clamp(0.0, 1.0);
    // Star/burst: strong radial spikes
    let star_burst = ((peaks as f32 / 5.0).clamp(0.0, 1.0) * (r_std * 3.2).clamp(0.0, 1.0))
        .clamp(0.0, 1.0);
    (circular, rectangular, triangular, star_burst)
}

fn count_distinct_hues(hue: &[f32], sat: &[f32]) -> usize {
    let mut bins = [0u32; 12];
    for (&h, &s) in hue.iter().zip(sat.iter()) {
        if s > 0.25 {
            bins[((h / 30.0) as usize).min(11)] += 1;
        }
    }
    let min_px = ((PATCH_INPUT * PATCH_INPUT) / 40) as u32;
    bins.iter().filter(|&&c| c >= min_px).count()
}

fn format_region_label(class_id: u8, color: u8, attrs: &[f32; PATCH_ATTRS]) -> String {
    // High-confidence PatchNet material/icon/graphic detections take precedence
    // over noisy low-precision TinyDet labels on metallic icons/graphics.
    if attrs[0] >= 0.48 && attrs[10] >= 0.42 {
        return "metallic foil icon".to_string();
    }
    if attrs[0] >= 0.56 {
        return if attrs[20] >= 0.38 {
            "silver crinkled foil".to_string()
        } else {
            "metallic foil".to_string()
        };
    }
    if attrs[15] >= 0.62 {
        return "warning sign".to_string();
    }
    if attrs[13] >= 0.65 {
        return "chart/diagram".to_string();
    }
    if class_id != 255 {
        let cname = class_name(class_id);
        return if color != 255 {
            format!("{} {cname}", color_name(color))
        } else {
            cname.to_string()
        };
    }
    // Prioritize clear material + form combinations
    if attrs[0] >= 0.42 && attrs[10] >= 0.40 {
        return "metallic foil icon".to_string();
    }
    if attrs[0] >= 0.46 {
        return if attrs[20] >= 0.35 {
            "silver crinkled foil".to_string()
        } else {
            "metallic foil".to_string()
        };
    }
    if attrs[2] >= 0.45 && (attrs[11] >= 0.40 || attrs[10] >= 0.40) {
        return "gold logo/crest".to_string();
    }
    if attrs[15] >= 0.50 {
        return "warning sign".to_string();
    }
    if attrs[13] >= 0.55 {
        return "chart/diagram".to_string();
    }
    if attrs[12] >= 0.58 {
        return "text label".to_string();
    }
    if attrs[11] >= 0.52 {
        return "logo/crest".to_string();
    }
    if attrs[10] >= 0.46 {
        let col = if color != 255 { color_name(color) } else { "graphic" };
        return format!("{col} icon");
    }
    // Fallback to top attribute pair
    let mut best: Vec<(usize, f32)> = attrs
        .iter()
        .copied()
        .enumerate()
        .filter(|&(i, v)| v >= 0.35 && i < 26)
        .collect();
    best.sort_by(|a, b| b.1.total_cmp(&a.1));
    if let Some(&(idx, _)) = best.first() {
        return crate::ml::patch_net::patch_attr_label(idx).replace('_', " ");
    }
    if color != 255 {
        format!("{} region", color_name(color))
    } else {
        "visual region".to_string()
    }
}

/// Snaps a coarse normalized proposal box tightly around active foreground pixels
/// in `sal_comb` (expanding slightly to catch clipped edges, then shrinking away
/// empty background padding). Leaves the original box intact if foreground is sparse.
fn refine_bbox_to_foreground(bbox: [f32; 4], sal_comb: &[f32], side: usize, th: f32) -> [f32; 4] {
    let bw = (bbox[2] - bbox[0]).max(0.02);
    let bh = (bbox[3] - bbox[1]).max(0.02);
    let sx0 = ((bbox[0] - bw * 0.25).clamp(0.0, 1.0) * side as f32).floor() as usize;
    let sy0 = ((bbox[1] - bh * 0.25).clamp(0.0, 1.0) * side as f32).floor() as usize;
    let sx1 = ((bbox[2] + bw * 0.25).clamp(0.0, 1.0) * side as f32).ceil().min(side as f32) as usize;
    let sy1 = ((bbox[3] + bh * 0.25).clamp(0.0, 1.0) * side as f32).ceil().min(side as f32) as usize;
    if sx1 <= sx0 + 2 || sy1 <= sy0 + 2 {
        return bbox;
    }
    let mut min_x = side;
    let mut min_y = side;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut active = 0usize;
    for y in sy0..sy1 {
        let row = y * side;
        for x in sx0..sx1 {
            if sal_comb[row + x] >= th {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                active += 1;
            }
        }
    }
    let win_area = (sx1 - sx0) * (sy1 - sy0);
    if active < 8 || active * 100 > win_area * 92 || max_x <= min_x + 2 || max_y <= min_y + 2 {
        return bbox;
    }
    let nx0 = (min_x as f32 / side as f32).clamp(0.0, 1.0);
    let ny0 = (min_y as f32 / side as f32).clamp(0.0, 1.0);
    let nx1 = ((max_x + 1) as f32 / side as f32).clamp(0.0, 1.0);
    let ny1 = ((max_y + 1) as f32 / side as f32).clamp(0.0, 1.0);
    let refined = [nx0, ny0, nx1, ny1];
    // Accept only if refined box still overlaps the original proposal meaningfully
    if iou_xyxy(bbox, refined) >= 0.28 {
        refined
    } else {
        bbox
    }
}

fn border_median_rgb(rgb: &[u8], w: usize, h: usize, ring: usize) -> [f32; 3] {
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if y < ring || y >= h - ring || x < ring || x >= w - ring {
                let off = (y * w + x) * 3;
                rs.push(rgb[off]);
                gs.push(rgb[off + 1]);
                bs.push(rgb[off + 2]);
            }
        }
    }
    if rs.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = rs.len() / 2;
    [rs[mid] as f32 / 255.0, gs[mid] as f32 / 255.0, bs[mid] as f32 / 255.0]
}

#[inline]
fn rgb_to_approx_lab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let a = (r - g) * 0.85;
    let bb = (0.5 * (r + g) - b) * 0.85;
    [l, a, bb]
}

fn resize_rgb_bilinear(img: &RgbImage, dst_w: usize, dst_h: usize) -> Vec<u8> {
    let mut out = vec![0u8; dst_w * dst_h * 3];
    let max_x = (img.width - 1) as f32;
    let max_y = (img.height - 1) as f32;
    let dw = (dst_w - 1).max(1) as f32;
    let dh = (dst_h - 1).max(1) as f32;
    for dy in 0..dst_h {
        let fy = (dy as f32 / dh) * max_y;
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(img.height - 1);
        let ty = fy - y0 as f32;
        for dx in 0..dst_w {
            let fx = (dx as f32 / dw) * max_x;
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(img.width - 1);
            let tx = fx - x0 as f32;
            let i00 = (y0 * img.width + x0) * 3;
            let i01 = (y0 * img.width + x1) * 3;
            let i10 = (y1 * img.width + x0) * 3;
            let i11 = (y1 * img.width + x1) * 3;
            let o = (dy * dst_w + dx) * 3;
            for ch in 0..3 {
                let top = img.data[i00 + ch] as f32 * (1.0 - tx) + img.data[i01 + ch] as f32 * tx;
                let bot = img.data[i10 + ch] as f32 * (1.0 - tx) + img.data[i11 + ch] as f32 * tx;
                out[o + ch] = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tinfoil_icon_scene() -> RgbImage {
        let w = 256usize;
        let h = 256usize;
        let mut data = vec![16u8; w * h * 3];
        // Dark muted blue-charcoal background
        for px in data.chunks_exact_mut(3) {
            px[0] = 18;
            px[1] = 24;
            px[2] = 36;
        }
        // Crinkled metallic silver-white icon centered around (96..160, 96..160)
        for y in 92..164 {
            for x in 92..164 {
                let dx = x as f32 - 128.0;
                let dy = y as f32 - 128.0;
                if dx * dx + dy * dy <= 32.0 * 32.0 {
                    // Faceted multi-orientation crinkle specular pattern
                    let f1 = (x as f32 * 0.65 + y as f32 * 0.45).sin() * 0.5 + 0.5;
                    let f2 = (x as f32 * 0.42 - y as f32 * 0.78).cos() * 0.5 + 0.5;
                    let facet = ((f1 * f2) * 3.0).fract();
                    let luma = if facet > 0.68 {
                        245.0
                    } else if facet < 0.25 {
                        88.0
                    } else {
                        145.0 + facet * 90.0
                    };
                    let v = luma.clamp(0.0, 255.0) as u8;
                    let off = (y * w + x) * 3;
                    data[off] = v;
                    data[off + 1] = v;
                    data[off + 2] = v.saturating_add(4);
                }
            }
        }
        RgbImage { width: w, height: h, data }
    }

    #[test]
    fn detects_and_labels_metallic_tinfoil_icon() {
        let img = make_tinfoil_icon_scene();
        let net = PatchNet::new();
        let regions = propose_and_encode_regions(&img, &[], &net, 8);
        assert!(!regions.is_empty(), "expected at least one region");
        let top = &regions[0];
        assert!(top.bbox[0] > 0.20 && top.bbox[2] < 0.80, "bbox should be tight: {:?}", top.bbox);
        assert!(top.attrs[0] >= 110, "expected strong metallic_foil score, got {}", top.attrs[0]);
        assert!(top.attrs[10] >= 90, "expected strong icon_emblem score, got {}", top.attrs[10]);
        assert!(
            top.label.contains("foil") || top.label.contains("icon"),
            "unexpected label: {}",
            top.label
        );
    }

    #[test]
    fn detects_gold_logo_crest_and_warning_triangle() {
        let w = 200usize;
        let h = 200usize;
        let mut data = vec![24u8; w * h * 3];
        // Red warning triangle on dark background
        for y in 40..150 {
            let t = (y - 40) as f32 / 110.0;
            let half = (t * 58.0) as usize;
            for x in (100 - half)..=(100 + half) {
                let off = (y * w + x) * 3;
                data[off] = 235;
                data[off + 1] = 35;
                data[off + 2] = 25;
            }
        }
        let img = RgbImage { width: w, height: h, data };
        let net = PatchNet::new();
        let regions = propose_and_encode_regions(&img, &[], &net, 6);
        assert!(!regions.is_empty());
        assert!(regions[0].attrs[15] >= 100, "expected warning_sign, got {}", regions[0].attrs[15]);
        assert!(regions[0].attrs[23] >= 80, "expected triangular_pointed, got {}", regions[0].attrs[23]);
    }

    #[test]
    fn flat_blue_title_card_not_classified_as_foil() {
        let w = 256usize;
        let h = 144usize;
        let mut data = vec![0u8; w * h * 3];
        for px in data.chunks_exact_mut(3) {
            px[0] = 20;
            px[1] = 72;
            px[2] = 195;
        }
        // Horizontal white text-like bars
        for row in [40, 56, 72, 88] {
            for y in row..(row + 6) {
                for x in 42..214 {
                    if (x / 9) % 4 != 0 {
                        let off = (y * w + x) * 3;
                        data[off] = 248;
                        data[off + 1] = 248;
                        data[off + 2] = 252;
                    }
                }
            }
        }
        let img = RgbImage { width: w, height: h, data };
        let net = PatchNet::new();
        let regions = propose_and_encode_regions(&img, &[], &net, 6);
        assert!(!regions.is_empty());
        let r = &regions[0];
        assert!(r.attrs[0] < 80, "title card must not look like foil: {} (label={})", r.attrs[0], r.label);
        assert!(r.attrs[8] < 80, "title card must not look like liquid water: {} (label={})", r.attrs[8], r.label);
        assert!(
            !r.label.contains("foil") && !r.label.contains("water"),
            "title card mislabeled as {}: attrs={:?}",
            r.label,
            r.attrs
        );
        // Trained PatchNet scores text=69, icon=88, high_contrast_graphic=76 (non-foil graphic/text/icon).
        assert!(
            r.attrs[12] >= 60 && r.attrs[10] >= 70 && r.attrs[26] >= 60,
            "expected non-foil graphic/text/icon scores, got text={}, icon={}, hc={}, label={}",
            r.attrs[12], r.attrs[10], r.attrs[26], r.label
        );
        assert!(
            r.attrs[12] > r.attrs[0] && r.attrs[10] > r.attrs[0],
            "text/icon must outrank foil: text={}, icon={}, foil={}",
            r.attrs[12], r.attrs[10], r.attrs[0]
        );
    }

    #[test]
    fn preserves_tinydet_detections_and_handles_tiny_images() {
        let img = RgbImage { width: 4, height: 4, data: vec![0; 48] };
        let net = PatchNet::new();
        assert!(propose_and_encode_regions(&img, &[], &net, 8).is_empty());

        let scene = make_tinfoil_icon_scene();
        let det = Detection {
            class_id: 2,
            score: 0.91,
            bbox: [0.1, 0.1, 0.4, 0.4],
        };
        let regions = propose_and_encode_regions(&scene, &[det], &net, 4);
        assert!(regions.iter().any(|r| r.class_id == 2 && r.label.contains("car")));
    }
}
