//! AskMe-PatchNet: compact pure-Rust per-region material, icon, form & shape
//! neural attribute classifier (`AMP1` binary container).
//!
//! Architecture:
//! - Input: `48×48×3` RGB bilinear crop normalized to `[-1, 1]` (`rgb/127.5 - 1.0`)
//! - 11 conv layers: `stem` (3→24, k3, s2), `b1` (dw/pw →32, s2), `b2` (dw/pw →48, s2),
//!   `b3` (dw/pw →48, s1, residual skip from `b2` before ReLU6),
//!   `b4` (dw/pw →64, s2), `b5` (dw/pw →96, s1)
//! - Global pooling: `concat([GAP(96), GMP(96)])` → 192 floats
//! - 2 dense layers: `fc1` (192→96, ReLU6), `head` (96→32, sigmoid)
//!
//! All compute dispatches through [`crate::ml::simd`] with zero `unsafe` in this module.

use std::sync::Arc;

use crate::ml::simd::{conv1x1_nhwc, conv_dw3x3_nhwc, dot_f32};
use crate::ml::tensor::sigmoid;
use crate::ml::vision_net::RgbImage;

/// Network square input side length.
pub const PATCH_INPUT: usize = 48;
/// Number of visual/material/form/shape attributes predicted per region.
pub const PATCH_ATTRS: usize = 32;

/// Canonical names of the 32 attributes emitted by `AskMe-PatchNet`.
pub const PATCH_ATTR_NAMES: [&str; PATCH_ATTRS] = [
    "metallic_foil",
    "shiny_metal",
    "gold_brass",
    "glass_crystal",
    "paper_document",
    "wood_natural",
    "fabric_soft",
    "glossy_plastic",
    "liquid_water",
    "glowing_light",
    "icon_emblem",
    "logo_crest",
    "text_label",
    "chart_diagram",
    "ui_control",
    "warning_sign",
    "kitchen_utensil",
    "food_organic",
    "tech_device",
    "living_subject",
    "crinkled_faceted",
    "circular_round",
    "rectangular_box",
    "triangular_pointed",
    "star_burst",
    "elongated_slim",
    "high_contrast_graphic",
    "photorealistic",
    "dark_moody",
    "bright_vivid",
    "warm_toned",
    "cool_achromatic",
];

/// Returns the canonical attribute label for `idx`, or `"unknown"` if out of range.
pub fn patch_attr_label(idx: usize) -> &'static str {
    PATCH_ATTR_NAMES.get(idx).copied().unwrap_or("unknown")
}

const MODEL_MAGIC: &[u8; 4] = b"AMP1";
const EXPECTED_CONVS: usize = 11;
const EXPECTED_FCS: usize = 2;
const MODEL_BYTES: &[u8] = include_bytes!("../../assets/patchnet.amp");

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "AMP1 integer overflow".to_string())?;
        if end > self.data.len() {
            return Err("truncated AMP1 model".into());
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f32(&mut self) -> Result<f32, String> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn string(&mut self) -> Result<String, String> {
        let len = self.u8()? as usize;
        let b = self.take(len)?;
        String::from_utf8(b.to_vec()).map_err(|_| "AMP1 invalid UTF-8 string".to_string())
    }
}

#[derive(Clone, Debug)]
struct PatchConv {
    out_c: usize,
    in_c: usize,
    k: usize,
    stride: usize,
    group: usize,
    bias: Vec<f32>,
    weights: Vec<f32>, // dense: [kh,kw,ic,oc], depthwise: [kh,kw,oc]
}

#[derive(Clone, Debug)]
struct PatchFc {
    out_d: usize,
    in_d: usize,
    bias: Vec<f32>,
    weights: Vec<f32>, // row-major [out_d, in_d] for contiguous dot_f32
}

#[derive(Clone, Debug)]
struct PatchWeights {
    stem: PatchConv,
    b1_dw: PatchConv,
    b1_pw: PatchConv,
    b2_dw: PatchConv,
    b2_pw: PatchConv,
    b3_dw: PatchConv,
    b3_pw: PatchConv,
    b4_dw: PatchConv,
    b4_pw: PatchConv,
    b5_dw: PatchConv,
    b5_pw: PatchConv,
    fc1: PatchFc,
    head: PatchFc,
    trained: bool,
}

impl PatchConv {
    fn parse(r: &mut ByteReader<'_>, name: &str) -> Result<Self, String> {
        let out_c = r.u32()? as usize;
        let in_c = r.u32()? as usize;
        let k = r.u32()? as usize;
        let stride = r.u32()? as usize;
        let group = r.u32()? as usize;
        if out_c == 0 || in_c == 0 || out_c > 512 || in_c > 512 {
            return Err(format!("AMP1 invalid conv dimensions in {name}"));
        }
        if !(group == 1 || group == in_c) {
            return Err(format!("AMP1 unsupported group={group} in {name}"));
        }
        if group != 1 && out_c != in_c {
            return Err(format!("AMP1 depthwise channel mismatch in {name}"));
        }
        if k != 1 && k != 3 {
            return Err(format!("AMP1 unsupported kernel k={k} in {name}"));
        }
        if stride != 1 && stride != 2 {
            return Err(format!("AMP1 unsupported stride={stride} in {name}"));
        }
        let mut scales = Vec::with_capacity(out_c);
        for _ in 0..out_c {
            let s = r.f32()?;
            if !s.is_finite() || s < 0.0 {
                return Err(format!("AMP1 invalid scale in {name}"));
            }
            scales.push(s);
        }
        let mut bias = Vec::with_capacity(out_c);
        for _ in 0..out_c {
            let b = r.f32()?;
            if !b.is_finite() {
                return Err(format!("AMP1 invalid bias in {name}"));
            }
            bias.push(b);
        }
        let count = out_c * (in_c / group) * k * k;
        let qbytes = r.take(count)?;
        let mut weights = Vec::with_capacity(count);
        for (idx, &qb) in qbytes.iter().enumerate() {
            let oc = idx % out_c;
            weights.push((qb as i8) as f32 * scales[oc]);
        }
        Ok(Self {
            out_c,
            in_c,
            k,
            stride,
            group,
            bias,
            weights,
        })
    }

    fn expect_shape(
        &self,
        name: &str,
        in_c: usize,
        out_c: usize,
        k: usize,
        stride: usize,
        group: usize,
    ) -> Result<(), String> {
        if self.in_c != in_c
            || self.out_c != out_c
            || self.k != k
            || self.stride != stride
            || self.group != group
        {
            return Err(format!(
                "AMP1 shape mismatch for {name}: got ({}->{}, k={}, s={}, g={})",
                self.in_c, self.out_c, self.k, self.stride, self.group
            ));
        }
        Ok(())
    }

    fn has_nonzero(&self) -> bool {
        self.weights.iter().any(|v| v.abs() > 1e-7) || self.bias.iter().any(|v| v.abs() > 1e-7)
    }
}

impl PatchFc {
    fn parse(r: &mut ByteReader<'_>, name: &str) -> Result<Self, String> {
        let out_d = r.u32()? as usize;
        let in_d = r.u32()? as usize;
        if out_d == 0 || in_d == 0 || out_d > 512 || in_d > 512 {
            return Err(format!("AMP1 invalid fc dimensions in {name}"));
        }
        let mut scales = Vec::with_capacity(out_d);
        for _ in 0..out_d {
            let s = r.f32()?;
            if !s.is_finite() || s < 0.0 {
                return Err(format!("AMP1 invalid scale in {name}"));
            }
            scales.push(s);
        }
        let mut bias = Vec::with_capacity(out_d);
        for _ in 0..out_d {
            let b = r.f32()?;
            if !b.is_finite() {
                return Err(format!("AMP1 invalid bias in {name}"));
            }
            bias.push(b);
        }
        let count = out_d * in_d;
        let qbytes = r.take(count)?;
        let mut weights = Vec::with_capacity(count);
        for (idx, &qb) in qbytes.iter().enumerate() {
            let o = idx / in_d;
            weights.push((qb as i8) as f32 * scales[o]);
        }
        Ok(Self {
            out_d,
            in_d,
            bias,
            weights,
        })
    }

    fn expect_shape(&self, name: &str, in_d: usize, out_d: usize) -> Result<(), String> {
        if self.in_d != in_d || self.out_d != out_d {
            return Err(format!(
                "AMP1 shape mismatch for {name}: got ({}->{})",
                self.in_d, self.out_d
            ));
        }
        Ok(())
    }

    fn has_nonzero(&self) -> bool {
        self.weights.iter().any(|v| v.abs() > 1e-7) || self.bias.iter().any(|v| v.abs() > 1e-7)
    }

    fn forward(&self, x: &[f32], relu6: bool, use_sigmoid: bool) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_d];
        for (o, dst) in out.iter_mut().enumerate() {
            let row = &self.weights[o * self.in_d..(o + 1) * self.in_d];
            let mut y = dot_f32(row, x) + self.bias[o];
            if relu6 {
                y = y.clamp(0.0, 6.0);
            } else if use_sigmoid {
                y = sigmoid(y);
            }
            *dst = y;
        }
        out
    }
}

impl PatchWeights {
    fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 24 || &data[0..4] != MODEL_MAGIC {
            return Err("invalid AMP1 magic".into());
        }
        let mut r = ByteReader::new(&data[4..]);
        let version = r.u32()?;
        if version != 1 {
            return Err(format!("unsupported AMP1 version {version}"));
        }
        let input_size = r.u32()? as usize;
        let num_attrs = r.u32()? as usize;
        let num_conv = r.u32()? as usize;
        let num_fc = r.u32()? as usize;
        if input_size != PATCH_INPUT
            || num_attrs != PATCH_ATTRS
            || num_conv != EXPECTED_CONVS
            || num_fc != EXPECTED_FCS
        {
            return Err("AMP1 header shape does not match runtime contract".into());
        }
        for (i, &expected) in PATCH_ATTR_NAMES.iter().enumerate() {
            let name = r.string()?;
            if name != expected {
                return Err(format!("AMP1 attr {i} mismatch: got '{name}', expected '{expected}'"));
            }
        }
        let mut convs: Vec<(String, PatchConv)> = Vec::with_capacity(num_conv);
        for _ in 0..num_conv {
            let name = r.string()?;
            let layer = PatchConv::parse(&mut r, &name)?;
            convs.push((name, layer));
        }
        let mut fcs: Vec<(String, PatchFc)> = Vec::with_capacity(num_fc);
        for _ in 0..num_fc {
            let name = r.string()?;
            let layer = PatchFc::parse(&mut r, &name)?;
            fcs.push((name, layer));
        }
        if r.pos != r.data.len() {
            return Err(format!("AMP1 trailing bytes: {}", r.data.len() - r.pos));
        }

        let take_conv = |list: &mut Vec<(String, PatchConv)>, target: &str| -> Result<PatchConv, String> {
            let idx = list
                .iter()
                .position(|(n, _)| n == target)
                .ok_or_else(|| format!("AMP1 missing conv '{target}'"))?;
            Ok(list.swap_remove(idx).1)
        };
        let take_fc = |list: &mut Vec<(String, PatchFc)>, target: &str| -> Result<PatchFc, String> {
            let idx = list
                .iter()
                .position(|(n, _)| n == target)
                .ok_or_else(|| format!("AMP1 missing fc '{target}'"))?;
            Ok(list.swap_remove(idx).1)
        };

        let stem = take_conv(&mut convs, "stem")?;
        let b1_dw = take_conv(&mut convs, "b1.dw")?;
        let b1_pw = take_conv(&mut convs, "b1.pw")?;
        let b2_dw = take_conv(&mut convs, "b2.dw")?;
        let b2_pw = take_conv(&mut convs, "b2.pw")?;
        let b3_dw = take_conv(&mut convs, "b3.dw")?;
        let b3_pw = take_conv(&mut convs, "b3.pw")?;
        let b4_dw = take_conv(&mut convs, "b4.dw")?;
        let b4_pw = take_conv(&mut convs, "b4.pw")?;
        let b5_dw = take_conv(&mut convs, "b5.dw")?;
        let b5_pw = take_conv(&mut convs, "b5.pw")?;
        let fc1 = take_fc(&mut fcs, "fc1")?;
        let head = take_fc(&mut fcs, "head")?;

        stem.expect_shape("stem", 3, 24, 3, 2, 1)?;
        b1_dw.expect_shape("b1.dw", 24, 24, 3, 2, 24)?;
        b1_pw.expect_shape("b1.pw", 24, 32, 1, 1, 1)?;
        b2_dw.expect_shape("b2.dw", 32, 32, 3, 2, 32)?;
        b2_pw.expect_shape("b2.pw", 32, 48, 1, 1, 1)?;
        b3_dw.expect_shape("b3.dw", 48, 48, 3, 1, 48)?;
        b3_pw.expect_shape("b3.pw", 48, 48, 1, 1, 1)?;
        b4_dw.expect_shape("b4.dw", 48, 48, 3, 2, 48)?;
        b4_pw.expect_shape("b4.pw", 48, 64, 1, 1, 1)?;
        b5_dw.expect_shape("b5.dw", 64, 64, 3, 1, 64)?;
        b5_pw.expect_shape("b5.pw", 64, 96, 1, 1, 1)?;
        fc1.expect_shape("fc1", 192, 96)?;
        head.expect_shape("head", 96, PATCH_ATTRS)?;

        let trained = stem.has_nonzero()
            || b1_dw.has_nonzero()
            || b1_pw.has_nonzero()
            || b2_dw.has_nonzero()
            || b2_pw.has_nonzero()
            || b3_dw.has_nonzero()
            || b3_pw.has_nonzero()
            || b4_dw.has_nonzero()
            || b4_pw.has_nonzero()
            || b5_dw.has_nonzero()
            || b5_pw.has_nonzero()
            || fc1.has_nonzero()
            || head.has_nonzero();

        Ok(Self {
            stem,
            b1_dw,
            b1_pw,
            b2_dw,
            b2_pw,
            b3_dw,
            b3_pw,
            b4_dw,
            b4_pw,
            b5_dw,
            b5_pw,
            fc1,
            head,
            trained,
        })
    }
}

struct Fm {
    h: usize,
    w: usize,
    c: usize,
    data: Vec<f32>,
}

fn run_conv(input: &Fm, layer: &PatchConv, residual: Option<&Fm>, relu6: bool) -> Fm {
    let ic = layer.in_c;
    let oc = layer.out_c;
    let k = layer.k;
    let s = layer.stride;
    let pad = k / 2;
    let oh = (input.h + 2 * pad - k) / s + 1;
    let ow = (input.w + 2 * pad - k) / s + 1;
    let mut out = vec![0.0f32; oh * ow * oc];

    if layer.group == 1 && k == 1 && s == 1 {
        conv1x1_nhwc(
            &input.data,
            &layer.weights,
            &layer.bias,
            residual.map(|r| r.data.as_slice()),
            &mut out,
            input.h * input.w,
            ic,
            oc,
            relu6,
        );
        return Fm { h: oh, w: ow, c: oc, data: out };
    }
    if layer.group == oc && k == 3 {
        let has_res = residual.is_some();
        conv_dw3x3_nhwc(
            &input.data,
            &layer.weights,
            &layer.bias,
            &mut out,
            input.h,
            input.w,
            oc,
            s,
            relu6 && !has_res,
        );
        if let Some(res) = residual {
            for (o, &r) in out.iter_mut().zip(res.data.iter()) {
                *o += r;
            }
            if relu6 {
                for o in out.iter_mut() {
                    *o = o.clamp(0.0, 6.0);
                }
            }
        }
        return Fm { h: oh, w: ow, c: oc, data: out };
    }

    // General dense 3x3 convolution (used for stem: 3 -> 24, stride 2).
    let in_data = &input.data;
    let w = &layer.weights;
    let b = &layer.bias;
    for oy in 0..oh {
        for ox in 0..ow {
            let out_off = (oy * ow + ox) * oc;
            out[out_off..out_off + oc].copy_from_slice(b);
            for ky in 0..k {
                let iy = (oy * s + ky) as isize - pad as isize;
                if iy < 0 || iy >= input.h as isize {
                    continue;
                }
                let iy = iy as usize;
                for kx in 0..k {
                    let ix = (ox * s + kx) as isize - pad as isize;
                    if ix < 0 || ix >= input.w as isize {
                        continue;
                    }
                    let ix = ix as usize;
                    let in_off = (iy * input.w + ix) * ic;
                    let w_tap = (ky * k + kx) * ic * oc;
                    for c in 0..ic {
                        let a = in_data[in_off + c];
                        if a == 0.0 {
                            continue;
                        }
                        let wp = &w[w_tap + c * oc..w_tap + (c + 1) * oc];
                        for o in 0..oc {
                            out[out_off + o] += a * wp[o];
                        }
                    }
                }
            }
        }
    }
    if let Some(res) = residual {
        for (o, &r) in out.iter_mut().zip(res.data.iter()) {
            *o += r;
        }
    }
    if relu6 {
        for o in out.iter_mut() {
            *o = o.clamp(0.0, 6.0);
        }
    }
    Fm { h: oh, w: ow, c: oc, data: out }
}

/// Bilinearly samples a normalized `bbox` (expanded by 6% context margin) from `img`
/// into a `PATCH_INPUT × PATCH_INPUT × 3` NHWC tensor normalized to `[-1, 1]`.
pub(crate) fn bilinear_crop_nhwc(img: &RgbImage, bbox: [f32; 4], margin: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; PATCH_INPUT * PATCH_INPUT * 3];
    if img.width == 0 || img.height == 0 || img.data.len() < img.width * img.height * 3 {
        return out;
    }
    let bx0 = bbox[0].clamp(0.0, 1.0);
    let by0 = bbox[1].clamp(0.0, 1.0);
    let bx1 = bbox[2].clamp(0.0, 1.0).max(bx0 + 1e-4);
    let by1 = bbox[3].clamp(0.0, 1.0).max(by0 + 1e-4);
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    let x0 = (bx0 - bw * margin).clamp(0.0, 1.0);
    let y0 = (by0 - bh * margin).clamp(0.0, 1.0);
    let x1 = (bx1 + bw * margin).clamp(0.0, 1.0).max(x0 + 1e-4);
    let y1 = (by1 + bh * margin).clamp(0.0, 1.0).max(y0 + 1e-4);

    let max_x = (img.width - 1) as f32;
    let max_y = (img.height - 1) as f32;
    let denom = (PATCH_INPUT - 1) as f32;

    for dy in 0..PATCH_INPUT {
        let fy = (y0 + (dy as f32 / denom) * (y1 - y0)) * max_y;
        let sy0 = fy.floor() as usize;
        let sy1 = (sy0 + 1).min(img.height - 1);
        let ty = fy - sy0 as f32;
        for dx in 0..PATCH_INPUT {
            let fx = (x0 + (dx as f32 / denom) * (x1 - x0)) * max_x;
            let sx0 = fx.floor() as usize;
            let sx1 = (sx0 + 1).min(img.width - 1);
            let tx = fx - sx0 as f32;

            let i00 = (sy0 * img.width + sx0) * 3;
            let i01 = (sy0 * img.width + sx1) * 3;
            let i10 = (sy1 * img.width + sx0) * 3;
            let i11 = (sy1 * img.width + sx1) * 3;
            let dst = (dy * PATCH_INPUT + dx) * 3;
            for ch in 0..3 {
                let top = img.data[i00 + ch] as f32 * (1.0 - tx) + img.data[i01 + ch] as f32 * tx;
                let bot = img.data[i10 + ch] as f32 * (1.0 - tx) + img.data[i11 + ch] as f32 * tx;
                let v = top * (1.0 - ty) + bot * ty;
                out[dst + ch] = v / 127.5 - 1.0;
            }
        }
    }
    out
}

/// Thread-safe embedded `AskMe-PatchNet` attribute classifier.
#[derive(Clone, Debug)]
pub struct PatchNet {
    weights: Arc<PatchWeights>,
}

impl PatchNet {
    /// Loads the embedded `assets/patchnet.amp` model container.
    pub fn new() -> Self {
        let weights = PatchWeights::from_bytes(MODEL_BYTES)
            .expect("embedded assets/patchnet.amp must be valid AMP1");
        Self {
            weights: Arc::new(weights),
        }
    }

    /// Parses and validates a `PatchNet` from raw `AMP1` container bytes.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        Ok(Self {
            weights: Arc::new(PatchWeights::from_bytes(data)?),
        })
    }

    /// Returns `true` when loaded weights contain non-zero learned parameters
    /// (allowing downstream region fusion to adapt gracefully on an untrained stub).
    pub fn is_trained(&self) -> bool {
        self.weights.trained
    }

    /// Runs a forward pass on a normalized `48×48×3` NHWC float patch (`[-1, 1]`).
    pub fn forward_nhwc(&self, input_nhwc: &[f32]) -> [f32; PATCH_ATTRS] {
        assert!(input_nhwc.len() >= PATCH_INPUT * PATCH_INPUT * 3);
        let w = &self.weights;
        let x = Fm {
            h: PATCH_INPUT,
            w: PATCH_INPUT,
            c: 3,
            data: input_nhwc[..PATCH_INPUT * PATCH_INPUT * 3].to_vec(),
        };
        let s = run_conv(&x, &w.stem, None, true); // 24×24×24
        let d1 = run_conv(&s, &w.b1_dw, None, true); // 12×12×24
        let b1 = run_conv(&d1, &w.b1_pw, None, true); // 12×12×32
        let d2 = run_conv(&b1, &w.b2_dw, None, true); // 6×6×32
        let b2 = run_conv(&d2, &w.b2_pw, None, true); // 6×6×48
        let d3 = run_conv(&b2, &w.b3_dw, None, true); // 6×6×48
        let b3 = run_conv(&d3, &w.b3_pw, Some(&b2), true); // 6×6×48 residual skip
        let d4 = run_conv(&b3, &w.b4_dw, None, true); // 3×3×48
        let b4 = run_conv(&d4, &w.b4_pw, None, true); // 3×3×64
        let d5 = run_conv(&b4, &w.b5_dw, None, true); // 3×3×64
        let b5 = run_conv(&d5, &w.b5_pw, None, true); // 3×3×96

        // Global pooling: concat [GAP(96), GMP(96)] -> 192
        let spatial = b5.h * b5.w;
        let c = b5.c;
        let mut pooled = vec![0.0f32; c * 2];
        let inv_sp = 1.0 / (spatial.max(1) as f32);
        for ch in 0..c {
            let mut sum = 0.0f32;
            let mut mx = f32::NEG_INFINITY;
            for p in 0..spatial {
                let v = b5.data[p * c + ch];
                sum += v;
                if v > mx {
                    mx = v;
                }
            }
            pooled[ch] = sum * inv_sp;
            pooled[c + ch] = if mx.is_finite() { mx } else { 0.0 };
        }

        let h = w.fc1.forward(&pooled, true, false);
        let probs = w.head.forward(&h, false, true);
        let mut out = [0.0f32; PATCH_ATTRS];
        out.copy_from_slice(&probs[..PATCH_ATTRS]);
        out
    }

    /// Crops `bbox` (normalized `[x0,y0,x1,y1]`) with a 6% context margin to `48×48`
    /// and returns 32 attribute probabilities in `[0, 1]`.
    pub fn predict_crop(&self, img: &RgbImage, bbox: [f32; 4]) -> [f32; PATCH_ATTRS] {
        let patch = bilinear_crop_nhwc(img, bbox, 0.06);
        self.forward_nhwc(&patch)
    }
}

impl Default for PatchNet {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.push(s.len() as u8);
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_synthetic_amp(scale: f32, bias_head: f32, qval: i8) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"AMP1");
        for v in [1u32, PATCH_INPUT as u32, PATCH_ATTRS as u32, 11u32, 2u32] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for name in PATCH_ATTR_NAMES {
            push_str(&mut buf, name);
        }
        let convs: &[(&str, u32, u32, u32, u32, u32)] = &[
            ("stem", 24, 3, 3, 2, 1),
            ("b1.dw", 24, 24, 3, 2, 24),
            ("b1.pw", 32, 24, 1, 1, 1),
            ("b2.dw", 32, 32, 3, 2, 32),
            ("b2.pw", 48, 32, 1, 1, 1),
            ("b3.dw", 48, 48, 3, 1, 48),
            ("b3.pw", 48, 48, 1, 1, 1),
            ("b4.dw", 48, 48, 3, 2, 48),
            ("b4.pw", 64, 48, 1, 1, 1),
            ("b5.dw", 64, 64, 3, 1, 64),
            ("b5.pw", 96, 64, 1, 1, 1),
        ];
        for &(name, oc, ic, k, st, grp) in convs {
            push_str(&mut buf, name);
            for v in [oc, ic, k, st, grp] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for _ in 0..oc {
                buf.extend_from_slice(&scale.to_le_bytes());
            }
            for _ in 0..oc {
                buf.extend_from_slice(&0.0f32.to_le_bytes());
            }
            let cnt = (oc * (ic / grp) * k * k) as usize;
            buf.extend(std::iter::repeat_n(qval as u8, cnt));
        }
        for &(name, out_d, in_d, bval) in &[("fc1", 96u32, 192u32, 0.0f32), ("head", 32u32, 96u32, bias_head)] {
            push_str(&mut buf, name);
            buf.extend_from_slice(&out_d.to_le_bytes());
            buf.extend_from_slice(&in_d.to_le_bytes());
            for _ in 0..out_d {
                buf.extend_from_slice(&scale.to_le_bytes());
            }
            for _ in 0..out_d {
                buf.extend_from_slice(&bval.to_le_bytes());
            }
            buf.extend(std::iter::repeat_n(qval as u8, (out_d * in_d) as usize));
        }
        buf
    }

    #[test]
    fn loads_embedded_patchnet_and_reports_untrained_seed() {
        let net = PatchNet::new();
        assert!(net.is_trained(), "embedded assets/patchnet.amp should carry trained weights");
        assert_eq!(patch_attr_label(0), "metallic_foil");
        assert_eq!(patch_attr_label(31), "cool_achromatic");
        assert_eq!(patch_attr_label(32), "unknown");
        let img = RgbImage { width: 64, height: 64, data: vec![128; 64 * 64 * 3] };
        let probs = net.predict_crop(&img, [0.2, 0.2, 0.8, 0.8]);
        assert!(probs.iter().all(|&p| p.is_finite() && (0.0..=1.0).contains(&p)));
        assert!(probs.iter().any(|&p| (p - 0.5).abs() > 1e-3), "trained model must move away from flat 0.5");
    }

    #[test]
    fn rejects_invalid_scales_and_corrupt_header() {
        assert!(PatchNet::from_bytes(b"NOPE").is_err());
        let neg = build_synthetic_amp(-0.01, 0.0, 0);
        assert!(PatchNet::from_bytes(&neg).is_err());
        let nan = build_synthetic_amp(f32::NAN, 0.0, 0);
        assert!(PatchNet::from_bytes(&nan).is_err());
    }

    #[test]
    fn runs_trained_synthetic_amp_with_expected_bias_output() {
        let bytes = build_synthetic_amp(0.01, 2.0, 0);
        let net = PatchNet::from_bytes(&bytes).expect("valid synthetic AMP1");
        assert!(net.is_trained());
        let img = RgbImage { width: 32, height: 32, data: vec![200; 32 * 32 * 3] };
        let probs = net.predict_crop(&img, [0.1, 0.1, 0.9, 0.9]);
        assert!(probs.iter().all(|&p| p > 0.85 && p < 0.91));
    }
}
