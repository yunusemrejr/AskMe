//! AskMe-TinyDet: zero-dependency pure-Rust object detection runtime.
//!
//! Architecture (trained from random initialization by `tools/detector/`):
//! depthwise-separable backbone (strides 2→32) + 3-level nearest-neighbor FPN +
//! FCOS-style dense anchor-free heads at strides 8/16/32 predicting per-cell
//! class logits, ltrb box distances (stride units) and centerness. Weights
//! live in a compact `AMW1` container with per-output-channel symmetric int8
//! quantization; this module dequantizes them once at startup and runs float
//! activations in NHWC for cache-friendly core loops.
//!
//! No pretrained checkpoints, external ML crates, or runtime downloads are used.

use std::sync::Arc;

use crate::ml::vision_net::RgbImage;

/// Network input side length (letterboxed square).
pub const DETECT_INPUT: usize = 160;
/// Number of classes emitted by the embedded detector.
pub const DETECT_CLASSES: usize = 20;
/// Strides of the three anchor-free prediction scales.
pub const DETECT_STRIDES: [usize; 3] = [8, 16, 32];
/// Grid sizes for a 160×160 input at each stride.
pub const DETECT_GRIDS: [usize; 3] = [20, 10, 5];

/// Class labels indexed by `class_id`.
pub const DETECT_CLASS_NAMES: [&str; DETECT_CLASSES] = [
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "bird", "cat", "dog", "horse",
    "sheep", "cow", "bottle", "chair", "potted plant", "tv", "laptop", "cell phone", "book",
    "clock",
];

const MODEL_MAGIC: &[u8; 4] = b"AMW1";
const MODEL_BYTES: &[u8] = include_bytes!("../../assets/detector.amw");

/// Returns the display label for a class id, or `"object"` if out of range.
pub fn class_name(class_id: u8) -> &'static str {
    DETECT_CLASS_NAMES
        .get(class_id as usize)
        .copied()
        .unwrap_or("object")
}

/// One detected object in normalized original-image coordinates `[x0, y0, x1, y1]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    pub class_id: u8,
    pub score: f32,
    pub bbox: [f32; 4],
}

impl Detection {
    pub fn label(&self) -> &'static str {
        class_name(self.class_id)
    }
}

/// Geometry of the letterbox transform applied to an image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Letterbox {
    pub src_w: usize,
    pub src_h: usize,
    pub new_w: usize,
    pub new_h: usize,
    pub pad_x: usize,
    pub pad_y: usize,
}

impl Letterbox {
    /// Maps a normalized letterboxed box `[x0,y0,x1,y1]` back to normalized source coordinates.
    pub fn to_source_box(&self, b: [f32; 4]) -> [f32; 4] {
        let s = DETECT_INPUT as f32;
        let nw = self.new_w.max(1) as f32;
        let nh = self.new_h.max(1) as f32;
        let px = self.pad_x as f32;
        let py = self.pad_y as f32;
        [
            ((b[0] * s - px) / nw).clamp(0.0, 1.0),
            ((b[1] * s - py) / nh).clamp(0.0, 1.0),
            ((b[2] * s - px) / nw).clamp(0.0, 1.0),
            ((b[3] * s - py) / nh).clamp(0.0, 1.0),
        ]
    }
}

/// A folded convolution layer with int8-quantized weights dequantized to f32 at load.
#[derive(Clone, Debug)]
struct ConvLayer {
    out_c: usize,
    in_c: usize,
    k: usize,
    stride: usize,
    group: usize,
    bias: Vec<f32>,
    weights: Vec<f32>, // dense: [kh,kw,in_c,out_c], depthwise: [kh,kw,out_c]
}

#[derive(Clone, Debug)]
struct Head {
    dw: ConvLayer,
    pw: ConvLayer,
    cls: ConvLayer,
    bbox: ConvLayer,
    ctr: ConvLayer,
}

#[derive(Clone, Debug)]
struct ModelWeights {
    stem: ConvLayer,
    s1_dw: ConvLayer,
    s1_pw: ConvLayer,
    s2_dw: ConvLayer,
    s2_pw: ConvLayer,
    s3_dw: ConvLayer,
    s3_pw: ConvLayer,
    s3b_dw: ConvLayer,
    s3b_pw: ConvLayer,
    s4_dw: ConvLayer,
    s4_pw: ConvLayer,
    s5_dw: ConvLayer,
    s5_pw: ConvLayer,
    s6_dw: ConvLayer,
    s6_pw: ConvLayer,
    s7_dw: ConvLayer,
    s7_pw: ConvLayer,
    lat5: ConvLayer,
    lat4: ConvLayer,
    lat3: ConvLayer,
    smooth4_dw: ConvLayer,
    smooth4_pw: ConvLayer,
    smooth3_dw: ConvLayer,
    smooth3_pw: ConvLayer,
    heads: [Head; 3],
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err("truncated AMW1 model".into());
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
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
        Ok(String::from_utf8_lossy(b).to_string())
    }
}

impl ConvLayer {
    fn parse(r: &mut ByteReader<'_>, name: &str) -> Result<Self, String> {
        let out_c = r.u32()? as usize;
        let in_c = r.u32()? as usize;
        let k = r.u32()? as usize;
        let stride = r.u32()? as usize;
        let group = r.u32()? as usize;
        if out_c == 0 || in_c == 0 || out_c > 512 || in_c > 512 {
            return Err(format!("AMW1 invalid layer dimensions for {name}"));
        }
        if !(group == 1 || group == in_c) {
            return Err(format!("AMW1 unsupported group={group} in {name}"));
        }
        if group != 1 && out_c != in_c {
            return Err(format!("AMW1 depthwise channels mismatch in {name}"));
        }
        if k != 1 && k != 3 {
            return Err(format!("AMW1 unsupported kernel k={k} in {name}"));
        }
        if stride != 1 && stride != 2 {
            return Err(format!("AMW1 unsupported stride={stride} in {name}"));
        }
        let mut scales = Vec::with_capacity(out_c);
        for _ in 0..out_c {
            let s = r.f32()?;
            if !s.is_finite() || s < 0.0 {
                return Err(format!("AMW1 invalid non-finite or negative scale in {name}"));
            }
            scales.push(s);
        }
        let mut bias = Vec::with_capacity(out_c);
        for _ in 0..out_c {
            let b = r.f32()?;
            if !b.is_finite() {
                return Err(format!("AMW1 invalid non-finite bias in {name}"));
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
}

impl ModelWeights {
    fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 4 || &data[0..4] != MODEL_MAGIC {
            return Err("invalid AMW1 magic".into());
        }
        let mut r = ByteReader::new(&data[4..]);
        let version = r.u32()?;
        if version != 1 {
            return Err(format!("unsupported AMW1 version {version}"));
        }
        let input_size = r.u32()? as usize;
        let num_classes = r.u32()? as usize;
        let num_scales = r.u32()? as usize;
        if input_size != DETECT_INPUT
            || num_classes != DETECT_CLASSES
            || num_scales != DETECT_STRIDES.len()
        {
            return Err("AMW1 model shape does not match runtime contract".into());
        }
        for (i, &expected) in DETECT_STRIDES.iter().enumerate() {
            let got = r.u32()? as usize;
            if got != expected || DETECT_GRIDS[i] != DETECT_INPUT / expected {
                return Err("AMW1 stride table mismatch".into());
            }
        }
        for &expected in &DETECT_GRIDS {
            if r.u32()? as usize != expected {
                return Err("AMW1 grid table mismatch".into());
            }
        }
        let num_tensors = r.u32()? as usize;
        if num_tensors > 128 {
            return Err("AMW1 implausible tensor count".into());
        }
        for (i, &expected) in DETECT_CLASS_NAMES.iter().enumerate().take(num_classes) {
            let name = r.string()?;
            if name != expected {
                return Err(format!("AMW1 class {i} mismatch: {name}"));
            }
        }
        let mut parsed: Vec<(String, ConvLayer)> = Vec::with_capacity(num_tensors);
        for _ in 0..num_tensors {
            let name = r.string()?;
            let layer = ConvLayer::parse(&mut r, &name)?;
            parsed.push((name, layer));
        }
        if r.pos != r.data.len() {
            return Err("AMW1 trailing bytes".into());
        }
        fn take(parsed: &mut Vec<(String, ConvLayer)>, name: &str) -> Result<ConvLayer, String> {
            let pos = parsed
                .iter()
                .position(|(n, _)| n == name)
                .ok_or_else(|| format!("AMW1 missing tensor {name}"))?;
            Ok(parsed.remove(pos).1)
        }
        let mut get = |name: &str| take(&mut parsed, name);
        let stem = get("stem")?;
        let s1_dw = get("s1.dw")?;
        let s1_pw = get("s1.pw")?;
        let s2_dw = get("s2.dw")?;
        let s2_pw = get("s2.pw")?;
        let s3_dw = get("s3.dw")?;
        let s3_pw = get("s3.pw")?;
        let s3b_dw = get("s3b.dw")?;
        let s3b_pw = get("s3b.pw")?;
        let s4_dw = get("s4.dw")?;
        let s4_pw = get("s4.pw")?;
        let s5_dw = get("s5.dw")?;
        let s5_pw = get("s5.pw")?;
        let s6_dw = get("s6.dw")?;
        let s6_pw = get("s6.pw")?;
        let s7_dw = get("s7.dw")?;
        let s7_pw = get("s7.pw")?;
        let lat5 = get("lat5")?;
        let lat4 = get("lat4")?;
        let lat3 = get("lat3")?;
        let smooth4_dw = get("smooth4.dw")?;
        let smooth4_pw = get("smooth4.pw")?;
        let smooth3_dw = get("smooth3.dw")?;
        let smooth3_pw = get("smooth3.pw")?;
        let mut heads: Vec<Head> = Vec::with_capacity(3);
        for name in ["head3", "head4", "head5"] {
            heads.push(Head {
                dw: get(&format!("{name}.dw"))?,
                pw: get(&format!("{name}.pw"))?,
                cls: get(&format!("{name}.cls"))?,
                bbox: get(&format!("{name}.box"))?,
                ctr: get(&format!("{name}.ctr"))?,
            });
        }
        if !parsed.is_empty() {
            return Err(format!("AMW1 unknown tensor {}", parsed[0].0));
        }
        let heads = [heads.remove(0), heads.remove(0), heads.remove(0)];
        Ok(Self {
            stem,
            s1_dw,
            s1_pw,
            s2_dw,
            s2_pw,
            s3_dw,
            s3_pw,
            s3b_dw,
            s3b_pw,
            s4_dw,
            s4_pw,
            s5_dw,
            s5_pw,
            s6_dw,
            s6_pw,
            s7_dw,
            s7_pw,
            lat5,
            lat4,
            lat3,
            smooth4_dw,
            smooth4_pw,
            smooth3_dw,
            smooth3_pw,
            heads,
        })
    }
}

#[derive(Clone, Debug)]
struct Fm {
    h: usize,
    w: usize,
    c: usize,
    data: Vec<f32>,
}

impl Fm {
    fn new(h: usize, w: usize, c: usize, data: Vec<f32>) -> Self {
        Self { h, w, c, data }
    }
}

fn conv_forward(input: &Fm, layer: &ConvLayer, residual: Option<&Fm>, relu6: bool) -> Fm {
    let ic = layer.in_c;
    let oc = layer.out_c;
    let k = layer.k;
    let s = layer.stride;
    let pad = k / 2;
    let ih = input.h;
    let iw = input.w;
    let oh = (ih + 2 * pad - k) / s + 1;
    let ow = (iw + 2 * pad - k) / s + 1;
    let mut out = vec![0.0f32; oh * ow * oc];
    let in_data = &input.data;
    let w = &layer.weights;
    let b = &layer.bias;

    // Fast SIMD dispatch for pointwise 1x1 (stride 1) and depthwise 3x3 convolutions.
    if layer.group == 1 && k == 1 && s == 1 {
        let res_slice = residual.map(|r| r.data.as_slice());
        crate::ml::simd::conv1x1_nhwc(in_data, w, b, res_slice, &mut out, ih * iw, ic, oc, relu6);
        return Fm::new(oh, ow, oc, out);
    }
    if layer.group == oc && k == 3 {
        let has_res = residual.is_some();
        crate::ml::simd::conv_dw3x3_nhwc(
            in_data,
            w,
            b,
            &mut out,
            ih,
            iw,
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
        return Fm::new(oh, ow, oc, out);
    }

    if layer.group == 1 {
        for oy in 0..oh {
            for ox in 0..ow {
                let out_off = (oy * ow + ox) * oc;
                out[out_off..out_off + oc].copy_from_slice(b);
                for ky in 0..k {
                    let iy = (oy * s + ky) as isize - pad as isize;
                    if iy < 0 || iy >= ih as isize {
                        continue;
                    }
                    let iy = iy as usize;
                    for kx in 0..k {
                        let ix = (ox * s + kx) as isize - pad as isize;
                        if ix < 0 || ix >= iw as isize {
                            continue;
                        }
                        let ix = ix as usize;
                        let in_off = (iy * iw + ix) * ic;
                        let w_tap = ((ky * k + kx) * ic) * oc;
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
    } else {
        let c_count = ic;
        for oy in 0..oh {
            for ox in 0..ow {
                let out_off = (oy * ow + ox) * oc;
                out[out_off..out_off + oc].copy_from_slice(b);
                for ky in 0..k {
                    let iy = (oy * s + ky) as isize - pad as isize;
                    if iy < 0 || iy >= ih as isize {
                        continue;
                    }
                    let iy = iy as usize;
                    for kx in 0..k {
                        let ix = (ox * s + kx) as isize - pad as isize;
                        if ix < 0 || ix >= iw as isize {
                            continue;
                        }
                        let ix = ix as usize;
                        let in_off = (iy * iw + ix) * c_count;
                        let w_tap = (ky * k + kx) * c_count;
                        for c in 0..c_count {
                            out[out_off + c] += in_data[in_off + c] * w[w_tap + c];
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
    Fm::new(oh, ow, oc, out)
}

fn upsample_add(up: &Fm, lat: &Fm, smooth_dw: &ConvLayer, smooth_pw: &ConvLayer) -> Fm {
    debug_assert_eq!(lat.h, up.h * 2);
    debug_assert_eq!(lat.w, up.w * 2);
    debug_assert_eq!(lat.c, up.c);
    let c = lat.c;
    let h = lat.h;
    let w = lat.w;
    let mut merged = vec![0.0f32; h * w * c];
    for y in 0..h {
        let uy = y / 2;
        for x in 0..w {
            let ux = x / 2;
            let dst = (y * w + x) * c;
            let src_up = (uy * up.w + ux) * c;
            for ch in 0..c {
                merged[dst + ch] = up.data[src_up + ch] + lat.data[dst + ch];
            }
        }
    }
    let fused = Fm::new(h, w, c, merged);
    let dw = conv_forward(&fused, smooth_dw, None, true);
    conv_forward(&dw, smooth_pw, None, true)
}

fn run_head(input: &Fm, head: &Head) -> (Fm, Fm, Fm) {
    let a = conv_forward(input, &head.dw, None, true);
    let b = conv_forward(&a, &head.pw, None, true);
    let cls = conv_forward(&b, &head.cls, None, false);
    let bbox = conv_forward(&b, &head.bbox, None, false);
    let ctr = conv_forward(&b, &head.ctr, None, false);
    (cls, bbox, ctr)
}

/// Preprocesses an RGB image to the detector's letterboxed, normalized NHWC tensor.
pub fn preprocess_image(img: &RgbImage) -> (Vec<f32>, Letterbox) {
    let w = img.width.max(1);
    let h = img.height.max(1);
    let scale = (DETECT_INPUT as f32 / w as f32).min(DETECT_INPUT as f32 / h as f32);
    let new_w = ((w as f32 * scale).round() as usize).clamp(1, DETECT_INPUT);
    let new_h = ((h as f32 * scale).round() as usize).clamp(1, DETECT_INPUT);
    let pad_x = (DETECT_INPUT - new_w) / 2;
    let pad_y = (DETECT_INPUT - new_h) / 2;
    let pad_norm = 114.0f32 / 127.5 - 1.0;
    let mut data = vec![pad_norm; DETECT_INPUT * DETECT_INPUT * 3];
    let sx = w as f32 / new_w as f32;
    let sy = h as f32 / new_h as f32;
    let src = &img.data;
    for dy in 0..new_h {
        let fy = ((dy as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let wy = fy - y0 as f32;
        for dx in 0..new_w {
            let fx = ((dx as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let wx = fx - x0 as f32;
            let p00 = (y0 * w + x0) * 3;
            let p01 = (y0 * w + x1) * 3;
            let p10 = (y1 * w + x0) * 3;
            let p11 = (y1 * w + x1) * 3;
            let dst = ((pad_y + dy) * DETECT_INPUT + (pad_x + dx)) * 3;
            for ch in 0..3 {
                let top = src[p00 + ch] as f32 * (1.0 - wx) + src[p01 + ch] as f32 * wx;
                let bot = src[p10 + ch] as f32 * (1.0 - wx) + src[p11 + ch] as f32 * wx;
                let val = top * (1.0 - wy) + bot * wy;
                let q = val.round().clamp(0.0, 255.0) as u8;
                data[dst + ch] = q as f32 / 127.5 - 1.0;
            }
        }
    }
    (
        data,
        Letterbox {
            src_w: w,
            src_h: h,
            new_w,
            new_h,
            pad_x,
            pad_y,
        },
    )
}

/// Sigmoid squash with clamping for stable confidence values.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// AskMe's embedded object detector. Cheap to clone via an internal `Arc`.
#[derive(Clone)]
pub struct Detector {
    weights: Arc<ModelWeights>,
}

impl core::fmt::Debug for Detector {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Detector(AskMe-TinyDet-160)")
    }
}

impl Detector {
    /// Loads and validates the embedded int8 weights once.
    pub fn new() -> Self {
        let weights = ModelWeights::from_bytes(MODEL_BYTES)
            .expect("embedded assets/detector.amw must be a valid AMW1 model");
        Self {
            weights: Arc::new(weights),
        }
    }

    /// Returns the embedded model payload size in bytes.
    pub fn weights_bytes() -> usize {
        MODEL_BYTES.len()
    }

    /// Runs raw logits for a normalized NHWC tensor of `160×160×3` floats.
    /// Returns one `(cls, box, ctr)` triple per stride scale.
    pub fn forward_raw(&self, input_nhwc: &[f32]) -> Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        assert_eq!(input_nhwc.len(), DETECT_INPUT * DETECT_INPUT * 3);
        let mut x = Fm::new(DETECT_INPUT, DETECT_INPUT, 3, input_nhwc.to_vec());
        let w = &self.weights;
        x = conv_forward(&x, &w.stem, None, true); // 80x80x24
        let dw = conv_forward(&x, &w.s1_dw, None, true);
        x = conv_forward(&dw, &w.s1_pw, None, true); // 40x40x32
        let dw = conv_forward(&x, &w.s2_dw, None, true);
        x = conv_forward(&dw, &w.s2_pw, None, true); // 20x20x48
        let dw = conv_forward(&x, &w.s3_dw, None, true);
        let p3 = conv_forward(&dw, &w.s3_pw, Some(&x), true); // 20x20x64
        let dw = conv_forward(&p3, &w.s3b_dw, None, true);
        let p3 = conv_forward(&dw, &w.s3b_pw, Some(&p3), true); // 20x20x64
        let dw = conv_forward(&p3, &w.s4_dw, None, true);
        x = conv_forward(&dw, &w.s4_pw, None, true); // 10x10x96
        let dw = conv_forward(&x, &w.s5_dw, None, true);
        let p4 = conv_forward(&dw, &w.s5_pw, Some(&x), true); // 10x10x96
        let dw = conv_forward(&p4, &w.s6_dw, None, true);
        x = conv_forward(&dw, &w.s6_pw, None, true); // 5x5x128
        let dw = conv_forward(&x, &w.s7_dw, None, true);
        let p5 = conv_forward(&dw, &w.s7_pw, Some(&x), true); // 5x5x128

        let f5 = conv_forward(&p5, &w.lat5, None, true);
        let l4 = conv_forward(&p4, &w.lat4, None, true);
        let f4 = upsample_add(&f5, &l4, &w.smooth4_dw, &w.smooth4_pw);
        let l3 = conv_forward(&p3, &w.lat3, None, true);
        let f3 = upsample_add(&f4, &l3, &w.smooth3_dw, &w.smooth3_pw);

        let (c3, b3, t3) = run_head(&f3, &w.heads[0]);
        let (c4, b4, t4) = run_head(&f4, &w.heads[1]);
        let (c5, b5, t5) = run_head(&f5, &w.heads[2]);
        vec![
            (c3.data, b3.data, t3.data),
            (c4.data, b4.data, t4.data),
            (c5.data, b5.data, t5.data),
        ]
    }

    /// Detects objects in an RGB image using deployment defaults (score >= 0.25, IoU 0.45, top 16).
    pub fn detect(&self, img: &RgbImage) -> Vec<Detection> {
        self.detect_with_options(img, 0.25, 0.45, 16)
    }

    /// Detects objects with explicit score threshold, per-class NMS IoU, and top-k cap.
    pub fn detect_with_options(
        &self,
        img: &RgbImage,
        score_thr: f32,
        iou_thr: f32,
        top_k: usize,
    ) -> Vec<Detection> {
        let (tensor, lb) = preprocess_image(img);
        let outputs = self.forward_raw(&tensor);
        decode_outputs(&outputs, lb, score_thr, iou_thr, top_k)
    }
}

impl Default for Detector {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    class_id: u8,
    score: f32,
    bbox: [f32; 4],
}

/// Decodes raw multi-scale FCOS AMW1 outputs into boxes in normalized source coordinates.
pub fn decode_outputs(
    outputs: &[(Vec<f32>, Vec<f32>, Vec<f32>)],
    lb: Letterbox,
    score_thr: f32,
    iou_thr: f32,
    top_k: usize,
) -> Vec<Detection> {
    let mut cands: Vec<Candidate> = Vec::new();
    for (si, (cls, bbox, ctr)) in outputs.iter().enumerate() {
        let grid = DETECT_GRIDS[si];
        let c = DETECT_CLASSES;
        if cls.len() < grid * grid * c
            || bbox.len() < grid * grid * 4
            || ctr.len() < grid * grid
        {
            continue;
        }
        for gy in 0..grid {
            for gx in 0..grid {
                let cell = (gy * grid + gx) * c;
                let bcell = (gy * grid + gx) * 4;
                let tcell = gy * grid + gx;
                let l = bbox[bcell].clamp(-5.0, 2.5).exp();
                let t = bbox[bcell + 1].clamp(-5.0, 2.5).exp();
                let r = bbox[bcell + 2].clamp(-5.0, 2.5).exp();
                let b = bbox[bcell + 3].clamp(-5.0, 2.5).exp();
                if !(l.is_finite() && t.is_finite() && r.is_finite() && b.is_finite()) {
                    continue;
                }
                let g = grid as f32;
                let cx = gx as f32 + 0.5;
                let cy = gy as f32 + 0.5;
                let box_l = [
                    ((cx - l) / g).clamp(0.0, 1.0),
                    ((cy - t) / g).clamp(0.0, 1.0),
                    ((cx + r) / g).clamp(0.0, 1.0),
                    ((cy + b) / g).clamp(0.0, 1.0),
                ];
                if box_l[2] - box_l[0] < 0.01 || box_l[3] - box_l[1] < 0.01 {
                    continue;
                }
                let ctr_p = sigmoid(ctr[tcell]).clamp(0.0, 1.0);
                for ci in 0..c {
                    let cls_p = sigmoid(cls[cell + ci]).clamp(0.0, 1.0);
                    let score = (cls_p * ctr_p).sqrt();
                    if score >= score_thr && score.is_finite() {
                        cands.push(Candidate {
                            class_id: ci as u8,
                            score,
                            bbox: box_l,
                        });
                    }
                }
            }
        }
    }
    cands.sort_by(|a, b| b.score.total_cmp(&a.score));
    if cands.len() > 2048 {
        cands.truncate(2048);
    }
    let mut kept: Vec<Candidate> = Vec::with_capacity(top_k.min(16));
    for cand in cands {
        if kept.len() >= top_k {
            break;
        }
        let suppressed = kept.iter().any(|k| {
            k.class_id == cand.class_id && iou_xyxy(k.bbox, cand.bbox) > iou_thr
        });
        if !suppressed {
            kept.push(cand);
        }
    }
    kept.into_iter()
        .map(|k| Detection {
            class_id: k.class_id,
            score: k.score,
            bbox: lb.to_source_box(k.bbox),
        })
        .collect()
}

/// Intersection-over-union of two normalized `[x0,y0,x1,y1]` boxes.
pub fn iou_xyxy(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let denom = area_a + area_b - inter;
    if denom <= 1e-9 {
        0.0
    } else {
        inter / denom
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_scale(si: usize, cell: (usize, usize), cls_id: usize, cls_logit: f32,
                       ctr_logit: f32, ltrb: [f32; 4]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let grid = DETECT_GRIDS[si];
        let mut cls = vec![-10.0f32; grid * grid * DETECT_CLASSES];
        let mut box_logits = vec![0.0f32; grid * grid * 4];
        let mut ctr = vec![-10.0f32; grid * grid];
        let (gx, gy) = cell;
        let cell_i = gy * grid + gx;
        cls[cell_i * DETECT_CLASSES + cls_id] = cls_logit;
        ctr[cell_i] = ctr_logit;
        box_logits[cell_i * 4..cell_i * 4 + 4].copy_from_slice(&ltrb);
        (cls, box_logits, ctr)
    }

    fn identity_lb() -> Letterbox {
        Letterbox {
            src_w: DETECT_INPUT,
            src_h: DETECT_INPUT,
            new_w: DETECT_INPUT,
            new_h: DETECT_INPUT,
            pad_x: 0,
            pad_y: 0,
        }
    }

    #[test]
    fn decode_keeps_overlapping_different_classes() {
        let mut outputs = Vec::new();
        for &grid in &DETECT_GRIDS {
            outputs.push((
                vec![-10.0f32; grid * grid * DETECT_CLASSES],
                vec![0.0f32; grid * grid * 4],
                vec![-10.0f32; grid * grid],
            ));
        }
        let g = 20usize;
        // Two nearly identical boxes at the same cell: class 0 and class 2.
        let cell_i = 5 * g + 5;
        outputs[0].0[cell_i * DETECT_CLASSES] = 4.0;
        outputs[0].0[cell_i * DETECT_CLASSES + 2] = 4.0;
        outputs[0].2[cell_i] = 4.0;
        outputs[0].1[cell_i * 4..cell_i * 4 + 4].copy_from_slice(&[1.0, 2.0, 1.0, 2.0]);
        let dets = decode_outputs(&outputs, identity_lb(), 0.5, 0.45, 16);
        assert_eq!(dets.len(), 2, "different classes must not suppress each other");
        assert!(dets.iter().any(|d| d.class_id == 0));
        assert!(dets.iter().any(|d| d.class_id == 2));
    }

    #[test]
    fn decode_suppresses_same_class_duplicates_and_honors_topk() {
        let mut outputs = Vec::new();
        for &grid in &DETECT_GRIDS {
            outputs.push((
                vec![-10.0f32; grid * grid * DETECT_CLASSES],
                vec![0.0f32; grid * grid * 4],
                vec![-10.0f32; grid * grid],
            ));
        }
        let g = 20usize;
        for (gx, gy, logit) in [(5usize, 5usize, 4.0f32), (6, 5, 3.8), (12, 12, 3.5)] {
            let cell_i = gy * g + gx;
            outputs[0].0[cell_i * DETECT_CLASSES + 1] = logit;
            outputs[0].2[cell_i] = 4.0;
            outputs[0].1[cell_i * 4..cell_i * 4 + 4].copy_from_slice(&[2.0, 2.0, 2.0, 2.0]);
        }
        let dets = decode_outputs(&outputs, identity_lb(), 0.5, 0.45, 16);
        assert_eq!(dets.len(), 2, "same-class near duplicates should be NMS-suppressed");
        assert!(dets.iter().all(|d| d.class_id == 1));
        let capped = decode_outputs(&outputs, identity_lb(), 0.5, 0.45, 1);
        assert_eq!(capped.len(), 1);
    }

    #[test]
    fn decode_ignores_low_scores_and_invalid_boxes() {
        let mut outputs = Vec::new();
        for &grid in &DETECT_GRIDS {
            outputs.push((
                vec![-10.0f32; grid * grid * DETECT_CLASSES],
                vec![0.0f32; grid * grid * 4],
                vec![-10.0f32; grid * grid],
            ));
        }
        let cell_i = 0;
        outputs[0].0[cell_i * DETECT_CLASSES] = -8.0;
        outputs[0].2[cell_i] = 4.0;
        let dets = decode_outputs(&outputs, identity_lb(), 0.5, 0.45, 16);
        assert!(dets.is_empty());
    }

    #[test]
    fn letterbox_round_trip_maps_center_box() {
        let lb = Letterbox {
            src_w: 320,
            src_h: 180,
            new_w: 160,
            new_h: 90,
            pad_x: 0,
            pad_y: 35,
        };
        let mapped = lb.to_source_box([0.25, (35.0 + 22.5) / 160.0, 0.75, (35.0 + 67.5) / 160.0]);
        assert!((mapped[0] - 0.25).abs() < 1e-4);
        assert!((mapped[1] - 0.25).abs() < 1e-4);
        assert!((mapped[2] - 0.75).abs() < 1e-4);
        assert!((mapped[3] - 0.75).abs() < 1e-4);
    }

    #[test]
    fn synthetic_decode_helper_builds_valid_tensor() {
        let (c, b, t) = synthetic_scale(0, (4, 4), 3, 4.0, 4.0, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(c.len(), 20 * 20 * DETECT_CLASSES);
        assert_eq!(b.len(), 20 * 20 * 4);
        assert_eq!(t.len(), 20 * 20);
    }
}

#[cfg(test)]
mod bench_tests {
    use super::*;

    #[test]
    #[ignore]
    fn bench_detector_latency() {
        let det = Detector::new();
        let mut data = vec![0u8; 160 * 120 * 3];
        for (i, v) in data.iter_mut().enumerate() {
            *v = ((i * 37 + 11) % 251) as u8;
        }
        let img = RgbImage { width: 160, height: 120, data };
        let _ = det.detect(&img);
        let mut times = Vec::new();
        for _ in 0..20 {
            let t = std::time::Instant::now();
            let d = det.detect(&img);
            times.push(t.elapsed().as_secs_f32() * 1000.0);
            let _ = d;
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!("detector latency ms: p50={:.2} p95={:.2} min={:.2} max={:.2} weights={} bytes",
            times[10], times[18], times[0], times[19], Detector::weights_bytes());
    }
}
