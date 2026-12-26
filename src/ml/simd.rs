//! Safe Rust wrappers around AskMe's optional C11 AVX2+FMA SIMD kernels.
//!
//! All `unsafe` FFI calls are isolated here with strict slice-length invariants.
//! When the native C library is not compiled (e.g., on environments without a C
//! compiler), clean portable Rust fallbacks are used automatically.

#![allow(unsafe_code)]

#[cfg(askme_native_simd)]
extern "C" {
    fn askme_simd_level() -> i32;
    fn askme_dot_f32(a: *const f32, b: *const f32, n: usize) -> f32;
    fn askme_dot_i8_f32(q: *const i8, scale: f32, b: *const f32, n: usize) -> f32;
    fn askme_dot_i8_i8(a: *const i8, b: *const i8, n: usize) -> i32;
    fn askme_hamming_256(a: *const u64, b: *const u64) -> u32;
    fn askme_conv1x1_nhwc_f32(
        in_data: *const f32,
        weights: *const f32,
        bias: *const f32,
        residual: *const f32,
        out_data: *mut f32,
        spatial: usize,
        ic: usize,
        oc: usize,
        relu6: i32,
    );
    fn askme_conv_dw3x3_nhwc_f32(
        in_data: *const f32,
        weights: *const f32,
        bias: *const f32,
        out_data: *mut f32,
        ih: usize,
        iw: usize,
        oc: usize,
        stride: usize,
        relu6: i32,
    );
}

/// Returns `"AVX2+FMA"` when native SIMD acceleration is active, else `"scalar"`.
pub fn simd_backend_name() -> &'static str {
    #[cfg(askme_native_simd)]
    {
        // SAFETY: pure CPU feature query with no pointer arguments.
        if unsafe { askme_simd_level() } >= 2 {
            return "C-AVX2+FMA";
        }
        "C-scalar"
    }
    #[cfg(not(askme_native_simd))]
    {
        "Rust-scalar"
    }
}

/// Fast SIMD dot product between two float slices.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(askme_native_simd)]
    {
        // SAFETY: `a` and `b` both have at least `n` valid `f32` elements.
        unsafe { askme_dot_f32(a.as_ptr(), b.as_ptr(), n) }
    }
    #[cfg(not(askme_native_simd))]
    {
        let mut s = 0.0f32;
        for i in 0..n {
            s += a[i] * b[i];
        }
        s
    }
}

/// Fast SIMD dot product between an Int8-quantized vector (with scale) and an f32 query.
#[inline]
pub fn dot_i8_f32(q: &[i8], scale: f32, b: &[f32]) -> f32 {
    let n = q.len().min(b.len());
    #[cfg(askme_native_simd)]
    {
        // SAFETY: `q` and `b` both contain at least `n` valid elements.
        unsafe { askme_dot_i8_f32(q.as_ptr(), scale, b.as_ptr(), n) }
    }
    #[cfg(not(askme_native_simd))]
    {
        let mut s = 0.0f32;
        for i in 0..n {
            s += (q[i] as f32) * b[i];
        }
        s * scale
    }
}

/// Fast SIMD integer dot product between two Int8 vectors, returning an `i32` sum.
#[inline]
pub fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    #[cfg(askme_native_simd)]
    {
        // SAFETY: `a` and `b` both contain at least `n` valid elements.
        unsafe { askme_dot_i8_i8(a.as_ptr(), b.as_ptr(), n) }
    }
    #[cfg(not(askme_native_simd))]
    {
        let mut s = 0i32;
        for i in 0..n {
            s += (a[i] as i32) * (b[i] as i32);
        }
        s
    }
}

/// Fast 256-bit Hamming distance via hardware POPCNT.
#[inline]
pub fn hamming_256(a: &[u64; 4], b: &[u64; 4]) -> u32 {
    #[cfg(askme_native_simd)]
    {
        // SAFETY: fixed-size `[u64; 4]` arrays guarantee 4 u64s each.
        unsafe { askme_hamming_256(a.as_ptr(), b.as_ptr()) }
    }
    #[cfg(not(askme_native_simd))]
    {
        (a[0] ^ b[0]).count_ones()
            + (a[1] ^ b[1]).count_ones()
            + (a[2] ^ b[2]).count_ones()
            + (a[3] ^ b[3]).count_ones()
    }
}

/// Fast SIMD pointwise 1x1 convolution on NHWC tensors with optional residual and ReLU6.
#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc(
    in_data: &[f32],
    weights: &[f32],
    bias: &[f32],
    residual: Option<&[f32]>,
    out_data: &mut [f32],
    spatial: usize,
    ic: usize,
    oc: usize,
    relu6: bool,
) {
    assert!(in_data.len() >= spatial * ic);
    assert!(weights.len() >= ic * oc);
    assert!(bias.len() >= oc);
    assert!(out_data.len() >= spatial * oc);
    if let Some(r) = residual {
        assert!(r.len() >= spatial * oc);
    }
    #[cfg(askme_native_simd)]
    {
        let res_ptr = residual.map_or(core::ptr::null(), |r| r.as_ptr());
        // SAFETY: all slice bounds are verified by the assertions above.
        unsafe {
            askme_conv1x1_nhwc_f32(
                in_data.as_ptr(),
                weights.as_ptr(),
                bias.as_ptr(),
                res_ptr,
                out_data.as_mut_ptr(),
                spatial,
                ic,
                oc,
                if relu6 { 1 } else { 0 },
            );
        }
    }
    #[cfg(not(askme_native_simd))]
    {
        for p in 0..spatial {
            let inp = &in_data[p * ic..(p + 1) * ic];
            let outp = &mut out_data[p * oc..(p + 1) * oc];
            outp.copy_from_slice(&bias[..oc]);
            for c in 0..ic {
                let a = inp[c];
                if a == 0.0 {
                    continue;
                }
                let wp = &weights[c * oc..(c + 1) * oc];
                for o in 0..oc {
                    outp[o] += a * wp[o];
                }
            }
            if let Some(r) = residual {
                let rp = &r[p * oc..(p + 1) * oc];
                for o in 0..oc {
                    let y = outp[o] + rp[o];
                    outp[o] = if relu6 { y.clamp(0.0, 6.0) } else { y };
                }
            } else if relu6 {
                for v in outp.iter_mut() {
                    *v = v.clamp(0.0, 6.0);
                }
            }
        }
    }
}

/// Fast SIMD depthwise 3x3 convolution (padding 1) on NHWC tensors with optional ReLU6.
#[allow(clippy::too_many_arguments)]
pub fn conv_dw3x3_nhwc(
    in_data: &[f32],
    weights: &[f32],
    bias: &[f32],
    out_data: &mut [f32],
    ih: usize,
    iw: usize,
    oc: usize,
    stride: usize,
    relu6: bool,
) {
    let oh = (ih + 2 - 3) / stride + 1;
    let ow = (iw + 2 - 3) / stride + 1;
    assert!(in_data.len() >= ih * iw * oc);
    assert!(weights.len() >= 9 * oc);
    assert!(bias.len() >= oc);
    assert!(out_data.len() >= oh * ow * oc);
    #[cfg(askme_native_simd)]
    {
        // SAFETY: all slice bounds are verified by the assertions above.
        unsafe {
            askme_conv_dw3x3_nhwc_f32(
                in_data.as_ptr(),
                weights.as_ptr(),
                bias.as_ptr(),
                out_data.as_mut_ptr(),
                ih,
                iw,
                oc,
                stride,
                if relu6 { 1 } else { 0 },
            );
        }
    }
    #[cfg(not(askme_native_simd))]
    {
        for oy in 0..oh {
            for ox in 0..ow {
                let outp = &mut out_data[(oy * ow + ox) * oc..(oy * ow + ox + 1) * oc];
                outp.copy_from_slice(&bias[..oc]);
                for ky in 0..3 {
                    let iy = (oy * stride + ky) as isize - 1;
                    if iy < 0 || iy >= ih as isize {
                        continue;
                    }
                    for kx in 0..3 {
                        let ix = (ox * stride + kx) as isize - 1;
                        if ix < 0 || ix >= iw as isize {
                            continue;
                        }
                        let inp = &in_data[((iy as usize) * iw + (ix as usize)) * oc
                            ..((iy as usize) * iw + (ix as usize) + 1) * oc];
                        let wp = &weights[(ky * 3 + kx) * oc..(ky * 3 + kx + 1) * oc];
                        for o in 0..oc {
                            outp[o] += inp[o] * wp[o];
                        }
                    }
                }
                if relu6 {
                    for v in outp.iter_mut() {
                        *v = v.clamp(0.0, 6.0);
                    }
                }
            }
        }
    }
}
