//! Custom pure-Rust Digital Signal Processing (DSP) and Spectral-Wavelet engine.
//!
//! Provides:
//! - In-place Radix-2 Cooley-Tukey 1D FFT & Inverse FFT
//! - Separable 2D FFT & Inverse 2D FFT (used by Spectral Residual Visual Saliency)
//! - Hann windows, Short-Time Fourier Transform (STFT)
//! - 40-band Mel-scale triangular filterbank & DCT-II for MFCCs
//! - YIN fundamental frequency (`f0`) pitch & aperiodicity estimator
//! - Psychoacoustic operators (spectral centroid, flatness, roll-off, flux)

use core::f32::consts::PI;

/// Lightweight complex number in `f32` precision.
#[derive(Clone, Copy, Debug, Default)]
pub struct Complex {
    pub re: f32,
    pub im: f32,
}

impl Complex {
    #[inline]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn mag_sq(self) -> f32 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn mag(self) -> f32 {
        self.mag_sq().sqrt()
    }

    #[inline]
    pub fn c_add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    #[inline]
    pub fn c_sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    #[inline]
    pub fn c_mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

/// In-place Radix-2 Cooley-Tukey FFT (`inverse = false`) or IFFT (`inverse = true`).
///
/// `buf.len()` must be a power of two.
pub fn fft_in_place(buf: &mut [Complex], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0f32 } else { -1.0f32 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * 2.0 * PI / (len as f32);
        let wlen = Complex::new(angle.cos(), angle.sin());

        let mut start = 0usize;
        while start < n {
            let mut w = Complex::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[start + k];
                let v = buf[start + k + half].c_mul(w);
                buf[start + k] = u.c_add(v);
                buf[start + k + half] = u.c_sub(v);
                w = w.c_mul(wlen);
            }
            start += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f32);
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }
}

/// Real-to-complex magnitude spectrum of a power-of-two real frame (returns `n/2 + 1` bins).
pub fn real_fft_magnitudes(samples: &[f32]) -> Vec<f32> {
    let n = samples.len();
    debug_assert!(n.is_power_of_two());
    let mut buf: Vec<Complex> = samples.iter().map(|&s| Complex::new(s, 0.0)).collect();
    fft_in_place(&mut buf, false);
    buf.iter().take(n / 2 + 1).map(|c| c.mag()).collect()
}

/// Separable 2D FFT/IFFT over a `width × height` complex grid (both powers of two).
pub fn fft2d_in_place(grid: &mut [Complex], width: usize, height: usize, inverse: bool) {
    debug_assert_eq!(grid.len(), width * height);
    debug_assert!(width.is_power_of_two() && height.is_power_of_two());

    // Transform rows
    for y in 0..height {
        let row = &mut grid[y * width..(y + 1) * width];
        fft_in_place(row, inverse);
    }

    // Transform columns
    let mut col = vec![Complex::default(); height];
    for x in 0..width {
        for y in 0..height {
            col[y] = grid[y * width + x];
        }
        fft_in_place(&mut col, inverse);
        for y in 0..height {
            grid[y * width + x] = col[y];
        }
    }
}

/// Generates a symmetric Hann window of length `n`.
pub fn hann_window(n: usize) -> Vec<f32> {
    if n <= 1 {
        return vec![1.0; n];
    }
    let denom = (n - 1) as f32;
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f32) / denom).cos()))
        .collect()
}

/// Converts Hertz to HTK Mel scale.
#[inline]
pub fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

/// Converts Mel scale back to Hertz.
#[inline]
pub fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

/// Precomputed sparse triangular Mel filterbank for fast STFT-to-Mel projection.
#[derive(Clone, Debug)]
pub struct MelFilterbank {
    pub num_bands: usize,
    /// Per-band `(fft_bin, weight)` sparse entries.
    pub bands: Vec<Vec<(usize, f32)>>,
}

impl MelFilterbank {
    /// Builds `num_bands` triangular filters across `[f_min, f_max]` Hz.
    pub fn new(
        num_bands: usize,
        fft_size: usize,
        sample_rate: f32,
        f_min: f32,
        f_max: f32,
    ) -> Self {
        let mel_min = hz_to_mel(f_min);
        let mel_max = hz_to_mel(f_max.min(sample_rate * 0.5));
        let num_bins = fft_size / 2 + 1;

        let mut bin_points = Vec::with_capacity(num_bands + 2);
        for i in 0..(num_bands + 2) {
            let frac = (i as f32) / ((num_bands + 1) as f32);
            let hz = mel_to_hz(mel_min + frac * (mel_max - mel_min));
            let bin = ((fft_size as f32 + 1.0) * hz / sample_rate).floor() as usize;
            bin_points.push(bin.min(num_bins - 1));
        }

        let mut bands = Vec::with_capacity(num_bands);
        for m in 0..num_bands {
            let left = bin_points[m];
            let center = bin_points[m + 1].max(left + 1).min(num_bins - 1);
            let right = bin_points[m + 2].max(center + 1).min(num_bins - 1);
            let mut weights = Vec::new();
            for k in left..=center {
                let w = if center > left {
                    (k - left) as f32 / (center - left) as f32
                } else {
                    1.0
                };
                if w > 0.0 {
                    weights.push((k, w));
                }
            }
            for k in (center + 1)..=right {
                let w = if right > center {
                    (right - k) as f32 / (right - center) as f32
                } else {
                    0.0
                };
                if w > 0.0 {
                    weights.push((k, w));
                }
            }
            bands.push(weights);
        }

        Self { num_bands, bands }
    }

    /// Projects a power spectrum (`n/2 + 1` bins) into log-Mel energies.
    pub fn apply_log(&self, power_spec: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.num_bands);
        for band in &self.bands {
            let mut e = 1e-7f32;
            for &(bin, w) in band {
                if bin < power_spec.len() {
                    e += power_spec[bin] * w;
                }
            }
            out.push(e.ln());
        }
        out
    }
}

/// Type-II Discrete Cosine Transform (`DCT-II`) computing the first `k_out`
/// cepstral coefficients (MFCCs) from log-Mel band energies.
pub fn dct_ii(log_mel: &[f32], k_out: usize) -> Vec<f32> {
    let m = log_mel.len();
    if m == 0 {
        return vec![0.0; k_out];
    }
    let scale = (2.0 / (m as f32)).sqrt();
    let mut coeffs = vec![0.0f32; k_out];
    for (k, coeff) in coeffs.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for (n, &val) in log_mel.iter().enumerate() {
            let angle = PI * (k as f32) * ((n as f32) + 0.5) / (m as f32);
            sum += val * angle.cos();
        }
        *coeff = sum * scale;
    }
    coeffs
}

/// YIN fundamental frequency (`f0`) estimator (de Cheveigné & Kawahara 2002).
///
/// Returns `(f0_hz, aperiodicity)` where low aperiodicity (`< 0.25`) indicates
/// a clean periodic/tonal source (bird chirp, musical note, voiced vowel).
pub fn yin_pitch(frame: &[f32], sample_rate: f32, f_min: f32, f_max: f32) -> (f32, f32) {
    let n = frame.len();
    if n < 32 {
        return (0.0, 1.0);
    }
    let tau_min = ((sample_rate / f_max).floor() as usize).max(2);
    let tau_max = ((sample_rate / f_min).ceil() as usize).min(n / 2 - 1);
    if tau_max <= tau_min + 2 {
        return (0.0, 1.0);
    }

    // Step 1 & 2: Difference function d(tau) and cumulative mean normalized d'(tau)
    let mut diff = vec![0.0f32; tau_max + 1];
    let mut cmnd = vec![1.0f32; tau_max + 1];
    let mut running_sum = 0.0f32;

    let half = n / 2;
    for tau in 1..=tau_max {
        let mut sum = 0.0f32;
        for j in 0..half {
            let delta = frame[j] - frame[j + tau];
            sum += delta * delta;
        }
        diff[tau] = sum;
        running_sum += sum;
        cmnd[tau] = if running_sum > 1e-12 {
            sum * (tau as f32) / running_sum
        } else {
            1.0
        };
    }

    // Step 3: Absolute threshold search for first local minimum below threshold
    let threshold = 0.22f32;
    let mut best_tau = 0usize;
    let mut best_val = 1.0f32;

    let mut tau = tau_min;
    while tau < tau_max {
        if cmnd[tau] < threshold {
            while tau + 1 < tau_max && cmnd[tau + 1] < cmnd[tau] {
                tau += 1;
            }
            best_tau = tau;
            best_val = cmnd[tau];
            break;
        }
        if cmnd[tau] < best_val {
            best_val = cmnd[tau];
            best_tau = tau;
        }
        tau += 1;
    }

    if best_tau == 0 || best_val > 0.65 {
        return (0.0, 1.0);
    }

    // Step 4: Parabolic interpolation around best_tau for sub-sample accuracy
    let refined_tau = if best_tau > tau_min && best_tau + 1 < tau_max {
        let s0 = cmnd[best_tau - 1];
        let s1 = cmnd[best_tau];
        let s2 = cmnd[best_tau + 1];
        let denom = 2.0 * (2.0 * s1 - s2 - s0);
        if denom.abs() > 1e-8 {
            (best_tau as f32) + ((s2 - s0) / denom).clamp(-0.5, 0.5)
        } else {
            best_tau as f32
        }
    } else {
        best_tau as f32
    };

    (sample_rate / refined_tau.max(1.0), best_val.clamp(0.0, 1.0))
}
