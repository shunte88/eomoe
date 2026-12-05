//! ggml block formats -> f32 (ports of ggml-quants.c dequantize_row_*), plus a
//! row-parallel matmul over quantized weights for the CPU reference path.

use crate::gguf::GgmlType;
use half::{bf16, f16};
use rayon::prelude::*;

const QK_K: usize = 256;

#[inline]
fn h(b: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([b[i], b[i + 1]]).to_f32()
}

#[inline]
pub(crate) fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Dequantize one row (`y.len()` elements) of type `ty` from its raw bytes.
pub fn dequant_row(ty: GgmlType, x: &[u8], y: &mut [f32]) {
    match ty {
        GgmlType::F32 => {
            for (o, c) in y.iter_mut().zip(x.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
        }
        GgmlType::F16 => {
            for (o, c) in y.iter_mut().zip(x.as_chunks::<2>().0) {
                *o = f16::from_le_bytes(*c).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (o, c) in y.iter_mut().zip(x.as_chunks::<2>().0) {
                *o = bf16::from_le_bytes(*c).to_f32();
            }
        }
        GgmlType::Q8_0 => {
            for (yb, b) in y.as_chunks_mut::<32>().0.iter_mut().zip(x.as_chunks::<34>().0) {
                let d = h(b, 0);
                for (o, &q) in yb.iter_mut().zip(&b[2..]) {
                    *o = d * (q as i8) as f32;
                }
            }
        }
        // Q4_0: d f16, qs[16]: element j = (qs[j] & 15) - 8, element j + 16 = (qs[j] >> 4) - 8.
        GgmlType::Q4_0 => {
            for (yb, b) in y.as_chunks_mut::<32>().0.iter_mut().zip(x.as_chunks::<18>().0) {
                let d = h(b, 0);
                for j in 0..16 {
                    yb[j] = d * ((b[2 + j] & 15) as i32 - 8) as f32;
                    yb[j + 16] = d * ((b[2 + j] >> 4) as i32 - 8) as f32;
                }
            }
        }
        // Q2_0: d f16, qs[16]: element j = ((qs[j / 4] >> 2 (j % 4)) & 3) - 1.
        GgmlType::Q2_0 => {
            for (yb, b) in y.as_chunks_mut::<64>().0.iter_mut().zip(x.as_chunks::<18>().0) {
                let d = h(b, 0);
                for (j, o) in yb.iter_mut().enumerate() {
                    *o = d * (((b[2 + j / 4] >> (2 * (j % 4))) & 3) as i32 - 1) as f32;
                }
            }
        }
        // IQ4_NL: d f16, then nibbles (low: elements 0..16, high: 16..32) into kvalues_iq4nl.
        GgmlType::IQ4_NL => {
            const KV: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
            for (yb, b) in y.as_chunks_mut::<32>().0.iter_mut().zip(x.as_chunks::<18>().0) {
                let d = h(b, 0);
                for j in 0..16 {
                    yb[j] = d * KV[(b[2 + j] & 15) as usize] as f32;
                    yb[j + 16] = d * KV[(b[2 + j] >> 4) as usize] as f32;
                }
            }
        }
        // MXFP4: e8m0 scale byte, then 16 bytes of e2m1 nibbles (low: elements 0..16, high: 16..32).
        GgmlType::MXFP4 => {
            const KV: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]; // doubled e2m1
            for (yb, b) in y.as_chunks_mut::<32>().0.iter_mut().zip(x.as_chunks::<17>().0) {
                // 2^(e - 128): half the e8m0 scale, since KV is doubled (ggml_e8m0_to_fp32_half).
                let d = f32::from_bits(if b[0] < 2 { 0x0020_0000 << b[0] } else { (b[0] as u32 - 1) << 23 });
                for j in 0..16 {
                    yb[j] = d * KV[(b[1 + j] & 15) as usize] as f32;
                    yb[j + 16] = d * KV[(b[1 + j] >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::Q4_K => {
            for (yb, b) in y.as_chunks_mut::<QK_K>().0.iter_mut().zip(x.as_chunks::<144>().0) {
                let (d, min) = (h(b, 0), h(b, 2));
                let (scales, qs) = (&b[4..16], &b[16..144]);
                for j in 0..4 {
                    let (sc1, m1) = scale_min_k4(2 * j, scales);
                    let (sc2, m2) = scale_min_k4(2 * j + 1, scales);
                    let (d1, m1, d2, m2) = (d * sc1 as f32, min * m1 as f32, d * sc2 as f32, min * m2 as f32);
                    let q = &qs[32 * j..32 * j + 32];
                    let o = &mut yb[64 * j..64 * j + 64];
                    for l in 0..32 {
                        o[l] = d1 * (q[l] & 0xF) as f32 - m1;
                        o[l + 32] = d2 * (q[l] >> 4) as f32 - m2;
                    }
                }
            }
        }
        // NVFP4: per 16 elements a UE4M3 scale (d[0..4]), qs[8 s + j]: element j low nibble, j + 8 high.
        GgmlType::NVFP4 => {
            const KV: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]; // doubled e2m1
            for (yb, b) in y.as_chunks_mut::<64>().0.iter_mut().zip(x.as_chunks::<36>().0) {
                for s in 0..4 {
                    let d = ue4m3_half(b[s]);
                    for j in 0..8 {
                        let q = b[4 + 8 * s + j];
                        yb[16 * s + j] = d * KV[(q & 15) as usize] as f32;
                        yb[16 * s + j + 8] = d * KV[(q >> 4) as usize] as f32;
                    }
                }
            }
        }
        // IQ2_XXS: d f16, then per 32 elements two u32: grid indices (4 bytes, 8 elements each) and
        // 4 x 7 sign bits + a 4-bit scale (top nibble).
        GgmlType::IQ2_XXS => {
            for (yb, b) in y.as_chunks_mut::<QK_K>().0.iter_mut().zip(x.as_chunks::<66>().0) {
                let d = h(b, 0);
                for (ib, o) in yb.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                    let q = &b[2 + 8 * ib..];
                    let a1 = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
                    let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                    for l in 0..4 {
                        let grid = IQ2XXS_GRID[q[l] as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            let v = db * grid[j] as f32;
                            o[8 * l + j] = if signs >> j & 1 != 0 { -v } else { v };
                        }
                    }
                }
            }
        }
        GgmlType::Q5_K => unimplemented!("Q5_K dequant"),
        GgmlType::Q6_K => {
            for (yb, b) in y.as_chunks_mut::<QK_K>().0.iter_mut().zip(x.as_chunks::<210>().0) {
                let d = h(b, 208);
                for n in 0..2 {
                    let ql = &b[64 * n..64 * n + 64];
                    let qh = &b[128 + 32 * n..128 + 32 * n + 32];
                    let sc = &b[192 + 8 * n..192 + 8 * n + 8];
                    let o = &mut yb[128 * n..128 * n + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        o[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        o[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        o[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        o[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
    }
}

/// ggml_ue4m3_to_fp32: an unsigned E4M3 scale, halved (the e2m1 table is doubled); 0 and 0x7F -> 0.
fn ue4m3_half(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let (e, m) = ((x >> 3) & 15, (x & 7) as f32);
    0.5 * if e == 0 { m * (-9f32).exp2() } else { (1.0 + m / 8.0) * (e as f32 - 7.0).exp2() }
}

/// ggml iq2xxs_grid: 8 magnitudes (bytes, low first) per 8-bit index.
pub(crate) const IQ2XXS_GRID: [u64; 256] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08, 0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819, 0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b, 0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08, 0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819, 0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808, 0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808, 0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08, 0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819, 0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808, 0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808, 0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819, 0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819, 0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19, 0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b, 0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908, 0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08, 0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819, 0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808, 0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819, 0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b, 0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808, 0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b, 0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08, 0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808, 0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b, 0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819, 0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908, 0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808, 0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b, 0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19, 0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
];
/// ggml ksigns_iq2xs: 7 sign bits -> 8 (the 8th makes the count even).
pub(crate) const KSIGNS_IQ2XS: [u8; 128] = [
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
];

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    // 8 accumulators so LLVM vectorizes without needing fast-math.
    let mut acc = [0f32; 8];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + ra.iter().zip(rb).map(|(x, y)| x * y).sum::<f32>()
}

/// out[t][r] = sum_k W[r][k] * x[t][k] for `n_rows` rows of length `k` starting at `w`
/// (raw bytes of consecutive rows of type `ty`), `x` is T x k, `out` is T x n_rows.
/// Each row is dequantized once and reused for all T inputs.
pub fn matmul(ty: GgmlType, w: &[u8], k: usize, x: &[f32], out: &mut [f32]) {
    let (be, bb) = ty.block();
    let row_bytes = k / be as usize * bb as usize;
    let n_rows = w.len() / row_bytes;
    let t = x.len() / k;
    debug_assert_eq!(out.len(), t * n_rows);
    // Compute row-major into a scratch (n_rows x T) for parallel writes, then transpose.
    let mut tmp = vec![0f32; n_rows * t];
    tmp.par_chunks_mut(t)
        .zip(w.par_chunks_exact(row_bytes))
        .for_each_init(
            || vec![0f32; k],
            |row, (o, wb)| {
                dequant_row(ty, wb, row);
                for (ti, ov) in o.iter_mut().enumerate() {
                    *ov = dot(row, &x[ti * k..(ti + 1) * k]);
                }
            },
        );
    for r in 0..n_rows {
        for ti in 0..t {
            out[ti * n_rows + r] = tmp[r * t + ti];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_low_nibbles_then_high_minus_8() {
        // d = 0.5 (f16 0x3800); qs[j] = low j, high 15 - j.
        let mut b = vec![0x00, 0x38];
        b.extend((0..16u8).map(|j| j | (15 - j) << 4));
        let mut y = [0f32; 32];
        dequant_row(GgmlType::Q4_0, &b, &mut y);
        assert_eq!(y[0], -4.0); // (0 - 8) * 0.5
        assert_eq!(y[15], 3.5); // (15 - 8) * 0.5
        assert_eq!(y[16], 3.5); // high nibble of qs[0] = 15
        assert_eq!(y[31], -4.0);
    }

    #[test]
    fn iq4_nl_nibbles_index_the_nonlinear_table() {
        // d = 0.5; qs[j] = low j, high 15 - j. Table ends: -127, 113 (ggml kvalues_iq4nl).
        let mut b = vec![0x00, 0x38];
        b.extend((0..16u8).map(|j| j | (15 - j) << 4));
        let mut y = [0f32; 32];
        dequant_row(GgmlType::IQ4_NL, &b, &mut y);
        assert_eq!((y[0], y[8], y[15]), (-63.5, 0.5, 56.5));
        assert_eq!((y[16], y[31]), (56.5, -63.5));
    }

    #[test]
    fn q2_0_packs_four_codes_per_byte_low_bits_first() {
        // d = 2 (f16 0x4000); byte 0 = codes 0,1,2,3 -> -1, 0, +1, +2 (times d); the rest code 1 (0).
        let mut b = vec![0x00, 0x40, 0b11_10_01_00];
        b.extend([0x55u8; 15]);
        let mut y = [9f32; 64];
        dequant_row(GgmlType::Q2_0, &b, &mut y);
        assert_eq!(y[..4], [-2.0, 0.0, 2.0, 4.0]);
        assert!(y[4..].iter().all(|&v| v == 0.0));
    }
}
