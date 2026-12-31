//! CPU expert FFN for the hybrid MoE path: experts that miss the GPU cache are computed here,
//! straight from the (pinned) host copy, while the GPU runs the resident ones. RAM bandwidth
//! (~40 GB/s) beats uploading the weights over PCIe (~14 GB/s).
//!
//! Activations stay f32 (like the GPU kernels), so results match the GPU to rounding.

use crate::gguf::GgmlType;
use crate::quant::dequant_row;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};
use std::sync::atomic::{AtomicPtr, AtomicUsize};
use std::sync::{Condvar, Mutex, OnceLock};

/// One expert's weights (gate, up, down rows; types) and the rows routed to it.
pub struct ExpertJob<'a> {
    pub w: [&'a [u8]; 3],
    pub ty: [GgmlType; 3],
    /// gpt-oss: f32 biases of gate, up, down (raw bytes).
    pub bias: Option<[&'a [u8]; 3]>,
    /// (row of `h`, routing weight)
    pub rows: Vec<(usize, f32)>,
    /// Bonsai: down's Hadamard-folded input transform.
    pub down_had: Option<&'a crate::hadamard::Had>,
}

/// Most rows of matvec work per task.
const ROWS_PER_TASK: usize = 64;

/// Workers that spin between calls for `SPIN`, then sleep. Decode calls `moe` once a layer,
/// ~0.2 ms apart, and waking parked rayon threads cost ~37 us a call (bench_moe_vs_bandwidth).
/// ponytail: spinning burns the cores while decoding (as Strata's pool does); no core pinning.
struct Spin {
    gen: AtomicUsize,
    left: AtomicUsize,
    job: AtomicPtr<()>,
    sleepers: AtomicUsize,
    /// One caller at a time (tests, several engines).
    call: Mutex<()>,
    lock: Mutex<()>,
    cv: Condvar,
}
const SPIN: std::time::Duration = std::time::Duration::from_millis(2);

/// The caller plus the spinning workers: one per physical core.
fn spin() -> &'static (Spin, usize) {
    static S: OnceLock<(Spin, usize)> = OnceLock::new();
    S.get_or_init(|| {
        let n = pool().current_num_threads();
        let sp = Spin { gen: AtomicUsize::new(0), left: AtomicUsize::new(0), job: AtomicPtr::new(std::ptr::null_mut()), sleepers: AtomicUsize::new(0), call: Mutex::new(()), lock: Mutex::new(()), cv: Condvar::new() };
        for w in 1..n {
            std::thread::Builder::new().name(format!("eomoe-moe{w}")).spawn(move || spin_worker(w)).expect("moe worker");
        }
        (sp, n)
    })
}

fn spin_worker(w: usize) {
    let sp = &spin().0;
    let mut seen = 0;
    loop {
        let t0 = std::time::Instant::now();
        let mut k = 0u32;
        while sp.gen.load(SeqCst) == seen {
            k = k.wrapping_add(1);
            if !k.is_multiple_of(1024) || t0.elapsed() < SPIN {
                std::hint::spin_loop();
                continue;
            }
            let g = sp.lock.lock().unwrap();
            sp.sleepers.fetch_add(1, SeqCst);
            drop(sp.cv.wait_while(g, |_| sp.gen.load(SeqCst) == seen).unwrap());
            sp.sleepers.fetch_sub(1, SeqCst);
        }
        seen = sp.gen.load(SeqCst);
        // SAFETY: `par_for` keeps the closure alive until `left` reaches 0.
        let f = unsafe { &*(sp.job.load(SeqCst) as *const &(dyn Fn(usize) + Sync)) };
        abort_on_panic(|| f(w));
        sp.left.fetch_sub(1, SeqCst);
    }
}

/// A panic mid-call would leave the other workers on a dead closure (or the caller waiting).
fn abort_on_panic(f: impl FnOnce()) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err() {
        std::process::abort();
    }
}

/// `body` over every task on the spinning workers (tasks claimed in order, as rayon would).
fn par_for<T: Send>(tasks: Vec<T>, body: impl Fn(T) + Sync) {
    let (sp, n) = spin();
    let cells: Vec<Mutex<Option<T>>> = tasks.into_iter().map(|t| Mutex::new(Some(t))).collect();
    let next = AtomicUsize::new(0);
    let run = |_w: usize| {
        while let Some(c) = cells.get(next.fetch_add(1, Relaxed)) {
            body(c.lock().unwrap().take().unwrap());
        }
    };
    let f: &(dyn Fn(usize) + Sync) = &run;
    let _call = sp.call.lock().unwrap_or_else(|e| e.into_inner());
    sp.left.store(n - 1, SeqCst);
    sp.job.store(&f as *const _ as *mut (), SeqCst);
    sp.gen.fetch_add(1, SeqCst);
    if sp.sleepers.load(SeqCst) > 0 {
        let _g = sp.lock.lock().unwrap();
        sp.cv.notify_all();
    }
    abort_on_panic(|| run(0));
    while sp.left.load(SeqCst) != 0 {
        std::hint::spin_loop();
    }
}

/// f32 `i` of raw little-endian bias bytes, 0 without a bias.
fn bias(b: Option<&[u8]>, i: usize) -> f32 {
    b.map_or(0.0, |b| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))
}

/// Physical cores only: the work streams weights from RAM, and SMT siblings just contend
/// (bench_moe_vs_bandwidth: 16 threads 27 GB/s, 32 threads 24 GB/s).
pub(crate) fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        // ponytail: assumes 2-way SMT; read the topology if a non-SMT host shows up.
        let n = std::thread::available_parallelism().map_or(1, |n| n.get()).div_ceil(2);
        rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("cpu_moe pool")
    })
}

/// out[r] += sum over jobs routed to row r of weight * down(glu(gate h[r], up h[r])), biases
/// added after each matvec when the job has them (`qwen3moe::glu` as `act`).
/// `h` and `out` are rows of `e`; experts have hidden size `ff`. Contributions are summed in
/// job order, so the result does not depend on threading.
pub fn moe(jobs: &[ExpertJob], h: &[f32], e: usize, ff: usize, act: crate::qwen3moe::Glu, out: &mut [f32]) {
    // gate | up | SwiGLU fused per (job, block of ROWS_PER_TASK hidden units): act^T [unit][token].
    let threads = spin().1;
    // Enough row blocks for every worker (a lone Qwen4 expert has only 512 rows).
    let rpt = |rows: usize| (rows * jobs.len()).div_ceil(2 * threads).clamp(32, ROWS_PER_TASK);
    let (rg, rd) = (rpt(ff), rpt(e));
    let mut act_t: Vec<Vec<f32>> = jobs.iter().map(|j| vec![0f32; j.rows.len() * ff]).collect();
    let tasks: Vec<(usize, usize, &mut [f32])> = act_t
        .iter_mut()
        .enumerate()
        .flat_map(|(ji, a)| {
            let n = jobs[ji].rows.len();
            a.chunks_mut(rg * n).enumerate().map(move |(b, c)| (ji, b * rg, c))
        })
        .collect();
    par_for(tasks, |(ji, i0, o)| {
        let j = &jobs[ji];
        let n = j.rows.len();
        let (rg, ru) = (j.w[0].len() / ff, j.w[1].len() / ff);
        for (k, ov) in o.chunks_mut(n).enumerate() {
            let i = i0 + k;
            let (gr, ur) = (&j.w[0][i * rg..(i + 1) * rg], &j.w[1][i * ru..(i + 1) * ru]);
            let xs: Vec<&[f32]> = j.rows.iter().map(|r| &h[r.0 * e..(r.0 + 1) * e]).collect();
            let (mut g, mut u) = (vec![0f32; n], vec![0f32; n]);
            dots(j.ty[0], gr, &xs, &mut g);
            dots(j.ty[1], ur, &xs, &mut u);
            for (t, v) in ov.iter_mut().enumerate() {
                *v = crate::qwen3moe::glu(act, g[t] + bias(j.bias.map(|b| b[0]), i), u[t] + bias(j.bias.map(|b| b[1]), i));
            }
        }
    });
    // Down wants each token's activations contiguous: act[t][unit].
    let acts: Vec<Vec<f32>> = jobs
        .iter()
        .zip(&act_t)
        .map(|(j, a)| {
            let n = j.rows.len();
            let mut r = vec![0f32; n * ff];
            for i in 0..ff {
                for t in 0..n {
                    r[t * ff + i] = a[i * n + t];
                }
            }
            if let Some(h) = j.down_had {
                h.fwd(&mut r);
            }
            r
        })
        .collect();
    // down: per (job, row block), [weight row][token].
    let mut dn: Vec<Vec<f32>> = jobs.iter().map(|j| vec![0f32; j.rows.len() * e]).collect();
    let tasks: Vec<(usize, usize, &mut [f32])> = dn
        .iter_mut()
        .enumerate()
        .flat_map(|(ji, d)| {
            let n = jobs[ji].rows.len();
            d.chunks_mut(rd * n).enumerate().map(move |(b, c)| (ji, b * rd, c))
        })
        .collect();
    par_for(tasks, |(ji, r0, o)| {
        let j = &jobs[ji];
        let n = j.rows.len();
        let rb = j.w[2].len() / e;
        let xs: Vec<&[f32]> = acts[ji].chunks(ff).collect();
        for (i, ov) in o.chunks_mut(n).enumerate() {
            dots(j.ty[2], &j.w[2][(r0 + i) * rb..(r0 + i + 1) * rb], &xs, ov);
            for v in ov.iter_mut() {
                *v += bias(j.bias.map(|b| b[2]), r0 + i);
            }
        }
    });
    for (j, d) in jobs.iter().zip(&dn) {
        let n = j.rows.len();
        for (t, &(r, wgt)) in j.rows.iter().enumerate() {
            let o = &mut out[r * e..(r + 1) * e];
            for (i, ov) in o.iter_mut().enumerate() {
                *ov += wgt * d[i * n + t];
            }
        }
    }
}

/// AVX2 + FMA present: the CPU expert dots run vectorized. Without them (pre-Haswell CPUs such
/// as Ivy Bridge) they fall back to scalar code, slower than uploading the expert to the GPU.
pub fn has_simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Dot product of one quantized weight row with f32 `x`.
pub fn dot(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_simd() {
        match ty {
            GgmlType::Q4_K => return unsafe { avx2::dot_q4_k(row, x) },
            GgmlType::Q6_K => return unsafe { avx2::dot_q6_k(row, x) },
            GgmlType::Q2_0 => return unsafe { avx2::dot_q2_0(row, x) },
            GgmlType::IQ2_XXS => return unsafe { avx2::dot_iq2_xxs(row, x) },
            GgmlType::IQ2_S => return unsafe { avx2::dot_iq2_s(row, x) },
            GgmlType::IQ4_NL => return unsafe { avx2::dot_iq4_nl(row, x) },
            GgmlType::Q5_0 => return unsafe { avx2::dot_q5_0(row, x) },
            _ => {}
        }
    }
    let mut w = vec![0f32; x.len()];
    dequant_row(ty, row, &mut w);
    crate::quant::dot(&w, x)
}

/// `out[t] = dot(row, xs[t])`, decoding each weight block once for up to 4 rows.
pub fn dots(ty: GgmlType, row: &[u8], xs: &[&[f32]], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if xs.len() > 1 && matches!(ty, GgmlType::Q4_K | GgmlType::Q6_K) && has_simd() {
        for (x, o) in xs.chunks(4).zip(out.chunks_mut(4)) {
            unsafe {
                match (ty, x.len()) {
                    (GgmlType::Q4_K, 4) => avx2::dot_q4_k_n::<4>(row, x, o),
                    (GgmlType::Q4_K, 3) => avx2::dot_q4_k_n::<3>(row, x, o),
                    (GgmlType::Q4_K, 2) => avx2::dot_q4_k_n::<2>(row, x, o),
                    (GgmlType::Q6_K, 4) => avx2::dot_q6_k_n::<4>(row, x, o),
                    (GgmlType::Q6_K, 3) => avx2::dot_q6_k_n::<3>(row, x, o),
                    (GgmlType::Q6_K, 2) => avx2::dot_q6_k_n::<2>(row, x, o),
                    _ => o[0] = dot(ty, row, x[0]),
                }
            }
        }
        return;
    }
    for (x, o) in xs.iter().zip(out) {
        *o = dot(ty, row, x);
    }
}

/// x as int8 per 32 elements (scale max|x| / 127), for the int8 dots (as llama.cpp's q8 x).
pub struct Q8 {
    pub q: Vec<i8>,
    pub d: Vec<f32>,
}

/// Quantize x to int8 per 32 (see `Q8`).
pub fn quant_q8(x: &[f32]) -> Q8 {
    let (mut q, mut d) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len() / 32));
    for c in x.chunks(32) {
        let am = c.iter().fold(0f32, |m, v| m.max(v.abs()));
        let id = if am > 0.0 { 127.0 / am } else { 0.0 };
        q.extend(c.iter().map(|v| (v * id).round() as i8));
        d.push(am / 127.0);
    }
    Q8 { q, d }
}

/// `out[t] = row . xs[t]` on int8 x: AVX2 for IQ2_XXS, Q5_0 and Q8_0, else the dequantized row against the
/// dequantized x (the same sums, in f32).
pub fn dots_q8(ty: GgmlType, row: &[u8], xs: &[&Q8], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_simd() {
        let f = match ty {
            GgmlType::IQ2_XXS => avx2::dot_iq2_xxs_q8,
            GgmlType::Q5_0 => avx2::dot_q5_0_q8,
            GgmlType::Q8_0 => avx2::dot_q8_0_q8,
            _ => return dots_q8_f32(ty, row, xs, out),
        };
        xs.iter().zip(out).for_each(|(x, o)| *o = unsafe { f(row, x) });
        return;
    }
    dots_q8_f32(ty, row, xs, out)
}

fn dots_q8_f32(ty: GgmlType, row: &[u8], xs: &[&Q8], out: &mut [f32]) {
    let mut w = vec![0f32; xs[0].q.len()];
    dequant_row(ty, row, &mut w);
    for (x, o) in xs.iter().zip(out) {
        *o = w.chunks(32).zip(x.q.chunks(32)).zip(&x.d).map(|((w, q), d)| d * w.iter().zip(q).map(|(a, b)| a * *b as f32).sum::<f32>()).sum();
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[inline]
    fn f16(b: &[u8], i: usize) -> f32 {
        half::f16::from_le_bytes([b[i], b[i + 1]]).to_f32()
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    /// Q2_0: per block d * sum((q - 1) * x), 8 elements (2 bytes) per step.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q2_0(row: &[u8], x: &[f32]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let (sh, m3, one) = (_mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14), _mm256_set1_epi32(3), _mm256_set1_ps(1.0));
        for (bi, b) in row.as_chunks::<18>().0.iter().enumerate() {
            let xb = x.as_ptr().add(bi * 64);
            // Four chains: one fmadd chain (4-cycle latency) capped the layer at ~22 GB/s.
            let mut s = [_mm256_setzero_ps(); 4];
            for i in 0..8 {
                let u = u16::from_le_bytes([b[2 + 2 * i], b[3 + 2 * i]]) as i32;
                let q = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(u), sh), m3);
                s[i % 4] = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(q), one), _mm256_loadu_ps(xb.add(8 * i)), s[i % 4]);
            }
            let s = _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3]));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(b, 0)), s, acc);
        }
        hsum(acc)
    }

    /// IQ2_XXS: per 32 elements, 4 x 8 grid magnitudes with their signs (the 8th sign makes the
    /// count even) times d * (0.5 + scale) / 4, as quant.rs.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq2_xxs(row: &[u8], x: &[f32]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let (bits, sign) = (_mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128), _mm256_set1_epi32(i32::MIN));
        for (sb, b) in row.as_chunks::<66>().0.iter().enumerate() {
            let d = f16(b, 0);
            for ib in 0..8 {
                let q = &b[2 + 8 * ib..];
                let a1 = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
                let xb = x.as_ptr().add(sb * 256 + 32 * ib);
                let mut s = [_mm256_setzero_ps(); 2];
                for l in 0..4 {
                    let gr = crate::quant::IQ2XXS_GRID[q[l] as usize];
                    let w = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(gr as i64)));
                    let sg = crate::quant::KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize] as i32;
                    let neg = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(sg), bits), bits);
                    let w = _mm256_xor_ps(w, _mm256_castsi256_ps(_mm256_and_si256(neg, sign)));
                    s[l % 2] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xb.add(8 * l)), s[l % 2]);
                }
                let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                acc = _mm256_fmadd_ps(_mm256_set1_ps(db), _mm256_add_ps(s[0], s[1]), acc);
            }
        }
        hsum(acc)
    }

    /// IQ2_S: per 32 elements, 4 x 8 grid magnitudes (10-bit index: qs byte + 2 qh bits) with an
    /// explicit sign byte each, two 4-bit scales per 32, as quant.rs.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq2_s(row: &[u8], x: &[f32]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let (bits, sign) = (_mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128), _mm256_set1_epi32(i32::MIN));
        for (sb, b) in row.as_chunks::<82>().0.iter().enumerate() {
            let d = f16(b, 0);
            let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
            for ib in 0..8 {
                let xb = x.as_ptr().add(sb * 256 + 32 * ib);
                let mut s = [_mm256_setzero_ps(); 2];
                for l in 0..4 {
                    let idx = qs[4 * ib + l] as usize | ((qh[ib] as usize) << (8 - 2 * l) & 0x300);
                    let gr = crate::quant::IQ2S_GRID[idx];
                    let w = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(gr as i64)));
                    let neg = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(signs[4 * ib + l] as i32), bits), bits);
                    let w = _mm256_xor_ps(w, _mm256_castsi256_ps(_mm256_and_si256(neg, sign)));
                    s[l / 2] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xb.add(8 * l)), s[l / 2]);
                }
                let db0 = d * (0.5 + (scales[ib] & 15) as f32) * 0.25;
                let db1 = d * (0.5 + (scales[ib] >> 4) as f32) * 0.25;
                acc = _mm256_fmadd_ps(_mm256_set1_ps(db0), s[0], acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(db1), s[1], acc);
            }
        }
        hsum(acc)
    }

    /// 32 signed bytes (elements 0-15 in lo, 16-31 in hi) . x[0..32], 4 fmadd chains.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot32_i8(lo: __m128i, hi: __m128i, xb: *const f32) -> __m256 {
        let c = |v: __m128i| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
        let a = _mm256_mul_ps(c(lo), _mm256_loadu_ps(xb));
        let b = _mm256_mul_ps(c(_mm_srli_si128(lo, 8)), _mm256_loadu_ps(xb.add(8)));
        let a = _mm256_fmadd_ps(c(hi), _mm256_loadu_ps(xb.add(16)), a);
        let b = _mm256_fmadd_ps(c(_mm_srli_si128(hi, 8)), _mm256_loadu_ps(xb.add(24)), b);
        _mm256_add_ps(a, b)
    }

    /// IQ4_NL: d * KVALUES_IQ4NL[nibble], low nibbles first (pshufb lookup).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq4_nl(row: &[u8], x: &[f32]) -> f32 {
        let (mut acc, m4) = (_mm256_setzero_ps(), _mm_set1_epi8(15));
        let lut = _mm_loadu_si128(crate::quant::KVALUES_IQ4NL.as_ptr() as *const __m128i);
        for (bi, b) in row.as_chunks::<18>().0.iter().enumerate() {
            let q = _mm_loadu_si128(b.as_ptr().add(2) as *const __m128i);
            let lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m4));
            let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(b, 0)), dot32_i8(lo, hi, x.as_ptr().add(32 * bi)), acc);
        }
        hsum(acc)
    }

    /// Q5_0: d * ((nibble | qh bit << 4) - 16), low nibbles first.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q5_0(row: &[u8], x: &[f32]) -> f32 {
        let (mut acc, m4, b16) = (_mm256_setzero_ps(), _mm_set1_epi8(15), _mm_set1_epi8(16));
        let bit = _mm_set1_epi64x(0x8040201008040201u64 as i64);
        let (s01, s23) = (_mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1), _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
        for (bi, b) in row.as_chunks::<22>().0.iter().enumerate() {
            let qh = _mm_set1_epi32(i32::from_le_bytes([b[2], b[3], b[4], b[5]]));
            // 0x10 where the element's qh bit is set.
            let h = |s: __m128i| _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qh, s), bit), bit), b16);
            let q = _mm_loadu_si128(b.as_ptr().add(6) as *const __m128i);
            let lo = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(q, m4), h(s01)), b16);
            let hi = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(q, 4), m4), h(s23)), b16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(b, 0)), dot32_i8(lo, hi, x.as_ptr().add(32 * bi)), acc);
        }
        hsum(acc)
    }

    /// KSIGNS_IQ2XS as 8 sign bytes (1 / -1) each, for _mm256_sign_epi8.
    const SIGN64: [i64; 128] = {
        let mut t = [0i64; 128];
        let mut i = 0;
        while i < 128 {
            let (s, mut v, mut j) = (crate::quant::KSIGNS_IQ2XS[i], 0u64, 0);
            while j < 8 {
                v |= (if (s >> j) & 1 == 1 { 0xFF } else { 1 }) << (8 * j);
                j += 1;
            }
            t[i] = v as i64;
            i += 1;
        }
        t
    };

    /// IQ2_XXS . int8 x: the signs go on x (_mm256_sign_epi8), maddubs takes the unsigned grid
    /// bytes (<= 43, so pair sums stay in i16), as llama.cpp's ggml_vec_dot_iq2_xxs_q8_K.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq2_xxs_q8(row: &[u8], x: &super::Q8) -> f32 {
        use crate::quant::IQ2XXS_GRID as G;
        let (mut acc, ones) = (_mm256_setzero_ps(), _mm256_set1_epi16(1));
        for (sb, b) in row.as_chunks::<66>().0.iter().enumerate() {
            let d = f16(b, 0);
            for ib in 0..8 {
                let q = &b[2 + 8 * ib..];
                let (a0, a1) = (u32::from_le_bytes([q[0], q[1], q[2], q[3]]), u32::from_le_bytes([q[4], q[5], q[6], q[7]]));
                let g = _mm256_set_epi64x(G[(a0 >> 24) as usize] as i64, G[(a0 >> 16 & 255) as usize] as i64, G[(a0 >> 8 & 255) as usize] as i64, G[(a0 & 255) as usize] as i64);
                let sg = _mm256_set_epi64x(SIGN64[(a1 >> 21 & 127) as usize], SIGN64[(a1 >> 14 & 127) as usize], SIGN64[(a1 >> 7 & 127) as usize], SIGN64[(a1 & 127) as usize]);
                let gi = sb * 8 + ib;
                let xv = _mm256_sign_epi8(_mm256_loadu_si256(x.q.as_ptr().add(gi * 32) as *const __m256i), sg);
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(g, xv), ones);
                let db = d * (0.5 + (a1 >> 28) as f32) * 0.25 * x.d[gi];
                acc = _mm256_fmadd_ps(_mm256_set1_ps(db), _mm256_cvtepi32_ps(p), acc);
            }
        }
        hsum(acc)
    }

    /// 32 signed weights . 32 int8 x at p, as 8 i32 lane sums in f32 (|w| on maddubs' unsigned
    /// side, w's sign on x; |w| <= 128, |x| <= 127, so pair sums stay in i16).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot32_ii(w: __m256i, p: *const i8) -> __m256 {
        let x = _mm256_loadu_si256(p as *const __m256i);
        _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w)), _mm256_set1_epi16(1)))
    }

    /// Q8_0 . int8 x.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q8_0_q8(row: &[u8], x: &super::Q8) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for (bi, b) in row.as_chunks::<34>().0.iter().enumerate() {
            let w = _mm256_loadu_si256(b.as_ptr().add(2) as *const __m256i);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(b, 0) * x.d[bi]), dot32_ii(w, x.q.as_ptr().add(32 * bi)), acc);
        }
        hsum(acc)
    }

    /// Q5_0 . int8 x: the weights decoded to int8 as dot_q5_0.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q5_0_q8(row: &[u8], x: &super::Q8) -> f32 {
        let (mut acc, m4, b16) = (_mm256_setzero_ps(), _mm_set1_epi8(15), _mm_set1_epi8(16));
        let bit = _mm_set1_epi64x(0x8040201008040201u64 as i64);
        let (s01, s23) = (_mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1), _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
        for (bi, b) in row.as_chunks::<22>().0.iter().enumerate() {
            let qh = _mm_set1_epi32(i32::from_le_bytes([b[2], b[3], b[4], b[5]]));
            let h = |s: __m128i| _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qh, s), bit), bit), b16);
            let q = _mm_loadu_si128(b.as_ptr().add(6) as *const __m128i);
            let lo = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(q, m4), h(s01)), b16);
            let hi = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(q, 4), m4), h(s23)), b16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(b, 0) * x.d[bi]), dot32_ii(_mm256_set_m128i(hi, lo), x.q.as_ptr().add(32 * bi)), acc);
        }
        hsum(acc)
    }

    /// 8 bytes at p, zero-extended to 8 x i32.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn u8x8(p: *const u8) -> __m256i {
        _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q4_k(row: &[u8], x: &[f32]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let m4 = _mm256_set1_epi32(0xF);
        for (sb, b) in row.as_chunks::<144>().0.iter().enumerate() {
            let (d, dmin) = (f16(b, 0), f16(b, 2));
            let (sc, qs) = (&b[4..16], &b[16..144]);
            let xb = x.as_ptr().add(sb * 256);
            for j in 0..4 {
                let (s1, m1) = crate::quant::scale_min_k4(2 * j, sc);
                let (s2, m2) = crate::quant::scale_min_k4(2 * j + 1, sc);
                let (mut lo, mut hi) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                let mut xs = _mm256_setzero_ps();
                for g in 0..4 {
                    let v = u8x8(qs.as_ptr().add(32 * j + 8 * g));
                    let (xl, xh) = (_mm256_loadu_ps(xb.add(64 * j + 8 * g)), _mm256_loadu_ps(xb.add(64 * j + 32 + 8 * g)));
                    lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(v, m4)), xl, lo);
                    hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(v, 4)), xh, hi);
                    xs = _mm256_fmadd_ps(_mm256_set1_ps(dmin * m1 as f32), xl, xs);
                    xs = _mm256_fmadd_ps(_mm256_set1_ps(dmin * m2 as f32), xh, xs);
                }
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d * s1 as f32), lo, acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d * s2 as f32), hi, acc);
                acc = _mm256_sub_ps(acc, xs);
            }
        }
        hsum(acc)
    }

    /// Q4_K against N rows: each 8-weight group is dequantized once (w = d*s*q - dmin*m) and FMA'd into every row.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q4_k_n<const N: usize>(row: &[u8], x: &[&[f32]], out: &mut [f32]) {
        let mut acc = [_mm256_setzero_ps(); N];
        let m4 = _mm256_set1_epi32(0xF);
        for (sb, b) in row.as_chunks::<144>().0.iter().enumerate() {
            let (d, dmin) = (f16(b, 0), f16(b, 2));
            let (sc, qs) = (&b[4..16], &b[16..144]);
            for j in 0..4 {
                let (s1, m1) = crate::quant::scale_min_k4(2 * j, sc);
                let (s2, m2) = crate::quant::scale_min_k4(2 * j + 1, sc);
                let (a1, b1) = (_mm256_set1_ps(d * s1 as f32), _mm256_set1_ps(dmin * m1 as f32));
                let (a2, b2) = (_mm256_set1_ps(d * s2 as f32), _mm256_set1_ps(dmin * m2 as f32));
                for g in 0..4 {
                    let v = u8x8(qs.as_ptr().add(32 * j + 8 * g));
                    let wl = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(v, m4)), a1, b1);
                    let wh = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(v, 4)), a2, b2);
                    let o = sb * 256 + 64 * j + 8 * g;
                    for t in 0..N {
                        let xp = x[t].as_ptr().add(o);
                        acc[t] = _mm256_fmadd_ps(wl, _mm256_loadu_ps(xp), acc[t]);
                        acc[t] = _mm256_fmadd_ps(wh, _mm256_loadu_ps(xp.add(32)), acc[t]);
                    }
                }
            }
        }
        for t in 0..N {
            out[t] = hsum(acc[t]);
        }
    }

    /// Q6_K against N rows, each weight group dequantized once.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q6_k_n<const N: usize>(row: &[u8], x: &[&[f32]], out: &mut [f32]) {
        let mut acc = [_mm256_setzero_ps(); N];
        let (m4, m3, k32) = (_mm256_set1_epi32(0xF), _mm256_set1_epi32(3), _mm256_set1_epi32(32));
        for (sb, b) in row.as_chunks::<210>().0.iter().enumerate() {
            let d = f16(b, 208);
            for n in 0..2 {
                let (ql, qh, sc) = (b.as_ptr().add(64 * n), b.as_ptr().add(128 + 32 * n), &b[192 + 8 * n..200 + 8 * n]);
                for l in (0..32).step_by(8) {
                    let is = l / 16;
                    let (a, c, h) = (u8x8(ql.add(l)), u8x8(ql.add(l + 32)), u8x8(qh.add(l)));
                    let q = [
                        _mm256_or_si256(_mm256_and_si256(a, m4), _mm256_slli_epi32(_mm256_and_si256(h, m3), 4)),
                        _mm256_or_si256(_mm256_and_si256(c, m4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 2), m3), 4)),
                        _mm256_or_si256(_mm256_srli_epi32(a, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 4), m3), 4)),
                        _mm256_or_si256(_mm256_srli_epi32(c, 4), _mm256_slli_epi32(_mm256_srli_epi32(h, 6), 4)),
                    ];
                    for (k, qk) in q.iter().enumerate() {
                        let w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(*qk, k32)), _mm256_set1_ps(d * (sc[is + 2 * k] as i8) as f32));
                        let o = sb * 256 + 128 * n + l + 32 * k;
                        for t in 0..N {
                            acc[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x[t].as_ptr().add(o)), acc[t]);
                        }
                    }
                }
            }
        }
        for t in 0..N {
            out[t] = hsum(acc[t]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q6_k(row: &[u8], x: &[f32]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let (m4, m3, k32) = (_mm256_set1_epi32(0xF), _mm256_set1_epi32(3), _mm256_set1_epi32(32));
        for (sb, b) in row.as_chunks::<210>().0.iter().enumerate() {
            let d = f16(b, 208);
            for n in 0..2 {
                let (ql, qh, sc) = (b.as_ptr().add(64 * n), b.as_ptr().add(128 + 32 * n), &b[192 + 8 * n..200 + 8 * n]);
                let xb = x.as_ptr().add(sb * 256 + 128 * n);
                for l in (0..32).step_by(8) {
                    let is = l / 16;
                    let (a, c, h) = (u8x8(ql.add(l)), u8x8(ql.add(l + 32)), u8x8(qh.add(l)));
                    let q = [
                        _mm256_or_si256(_mm256_and_si256(a, m4), _mm256_slli_epi32(_mm256_and_si256(h, m3), 4)),
                        _mm256_or_si256(_mm256_and_si256(c, m4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 2), m3), 4)),
                        _mm256_or_si256(_mm256_srli_epi32(a, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 4), m3), 4)),
                        _mm256_or_si256(_mm256_srli_epi32(c, 4), _mm256_slli_epi32(_mm256_srli_epi32(h, 6), 4)),
                    ];
                    for (k, qk) in q.iter().enumerate() {
                        let qf = _mm256_cvtepi32_ps(_mm256_sub_epi32(*qk, k32));
                        let p = _mm256_mul_ps(qf, _mm256_loadu_ps(xb.add(l + 32 * k)));
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (sc[is + 2 * k] as i8) as f32), p, acc);
                    }
                }
            }
        }
        hsum(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    /// Deterministic pseudo-random bytes with every f16 scale field set to a sane value.
    fn blocks(ty: GgmlType, n_blocks: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut b: Vec<u8> = (0..n_blocks * if ty == GgmlType::Q4_K { 144 } else { 210 })
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s as u8
            })
            .collect();
        let d = half::f16::from_f32(0.0123).to_le_bytes();
        for blk in b.chunks_mut(if ty == GgmlType::Q4_K { 144 } else { 210 }) {
            if ty == GgmlType::Q4_K {
                blk[0..2].copy_from_slice(&d);
                blk[2..4].copy_from_slice(&half::f16::from_f32(0.0071).to_le_bytes());
            } else {
                blk[208..210].copy_from_slice(&d);
            }
        }
        b
    }

    #[test]
    fn dots_match_dequant_reference() {
        for ty in [GgmlType::Q4_K, GgmlType::Q6_K] {
            let row = blocks(ty, 8, 7);
            let x: Vec<f32> = (0..2048).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
            let mut w = vec![0f32; 2048];
            dequant_row(ty, &row, &mut w);
            let want: f64 = w.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
            let got = dot(ty, &row, &x) as f64;
            assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "{ty:?}: {got} vs {want}");
        }
        // Multi-row dots agree with the single-row ones for 1..=5 rows.
        for ty in [GgmlType::Q4_K, GgmlType::Q6_K] {
            let row = blocks(ty, 8, 11);
            let xr: Vec<Vec<f32>> = (0..5).map(|t| (0..2048).map(|i| ((i * 37 + t * 11) % 101) as f32 / 50.0 - 1.0).collect()).collect();
            for n in 1..=5 {
                let xs: Vec<&[f32]> = xr[..n].iter().map(|v| v.as_slice()).collect();
                let mut got = vec![0f32; n];
                dots(ty, &row, &xs, &mut got);
                for (t, g) in got.iter().enumerate() {
                    let want = dot(ty, &row, xs[t]);
                    assert!((g - want).abs() <= 1e-4 * want.abs().max(1.0), "{ty:?} n={n} t={t}: {g} vs {want}");
                }
            }
        }
        // Q2_0: 32 blocks of f16 d + 16 code bytes.
        let row: Vec<u8> = (0..32).flat_map(|b| half::f16::from_f32(0.01 * (b + 1) as f32).to_le_bytes().into_iter().chain((0..16).map(move |i| (b * 16 + i) as u8 * 37))).collect();
        let x: Vec<f32> = (0..2048).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let mut w = vec![0f32; 2048];
        dequant_row(GgmlType::Q2_0, &row, &mut w);
        let want: f64 = w.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
        let got = dot(GgmlType::Q2_0, &row, &x) as f64;
        assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "Q2_0: {got} vs {want}");
        // IQ2_XXS: 8 blocks of f16 d + 64 bytes (grid indices, sign / scale words).
        let row: Vec<u8> = (0..8u32).flat_map(|b| half::f16::from_f32(0.003 * (b + 1) as f32).to_le_bytes().into_iter().chain((0..64u32).map(move |i| ((b * 64 + i).wrapping_mul(2654435761) >> 13) as u8))).collect();
        let mut w = vec![0f32; 2048];
        dequant_row(GgmlType::IQ2_XXS, &row, &mut w);
        let want: f64 = w.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
        let got = dot(GgmlType::IQ2_XXS, &row, &x) as f64;
        assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "IQ2_XXS: {got} vs {want}");
        // int8 x: the AVX2 sums as the f32 fallback's, and near the f32 dot (x rounding).
        let xq = quant_q8(&x);
        let mut q8 = [0f32];
        dots_q8(GgmlType::IQ2_XXS, &row, &[&xq], &mut q8);
        let xd: Vec<f32> = xq.q.iter().enumerate().map(|(i, q)| *q as f32 * xq.d[i / 32]).collect();
        let want_q: f64 = w.iter().zip(&xd).map(|(a, b)| *a as f64 * *b as f64).sum();
        assert!((q8[0] as f64 - want_q).abs() <= 1e-4 * want_q.abs().max(1.0), "IQ2_XXS q8: {} vs {want_q}", q8[0]);
        assert!((q8[0] as f64 - want).abs() <= 1e-2 * want.abs().max(1.0), "IQ2_XXS q8 vs f32: {} vs {want}", q8[0]);
        // Flash-Next experts: IQ2_S (256 / 82 B), IQ4_NL (32 / 18 B), Q5_0 (32 / 22 B); f16 d first.
        for (ty, n, bb) in [(GgmlType::IQ2_S, 256, 82), (GgmlType::IQ4_NL, 32, 18), (GgmlType::Q5_0, 32, 22)] {
            let row: Vec<u8> = (0..2048 / n as u32).flat_map(|b| half::f16::from_f32(0.003 * (b % 7 + 1) as f32).to_le_bytes().into_iter().chain((0..bb as u32 - 2).map(move |i| ((b * 97 + i).wrapping_mul(2654435761) >> 13) as u8))).collect();
            dequant_row(ty, &row, &mut w);
            let want: f64 = w.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
            let got = dot(ty, &row, &x) as f64;
            assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "{ty:?}: {got} vs {want}");
        }
        // Nemotron 3 Nano's CPU experts on int8 x: Q5_0, Q8_0 (32 / 34 B, int8 levels incl. -128).
        for (ty, bb) in [(GgmlType::Q5_0, 22), (GgmlType::Q8_0, 34)] {
            let row: Vec<u8> = (0..64u32).flat_map(|b| half::f16::from_f32(0.003 * (b % 7 + 1) as f32).to_le_bytes().into_iter().chain((0..bb - 2).map(move |i| ((b * 97 + i).wrapping_mul(2654435761) >> 13) as u8))).collect();
            dequant_row(ty, &row, &mut w);
            let want_q: f64 = w.iter().zip(&xd).map(|(a, b)| *a as f64 * *b as f64).sum();
            dots_q8(ty, &row, &[&xq], &mut q8);
            assert!((q8[0] as f64 - want_q).abs() <= 1e-4 * want_q.abs().max(1.0), "{ty:?} q8: {} vs {want_q}", q8[0]);
        }
    }

    /// Qwen3.8's dense FFN (Q4_K gate/up, Q6_K down, 5120 x 17408) on the CPU, 1-8 rows
    /// (decode, MTP verify; past 4 rows the f32 dots are issue-bound, not RAM-bound): GB/s against a plain read of the same bytes.
    #[test]
    #[ignore = "timing"]
    fn bench_q4_k_dense_ffn() {
        let (e, ff) = (5120, 17408);
        let ws: Vec<[Vec<u8>; 3]> = (0..8u64).map(|k| [blocks(GgmlType::Q4_K, e * ff / 256, 3 * k + 1), blocks(GgmlType::Q4_K, e * ff / 256, 3 * k + 2), blocks(GgmlType::Q6_K, e * ff / 256, 3 * k + 3)]).collect();
        let h: Vec<f32> = (0..8 * e).map(|i| ((i * 13 % 29) as f32 - 14.0) / 140.0).collect();
        let mut out = vec![0f32; 8 * e];
        let bytes: usize = ws[0].iter().map(|b| b.len()).sum();
        for rows in [1usize, 4, 6, 8] {
            let t0 = std::time::Instant::now();
            for it in 0..24 {
                let w = &ws[it % 8];
                let job = ExpertJob { w: [&w[0], &w[1], &w[2]], ty: [GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q6_K], bias: None, rows: (0..rows).map(|r| (r, 1.0)).collect(), down_had: None };
                moe(&[job], &h, e, ff, crate::qwen3moe::Glu::Silu, &mut out);
            }
            let us = t0.elapsed().as_micros() as f64 / 24.0;
            println!("q4_k dense ffn x {rows} rows: {:.1} ms/layer, {:.1} GB/s", us / 1e3, bytes as f64 / us / 1e3);
        }
        let t0 = std::time::Instant::now();
        let mut tot = 0u64;
        for it in 0..24 {
            tot += ws[it % 8].iter().map(|b| b.par_chunks(1 << 16).map(|c| c.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).fold(0u64, u64::wrapping_add)).reduce(|| 0, u64::wrapping_add)).fold(0, u64::wrapping_add);
        }
        let us = t0.elapsed().as_micros() as f64 / 24.0;
        println!("read: {:.1} ms/layer, {:.1} GB/s ({tot})", us / 1e3, bytes as f64 / us / 1e3);
    }

    /// Bonsai's dense FFN (Q2_0, 5120 x 17408) on the CPU, one token: GB/s against the ~27 GB/s read roof.
    #[test]
    #[ignore = "timing"]
    fn bench_q2_0_dense_ffn() {
        let (e, ff) = (5120, 17408);
        let q2 = |n: usize, seed: u8| -> Vec<u8> { (0..n / 64).flat_map(|b| [0x00, 0x20].into_iter().chain((0..16).map(move |i| (b as u8).wrapping_mul(31) ^ (i as u8 * 7) ^ seed))).collect() };
        let ws: Vec<[Vec<u8>; 3]> = (0..8).map(|k| [q2(e * ff, 3 * k), q2(e * ff, 3 * k + 1), q2(e * ff, 3 * k + 2)]).collect();
        let h: Vec<f32> = (0..e).map(|i| ((i * 13 % 29) as f32 - 14.0) / 140.0).collect();
        let mut out = vec![0f32; e];
        let t0 = std::time::Instant::now();
        for it in 0..24 {
            let w = &ws[it % 8];
            let job = ExpertJob { w: [&w[0], &w[1], &w[2]], ty: [GgmlType::Q2_0; 3], bias: None, rows: vec![(0, 1.0)], down_had: None };
            moe(&[job], &h, e, ff, crate::qwen3moe::Glu::Silu, &mut out);
        }
        let us = t0.elapsed().as_micros() as f64 / 24.0;
        let bytes: usize = ws[0].iter().map(|b| b.len()).sum();
        println!("q2_0 dense ffn: {us:.0} us/layer, {:.1} GB/s", bytes as f64 / us / 1e3);
    }

    #[test]
    fn moe_matches_reference_ffn() {
        let (e, ff) = (256, 512);
        let gw = blocks(GgmlType::Q4_K, ff, 1);
        let uw = blocks(GgmlType::Q4_K, ff, 2);
        let dw = blocks(GgmlType::Q6_K, e * 2, 3);
        let h: Vec<f32> = (0..3 * e).map(|i| ((i * 13 % 29) as f32 - 14.0) / 14.0).collect();
        let job = ExpertJob { w: [&gw, &uw, &dw], ty: [GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q6_K], bias: None, rows: vec![(0, 0.5), (2, 0.25)], down_had: None };
        let mut out = vec![1f32; 3 * e];
        moe(&[job], &h, e, ff, crate::qwen3moe::Glu::Silu, &mut out);
        // Reference: dequantize everything, plain f64 loops.
        let deq = |ty, w: &[u8], rows: usize, k: usize| {
            let mut m = vec![0f32; rows * k];
            for (r, o) in m.chunks_mut(k).enumerate() {
                dequant_row(ty, &w[r * w.len() / rows..(r + 1) * w.len() / rows], o);
            }
            m
        };
        let (g, u, d) = (deq(GgmlType::Q4_K, &gw, ff, e), deq(GgmlType::Q4_K, &uw, ff, e), deq(GgmlType::Q6_K, &dw, e, ff));
        for (r, wgt) in [(0usize, 0.5f64), (1, 0.0), (2, 0.25)] {
            let x = &h[r * e..(r + 1) * e];
            let mv = |m: &[f32], i: usize, k: usize, v: &[f64]| (0..k).map(|c| m[i * k + c] as f64 * v[c]).sum::<f64>();
            let xd: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let a: Vec<f64> = (0..ff).map(|i| { let (gt, ut) = (mv(&g, i, e, &xd), mv(&u, i, e, &xd)); gt / (1.0 + (-gt).exp()) * ut }).collect();
            for i in 0..e {
                let want = 1.0 + wgt * mv(&d, i, ff, &a);
                let got = out[r * e + i] as f64;
                assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "row {r} col {i}: {got} vs {want}");
            }
        }
    }

    /// Flash-Next's decode experts (2560 x 640: IQ2_S gate/up, IQ4_NL down), 3 (decode's CPU share) and 10 per layer: GB/s
    /// against a plain read of the same bytes.
    #[test]
    #[ignore = "timing"]
    fn bench_flash_next_experts() {
        let (e, ff, n_ex) = (2560, 640, 200);
        for per in [3usize, 10] {
            let raw = |n: usize, bb: usize, seed: u64| -> Vec<u8> {
                let mut s = seed | 1;
                let mut v: Vec<u8> = (0..n * bb).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s as u8 }).collect();
                v.chunks_mut(bb).for_each(|b| b[..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes()));
                v
            };
            let ws: Vec<[Vec<u8>; 3]> = (0..n_ex as u64).map(|k| [raw(ff * e / 256, 82, 3 * k + 1), raw(ff * e / 256, 82, 3 * k + 2), raw(e * ff / 32, 18, 3 * k + 3)]).collect();
            let h: Vec<f32> = (0..e).map(|i| ((i * 13 % 29) as f32 - 14.0) / 140.0).collect();
            let mut out = vec![0f32; e];
            let bytes: usize = ws[0].iter().map(|b| b.len()).sum::<usize>() * per;
            let iters = 200;
            let t0 = std::time::Instant::now();
            for it in 0..iters {
                let jobs: Vec<ExpertJob> = (0..per)
                    .map(|j| {
                        let w = &ws[(it * per + j) % n_ex];
                        ExpertJob { w: [&w[0], &w[1], &w[2]], ty: [GgmlType::IQ2_S, GgmlType::IQ2_S, GgmlType::IQ4_NL], bias: None, rows: vec![(0, 0.1)], down_had: None }
                    })
                    .collect();
                moe(&jobs, &h, e, ff, crate::qwen3moe::Glu::Silu, &mut out);
            }
            let us = t0.elapsed().as_micros() as f64 / iters as f64;
            println!("flash-next moe {per} experts x 1 row: {us:.0} us/layer, {:.1} GB/s", bytes as f64 / us / 1e3);
            // As in decode: the pool idles ~0.5 ms between layers (attention on the GPU).
            let mut cold = std::time::Duration::ZERO;
            for it in 0..iters {
                std::thread::sleep(std::time::Duration::from_micros(500));
                let jobs: Vec<ExpertJob> = (0..per)
                    .map(|j| {
                        let w = &ws[(it * per + j) % n_ex];
                        ExpertJob { w: [&w[0], &w[1], &w[2]], ty: [GgmlType::IQ2_S, GgmlType::IQ2_S, GgmlType::IQ4_NL], bias: None, rows: vec![(0, 0.1)], down_had: None }
                    })
                    .collect();
                let t0 = std::time::Instant::now();
                moe(&jobs, &h, e, ff, crate::qwen3moe::Glu::Silu, &mut out);
                cold += t0.elapsed();
            }
            let us = cold.as_micros() as f64 / iters as f64;
            println!("  after 0.5 ms idle: {us:.0} us/layer, {:.1} GB/s", bytes as f64 / us / 1e3);
            let t0 = std::time::Instant::now();
            let mut tot = 0u64;
            for it in 0..iters {
                tot += (0..per).into_par_iter().map(|j| ws[(it * per + j) % n_ex].iter().map(|b| b.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).fold(0u64, u64::wrapping_add)).fold(0, u64::wrapping_add)).reduce(|| 0, u64::wrapping_add);
            }
            let us = t0.elapsed().as_micros() as f64 / iters as f64;
            println!("read: {us:.0} us/layer, {:.1} GB/s ({tot})", bytes as f64 / us / 1e3);
        }
    }

    /// `cargo test --release --lib cpu_moe::tests::bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_moe_vs_bandwidth() {
        let (e, ff, n_ex, per) = (2048, 768, 64, 10);
        let ws: Vec<[Vec<u8>; 3]> = (0..n_ex as u64)
            .map(|k| [blocks(GgmlType::Q4_K, ff * e / 256, 3 * k + 1), blocks(GgmlType::Q4_K, ff * e / 256, 3 * k + 2), blocks(GgmlType::Q6_K, e * ff / 256, 3 * k + 3)])
            .collect();
        let h: Vec<f32> = (0..8 * e).map(|i| ((i * 13 % 29) as f32 - 14.0) / 140.0).collect();
        let mut out = vec![0f32; 8 * e];
        for rows in [1usize, 2] {
            let t0 = std::time::Instant::now();
            let iters = 60;
            for it in 0..iters {
                let jobs: Vec<ExpertJob> = (0..per)
                    .map(|j| {
                        let w = &ws[(it * per + j) % n_ex];
                        ExpertJob { w: [&w[0], &w[1], &w[2]], ty: [GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q6_K], bias: None, rows: (0..rows).map(|r| ((j + r) % 4, 0.1)).collect(), down_had: None }
                    })
                    .collect();
                moe(&jobs, &h, e, ff, crate::qwen3moe::Glu::Silu, &mut out);
            }
            let us = t0.elapsed().as_micros() as f64 / iters as f64;
            let bytes: usize = ws[0].iter().map(|b| b.len()).sum::<usize>() * per;
            println!("moe {per} experts x {rows} rows: {us:.0} us/call, {:.1} GB/s", bytes as f64 / us / 1e3);
        }
        // Qwen4 decode: ff 512, all Q4_K, a few misses a layer.
        let q4: Vec<[Vec<u8>; 3]> = (0..n_ex as u64).map(|k| [0, 1, 2].map(|m| blocks(GgmlType::Q4_K, 512 * e / 256, 3 * k + m))).collect();
        for per in [1usize, 2, 3] {
            let iters = 600;
            let t0 = std::time::Instant::now();
            for it in 0..iters {
                let jobs: Vec<ExpertJob> = (0..per)
                    .map(|j| {
                        let w = &q4[(it * per + j) % n_ex];
                        ExpertJob { w: [&w[0], &w[1], &w[2]], ty: [GgmlType::Q4_K; 3], bias: None, rows: vec![(0, 0.1)], down_had: None }
                    })
                    .collect();
                moe(&jobs, &h, e, 512, crate::qwen3moe::Glu::Silu, &mut out);
            }
            let us = t0.elapsed().as_micros() as f64 / iters as f64;
            let bytes: usize = q4[0].iter().map(|b| b.len()).sum::<usize>() * per;
            println!("qwen4 {per} experts: {:.0} us/expert, {:.1} GB/s", us / per as f64, bytes as f64 / us / 1e3);
        }
        let t0 = std::time::Instant::now();
        let mut tot = 0u64;
        for it in 0..60 {
            tot += (0..per).into_par_iter().map(|j| ws[(it * per + j) % n_ex].iter().map(|b| b.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).fold(0u64, u64::wrapping_add)).fold(0, u64::wrapping_add)).reduce(|| 0, u64::wrapping_add);
        }
        let us = t0.elapsed().as_micros() as f64 / 60.0;
        let bytes: usize = ws[0].iter().map(|b| b.len()).sum::<usize>() * per;
        println!("read {per} experts: {us:.0} us/call, {:.1} GB/s ({tot})", bytes as f64 / us / 1e3);
    }
}
