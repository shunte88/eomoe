//! Memory-mapped GGUF (v2/v3) reader: metadata, tensor index, zero-copy tensor bytes.

use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    /// Ternary-in-2-bit (Bonsai 2.5): 64 per block, f16 d, code q in 0..4 -> (q - 1) * d.
    Q2_0,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
    BF16,
    MXFP4,
    /// 2.06 bpw: 256 per block, f16 d + 32 u16 (8-weight E8-lattice grid index, signs, 4-bit scale).
    IQ2_XXS,
    /// 64 per block: four UE4M3 scales (one per 16) + 32 bytes of E2M1 nibbles.
    NVFP4,
    /// 32 per block: f16 d + 16 bytes of nibbles indexing a fixed non-linear 16-value table.
    IQ4_NL,
    /// 32 per block: f16 d, u32 of 5th bits, 16 bytes of low nibbles; q - 16.
    Q5_0,
    /// 32 per block: f16 d, f16 m, u32 of 5th bits, 16 bytes of low nibbles; d q + m.
    Q5_1,
    /// 2.5625 bpw: 256 per block, f16 d, 32 grid-low bytes, 32 sign bytes, 8 qh (grid bits 8-9), 8 x 2 4-bit scales.
    IQ2_S,
    /// 4.25 bpw: 256 per block, f16 d, 6-bit scale per 32 (u16 high 2-bit pairs + 4 low-nibble bytes), IQ4_NL nibbles.
    IQ4_XS,
    /// 3.4375 bpw: 256 per block, f16 d, 64 grid-low bytes, 8 qh (grid bit 8), 32 sign bytes, 4 x 2 4-bit scales.
    IQ3_S,
}

impl GgmlType {
    fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            42 => Self::Q2_0,
            8 => Self::Q8_0,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            30 => Self::BF16,
            39 => Self::MXFP4,
            16 => Self::IQ2_XXS,
            40 => Self::NVFP4,
            20 => Self::IQ4_NL,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            22 => Self::IQ2_S,
            23 => Self::IQ4_XS,
            21 => Self::IQ3_S,
            _ => return None,
        })
    }
    /// (elements per block, bytes per block)
    pub fn block(self) -> (u64, u64) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 | Self::IQ4_NL => (32, 18),
            Self::Q2_0 => (64, 18),
            Self::Q8_0 => (32, 34),
            Self::Q4_K => (256, 144),
            Self::Q5_K => (256, 176),
            Self::Q6_K => (256, 210),
            Self::IQ2_XXS => (256, 66),
            Self::NVFP4 => (64, 36),
            Self::MXFP4 => (32, 17),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::IQ2_S => (256, 82),
            Self::IQ4_XS => (256, 136),
            Self::IQ3_S => (256, 110),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the contiguous (row) dimension.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Absolute byte offset into its shard file.
    pub offset: usize,
    /// Shard holding the data (0 unless the model is a split GGUF).
    pub file: usize,
    pub size: usize,
}

impl TensorInfo {
    pub fn row_bytes(&self) -> usize {
        let (be, bb) = self.ty.block();
        (self.dims[0] / be * bb) as usize
    }

    /// Rows [r0, r1) of a 2-D tensor, as a tensor of its own.
    pub fn rows(&self, r0: usize, r1: usize) -> TensorInfo {
        let rb = self.row_bytes();
        TensorInfo { dims: vec![self.dims[0], (r1 - r0) as u64], offset: self.offset + r0 * rb, size: (r1 - r0) * rb, ..self.clone() }
    }
}

pub struct Gguf {
    mmaps: Vec<Mmap>,
    pub version: u32,
    pub meta: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    /// LoRA deltas by base tensor name (attach_lora), merged into the weights at GPU upload.
    pub lora: HashMap<String, Lora>,
}

/// A LoRA pair for one base matrix (n rows of k): delta = B A, A r rows of k, B n rows of r,
/// with the scale folded into B.
pub struct Lora {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub r: usize,
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

type Res<T> = Result<T, String>;

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.b.len()).ok_or("GGUF truncated")?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Res<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Res<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn str(&mut self) -> Res<String> {
        let n = self.u64()? as usize;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|e| format!("GGUF string not UTF-8: {e}"))
    }
    fn value(&mut self, ty: u32) -> Res<Value> {
        let le = |s: &[u8]| {
            let mut a = [0u8; 8];
            a[..s.len()].copy_from_slice(s);
            a
        };
        Ok(match ty {
            0 => Value::U64(self.take(1)?[0] as u64),
            1 => Value::I64(self.take(1)?[0] as i8 as i64),
            2 => Value::U64(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64),
            3 => Value::I64(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            4 => Value::U64(self.u32()? as u64),
            5 => Value::I64(self.u32()? as i32 as i64),
            6 => Value::F64(f32::from_le_bytes(self.take(4)?.try_into().unwrap()) as f64),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.str()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(le(self.take(8)?))),
            12 => Value::F64(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            t => return Err(format!("unknown GGUF value type {t}")),
        })
    }
}

impl Gguf {
    /// Opens a GGUF; for a split one (NAME-00001-of-0000N.gguf, any shard given) every shard,
    /// with metadata from the first.
    pub fn open(path: impl AsRef<Path>) -> Res<Self> {
        let path = path.as_ref();
        let (mmap, version, mut meta, mut tensors) = shard(path, 0)?;
        let n = match meta.get("split.count") {
            Some(Value::U64(n)) => *n as usize,
            _ => 1,
        };
        let mut mmaps = vec![mmap];
        if n > 1 {
            let name = path.file_name().and_then(|f| f.to_str()).unwrap_or_default();
            let tail = format!("-of-{n:05}.gguf");
            let stem = name.strip_suffix(&tail).and_then(|s| s.rsplit_once('-')).map(|(stem, _)| stem);
            let stem = stem.ok_or_else(|| format!("{}: split GGUF not named NAME-00001{tail}", path.display()))?;
            let at = |i: usize| path.with_file_name(format!("{stem}-{i:05}{tail}"));
            let (m0, _, meta0, t0) = shard(&at(1), 0)?;
            (mmaps, meta, tensors) = (vec![m0], meta0, t0);
            for i in 2..=n {
                let (m, _, _, t) = shard(&at(i), i - 1)?;
                mmaps.push(m);
                tensors.extend(t);
            }
        }
        let index = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        let g = Self { mmaps, version, meta, tensors, index, lora: HashMap::new() };
        // Per-token row gathers (the qwen4exp engram, 28.8 GB on NVMe for Flash-Next,
        // also Qwen4-35B-A3B): rows of a few hundred bytes would otherwise fault in 128 KiB of readahead each.
        if let Some(t) = g.tensor("per_layer_token_embd.weight") {
            #[cfg(unix)]
            let _ = g.mmaps[t.file].advise_range(memmap2::Advice::Random, t.offset, t.size);
        }
        Ok(g)
    }

    /// Attaches a llama.cpp LoRA adapter GGUF (convert_lora_to_gguf.py) at a user scale, as
    /// llama.cpp's --lora-scaled: delta = scale * alpha / r * B A (scale alone with no alpha).
    /// Routed-expert (`_exps`) tensors are refused.
    pub fn attach_lora(&mut self, path: impl AsRef<Path>, scale: f32) -> Res<()> {
        let path = path.as_ref();
        let ad = Gguf::open(path)?;
        let e = |m: String| format!("{}: {m}", path.display());
        if ad.str("general.type") != Some("adapter") || ad.str("adapter.type") != Some("lora") {
            return Err(e("not a LoRA adapter GGUF".into()));
        }
        if ad.str("general.architecture") != self.str("general.architecture") {
            let arch = |g: &Gguf| g.str("general.architecture").unwrap_or("?").to_string();
            return Err(e(format!("adapter for {}, model is {}", arch(&ad), arch(self))));
        }
        if ad.meta.contains_key("adapter.alora.invocation_tokens") {
            return Err(e("aLoRA (applied after invocation tokens) is not supported".into()));
        }
        // As llama.cpp: every tensor is half of a lora_a / lora_b pair.
        for t in &ad.tensors {
            let partner = match t.name.rsplit_once('.') {
                Some((b, "lora_a")) => format!("{b}.lora_b"),
                Some((b, "lora_b")) => format!("{b}.lora_a"),
                _ => return Err(e(format!("{}: not a lora_a / lora_b tensor", t.name))),
            };
            if ad.tensor(&partner).is_none() {
                return Err(e(format!("{}: no {partner}", t.name)));
            }
        }
        let alpha = ad.f64("adapter.lora.alpha").unwrap_or(0.0) as f32;
        let f32s = |t: &TensorInfo| {
            let mut v = vec![0f32; t.dims.iter().product::<u64>() as usize];
            crate::quant::dequant_row(t.ty, ad.data(t), &mut v);
            v
        };
        // Qwen4 bases fuse [attn_qkv | attn_gate] and [ssm_beta | ssm_alpha], but llama.cpp's
        // converter writes LoRAs for the halves: the first half's rows come first, the second's last.
        const FUSED: [(&str, &str, &str); 2] = [("attn_qkv_gate", "attn_qkv", "attn_gate"), ("ssm_beta_alpha", "ssm_beta", "ssm_alpha")];
        // Per base matrix: (first row, a, b with the scale folded in, r, rows) of each part.
        type Part = (u64, Vec<f32>, Vec<f32>, u64, u64);
        let mut parts: HashMap<String, Vec<Part>> = HashMap::new();
        for ta in &ad.tensors {
            let Some(name) = ta.name.strip_suffix(".lora_a") else { continue };
            let tb = ad.tensor(&format!("{name}.lora_b")).unwrap();
            let half = || {
                FUSED.iter().find_map(|(f, h0, h1)| {
                    let fused = |h: &str| name.strip_suffix(&format!("{h}.weight")).map(|p| format!("{p}{f}.weight"));
                    fused(h0).map(|b| (b, false)).or_else(|| fused(h1).map(|b| (b, true)))
                })
            };
            let (base, last) = if self.tensor(name).is_some() { (name.to_string(), false) } else { half().filter(|(b, _)| self.tensor(b).is_some()).ok_or_else(|| e(format!("{name}: not in the model")))? };
            let w = self.tensor(&base).unwrap();
            if base.contains("_exps") || base.starts_with("token_embd") {
                // token_embd: llama.cpp stores it transposed, and a tied LM head would get it half-way.
                return Err(e(format!("{base}: LoRA on routed experts or the token embedding is not supported")));
            }
            if !w.dims[0].is_multiple_of(32) {
                return Err(e(format!("{base}: rows of {} are not whole Q8_0 blocks", w.dims[0])));
            }
            let ok = |t: GgmlType| matches!(t, GgmlType::F16 | GgmlType::F32 | GgmlType::BF16 | GgmlType::Q8_0);
            if !ok(ta.ty) || !ok(tb.ty) {
                return Err(e(format!("{name}: LoRA type {:?}/{:?}, want F16, BF16, F32 or Q8_0", ta.ty, tb.ty)));
            }
            let r = ta.dims.get(1).copied().unwrap_or(0);
            let rows = tb.dims.get(1).copied().unwrap_or(0);
            // A half must have exactly its rows: z is ssm.inner_size wide, beta and alpha are equal halves.
            let n = w.dims[1];
            let cut = if base == name { Some(n) } else if base.ends_with("attn_qkv_gate.weight") {
                self.u64(&format!("{}.ssm.inner_size", self.str("general.architecture").unwrap_or("?"))).and_then(|z| n.checked_sub(z))
            } else { Some(n / 2) };
            let fits = cut.is_some_and(|c| rows == if last { n - c } else { c });
            if w.dims.len() != 2 || ta.dims != [w.dims[0], r] || tb.dims != [r, rows] || !fits {
                return Err(e(format!("{name}: shapes a {:?} b {:?} do not fit {:?}", ta.dims, tb.dims, w.dims)));
            }
            let s = if alpha != 0.0 { scale * alpha / r as f32 } else { scale };
            let b = f32s(tb).into_iter().map(|v| v * s).collect();
            parts.entry(base).or_default().push((if last { w.dims[1] - rows } else { 0 }, f32s(ta), b, r, rows));
        }
        // One LoRA per base matrix: halves fold block-diagonally, A stacked, B side by side.
        for (base, mut ps) in parts {
            ps.sort_by_key(|p| p.0);
            let n = self.tensor(&base).unwrap().dims[1];
            if ps.windows(2).any(|w| w[0].0 + w[0].4 > w[1].0) {
                return Err(e(format!("{base}: both the fused matrix and its halves have a LoRA")));
            }
            let r: u64 = ps.iter().map(|p| p.3).sum();
            let (mut a, mut b, mut c) = (vec![], vec![0f32; (n * r) as usize], 0);
            for (row0, pa, pb, pr, rows) in ps {
                a.extend(pa);
                for i in 0..rows {
                    b[((row0 + i) * r + c) as usize..][..pr as usize].copy_from_slice(&pb[(i * pr) as usize..][..pr as usize]);
                }
                c += pr;
            }
            self.lora.insert(base, Lora { a, b, r: r as usize });
        }
        if self.lora.is_empty() {
            return Err(e("no LoRA tensors".into()));
        }
        Ok(())
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        &self.mmaps[t.file][t.offset..t.offset + t.size]
    }

    /// Raw bytes of row `i`; 3-D tensors (experts) are treated as rows flattened over dims[1..].
    pub fn row(&self, t: &TensorInfo, i: usize) -> &[u8] {
        let rb = t.row_bytes();
        &self.data(t)[i * rb..(i + 1) * rb]
    }

    /// Zero-copy view of an F32 tensor.
    pub fn f32s(&self, t: &TensorInfo) -> &[f32] {
        assert_eq!(t.ty, GgmlType::F32, "{} is not F32", t.name);
        let b = self.data(t);
        // SAFETY: mmap is page-aligned and offsets are 32-byte aligned; f32 has no invalid bit patterns.
        let (pre, f, _) = unsafe { b.align_to::<f32>() };
        assert!(pre.is_empty());
        f
    }

    pub fn str(&self, k: &str) -> Option<&str> {
        match self.meta.get(k)? {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn u64(&self, k: &str) -> Option<u64> {
        match self.meta.get(k)? {
            Value::U64(v) => Some(*v),
            Value::I64(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn f64(&self, k: &str) -> Option<f64> {
        match self.meta.get(k)? {
            Value::F64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn bool(&self, k: &str) -> Option<bool> {
        match self.meta.get(k)? {
            Value::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn arr(&self, k: &str) -> Option<&[Value]> {
        match self.meta.get(k)? {
            Value::Arr(v) => Some(v),
            _ => None,
        }
    }
}

/// One GGUF file: its mapping, version, metadata and tensors (tagged with shard `file`).
type Shard = (Mmap, u32, HashMap<String, Value>, Vec<TensorInfo>);

fn shard(path: &Path, file: usize) -> Res<Shard> {
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    // SAFETY: the model file is treated as read-only for the life of the process.
    let mmap = unsafe { Mmap::map(&f) }.map_err(|e| format!("mmap {}: {e}", path.display()))?;

    let mut r = Reader { b: &mmap, pos: 0 };
    if r.take(4)? != b"GGUF" {
        return Err(format!("{}: not a GGUF file", path.display()));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let n_tensors = r.u64()? as usize;
    let n_kv = r.u64()? as usize;

    let mut meta = HashMap::new();
    for _ in 0..n_kv {
        let k = r.str()?;
        let ty = r.u32()?;
        meta.insert(k, r.value(ty)?);
    }

    let mut raw = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = r.str()?;
        let nd = r.u32()? as usize;
        let dims = (0..nd).map(|_| r.u64()).collect::<Res<Vec<_>>>()?;
        let tid = r.u32()?;
        let ty = GgmlType::from_id(tid).ok_or_else(|| format!("{name}: unsupported ggml type {tid}"))?;
        raw.push((name, dims, ty, r.u64()?));
    }

    let align = match meta.get("general.alignment") {
        Some(Value::U64(a)) => *a as usize,
        _ => 32,
    };
    let base = r.pos.div_ceil(align) * align;

    let mut tensors = Vec::with_capacity(n_tensors);
    for (name, dims, ty, off) in raw {
        let (be, bb) = ty.block();
        let n: u64 = dims.iter().product();
        if dims[0] % be != 0 {
            return Err(format!("{name}: row {} not a multiple of block {be}", dims[0]));
        }
        let size = (n / be * bb) as usize;
        let offset = base + off as usize;
        if offset + size > mmap.len() {
            return Err(format!("{name}: data past end of file"));
        }
        tensors.push(TensorInfo { name, dims, ty, offset, file, size });
    }
    Ok((mmap, version, meta, tensors))
}
