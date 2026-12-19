# Requantize an F16 LoRA adapter GGUF to Q8_0, the form Unsloth saves by default (ggml
# quantize_row_q8_0_ref: d = amax/127 as f16, q = roundf(x / d)). Pure Python, no numpy.
# Usage: python3 -I tools/lora_q8_0.py in-f16.gguf out-q8_0.gguf
# ponytail: F16 tensors and str/u32/f32/u64 keys only (what llama.cpp's converter writes); add types if an input asserts.
import struct, sys, math
def rd(f, fmt): return struct.unpack("<"+fmt, f.read(struct.calcsize("<"+fmt)))
def s(f): n, = rd(f,"Q"); return f.read(n).decode()
SZ = {4:"I",6:"f",10:"Q"}
src, dst = sys.argv[1:3]
f = open(src,"rb"); assert f.read(4) == b"GGUF"; ver, nt, nk = rd(f,"IQQ")
kv = []
for _ in range(nk):
    k = s(f); t, = rd(f,"I")
    assert t in (8, 4, 6, 10), (k, t)
    kv.append((k, t, s(f) if t == 8 else rd(f, SZ[t])[0]))
al = dict((k, v) for k, t, v in kv).get("general.alignment", 32)
ts = []
for _ in range(nt):
    n = s(f); nd, = rd(f,"I"); dims = rd(f,"Q"*nd); ty, off = rd(f,"IQ"); assert ty == 1; ts.append((n, dims, off))
base = (f.tell()+al-1)//al*al
def q8(vals):
    out = bytearray()
    for i in range(0, len(vals), 32):
        blk = vals[i:i+32]; amax = max(abs(x) for x in blk); d = amax/127; idv = 1/d if d else 0.0
        dh = struct.pack("<e", d)
        out += dh + bytes((int(math.copysign(math.floor(abs(x*idv)+0.5), x*idv)) & 0xff) for x in blk)
    return bytes(out)
datas = []
for n, dims, off in ts:
    assert dims[0] % 32 == 0, n
    c = dims[0]*dims[1]; f.seek(base+off); datas.append(q8(struct.unpack("<%de" % c, f.read(2*c))))
def ws(o, x): b = x.encode(); o.write(struct.pack("<Q", len(b)) + b)
with open(dst, "wb") as o:
    o.write(b"GGUF" + struct.pack("<IQQ", ver, nt, nk))
    for k, t, v in kv:
        ws(o, k); o.write(struct.pack("<I", t))
        ws(o, v) if t == 8 else o.write(struct.pack("<"+SZ[t], v))
    off = 0
    for (n, dims, _), d in zip(ts, datas):
        ws(o, n); o.write(struct.pack("<I", len(dims)) + struct.pack("<"+"Q"*len(dims), *dims) + struct.pack("<IQ", 8, off))
        off = (off + len(d) + al - 1)//al*al
    o.write(b"\0" * ((-o.tell()) % al))
    for d in datas:
        o.write(d); o.write(b"\0" * ((-len(d)) % al))
print("wrote", dst)
