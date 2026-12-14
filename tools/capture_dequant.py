#!/usr/bin/env python3
"""Reference dequantized rows from llama.cpp's gguf-py (needs numpy) -> tests/golden/dequant.json
(Qwen3-Coder) or tests/golden/dequant_<arch>.json (others).

Usage: uv run --with numpy python tools/capture_dequant.py <model.gguf> <llama.cpp dir> [arch]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[2]) / "gguf-py"))
import numpy as np  # noqa: E402
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

# (tensor, row indices): one Q4_K and one Q6_K per kind of layout we load.
PICK = {"qwen3moe": [
    ("token_embd.weight", [0, 151645]),          # Q4_K
    ("output.weight", [0, 7777]),                # Q6_K
    ("blk.0.ffn_down_exps.weight", [0, 100000]), # 3-D expert tensor, rows flattened
    ("blk.0.ffn_gate_exps.weight", [0, 90000]),  # Q4_K expert tensor
], "gpt-oss": [
    ("token_embd.weight", [0, 200002]),          # Q8_0
    ("blk.0.attn_q.weight", [0, 4095]),          # Q8_0
    ("blk.0.ffn_down_exps.weight", [0, 90000]),  # MXFP4 expert tensor, rows flattened
    ("blk.23.ffn_up_exps.weight", [0, 92159]),   # MXFP4, last row
], "nemotron_h_moe": [
    ("blk.0.ssm_in.weight", [0, 18559]),         # NVFP4
    ("blk.86.ssm_out.weight", [0, 4095]),        # NVFP4
    ("blk.1.ffn_up_exps.weight", [0, 491519]),   # IQ2_XXS expert tensor (240 x 2048 rows), last row
    ("blk.85.ffn_down_exps.weight", [0, 500000]),  # IQ2_XXS, k 2560
    ("blk.1.ffn_up_shexp.weight", [5375]),       # IQ2_XXS
    ("blk.1.ffn_latent_down.weight", [1023]),    # Q8_0
], "qwen4exp": [  # Qwen3.8-Flash-Next UD-IQ2_XS, shard 2 (pass the arch: split shards lack it)
    ("token_embd.weight", [0, 248319]),          # IQ4_XS
    ("blk.3.ffn_gate_exps.weight", [0, 327679]), # IQ2_S expert tensor (512 x 640 rows), last row
    ("blk.3.ffn_up_exps.weight", [100000]),      # IQ2_S
    ("blk.4.ffn_down_exps.weight", [0, 1310719]), # Q5_0 (the only one), k 640, last row
 ], "bailingmoe3": [  # Ling-3.0-flash bartowski IQ2_M
    ("token_embd.weight", [0, 157183]),          # IQ3_S
    ("blk.2.ffn_down_exps.weight", [0, 1310719]), # IQ3_S expert tensor (512 x 2560 rows), last row
    ("blk.10.ffn_down_exps.weight", [700000]),   # IQ2_S, k 768
    ("blk.10.ffn_gate_exps.weight", [0, 393215]), # IQ2_S
    ("blk.0.attn_output.weight", [0, 2559]),     # Q5_K
    ("output.weight", [0, 157183]),              # Q5_K
]}

r = GGUFReader(sys.argv[1])
arch = sys.argv[3] if len(sys.argv) > 3 else bytes(r.fields["general.architecture"].parts[-1]).decode()
by_name = {t.name: t for t in r.tensors}
out = []
for name, rows in PICK[arch]:
    t = by_name[name]
    row_len = int(t.shape[0])
    data = np.asarray(t.data).reshape(-1)   # raw bytes of all rows
    row_bytes = data.size // (int(np.prod(t.shape)) // row_len)
    for ri in rows:
        raw = data[ri * row_bytes:(ri + 1) * row_bytes]
        vals = dequantize(raw, t.tensor_type).reshape(-1).astype(np.float32)
        assert vals.size == row_len
        out.append({"tensor": name, "type": t.tensor_type.name, "row": ri,
                    "values": [float(v) for v in vals]})
        print(name, t.tensor_type.name, ri, vals[:3])
dst = Path(__file__).resolve().parent.parent / "tests" / "golden" / ("dequant.json" if arch == "qwen3moe" else f"dequant_{arch}.json")
dst.write_text(json.dumps(out))
print("wrote", dst, dst.stat().st_size, "bytes")
