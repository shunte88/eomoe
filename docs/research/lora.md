# LoRA adapters: which base, which adapter, and what llama.cpp does

Research date: 2026-12-16. Primary sources only: the Hugging Face Hub API, adapter_config.json and adapter_model.safetensors headers (read over HTTP range requests, no weights downloaded), and llama.cpp source. The only file downloaded whole was one 205,792-byte adapter GGUF (section 4).

Source revisions used:

- llama.cpp master at `26c4f74c` (2026-12-16): https://github.com/ggml-org/llama.cpp/tree/26c4f74c721af944961d61e71f27a9ad41021027 (cited as `LC <path>:<line>`). `git diff e6443bd 26c4f74c` and `git diff db7654f 26c4f74c` are empty for `convert_lora_to_gguf.py`, `src/llama-adapter.cpp`, `src/llama-adapter.h` and `tools/export-lora/`, so everything said here about converting, loading and merging also holds at the oracle commits `e6443bd` and `db7654f` (the Qwen4 oracle, STATUS.md Phase 22). Only `tools/server/server-common.cpp` changed in that range.
- PEFT main at `f65931fd`: https://github.com/huggingface/peft
- transformers main at `6829bfa6`: https://github.com/huggingface/transformers
- Unsloth main at `78ec4c07`: https://github.com/unslothai/unsloth
- Hub counts and file lists: snapshot taken 2026-12-16 from `https://huggingface.co/api/models...`. They move daily.

"(unverified)" marks anything I could not confirm in a primary source.

## 0. How to read the download numbers

- The API field `downloads` is the last 30 days. `downloads_all_time` is the total. Source: `huggingface_hub` docstring, https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/hf_api.py ("Number of downloads of the model over the last 30 days"). Every number below is the 30-day figure. Most of these repos are less than 30 days old, so the two are often equal.
- What counts as a download depends on the repo's library. For `peft` repos it is every GET or HEAD of `adapter_config.json` (https://github.com/huggingface/huggingface.js/blob/main/packages/tasks/src/model-libraries.ts, `peft: ... countDownloads: path:"adapter_config.json"`). Every GGUF file in any repo is also counted, one per request (https://github.com/huggingface/hub-docs/blob/main/docs/hub/models-download-stats.md, "How are GGUF files handled?").
- So a repo that ships merged full-model GGUFs next to its LoRA gets those GGUF downloads too. The top adapter below does exactly that, so its count measures interest in the whole repo, not only in the LoRA file.
- "Adapter" on the Hub means the uploader set `base_model_relation: adapter` (or the Hub inferred it). Many tagged "adapters" are not LoRAs: steering vectors, speculative-decoding drafts, merged GGUFs. Section 1 separates them.

## 1. Base models: how many adapters, how many downloads

Query: `https://huggingface.co/api/models?filter=base_model:adapter:<repo>&limit=1000` (count and sum of `downloads`), sorted with `&sort=downloads&direction=-1` for the top entries. Canonical repos were found with `https://huggingface.co/api/models?author=<org>&search=<name>`.

| eomoe model | HF base repo | adapters tagged | sum of 30-day downloads | top adapter (30-day downloads) |
|---|---|---:|---:|---|
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B` | 212 | 2,161,979 | `AtomicChat/Qwen4-35B-A3B-Pi-LoRA` (847,163) |
| Qwen3.8-27B (dense) | `Qwen/Qwen3.8-27B` | 523 | 181,663 | `posprivacy/teachmaster` (97,951) |
| Qwen3.6-35B-A3B | `Qwen/Qwen3.6-35B-A3B` | 425 | 31,569 | `rico03/Qwen3.6-35B-Opus-Reasoning-GGUF` (9,651, not a LoRA) |
| gemma-4-26B-A4B | `google/gemma-4-26B-A4B-it` | 228 | 28,508 | `autotrust/GEV-26B-Decide` (17,354) |
| Ternary-Bonsai-2.5-27B | `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` (its own base_model is `Qwen/Qwen3.8-27B`) | 9 | 16,333 | `ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp` (12,866, a draft, not a LoRA) |
| gpt-oss-20b | `openai/gpt-oss-20b` | 574 | 11,597 | `jorge-erdb/gpt-oss-20b-sonnet-flavored-gguf` (796) |
| Qwen3.8-Flash-Next | `Qwen/Qwen3.8-Flash-Next` | 15 | 8,424 | `nchapman/Qwen3.8-Flash-Next-Heretic-LoRA` (2,251) |
| Qwen3-Coder-30B-A3B-Instruct | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | 60 | 4,411 | `simorg-platform/poc-simorg-coder-30b-a3b-qwen3-lora-v0.1` (886) |
| GLM-4.7-Flash | `zai-org/GLM-4.7-Flash` | 24 | 1,484 | `mradermacher/GLM-4.7-Flash-Springdragon-i1-GGUF` (810, not a LoRA) |
| Qwen3-Coder-Next | `Qwen/Qwen3-Coder-Next` | 11 | 875 | `ApplauseLab/bankai-v1` (259) |
| Recursive Flint | `RecursiveSI/flint` (v1.0) / `RecursiveSI/flint-v1.1` | 1 / 0 | 33 / 0 | `AlexWortega/flint-opus-curriculum-20261026` (33) |
| Ling-3.0-flash | `inclusionAI/Ling-3.0-flash` | 0 | 0 | none |
| Nemotron 3.5 Bolt 74B-A9B | `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16`, `...-24GB` | 0, 0 | 0 | none |

Answer to "which supported model has the most adapters":

- By count, `openai/gpt-oss-20b` (574), then `Qwen/Qwen3.8-27B` (523) and `Qwen/Qwen3.6-35B-A3B` (425). Most of them are small and rarely downloaded.
- By downloads (the meter asked for), `Qwen/Qwen4-35B-A3B` wins by more than 10x: 2,161,979 across 212 adapters. That is 84% of the downloads summed over all 13 bases.
- The single most downloaded adapter is `AtomicChat/Qwen4-35B-A3B-Pi-LoRA` (847,163 in 30 days, 64 likes). Section 0 explains why that number includes merged GGUF downloads.

## 2. The top adapters, one by one

Fields: 30-day downloads, likes, `r` / `lora_alpha` and `target_modules` from adapter_config.json, what the safetensors header really holds (the config alone is not always right, see the gpt-oss row), format, license, purpose (from the README). Link pattern: `https://huggingface.co/<repo>`, config at `https://huggingface.co/<repo>/raw/main/adapter_config.json`.

### Qwen/Qwen4-35B-A3B (eomoe: supported, arch `qwen4exp`, Phase 22)

| repo | dl30 | likes | r / alpha | targets (from the weights) | format | license | purpose |
|---|---:|---:|---|---|---|---|---|
| `AtomicChat/Qwen4-35B-A3B-Pi-LoRA` | 847,163 | 64 | 8 / 16 | regex `.*layers\.39\.self_attn\.(q_proj\|v_proj)$`: q and v of layer 39 only (a full-attention layer). Attention only | PEFT safetensors + `adapter.gguf` (F16 LoRA GGUF) + 5 merged full-model GGUFs | apache-2.0 | GRPO-trained for the Pi coding agent; README reports 85/96 vs 79/96 on held-out UltraTerminal tasks |
| `Cudecnik/Qwen4-35B-A3B-steering-matrix` | 337,750 | 12 | none | control vectors, not a LoRA (117 GGUF vectors, no adapter_config.json) | GGUF control vectors | cc-by-4.0 | behavior steering |
| `rico03/Qwen4-35B-A3B-Claude-Opus-Reasoning-Distilled-GGUF` | 329,362 | 2 | none | merged full model, not a LoRA | GGUF | apache-2.0 | reasoning distill |
| `RadixArk/Qwen4-35B-A3B-Dflash2` | 291,190 | 393 | none | DFlash2 draft model for SGLang, not a LoRA | safetensors | apache-2.0 | speculative decoding |
| `dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA` | 88,895 | 9 | 32 / 64 | q/k/v/o, DeltaNet `in_proj_qkv`, `in_proj_z`, `out_proj`, `shared_expert.{gate,up,down}_proj`. No routed experts | PEFT + F16 LoRA GGUFs + MTP GGUFs | apache-2.0 | QLoRA + DPO agent tuning, "think-preserving" |
| `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` | 63,582 | 663 | 37 / 37 | `lm_head` only (config at `peft/adapter_config.json`); the GGUF holds one tensor pair, `output.weight` | PEFT + F16 LoRA GGUF | apache-2.0 | stops language leakage in non-English replies |
| `joshuaswarren/SelfForge-35B` | 54,743 | 43 | 64 / 128 | attention, DeltaNet, hyper-connection mixers, shared expert. Bare `gate_proj`/`up_proj`/`down_proj` in the config, but the weights hold only `shared_expert.*`, no routed experts | PEFT + 11 merged GGUFs | apache-2.0 | self-improvement coding model |
| `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` | 25,929 | 32 | 8 / 16 | attention, DeltaNet, shared expert, `exclude_modules: .*(visual\|mtp).*`. No routed experts | PEFT + F16 LoRA GGUFs | apache-2.0 | Pi agent tool use |
| `nchapman/Qwen4-35B-A3B-Heretic-LoRA` | 11,874 | 21 | 2 / 2 | `linear_attn.out_proj`, `self_attn.o_proj`, `shared_expert.down_proj`, plus routed experts through `target_parameters` (`mlp.experts.down_proj`) | PEFT + LoRA GGUFs | apache-2.0 | refusal ablation |

### Qwen/Qwen3.8-27B (dense; eomoe: supported)

| repo | dl30 | likes | r / alpha | targets | format | license | purpose |
|---|---:|---:|---|---|---|---|---|
| `posprivacy/teachmaster` | 97,951 | 0 | 64 / 128 | q/k/v/o | PEFT | none given | lesson text to Remotion TSX |
| `hmmsurfeu/Qwen3.8-27B-NY-Podcast` | 11,491 | 1 | (no root adapter_config.json) | (unverified) | PEFT safetensors + merged GGUFs | apache-2.0 | persona |
| `harness-hub/Qwen3.8-27B-pi-adapted` | 5,941 | 880 | 32 / 64 | q/k/v/o + gate/up/down (dense MLP) | PEFT | apache-2.0 | RL for the pi coding agent |
| `SurdAI/SPX-CD-Pro` | 2,865 | 4 | 32 / 64 | attention, DeltaNet, dense MLP | PEFT | apache-2.0 | calibrated decision scoring |

### Smaller MoE bases (best entries that are real LoRAs)

| base | repo | dl30 | r / alpha | targets | format | license | purpose |
|---|---|---:|---|---|---|---|---|
| gemma-4-26B-A4B-it | `autotrust/GEV-26B-Decide` | 17,354 | (no root adapter_config.json) | (unverified) | PEFT safetensors | apache-2.0 | ranking decisions |
| gemma-4-26B-A4B-it | `Carchofa/Gemma-4-26B-A4B-Humanlike-Chat` | 1,597 | 64 / 128 | q/k/v/o + `mlp.{gate,up,down}_proj`, which in the weights is the dense MLP (2112 wide), no routed experts | PEFT + F16 LoRA GGUF + merged Q4_K_M | apache-2.0 | humanlike chat |
| Qwen3.6-35B-A3B | `SurdAI/SPX-CD-Flash` | 1,853 | 64 / 128 | attention, DeltaNet, shared expert (config lists bare `gate_proj`/`up_proj`, weights hold only `shared_expert.*`) | PEFT | apache-2.0 | calibrated decisions |
| Qwen3.8-Flash-Next | `nchapman/Qwen3.8-Flash-Next-Heretic-LoRA` | 2,251 | 1 / 1 | out_proj, shared expert, routed experts via `target_parameters` | PEFT + LoRA GGUFs | apache-2.0 | refusal ablation |
| Qwen3.8-Flash-Next | `LPFchan/Qwen3.8-Flash-Next-Multilingual-Fix-LoRA` | 1,022 | 37 / 37 | `lm_head` | PEFT + LoRA GGUF | apache-2.0 | language leakage fix |
| Ternary-Bonsai-2.5-27B | `AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-LoRA-GGUF` | 2,171 | (GGUF only) | README: rank one, 128 sites (unverified which tensors) | LoRA GGUF | apache-2.0 | uncensoring |
| gpt-oss-20b | `alxjnz76/gesherel-gpt-oss-20b` | 552 | 16 / 32 | q/k/v/o | PEFT + merged GGUF | none given | (README is a blank template) |
| gpt-oss-20b | `charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2` | 332 | 64 / 128 | config says q/k/v/o, but the weights also hold 3D routed-expert LoRAs (`mlp.experts.{gate_proj_gmm,up_proj_gmm,down_proj}.lora_A` shaped [32, 2880, 64]) plus full `lm_head`, `embed_tokens` and router weights | custom safetensors | apache-2.0 | EU AI Act gap assessment |

## 3. Do MoE LoRAs touch the routed experts?

Sample: the top 40 adapters (by 30-day downloads) of each of the 8 MoE bases with any adapters (Qwen4-35B-A3B, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B, gpt-oss-20b, GLM-4.7-Flash, Qwen3-Coder-Next, Qwen3.8-Flash-Next, gemma-4-26B-A4B-it), 250 repos. For each, I read adapter_config.json and then the safetensors header, and classed it by the tensor names it really holds (`.experts.` in a name = routed experts).

| class | repos | 30-day downloads |
|---|---:|---:|
| no PEFT config (steering vectors, drafts, merged GGUFs, GGUF-only LoRAs) | 100 | 1,073,501 |
| attention and other non-MLP tensors only (includes `lm_head`-only) | 63 | 927,051 |
| shared expert or dense MLP, no routed experts | 30 | 190,592 |
| routed experts | 55 | 22,763 |
| config present, weights not readable | 2 | 279 |

So 55 of 148 readable PEFT adapters (37%) touch routed experts, but they hold only 2% of the PEFT-adapter downloads (22,763 of 1,140,406). Every popular MoE adapter leaves the routed experts alone. The routed-expert ones are mostly small single-task SFT runs (for example 20 `finalform/*` and `tam2003/*` adapters on Qwen3-Coder-30B-A3B with 36,864 per-expert tensors each, 10 to 17 downloads) and refusal ablations (`nchapman/*-Heretic-LoRA`).

Three different layouts of routed-expert LoRA appear in the weights:

1. Per-expert `nn.Linear` names, `mlp.experts.<E>.gate_proj.lora_A.weight` (for example `tam2003/Qwen3-Coder-30b-v5-2ep`). This is what older transformers produced, when experts were a list of modules.
2. PEFT `target_parameters` on fused 3D experts, one pair per layer, `mlp.experts.lora_A.weight` shaped [r x n_expert, in] (for example `nchapman/Qwen4-35B-A3B-Heretic-LoRA`, [512, 512] for r = 2 and 256 experts).
3. Custom 3D tensors without the `.weight` suffix (the `charlie-halo/*` gpt-oss adapters, `mlp.experts.down_proj.lora_A` [32, 2880, 64]).

Why bare `gate_proj` no longer reaches routed experts:

- transformers main now stores Qwen3-MoE experts as 3D parameters: `Qwen3MoeExperts` holds `gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * intermediate, hidden))` and `down_proj` likewise (https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py, `class Qwen3MoeExperts`). gpt-oss has always been fused this way (`GptOssExperts`, https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt_oss/modeling_gpt_oss.py).
- PEFT says plain `target_modules` cannot wrap such parameters: "in many mixture of expert (MoE) layers in HF Transformers, instead of using `nn.Linear`, an `nn.Parameter` is used ... it needs to be targeted with `target_parameters`" (https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/config.py, `target_parameters` field). That matches the data: SelfForge, SPX-CD-Flash and Carchofa list bare `gate_proj`/`up_proj`/`down_proj` but their weights only hold shared-expert or dense-MLP LoRAs.
- PEFT default: `target_modules` has no fixed default; it is per model family (not checked further, unverified for these models).
- Unsloth default: `get_peft_model(r = 16, target_modules = _DEFAULT_TARGET_MODULES, lora_alpha = 16, ...)` with `_DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]` (https://github.com/unslothai/unsloth/blob/main/unsloth/models/llama.py). For MoE models it then calls `get_moe_target_parameters`, which turns `down_proj` into `mlp.experts.down_proj` and `gate_proj`/`up_proj` into `mlp.experts.gate_up_proj` (https://github.com/unslothai/unsloth/blob/main/unsloth/models/_utils.py, `def get_moe_target_parameters`). So a default Unsloth run on a MoE trains the routed experts too. How old that behavior is, I did not check (unverified). In the sample above, the popular adapters were not trained that way.

## 4. llama.cpp LoRA support (master 26c4f74c, same code at e6443bd and db7654f)

### 4.1 convert_lora_to_gguf.py

Source: https://github.com/ggml-org/llama.cpp/blob/26c4f74c721af944961d61e71f27a9ad41021027/convert_lora_to_gguf.py

- Architectures: it does not keep its own list. It reads the base model's config.json (from `--base`, `--base-model-id`, or `base_model_name_or_path` in adapter_config.json), picks the same `ModelBase` subclass that `convert_hf_to_gguf.py` would use (`get_model_class(model_arch)`, line ~404), and subclasses it as `LoraModel` (line 410). So any architecture the HF converter supports is, in principle, supported. An unsupported one exits with "Model ... is not supported".
- It writes `general.type = adapter`, `adapter.type = lora` and `adapter.lora.alpha` (from `lora_alpha`) (`set_type`, `set_gguf_parameters`). It also supports aLoRA invocation tokens.
- Each base tensor becomes `<gguf name>.lora_a` and `<gguf name>.lora_b`. The LoRA pair travels through the arch's normal `modify_tensors` as a `LoraTorchTensor`, which implements reshape, permute, transpose, split, cat and stack on the A/B pair (lines ~40-270).
- MoE experts: `torch.stack` on LoRA tensors stacks A and B per expert (line ~237: `torch.stack([a._lora_A ...]), torch.stack([b._lora_B ...])`). So layout 1 from section 3 (per-expert `experts.<E>.*_proj` LoRAs) can be merged into 3D `ffn_{gate,up,down}_exps.weight.lora_a/lora_b`, as long as the arch's converter stacks experts with `torch.stack` (true for Qwen-style converters that collect `experts.<E>` tensors; I did not run it on any MoE adapter, unverified end to end).
- `torch.cat` of 2D LoRAs works only if all parts share the same A (line ~256), else `NotImplementedError`. That matters for fused GGUF tensors such as `attn_qkv_gate` or `ffn_gate_up_exps` when the PEFT run trained q, k, v (or gate and up) as separate LoRAs.
- Layouts 2 and 3 (PEFT `target_parameters`, custom 3D): there is no code path. The script only knows names ending in `.lora_A.weight` / `.lora_B.weight` (and `lora_embedding_*`), maps them by stripping to `.weight`, and exits with "Unexpected name ... Not a lora_A or lora_B tensor" for anything else (around line 483). A `mlp.experts.lora_A.weight` name would map to a base tensor `mlp.experts.weight` that no converter knows. My reading: these adapters do not convert with upstream llama.cpp (not run, unverified).
- `lm_head`: allowed unless the base ties embeddings, in which case it raises "lm_head is present in adapter, but is ignored in base model" (line 512). Qwen4 has `tie_word_embeddings: false` (https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json), and `LPFchan/...Multilingual-Fix-LoRA` indeed ships an `output.weight` LoRA GGUF.
- The only automated test converts tiny Gemma2, Llama and Phi3 adapters (https://github.com/ggml-org/llama.cpp/blob/26c4f74c721af944961d61e71f27a9ad41021027/tests/test-lora-conversion-inference.sh). No MoE test.

### 4.2 Loading and applying (src/llama-adapter.cpp, src/llama-graph.cpp)

- Load: `llama_adapter_lora_init_impl` (https://github.com/ggml-org/llama.cpp/blob/26c4f74c721af944961d61e71f27a9ad41021027/src/llama-adapter.cpp, line 151). It requires `general.architecture` to equal the model's arch ("model arch and LoRA arch mismatch", line 213) and `adapter.type == "lora"` (line 217). It pairs `.lora_a` / `.lora_b` tensors by name (lines 268-295) and needs each base tensor name to exist in the model ("does not exist in base model", line 335).
- Shape check (lines 363-375): `model.ne[0] == a.ne[0]`, `model.ne[1] == b.ne[1]`, `a.ne[1] == b.ne[0]` (the rank). For 3D expert tensors only ne[0] and ne[1] are checked.
- Buffers: LoRA tensors go to the same device as the base tensor, except repacked "extra" buffer types, where they fall back to CPU (lines 345-357).
- Scale: `scale = adapter_scale * alpha / rank`, with rank = `b->ne[0]`, and `adapter_scale` alone if alpha is 0 (`llama_adapter_lora_weight::get_scale`, https://github.com/ggml-org/llama.cpp/blob/26c4f74c721af944961d61e71f27a9ad41021027/src/llama-adapter.h line 53).
- Dense matmuls: `build_lora_mm(w, cur)` computes the normal matmul, then for every active adapter that has a LoRA for `w` adds `scale * (B @ (A @ cur))` (https://github.com/ggml-org/llama.cpp/blob/26c4f74c721af944961d61e71f27a9ad41021027/src/llama-graph.cpp line 1922). The weights are never changed; it is unmerged, per graph.
- Expert matmuls: `build_lora_mm_id(w, cur, ids, ...)` (same file, line 2002) does the same with `ggml_mul_mat_id` on 3D `lora_a` / `lora_b`, using the router's selected expert ids. `build_moe_ffn` calls it for `ffn_gate_up_exps`, `ffn_up_exps`, `ffn_gate_exps` and `ffn_down_exps` (lines 2640, 2655, 2664, 2774). So routed-expert LoRA is supported at runtime if the GGUF has those 3D tensors.
- The full-attention Q/K/V path goes through `build_qkv`, which uses `build_lora_mm(layer.wq, cur)` etc. (llama-graph.cpp ~2117 and ~2155). `src/models/qwen4exp.cpp` uses `build_lora_mm` for the DeltaNet `wqkv_z` / `wqkv` / `wqkv_gate`, `wo`, `ssm_beta_alpha`, `ssm_out`, shared-expert gate, PLE and `output` (lines 706-725, 1363, 1397, 1506, 1550, 599). Many other matmuls in that file are plain `ggml_mul_mat` and ignore LoRAs (for example line 1820), so not every tensor can be adapted.

### 4.3 Command line and server

- `--lora FNAME` (scale 1.0, comma-separated for several) and `--lora-scaled FNAME:SCALE,...` (https://github.com/ggml-org/llama.cpp/blob/26c4f74c721af944961d61e71f27a9ad41021027/common/arg.cpp lines 2993-3015). `--lora-init-without-apply` loads adapters at scale 0 (same file, line 3935).
- Server (https://github.com/ggml-org/llama.cpp/blob/26c4f74c721af944961d61e71f27a9ad41021027/tools/server/README.md):
  - `GET /lora-adapters` lists `{id, path, scale}` (README line 1364).
  - `POST /lora-adapters` with `[{"id": 0, "scale": 0.2}, ...]` sets the global scales; scale 0 disables (line 1391). This is "hot-swap" only among adapters loaded at startup. There is no endpoint that loads a new file at runtime (none in the README).
  - Per request: the completion field `lora: [{"id": 0, "scale": 0.5}]` overrides the global scales for that request; missing ids default to 0.0, and "requests with different LoRA configurations will not be batched together" (line 653).
  - The prompt disk cache is skipped for prompts run with a LoRA setup other than the startup one (lines 370, 1308).

### 4.4 llama-export-lora (merge offline)

Source: https://github.com/ggml-org/llama.cpp/blob/26c4f74c721af944961d61e71f27a9ad41021027/tools/export-lora/export-lora.cpp and its README.

- `llama-export-lora -m base.gguf --lora a.gguf [--lora-scaled b.gguf:0.5] -o merged.gguf`.
- It refuses split base models ("split model is not yet supported", line 142). eomoe's Qwen4 base is 3 shards, so it must be joined first (for example with `llama-gguf-split --merge`, not tried).
- Each tensor that has a LoRA is dequantized to F32, gets `W + scale * B A` added, and is written as F16 (or F32/BF16 if the base tensor was that type) (`get_out_tensor_type`, line 182; dequant, line 320). Untouched tensors are copied as is. The file type is set to F16 ("output is forced to f16 for now", line 195).
- Quantized LoRA tensors are refused (line 311). All adapters merged at once must cover the same tensor list (line 200).

## 5. What the top adapter looks like on disk

`AtomicChat/Qwen4-35B-A3B-Pi-LoRA` at `583dc980`:

- `adapter.gguf`, 205,792 bytes, SHA-256 `135fa675f82ff8399207c94bcb3a746ab24ae8f6b3cc8e1de078b9d8031179f7`, which matches the SHA-256 in the README (https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA/blob/main/README.md). Header, read with a small stdlib GGUF parser:
  - `general.architecture = qwen4exp`, `general.type = adapter`, `adapter.type = lora`, `adapter.lora.alpha = 16.0`
  - `blk.39.attn_q.weight.lora_a` [2048, 8] F16, `blk.39.attn_q.weight.lora_b` [8, 8192] F16
  - `blk.39.attn_v.weight.lora_a` [2048, 8] F16, `blk.39.attn_v.weight.lora_b` [8, 512] F16
- eomoe's base `~/.local/share/eomoe/models/Qwen4-35B-A3B-Q4_K_M` (ggml-org Q4_K_M) has `blk.39.attn_q.weight` [2048, 8192] and `blk.39.attn_v.weight` [2048, 512], both Q8_0. So llama.cpp's shape check passes. The 8192 rows of `attn_q` are q plus the output gate per head (qwen35-style gated attention), and the LoRA B uses the same row order, so the delta just adds to the existing matmul output.
- Layer 39 is a full-attention layer (`layer_types[39] = "full_attention"`, https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json; docs/research/qwen4-arch.md: full attention on il = 3, 7, ..., 39).
- Effective scale at `--lora` 1.0: 16 / 8 = 2.0.
- The README says it was measured with llama.cpp `c1ba741` using `llama-server ... --lora pi-step070/adapter.gguf` and that the loaded scale can be checked at `/lora-adapters`. Commit `c1ba741` is not in the local llama.cpp clone (shallow), so I could not place it (unverified).
- Name trap seen in the other Qwen4 LoRA GGUFs: `jamesarslan/...Pi-Agent-LoRA-F16.gguf` uses `attn_qkv_gate` and `ssm_beta_alpha` (the names in eomoe's base), while `dymoo/...-unmerged-f16.gguf` uses split `attn_qkv` + `attn_gate`. llama.cpp would reject the dymoo file against eomoe's base ("does not exist in base model"). LoRA GGUF tensor names must match the exact base GGUF, not just the arch. The Pi-LoRA avoids this, because it only touches `attn_q` and `attn_v`.

## 6. Recommendation

First eomoe LoRA phase: **base `Qwen/Qwen4-35B-A3B` (eomoe's ggml-org Q4_K_M) + adapter `AtomicChat/Qwen4-35B-A3B-Pi-LoRA` step 070 (`adapter.gguf`)**.

Why:

- Popularity: the most downloaded adapter of any eomoe base (847,163 in 30 days, 64 likes), on the base with by far the most adapter downloads (2.16M). The count includes the repo's merged GGUFs (section 0), but even the LoRA-only Qwen4 adapters beat every other base.
- eomoe already runs the base (Phase 22, `qwen4exp`).
- Oracle: it ships a ready llama.cpp LoRA GGUF whose SHA matches the README, and the Qwen4 oracle worktree `db7654f` has the same adapter code as master. Goldens need only `--lora adapter.gguf` on the existing oracle, no conversion step. If the PEFT file is wanted as well, `convert_lora_to_gguf.py` handles plain q_proj/v_proj LoRAs on any arch the HF converter supports.
- Cost: attention only, one layer, two tensors, rank 8, 205 KB. No routed experts, so no `mul_mat_id` LoRA path and no change to expert streaming or the CPU/GPU expert split. It is the smallest real-world test of the `y += scale * B (A x)` path, and the effect is real (README: 85/96 vs 79/96).
- License: apache-2.0.

Next steps after it, in order of cost:

1. `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` (25,929 dl, apache-2.0, r = 8): every layer, attention, DeltaNet (`attn_qkv_gate`, `ssm_beta_alpha`, `ssm_out`) and shared expert, with GGUF names that match eomoe's base. Good coverage test, still no routed experts.
2. `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (63,582 dl, 663 likes): one `output.weight` LoRA, r = 37. Tests the LM head path.
3. Routed experts (`build_lora_mm_id`) only if a user asks: 2% of MoE adapter downloads, and most of those adapters use layouts that upstream llama.cpp cannot convert, so goldens would be hard.

Merge-offline alternative (no eomoe code at all):

- `llama-export-lora -m <single-file base> --lora adapter.gguf -o merged.gguf` bakes the delta in. For the Pi-LoRA only `blk.39.attn_q` and `blk.39.attn_v` change (to F16); everything else is copied byte for byte. The base must first be joined into one file (export-lora rejects splits).
- AtomicChat already publishes merged full models in the same repo (`gguf/step-070/*-AD-IQ1-Quality`, `AD-IQ2-Quality-v3`, `AD-IQ4_XS`, `AD-Q4-Quality`, `AD-Q6_K`). Whether eomoe loads their quant mixes is unchecked (unverified).
- Cost of merging: no hot-swap, no per-request scale, and one more full-size model file per adapter. Runtime LoRA keeps one base and lets the server serve several adapters through the llama.cpp-compatible `/lora-adapters` and per-request `lora` field.

## 7. Unverified, collected

- End-to-end conversion of MoE per-expert LoRAs (layout 1) to `ffn_*_exps` 3D LoRAs: from reading the code, not run.
- That PEFT `target_parameters` and custom 3D expert LoRAs (layouts 2 and 3) fail to convert: from reading the code, not run.
- llama.cpp commit `c1ba741` named in the Pi-LoRA README.
- Whether eomoe loads AtomicChat's merged "AD-*" quant files.
- Target tensors of `hmmsurfeu/Qwen3.8-27B-NY-Podcast`, `autotrust/GEV-26B-Decide` (no root adapter_config.json) and `AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-LoRA-GGUF` (header not read).
- How long Unsloth has added routed experts by default, and PEFT's per-family default targets for these models.
- Download counts are a 2026-12-16 snapshot; my own GET/HEAD requests on adapter_config.json count as downloads too (a handful each).
