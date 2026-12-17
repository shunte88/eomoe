# QLoRA: what it means for an inference server like eomoe

## 2026-12-17

Primary sources only: the QLoRA and LoftQ papers on arXiv, PEFT, bitsandbytes and llama.cpp source on GitHub, Unsloth's own docs, the Hugging Face Hub API, and adapter_config.json, README and safetensors headers read over HTTP (range requests, no weights downloaded). GGUF headers of local files were read with a small stdlib parser.

Source revisions used:

- llama.cpp master at `ce045362` (2026-12-17): https://github.com/ggml-org/llama.cpp/tree/ce045362 (cited as `LC <path>:<line>`). docs/research/lora.md used `26c4f74c`; what it says about loading and the server still holds.
- PEFT main at `f65931fd`: https://github.com/huggingface/peft/tree/f65931fd
- bitsandbytes main at `43bbf8bd`: https://github.com/bitsandbytes-foundation/bitsandbytes/tree/43bbf8bd
- Unsloth docs as served on 2026-12-17 (markdown form, `.md` added to the page URL).
- Hub counts: snapshot taken 2026-12-17. The `downloads` field is the last 30 days (see docs/research/lora.md section 0).

"(unverified)" marks anything I could not confirm in a primary source.

Short version:

- A QLoRA adapter is a normal LoRA adapter. Same files, same tensors, same math at inference. eomoe can already load the ones that ship as F16/BF16/F32 LoRA GGUFs.
- The one real gap found: Unsloth, the main tool people use to QLoRA-train Qwen4, saves a **Q8_0** LoRA GGUF by default, and eomoe refuses Q8_0 LoRA tensors today.
- Training inside eomoe is a very large job with no llama.cpp oracle, and Unsloth already trains Qwen4 LoRAs on 8 GB of VRAM.

## 1. Is a QLoRA adapter different from a LoRA adapter at inference?

### 1.1 What QLoRA is

- QLoRA freezes the base model in 4-bit (NF4) and trains only small LoRA matrices on top. The paper: "QLoRA backpropagates gradients through a frozen, 4-bit quantized pretrained language model into Low Rank Adapters (LoRA)" (https://arxiv.org/abs/2305.14314, abstract).
- The paper adds three things, all for training memory: the NF4 data type, double quantization of the scale constants, and paged optimizers (same abstract).
- Each layer computes `Y = X * doubleDequant(W_NF4) + X * L1 * L2`, all in BF16 (paper eq. 5, section 3). "QLoRA has one storage data type (usually 4-bit NormalFloat) and a computation data type (16-bit BrainFloat)", and the LoRA parameters "use 16-bit BrainFloat" (section 3, same paper).
- So the base is 4-bit. The adapter is not.

### 1.2 What ends up on disk

PEFT saves the same files for LoRA and QLoRA: `adapter_config.json` plus `adapter_model.safetensors` with `...lora_A.weight` [r, in] and `...lora_B.weight` [out, r]. I read the safetensors headers of real adapters:

| adapter | trained how (README) | tensors | dtype |
|---|---|---:|---|
| `dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA` | "QLoRA + DPO" | 500 | F32 |
| `noisebridge/qwen4-35b-a3b-taiwan-pilled` (`LoRA/`) | QLoRA, own NF4 expert loader | 500 | F32 |
| `xerus19573/Qwen3-30B-A3B-Finance` | "QLoRA (4-bit NF4)" | 384 | F32 |
| `krush420/qwen3-coder-30b-sre-lora` | "4-bit NF4 attention + frozen BF16 3D MoE experts" | 384 | BF16 |
| `AtomicChat/Qwen4-35B-A3B-Pi-LoRA` (the Phase 25 adapter) | GRPO, no QLoRA claim | 4 | F32 |
| `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` | Unsloth, no QLoRA claim | 620 | F32 |

Headers read from `https://huggingface.co/<repo>/resolve/main/<file>` (first 8 bytes, then the JSON header).

- There is no NF4 data, no quant state and no 4-bit anything in the adapter file. The dtype is F32 or BF16 for both kinds.
- Why F32 is common: PEFT's `autocast_adapter_dtype` defaults to True and "will only cast adapter weights using float16 and bfloat16 to float32, as this is typically required for stable training" (https://github.com/huggingface/peft/blob/f65931fd/src/peft/peft_model.py line 174).
- The only trace of QLoRA in a repo is in the README, tags, or `base_model_name_or_path` (for example a `*-bnb-4bit` repo). Section 2.3 lists how to spot it.
- Target modules: QLoRA as written in the paper puts LoRA on all linear layers (paper section 4: "LoRA on all linear transformer block layers" is needed to match 16-bit). PEFT's guide says the same for "QLoRA-style training": `target_modules="all-linear"` (https://github.com/huggingface/peft/blob/f65931fd/docs/source/developer_guides/quantization.md, "QLoRA-style training"). In practice the Qwen4 QLoRA adapters above target attention, DeltaNet and the shared expert, the same as plain LoRAs (section 2).

### 1.3 Does llama.cpp's converter treat QLoRA adapters differently?

No. `convert_lora_to_gguf.py` has no bitsandbytes, NF4 or 4-bit code at all (https://github.com/ggml-org/llama.cpp/blob/ce045362/convert_lora_to_gguf.py, 550 lines; no match for "bnb", "bitsandbytes", "nf4", "4bit").

What it does do:

- It loads `adapter_model.safetensors` (or `.bin`) and reads only `lora_alpha` and `base_model_name_or_path` from the config (lines 370-399, 545).
- It needs the base model's config.json (from `--base`, `--base-model-id`, or `base_model_name_or_path`). For a QLoRA run that name is often a `*-bnb-4bit` repo. It only reads hparams from it, so that should work, but I did not run it (unverified).
- If A and B have different dtypes, both become F32 (lines 48-50). Output type is `--outtype f32|f16|bf16|q8_0|auto`, default f32 (line 290).
- It skips `.base_layer.weight` tensors (line 478) and stops on anything that is not a `lora_A` / `lora_B` pair (line 483).
- It does not read `use_rslora` or `use_dora` (no match in the file). An rsLoRA adapter is scaled by `lora_alpha / sqrt(r)` in PEFT (https://github.com/huggingface/peft/blob/f65931fd/src/peft/tuners/lora/config.py line 739), but llama.cpp scales by `alpha / r` (docs/research/lora.md section 4.2). So a converted rsLoRA comes out `sqrt(r)` times too weak. Example: `darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA` has `r = 16, lora_alpha = 16, use_rslora = true` (peft/adapter_config.json), so 4 in PEFT and 1 after a plain convert. That repo says it ships its own converter; whether it fixes the scale I did not check (unverified). This is a LoRA issue, not a QLoRA issue, but it matters for any direct PEFT loader (section 3.1).

### 1.4 Does an adapter trained on an NF4 base behave differently on another quantized base?

What the sources say:

- **Unsloth (measured, on GGUF bases):** "A LoRA trained on a 4-bit GGUF transfers to Q8_0 and BF16. A LoRA trained on a 2-bit GGUF mostly fixes that file's rounding error, so use it on that file." Also: re-quantizing a merged model to a low-bit type "can round a small LoRA away", so they prefer the separate adapter, or Q8_0 / BF16 for merged files (https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training.md, "Run a trained LoRA with llama.cpp"). This is the closest primary source. It is about GGUF-trained adapters, not bitsandbytes NF4.
- **LoftQ paper:** with quantization plus LoRA "it is common to observe a consistent gap in the performance on downstream tasks between full fine-tuning and quantization plus LoRA fine-tuning", and LoftQ picks a LoRA start point that "alleviates the discrepancy between the quantized and full-precision model" (https://arxiv.org/abs/2310.08659, abstract). So the LoRA does learn to make up for part of the quantization error of the base it was trained on.
- **QLoRA paper:** "finetuning after quantization seems to recover most of the information that is lost during quantization" (section 8, Limitations, https://arxiv.org/abs/2305.14314). Same idea.
- **PEFT:** merging an adapter into a 4-bit layer "may get different generations due to rounding errors" (https://github.com/huggingface/peft/blob/f65931fd/src/peft/tuners/lora/bnb.py line 388), and merge "dequantizes the base weight, adds the adapter weights, and quantizes the result again" (quantization.md, last section). That is about merging, not about a different base.

What I did **not** find: any measurement of an adapter trained on bitsandbytes NF4 and then run on a llama.cpp Q4_K_M base. The claim "always merge a QLoRA adapter into the full-precision base, never into a quantized one" is common advice, but I found no primary source with numbers for it (unverified, folklore).

Why it matters less for Qwen4 than it sounds:

- Unsloth's Qwen4 NF4 path now "quantizes only the routed experts" (https://unsloth.ai/docs/models/qwen4/train.md, "Fine-tuning tips", Unsloth PR #22701, merged 2026-12-11: https://github.com/unslothai/unsloth/pull/22701). The noisebridge training script does the same: bitsandbytes "only converts nn.Linear, so the fused 3D expert tensors (64 GB bf16) would stay bf16", so it quantizes the experts to NF4 by hand and keeps attention, DeltaNet and the shared expert in BF16 (https://huggingface.co/noisebridge/qwen4-35b-a3b-taiwan-pilled/blob/main/training/qwen4_qlora.py, docstring).
- So in current Qwen4 QLoRA runs, the matrices the adapter sits on were **not** 4-bit during training. Only the experts were, and no popular adapter touches the experts (docs/research/lora.md section 3).
- In every common Qwen4 4-bit GGUF, those same matrices are Q8_0. I read the tensor types (section 3.2): ggml-org Q4_K_M (eomoe's base), Unsloth UD-Q4_K_M and UD-Q4_K_XL all store attention, DeltaNet and shared-expert weights as Q8_0. Only the routed experts are 4-bit.

So for Qwen4: an attention-only QLoRA adapter on eomoe's base sees BF16-like weights where it was trained on BF16 weights, and 4-bit experts where it was trained on 4-bit experts (NF4 then, Q4_K now). The leftover mismatch is NF4 versus Q4_K in the experts. Nobody has measured that (unverified), and Unsloth's measured result above suggests 4-bit-trained adapters move fine to finer bases.

## 2. How common are QLoRA adapters for Qwen4-35B-A3B and Qwen3 MoE?

### 2.1 Totals

Query: `https://huggingface.co/api/models?filter=base_model:adapter:<repo>&sort=downloads&direction=-1&limit=1000&full=true`. For the top 60 of each base I read adapter_config.json and README.md and counted a repo as "QLoRA" only on strong evidence: tag `qlora`, `bitsandbytes` or `4-bit`, README text `QLoRA`, `NF4`, `load_in_4bit` or `bnb_4bit`, or a `base_model_name_or_path` with `bnb`/`4bit`. "Unsloth" alone does not count, because Unsloth also does 16-bit LoRA.

| base | adapters tagged | 30-day downloads (all) | PEFT adapters in top 60 | of those, QLoRA evidence | QLoRA downloads |
|---|---:|---:|---:|---:|---:|
| `Qwen/Qwen4-35B-A3B` | 222 | 2,473,616 | 38 (1,396,439 dl) | 3 | 103,706 (7%) |
| `Qwen/Qwen3-30B-A3B` | 69 | 3,738 | 59 (3,676 dl) | 4 | 2,822 |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | 89 | 1,189 | 55 (944 dl) | 4 | 79 |
| `Qwen/Qwen3-30B-A3B-Thinking-2507` | 10 | 304 | 7 (77 dl) | 2 | 19 |
| `Qwen/Qwen3-30B-A3B-Base` | 24 | 217 | 24 (217 dl) | 1 | 8 |
| `Qwen/Qwen3-Coder-30B-A3B-Instruct` | 60 | 4,445 | 50 (2,410 dl) | 13 | 1,994 |
| `unsloth/Qwen4-35B-A3B` | 3 | 12,190 | 1 | 0 | 0 |
| `unsloth/Qwen3-Coder-30B-A3B-Instruct`, `unsloth/Qwen3-30B-A3B-Instruct-2507`, `unsloth/Qwen3-30B-A3B` | 12, 4, 2 | 194 | 18 | 5 | 52 |

- The 4-bit base repos have no adapters at all: `unsloth/Qwen3-30B-A3B-bnb-4bit` (1,152 dl), `danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit` (424), `danielhanchen/...-bf16ngram` (358), `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit` (0), `unsloth/Qwen3-30B-A3B-Base-bnb-4bit` (0). Every QLoRA adapter found names the full-precision base.
- On Qwen4 the QLoRA share is small (7% of PEFT downloads in the top 60, almost all of it one repo). On the Qwen3 30B-A3B family more than half of the (tiny) downloads are QLoRA, about 4,970 of 7,520. In both cases the evidence is only what the uploader wrote (unverified past that).
- 14 Qwen4 adapters in the top 60 (213,820 dl) mention Unsloth. Unsloth now trains Qwen4 in BF16, FP8, NF4 or straight on a GGUF (https://unsloth.ai/docs/models/qwen4/train.md), so a mention says nothing about 4-bit.

### 2.2 Top QLoRA adapters

| repo | base | dl30 | r | targets | ships a LoRA GGUF? |
|---|---|---:|---:|---|---|
| `dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA` | Qwen4-35B-A3B | 100,796 | 32 | attention, DeltaNet (`in_proj_qkv`, `in_proj_z`, `out_proj`), shared expert | yes, F16, two forms: `...-f16.gguf` and `...-unmerged-f16.gguf` (split `attn_qkv` + `attn_gate`, which eomoe's base lacks, see lora.md section 5) |
| `xerus19573/Qwen3-30B-A3B-Finance` | Qwen3-30B-A3B | 2,769 | 32 | q/k/v/o | no, only merged `q3_k_m` / `q4_k_m` |
| `Max77788990/Qwen4-35B-A3B-German-Fix-LoRA` | Qwen4-35B-A3B | 1,823 | 16 | attention, DeltaNet incl. `in_proj_b` / `in_proj_a` | yes, `Qwen4-35B-A3B-DE-LoRA-f16.gguf` |
| `noisebridge/qwen4-35b-a3b-taiwan-pilled` | Qwen4-35B-A3B | 1,087 | 16 | attention, DeltaNet, shared expert | yes, `...-lora-F16.gguf`, folded into `attn_qkv_gate` by `training/merge_qkv_gate.py` |
| `simorg-platform/poc-simorg-coder-30b-a3b-qwen3-lora-v0.1` | Qwen3-Coder-30B-A3B | 889 | 16 | q/k/v/o + gate/up/down | no, only merged GGUFs |
| `bytecodehr/qwen3-coder-30b-rails` | Qwen3-Coder-30B-A3B | 866 | 16 | attention + routed experts via `target_parameters` | no, only merged GGUFs |
| `krush420/qwen3-coder-30b-sre-lora` | Qwen3-Coder-30B-A3B | 103 | 16 | q/k/v/o | yes, `adapter.gguf` (type not read, unverified) |

Sources: `https://huggingface.co/<repo>` README, `/raw/main/adapter_config.json`, and the `siblings` list from `https://huggingface.co/api/models/<repo>`. dymoo's count also includes its MTP GGUF downloads (lora.md section 0).

Eomoe runs Qwen4, not Qwen3-30B-A3B or Qwen3-Coder-30B-A3B (lora.md section 1 table), so the Qwen3 adapters only matter if those models are added.

### 2.3 How to spot a QLoRA adapter

Nothing in the weights tells you. Look for:

- tags `qlora`, `bitsandbytes`, `4-bit`;
- README text: `QLoRA`, `NF4`, `load_in_4bit=True`, `BitsAndBytesConfig(... bnb_4bit_quant_type="nf4")`;
- `base_model_name_or_path` ending in `-bnb-4bit` or `-unsloth-bnb-4bit`. None of the MoE adapters above had this;
- for Unsloth runs, `load_in_4bit = True` in the README's training code.

For eomoe none of this changes anything. The adapter loads the same way.

## 3. What "QLoRA support" could mean for eomoe, and what each costs

### 3.0 First: the free win, Q8_0 LoRA GGUFs

- Unsloth's Qwen4 guide says Unsloth Desktop "automatically saves a Q8_0 LoRA GGUF", and its Python recipe calls `save_pretrained_gguf(..., save_method = "lora", quantization_method = "q8_0")`, then `llama-cli -m <first shard> --lora adapter.gguf` (https://unsloth.ai/docs/models/qwen4/train.md, Quickstart). Their GGUF page calls the Q8_0 LoRA GGUF "recommended" (gguf-training.md, "Saving and exporting").
- llama.cpp's converter can also write `--outtype q8_0` (LC convert_lora_to_gguf.py:290), and llama.cpp's loader has no dtype check on `lora_a` / `lora_b` (LC src/llama-adapter.cpp:268-375, only names and shapes are checked).
- eomoe refuses them: `attach_lora` returns `"LoRA type ... want F16, BF16 or F32"` for anything else (src/gguf.rs, in `attach_lora`). But the same function already turns each LoRA tensor into f32 with `crate::quant::dequant_row`, which handles Q8_0. So the fix is one `matches!` arm.
- Whether Unsloth's Qwen4 LoRA GGUF uses the fused `attn_qkv_gate` name eomoe's base uses: likely, since it is meant to load in llama.cpp on the same Unsloth GGUF, which has `attn_qkv_gate` (section 3.2). Not checked (unverified).

### 3.1 (a) Loading PEFT safetensors directly, with no convert step

What llama.cpp's converter does that eomoe would have to copy:

1. **Read safetensors.** 8-byte header length, a JSON header, raw tensors. eomoe has no safetensors reader today (no match in src/), but `serde_json` and `half` are already dependencies (Cargo.toml).
2. **Map names.** Strip `.lora_A.weight` / `.lora_B.weight` to the base name (LC convert_lora_to_gguf.py:274-275), then map the HF name to the GGUF name with the arch's normal tensor map, e.g. `model.layers.N.self_attn.q_proj` to `blk.N.attn_q`. Qwen4 adapters come with two prefixes, `model.layers...` and `model.language_model.layers...` (section 1.2 headers).
3. **No transpose for normal matrices.** PEFT A is [r, in] and B is [out, r] in torch order, which is GGUF `lora_a` ne [in, r] and `lora_b` ne [r, out], the layout llama.cpp checks (LC src/llama-adapter.cpp:366-374). Only `token_embd` gets `lora_a.T` (LC convert_lora_to_gguf.py:527), and eomoe refuses `token_embd` anyway.
4. **Qwen4 / Qwen3.5 DeltaNet V-head reorder.** Qwen4 has 16 key heads and 32 value heads (https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json, `linear_num_key_heads`, `linear_num_value_heads`). The converter reorders V heads from grouped to tiled order in `in_proj_qkv` (V rows only), `in_proj_z`, `in_proj_b`, `in_proj_a` (rows) and `out_proj` (columns). For LoRA it permutes the rows of B or the columns of A instead (`_reorder_v_heads`, https://github.com/ggml-org/llama.cpp/blob/ce045362/conversion/qwen.py lines 563-587 and 690-740). Get this wrong and the delta lands on the wrong heads with no error.
5. **Fused tensors.** The Qwen4 converter writes `attn_qkv_gate = [attn_qkv ; attn_gate]` and `ssm_beta_alpha = [ssm_beta ; ssm_alpha]` on DeltaNet layers (`_SHARED_INPUT_MERGES`, https://github.com/ggml-org/llama.cpp/blob/ce045362/conversion/qwen4exp.py), but skips that merge for LoRA tensors (`hasattr(data, "get_lora_A_B")`, qwen.py line 532). That is why converted Qwen4 LoRAs name `attn_qkv` + `attn_gate` and fail on the fused base. noisebridge fixes it with a block-diagonal fold: `dW = [s1 B1 A1 ; s2 B2 A2]`, rank r1 + r2, B scaled so `alpha / rank` still comes out right (training/merge_qkv_gate.py docstring). Because eomoe merges at load, it can do the simpler thing: add each half's `B A` to its own row range.
6. **Scale.** `alpha / r`, or `alpha / sqrt(r)` if `use_rslora` (section 1.3). Refuse `use_dora`, `target_parameters`, `modules_to_save` and anything not a `lora_A` / `lora_B` pair, as the converter does.

Cost: a few hundred lines per architecture family, most of it the Qwen4 reorder and fold. Oracle: run `convert_lora_to_gguf.py` on the same adapter and check that eomoe's in-memory `lora_a` / `lora_b` match the GGUF tensors exactly (no GPU needed), then reuse the Phase 25 differential logits gate. Value: saves the user one Python step. Most popular Qwen4 adapters already ship a LoRA GGUF (lora.md section 2, and 4 of the 7 rows in section 2.2).

### 3.2 (b) Unmerged runtime LoRA on a quantized base

Today eomoe merges at load and stores the merged matrix as Q8_0 (STATUS.md, Phase 25, "How eomoe applies it"). The other way, as llama.cpp does it: keep the base as is and add `scale * B (A x)` at every adapted matmul (LC src/llama-graph.cpp `build_lora_mm`, see lora.md section 4.2).

**Memory for Qwen4-35B-A3B.** Dims from config.json: hidden 2048, 16 query heads x 256 with an output gate, 2 KV heads x 256, 10 full-attention layers and 30 DeltaNet layers, shared expert 512 wide, 40 layers (https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json). GGUF shapes from eomoe's base header:

| matrices | count | shape (in x out) | elements |
|---|---:|---|---:|
| `attn_q` | 10 | 2048 x 8192 | 167,772,160 |
| `attn_k`, `attn_v` | 10 + 10 | 2048 x 512 | 20,971,520 |
| `attn_output` | 10 | 4096 x 2048 | 83,886,080 |
| `attn_qkv_gate` | 30 | 2048 x 12288 | 754,974,720 |
| `ssm_out` | 30 | 4096 x 2048 | 251,658,240 |
| `ffn_{gate,up,down}_shexp` | 120 | 2048 x 512 | 125,829,120 |
| total (what dymoo / jamesarslan / noisebridge touch) | 220 | | 1,405,091,840 |

Bytes per element: Q8_0 is 34 bytes per 32 (8.5 bits), Q4_K is 144 bytes per 256 (4.5 bits) (ggml block sizes).

- If these were Q4_K: 1,405,091,840 x 4.5 / 8 = 790 MB = **754 MiB**.
- Merged into Q8_0: 1,405,091,840 x 8.5 / 8 = 1,493 MB = **1,424 MiB**. Growth: **670 MiB**.
- Unmerged, F16 A and B: each matrix costs `r x (in + out) x 2` bytes. Sum of `in + out`: full attention 21,504 per layer x 10 = 215,040; DeltaNet 20,480 x 30 = 614,400; shared expert 7,680 x 40 = 307,200; total 1,136,640. That is 2.17 MiB per unit of rank: **17 MiB at r = 8, 35 MiB at r = 16, 69 MiB at r = 32**.
- So on a Q4_K base, unmerged r = 16 would be 754 + 35 = 789 MiB against 1,424 MiB merged: **about 635 MiB saved**.

**But the real Qwen4 GGUFs are already Q8_0 there.** Tensor types read from the headers:

| GGUF | attn_q/k/v/output | attn_qkv_gate | ssm_out | shared expert |
|---|---|---|---|---|
| ggml-org Q4_K_M (eomoe, local) | Q8_0 | Q8_0 | Q8_0 | Q8_0 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M | Q8_0 (Q5_K on the MTP layer) | Q8_0 | Q8_0 | Q8_0 |
| `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_XL | Q8_0 (Q5_K on the MTP layer) | Q8_0 | Q8_0 | Q8_0 |

(Unsloth headers read with 16 MiB range requests on `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/<quant>/<file>`.)

So for Qwen4, merging costs **0 extra bytes**, and unmerged would cost 17 to 69 MiB **more**. The memory case for runtime LoRA only shows up on bases with 4-bit attention. Example, eomoe's local Qwen3.8-27B Q4_K_M (dense; attention is Q4_K/Q6_K):

| part | now | as Q8_0 | merge growth | unmerged F16 A+B |
|---|---:|---:|---:|---:|
| q/k/v/o, 16 layers | 910 MiB | 1,700 MiB | 790 MiB | 1.25 MiB per rank (80 MiB at r = 64) |
| DeltaNet qkv/gate/out, 48 layers | 3,279 MiB | 5,610 MiB | 2,331 MiB | 3.47 MiB per rank |
| dense MLP, 64 layers | 9,881 MiB | 17,340 MiB | 7,459 MiB | 8.25 MiB per rank |

`posprivacy/teachmaster` (q/k/v/o, r = 64) would cost 790 MiB merged versus 80 MiB unmerged on that model (lora.md section 2 for the adapter).

**Speed cost (estimate, unverified).** Extra math is small: `2 x r x 1,136,640` = 36 MFLOP per token at r = 16, against 2.8 GFLOP for the same base matrices (1.3%). The real cost is launches: 220 adapted matrices means 440 extra tiny GEMVs per token if not fused. At eomoe's 52 tok/s (19 ms per token, STATUS.md Phase 25) and a few microseconds each, that could be 5 to 10% (my guess, not measured). Merged costs nothing (STATUS.md: 51.8 vs 52.0 tok/s).

**What unmerged buys:**

- Several adapters on one base, and changing scales live. llama.cpp's server: `GET /lora-adapters` lists `{id, path, scale}`; `POST /lora-adapters` sets global scales, scale 0 turns one off; the request field `lora: [{"id": 0, "scale": 0.5}]` overrides per request, missing ids default to 0, and "requests with different LoRA configurations will not be batched together"; `--lora-init-without-apply` loads at scale 0 (https://github.com/ggml-org/llama.cpp/blob/ce045362/tools/server/README.md lines 258, 654, 1365-1400). There is no endpoint to load a new file at runtime, so "hot-swap" means only among adapters loaded at startup.
- The prompt cache must be keyed by the adapter set. llama.cpp skips its disk cache for other LoRA setups (README line 1309, `prompt_cache_disk_skips_total` reason `lora`).
- It is gateable: llama.cpp does all of this, so the per-request goldens can come from the oracle.

### 3.3 (c) Real QLoRA fine-tuning inside eomoe

What is known to work, from Unsloth's docs:

- **Qwen4-35B-A3B on 8 GB:** "UD-Q4_K_XL fits on 8GB VRAM + 32GB RAM with attention LoRA and Auto offload", training a LoRA straight on the GGUF while the base "stays packed and frozen" (https://unsloth.ai/docs/models/qwen4/train.md; https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training.md). VRAM budget "About 5 to 6 GB" for Qwen4 UD-Q4_K_XL with attention LoRA at 1024 tokens (gguf-training.md). A free T4 ran UD-IQ1_S at 12.4 GB peak, 14.5 s per step (same page, benchmarks table). They tell users to start with attention LoRA and keep the routed experts and engram frozen.
- **Qwen4 loss gap versus BF16** (40 steps, rank 16 including experts, RTX PRO 6000): GGUF UD-Q4_K_XL 0.009 at 44 GB peak; NF4 experts only 0.011 at 41-42 GB; NF4 every linear 0.028; BF16 rerun noise 0.005; BF16 itself 84 GB (qwen4/train.md and gguf-training.md tables).
- **Qwen3-30B-A3B:** "works on just 17.5GB VRAM" with QLoRA, but the 16-bit model must be downloaded and turned into 4-bit on the fly because importing 4-bit bitsandbytes MoE models has issues; the router is not trained by default (https://unsloth.ai/docs/models/tutorials/qwen3-how-to-run-and-fine-tune.md, "Qwen3 MOE models fine-tuning"). 16-bit LoRA of Qwen3-30B-A3B "uses 63GB" (https://unsloth.ai/docs/basics/faster-moe.md).
- The Unsloth pages disagree: faster-moe.md says 4-bit QLoRA for MoE is not recommended because bitsandbytes does not support it and sets `load_in_4bit = False` for Qwen3-30B-A3B; the newer Qwen4 page says NF4 now quantizes only the routed experts (PR #22701, 2026-12-11). Whether Qwen3-30B-A3B also trains from a GGUF on 8 GB is not stated on the pages I read (unverified).
- General table: QLoRA needs about 26 GB VRAM for 32B and 30 GB for 40B dense models (https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md). MoE with offload is far less, as above.

Is it doable on this box (RTX 5060 8 GB + 64 GB RAM)? By Unsloth's numbers, yes for Qwen4 attention LoRA with Unsloth itself (8 GB + 32 GB is their stated minimum). Not run here (unverified). It cannot share the GPU with a running eomoe server.

What eomoe would have to build to train by itself:

- A backward pass for every op on the path from loss to the adapted weights: cross-entropy, LM head, RMSNorm (Unsloth traced fp16 overflow to the gated RMSNorm backward in the first DeltaNet layer, qwen4/train.md "NaN gradient norms"), full attention with QSA and partial RoPE, the DeltaNet recurrent scan, SwiGLU, the hyper-connection mixers, PLE, and the MoE block. Gradients must flow through the expert outputs and the router weights even when the router and experts are frozen.
- Matmuls whose weights stay quantized: `dX = dY * dequant(W)^T` for Q4_K / Q8_0 / IQ types. The QLoRA paper does exactly this with NF4, dequantizing to BF16 each time (paper section 3).
- Activation memory: gradient checkpointing. The paper calls it important and adds paged optimizers to survive its memory spikes (paper sections 2 and 3). PEFT's `prepare_model_for_kbit_training` turns it on by default and casts norms to fp32 (https://github.com/huggingface/peft/blob/f65931fd/src/peft/utils/other.py line 161).
- Optimizer state for the LoRA weights only: AdamW keeps two fp32 moments. At r = 16 on the 220 Qwen4 matrices (18 M params, section 3.2) that is about 18 M x (4 weight + 4 grad + 8 Adam) = 290 MB. Small; Unsloth uses `adamw_8bit` anyway.
- Data side: chat template, masking so only assistant tokens count, batching, packing, a learning-rate schedule, checkpoints, and export as a LoRA GGUF.
- NF4 itself is not needed. The base is already 4-bit GGUF; Unsloth's GGUF training shows that works with the same loss as NF4 or better (tables above).

Oracle problem: the project rule is a gate against llama.cpp output. llama.cpp's own training is "technically functional (for FP32 models and limited hardware setups) but the code is very much WIP", tested on Stories 260K and Llama 3.2 1B, and flash attention has no backward pass (https://github.com/ggml-org/llama.cpp/blob/ce045362/examples/training/README.md). So there is no llama.cpp oracle for Qwen4 training. The best gate would be indirect: train with eomoe, export the LoRA GGUF, and check that llama.cpp with that adapter matches eomoe's logits, plus a loss curve compared with an Unsloth run. Neither checks the gradients themselves against llama.cpp.

## 4. Recommendation, ranked by user value for the effort

1. **Accept Q8_0 LoRA tensors in `--lora`.** Effort: one `matches!` arm in `attach_lora` plus a no-GPU test (the tiny-GGUF writer in tests/common already exists). Value: high. It is what Unsloth writes by default, and Unsloth is how most people will QLoRA-train Qwen4 on a small GPU. Gate: convert the Pi-LoRA PEFT file with `convert_lora_to_gguf.py --outtype q8_0`, capture llama.cpp goldens with it, and reuse the Phase 25 differential gate. Also add one line to README: "QLoRA adapters are normal LoRA adapters; train on any 4-bit base, serve with `--lora`."
2. **Fold split `attn_qkv` + `attn_gate` (and `ssm_beta` + `ssm_alpha`) LoRA pairs into the fused base tensor at load.** Effort: small, because eomoe merges at load, so each half adds to its own row range. Value: medium. Every Qwen4 LoRA made with upstream `convert_lora_to_gguf.py` uses the split names (section 3.1 item 5), including dymoo's "unmerged" file (100K downloads, QLoRA). llama.cpp itself refuses these on the fused base, so the gate must use a folded file made by a script like noisebridge's as the oracle input, and compare eomoe on the split file with llama.cpp on the folded file.
3. **Direct PEFT safetensors loading.** Effort: medium (safetensors reader, name map, DeltaNet V-head reorder, fold, rsLoRA scale, refusals). Value: medium-low, since most popular adapters already ship GGUFs. Gate: tensor-exact against `convert_lora_to_gguf.py` output (no GPU), then the existing logits gate. Do it only after 1 and 2, and only if users ask.
4. **Unmerged runtime LoRA with `/lora-adapters` and per-request `lora`.** Effort: large (new matmul path, API, no batching across adapter sets, prompt cache keyed by adapter). Value: low on Qwen4, because merging costs no memory there (attention is Q8_0 already) and unmerged would be a bit slower. It becomes worth it for bases with 4-bit attention (Qwen3.8-27B: 790 MiB to 2.3 GiB saved) or when someone wants several adapters live. Fully gateable against llama.cpp's server.
5. **Training (real QLoRA) inside eomoe.** Effort: very large (backward for DeltaNet, attention, MoE, hyper-connections; checkpointing; optimizer; data pipeline). Value: low next to the effort, because Unsloth already trains Qwen4 LoRAs on 8 GB VRAM + 32 GB RAM from the same GGUF family. And there is no llama.cpp oracle for training these models, so it cannot meet the gate rule. Recommendation: do not build it. Point users to Unsloth GGUF training, then serve the result with `eomoe serve --lora` (which needs item 1).

## 5. Unverified, collected

- That `convert_lora_to_gguf.py` works when `base_model_name_or_path` is a `*-bnb-4bit` repo (read the code, not run).
- Whether `darkdarkcocoa`'s own converter fixes the rsLoRA scale.
- Any measured effect of running a bitsandbytes-NF4-trained adapter on a Q4_K_M GGUF base. Found none; the "merge into full precision only" rule is folklore as far as I could find.
- Whether Unsloth's Qwen4 Q8_0 LoRA GGUF uses fused `attn_qkv_gate` names.
- The tensor type inside `krush420/qwen3-coder-30b-sre-lora/adapter.gguf`.
- Whether Qwen3-30B-A3B GGUF training fits 8 GB in Unsloth.
- That this box (8 GB + 64 GB) runs Unsloth Qwen4 GGUF training; Unsloth says 8 GB + 32 GB is enough.
- The 5 to 10% decode cost for unmerged LoRA on Qwen4 is my estimate, not a measurement.
- QLoRA classification relies on what uploaders wrote; the weights look the same either way. Download counts are a 2026-12-17 snapshot, and my own reads of adapter_config.json count as downloads.
