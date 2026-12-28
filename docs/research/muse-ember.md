# Muse Ember: can eomoe run it?

Date: 2026-12-28.

Short answer: **no.** Muse Ember is a closed-weights Meta model. It is sold only through Meta's API and a few cloud resellers. There is no config.json, no GGUF, and no llama.cpp arch for it, so there is nothing for eomoe to load. Questions 2 to 6 of the brief (architecture diff, GGUF file, llama.cpp support, chat format, incorporation plan) cannot be answered from primary sources because the sources do not exist.

Method: HF API searches without a token, Meta's launch post, a provider listing, a grep of both local llama.cpp trees, and a GitHub search of upstream llama.cpp. No downloads, no builds, no GPU jobs.

## What Muse Ember is

| Fact | Value | Source |
|---|---|---|
| Maker | Meta (Muse family) | https://research.meta.ai/blog/muse-ember |
| Released | 2026-11-09 | https://research.meta.ai/blog/muse-ember |
| API model id | `muse-ember-1.0` | https://research.meta.ai/blog/muse-ember |
| Access | Muse Code, Meta Model API (dev.meta.ai), Google Cloud, Oracle Cloud; Cloudflare lists it as `meta/muse-ember-1.0` | https://research.meta.ai/blog/muse-ember, https://developers.cloudflare.com/ai/models/meta/muse-ember-1.0/ |
| Purpose | "Meta's fast, efficient model ... built for subagent workloads" | https://developers.cloudflare.com/ai/models/meta/muse-ember-1.0/ |
| Inputs | text, images, audio, video | https://research.meta.ai/blog/muse-ember |
| Context | 1M tokens, up to 512K output | https://research.meta.ai/blog/muse-ember |
| Size, architecture | not disclosed | https://research.meta.ai/blog/muse-ember |
| Weights | none published. The launch post says nothing about open weights or Hugging Face; Epoch AI lists it as closed weights | https://research.meta.ai/blog/muse-ember, https://epoch.ai/models/muse-ember |
| Successor | Muse Ember 1.1, also API only (third-party listing) | https://www.llmreference.com/model/muse-ember-1.1/meta-model-api |

## Checks that came back empty

| Check | Result | Source |
|---|---|---|
| HF search `Muse-Ember`, `muse-ember`, `muse_ember`, `MuseEmber`, `Muse Ember` | 0 repos | `https://huggingface.co/api/models?search=<q>` |
| All `meta-models` repos | 14 repos: Muse Glimmer 30B, Muse Glimmer 1.5 30B (and its GGUF, INT4, NVFP4, ExecuTorch, assistant variants), Muse Spark Open 816B-A42B. No Ember | https://huggingface.co/api/models?author=meta-models&limit=100 |
| HF search `muse` (top 40 by downloads) | Glimmer, Glimmer 1.5 and Spark Open repos and their fine-tunes only | https://huggingface.co/api/models?search=muse&sort=downloads&direction=-1 |
| Local oracle tree `~/.local/share/eomoe/oracle/llama.cpp-qwen4` (db7654fe, 2026-12-05) | no `ember` arch; Muse arches are `muse-glimmer` and `muse-spark` only | `src/llama-arch.cpp:84-85` |
| Second local tree `~/.local/share/local-code-llm/llama.cpp` (e6443bd7, 2026-11-24) | same, no `ember` | `src/llama-arch.cpp:83-84` |
| Upstream llama.cpp PRs mentioning `muse` or `ember` | only Glimmer work (for example #35521 Q4_F type, #35154 SWA cache types, #35889 tool turns); nothing for Ember | `gh search prs --repo ggml-org/llama.cpp muse` |

## Closest candidates

| Candidate | What it is | Fits 8 GB + 64 GB? | eomoe status |
|---|---|---|---|
| `meta-models/Muse-Glimmer-1.5-30B` | Meta's open small Muse model, 30B dense, Apache 2.0 | yes (Q4_K 15.7 GB) | **already supported** (STATUS.md Phase 29) |
| `meta-models/Muse-Glimmer-30B` | Glimmer 1.0, same arch | yes | same module as 1.5 (`docs/research/hf-top-models.md`, Glimmer 1.0 note) |
| `meta-models/Muse-Spark-Open-816B-A42B` | open Muse Spark, 822,036,529,664 params, `MuseSparkForConditionalGeneration`, license "other" (Muse Model License), created 2026-09-15, 8,870 downloads / 790 likes | **no**: smallest GGUF found, Interchained Q4_K_M, is about 499.5 GB in 3 parts | not supported; llama.cpp arch `muse-spark` is in the local tree (`src/llama-arch.cpp:85`) | 
| `Kryzern/Ember-4-35B-A3B` | community fine-tune named "Ember", base `Qwen/Qwen4-35B-A3B`, Apache 2.0, 316 downloads, not a Meta model | yes | base arch already supported (STATUS.md Phase 22) |
| `dihazkawsar/Ember-1`, `Ember-2`, `Kryzern/Ember-2-Mini-GGUF` | unrelated community models named "Ember" | not checked | not checked |

Sources for the table: https://huggingface.co/api/models/meta-models/Muse-Spark-Open-816B-A42B, https://huggingface.co/api/models/Interchained/Muse-Spark-Open-816B-A42B-GGUF/tree/main?recursive=true, https://huggingface.co/api/models/Kryzern/Ember-4-35B-A3B, https://huggingface.co/api/models?search=Ember&sort=downloads&direction=-1.

## What to do

- Nothing to build now. Watch `https://huggingface.co/api/models?author=meta-models` for an Ember repo. Meta's open-weight promise named Muse Spark 1.2, not Ember (third-party reporting, not checked against a Meta page).
- If Meta does publish Ember weights, redo this file with the Glimmer section of `docs/research/hf-top-models.md` as the template: config.json diff against Glimmer, official GGUF file and LFS sha256, llama.cpp arch and parser, oracle recipe.
- If the user meant Glimmer, it already runs (Phase 29, `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`).
