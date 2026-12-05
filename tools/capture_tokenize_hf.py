#!/usr/bin/env python3
"""Tokenizer goldens from HF `tokenizers` with the model's own tokenizer.json (model-free oracle)
-> tests/golden/tokenize_<name>.json, same shape as tokenize.json (parse_special true: HF always
splits added tokens).

Usage: uv run --with tokenizers python tools/capture_tokenize_hf.py openai/gpt-oss-20b gpt-oss
       (also zai-org/GLM-4.7-Flash glm, Qwen/Qwen3.6-35B-A3B qwen36,
       google/gemma-4-26B-A4B-it gemma4, Qwen/Qwen4-35B-A3B qwen4, nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB bolt)
"""
import json, sys
from pathlib import Path
from tokenizers import Tokenizer

repo, name = sys.argv[1], sys.argv[2]
# Qwen4 keeps tokenizer.json under tokenizer-compat/ (its main tokenizer is tiktoken + remote code)
if name == "qwen4":
    from huggingface_hub import hf_hub_download
    tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer-compat/tokenizer.json"))
else:
    tok = Tokenizer.from_pretrained(repo)
root = Path(__file__).resolve().parent.parent / "tests" / "golden"
texts = [c["text"] for c in json.load(open(root / "tokenize.json"))]
texts += [
    "DON'T you KNOW it's 1234567 o'clock? They'll've we'D", "HTTPServerError camelCaseIdentifier XMLHttpRequest",
    "日本語のテキスト、中文文本。한국어", "emoji 🚀🔥 and café naïve façade", "tabs\tand\r\nCRLF\n\n\n   trailing   ",
    "path/to/file.rs:42\n// comment\n/* block */", "fn main() {\n    println!(\"{}\", 3.14159);\n}\n",
    "<|start|>user<|message|>Hello<|end|><|start|>assistant<|channel|>final<|message|>Hi<|return|>",
    "<|startoftext|><|endoftext|> <|call|><|constrain|>json",
    "[gMASK]<sop><|system|>sys<|user|>hi<|assistant|><think>x</think><tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call><|observation|>",
    "Hello!  How's it going? 你好世界 12345678 don't", "根据 参考资料, 演员 王 而 者 据",  # glm4 ignore_merges words
    "    \n\t  nbsp em-space", "x" * 300 + " " + "9" * 31,
    "नमस्ते दुनिया ক্ষমা தமிழ் ภาษาไทย",  # \p{M} combining marks (qwen35 pre-tokenizer)
    "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call><|im_end|>",
]
if name == "qwen4":  # n-gram PLE ids depend on exact token ids: code, numbers and tool markup
    texts += ["<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>describe<|im_end|>",
              "def f(x):\n    return [i**2 for i in range(x) if i % 3 == 0]  # 0xFF 1e-6 3.14\n"]
if name == "gemma4":  # SPM-style BPE: byte fallback, newline runs, its own turn tokens
    texts += ["<bos><|turn>user\nHi there<turn|>\n<|turn>model\n<|channel>thought\n<channel|>Hello<turn|>",
              "\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n x", "\x01\x7f\u0378 rare \U0001fae9 bytes",
              " leading space", "two  spaces   three"]
out = []
for t in dict.fromkeys(texts):
    ids = tok.encode(t, add_special_tokens=False).ids
    out.append({"text": t, "parse_special": True, "tokens": ids})
dst = root / f"tokenize_{name}.json"
dst.write_text(json.dumps(out, ensure_ascii=False, indent=0))
print("wrote", dst, len(out), "cases")
