#!/usr/bin/env python3
"""Inter-token latency across workload switches: Rust code <-> document translation.
usage: itl.py <port> <out.json> [streams]   (server already running; streams > 1 runs that many
clients at once, client i starting at task i so Rust and translation mix in every step)"""
import json, sys, threading, time, urllib.request

PORT, OUT = int(sys.argv[1]), sys.argv[2]
C = int(sys.argv[3]) if len(sys.argv) > 3 else 1
DOC = ("The town library opens at nine in the morning and closes at six in the evening on weekdays. "
       "On Saturdays it closes at noon, and on Sundays it stays closed. Anyone who lives in the town can get a "
       "library card for free; you only need to bring a letter or a bill with your name and address on it. "
       "With a card you can borrow up to ten books at a time for three weeks. If you need a book for longer, "
       "you can renew it twice, either at the front desk or on the library website, as long as nobody else has "
       "asked for it. Late books cost ten cents a day, up to a limit of five dollars per book. Children's books "
       "never have late fees. The library also lends board games, musical instruments and tools such as drills "
       "and ladders, but these must come back within one week. On the second floor there are quiet study rooms "
       "that you can book for two hours a day. Please keep phone calls in the lobby, and do not bring food "
       "upstairs. Every Wednesday afternoon a volunteer helps older people with phones and computers, and on "
       "the first Saturday of each month there is a book sale where every paperback costs one dollar. ") * 2
TASKS = [
    ("rust", "Write a complete Rust program that implements an LRU cache with a HashMap and a doubly linked list "
             "stored in a Vec, with get, put and a small test module. Only output code."),
    ("translate", "Translate this text into German. Only output the translation.\n\n" + DOC),
    ("rust", "Write a complete Rust program for a command line tool that reads a CSV file, groups rows by the "
             "first column and prints the sum and mean of the third column per group, with error handling. "
             "Only output code."),
    ("translate", "Translate this text into French. Only output the translation.\n\n" + DOC),
    ("rust", "Write a complete Rust program that parses simple arithmetic expressions with + - * / and "
             "parentheses into an AST with a recursive descent parser and evaluates it, with tests. Only output code."),
    ("translate", "Translate this text into Spanish. Only output the translation.\n\n" + DOC),
]

def run(prompt):
    body = {"model": "local-code", "temperature": 0, "max_tokens": 400, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0, times, usage = time.perf_counter(), [], None
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                if c.get("delta", {}).get("content"):
                    times.append(time.perf_counter() - t0)
    return times, usage

def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p / 100 * len(v)))]

res, lock = [], threading.Lock()

def client(i):
    for kind, prompt in TASKS[i:] + TASKS[:i]:
        times, usage = run(prompt)
        with lock:
            record(kind, times, usage)

def record(kind, times, usage):
    gaps = [1000 * (b - a) for a, b in zip(times, times[1:])]
    n = usage["completion_tokens"]
    r = {"kind": kind, "prompt_tokens": usage["prompt_tokens"], "tokens": n, "chunks": len(times),
         "ttft_ms": round(1000 * times[0]), "decode_tps": round((n - 1) / (times[-1] - times[0]), 1),
         "p50": round(pct(gaps, 50), 1), "p95": round(pct(gaps, 95), 1), "p99": round(pct(gaps, 99), 1),
         "max": round(max(gaps), 1), "first32_mean": round(sum(gaps[:32]) / 32, 1),
         "rest_mean": round(sum(gaps[32:]) / max(1, len(gaps) - 32), 1), "gaps": [round(g, 1) for g in gaps]}
    res.append(r)
    print({k: v for k, v in r.items() if k != "gaps"}, flush=True)

t0 = time.perf_counter()
ts = [threading.Thread(target=client, args=(i,)) for i in range(C)]
for t in ts:
    t.start()
for t in ts:
    t.join()
g = [x for r in res for x in r["gaps"]]
print(f"ALL streams={C}: p50 {pct(g, 50):.1f} p95 {pct(g, 95):.1f} p99 {pct(g, 99):.1f} max {max(g):.1f} ms, "
      f"total {sum(r['tokens'] for r in res) / (time.perf_counter() - t0):.1f} tok/s incl. prefill", flush=True)
json.dump(res, open(OUT, "w"))
