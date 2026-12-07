#!/usr/bin/env python3
"""ab_hash.py: greedy A/B against a running Strata server: tok/s and a hash of every reply.
(Server-side stand-in for the Mac's ab_test.py with reply hashes; stdlib only.)

3 fixed prompts x ROUNDS rounds, temperature 0, 256 tokens, thinking off.  The reply text of each prompt is hashed
(sha256/16); with --base LABEL the hashes are compared with that label's record: "same-as-base 3/3" = no answer changed.
With --auth the API key is read from ~/strata-api-key.txt into memory (never printed); the test servers need none.

usage: ab_hash.py LABEL [--base LABEL0] [--rounds 2] [--url http://127.0.0.1:8080] [--out FILE.jsonl]
"""
import hashlib, json, os, statistics, sys, time, urllib.request

PROMPTS = [
    "Write a short story (about 200 words) about a lighthouse keeper who finds a message in a bottle.",
    "Write a Python function that parses a CSV file of orders (id, customer, amount, date) and returns "
    "the total amount per customer per month. Include type hints and a short docstring.",
    "Explain clearly how a CPU cache hierarchy (L1, L2, L3) works and why it matters for performance.",
]
a = sys.argv[1:]
label = a[0]
opt = lambda k, d: a[a.index(k) + 1] if k in a else d
url, rounds = opt("--url", "http://127.0.0.1:8080"), int(opt("--rounds", "2"))
out = os.path.expanduser(opt("--out", "~/ai-server-config/results/ab.jsonl"))
base = opt("--base", None)
AUTH = {}
if "--auth" in a:   # only for the production server; run_variant.sh's test server is localhost-only without a key
    AUTH = {"Authorization": "Bearer " + open(os.path.expanduser("~/strata-api-key.txt")).read().strip()}

def ask(prompt, max_tokens=256):
    body = json.dumps({"model": "strata", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                       "temperature": 0, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json", **AUTH})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    t = d.get("timings") or {}
    txt = d["choices"][0]["message"].get("content") or ""
    return {"decode": t.get("predicted_per_second"), "prompt": t.get("prompt_per_second"),
            "tokens": (d.get("usage") or {}).get("completion_tokens"), "hash": hashlib.sha256(txt.encode()).hexdigest()[:16]}

ask("Say hello in one sentence.", 32)   # warm-up, not counted
res = []
for rnd in range(rounds):
    for i, p in enumerate(PROMPTS):
        r = ask(p); r["prompt_id"] = i; res.append(r)
        print(f"  round {rnd + 1} prompt {i + 1}: decode {r['decode']} tok/s, prompt {r['prompt']} tok/s, {r['tokens']} tokens, hash {r['hash']}", flush=True)
# Replies depend on the expert-cache state (route tail skip), so round 2 of a prompt may differ from round 1 on the
# SAME engine; what must match is the whole sequence after a fresh start: reply k of this run vs reply k of the base run.
hashes = [r["hash"] for r in res]
dec = [r["decode"] for r in res if r["decode"]]
rec = {"label": label, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "decode_median": round(statistics.median(dec), 2),
       "decode_mean": round(statistics.mean(dec), 2), "decode_all": dec, "prompt_tps": [r["prompt"] for r in res],
       "hashes": hashes}
same = None
if base and os.path.exists(out):
    b = [json.loads(l) for l in open(out) if l.strip()]
    b = [x for x in b if x["label"] == base]
    if b:
        same = sum(x == y for x, y in zip(hashes, b[-1]["hashes"]))
        rec["base"] = base; rec["same_as_base"] = f"{same}/{len(hashes)}"
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "a").write(json.dumps(rec) + "\n")
print(f"RESULT {label}: decode median {rec['decode_median']} tok/s (mean {rec['decode_mean']})"
      + (f", same-as-base({base}) {rec['same_as_base']}" if same is not None else ""), flush=True)
