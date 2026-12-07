#!/usr/bin/env python3
"""stage_report.py: per-stage GPU ms per decode window from a Strata log (STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1).
(Re-created on the server 2026-11-13: the Mac copy was not reachable.)

Reads the "strata decode timing:" and "strata decode GPU stages" lines written after --from-line (default: all),
weights each by its window count, and prints the mean per stage for stage 0 (card 0), stage 1 (card 1) and both.

usage: stage_report.py LOG [--from-line N] [--min-windows 20] [--label NAME] [--json OUT]
"""
import json, re, sys

def num_pairs(seg):
    """'name 1.23 other name 4.5' -> {name: 1.23, 'other name': 4.5}"""
    out = {}
    for m in re.finditer(r"([A-Za-z0-9+/()\-\. ]*?[A-Za-z)+])\s+(-?\d+\.\d+)(?=\s|$)", seg):
        out[m.group(1).strip()] = float(m.group(2))
    return out

a = sys.argv[1:]
log = a[0]
start = int(a[a.index("--from-line") + 1]) if "--from-line" in a else 0
minw = int(a[a.index("--min-windows") + 1]) if "--min-windows" in a else 20
label = a[a.index("--label") + 1] if "--label" in a else log
W = 0; tim = {}; st = [{}, {}]; tok = 0.0; cur = None
for i, line in enumerate(open(log, errors="replace"), 1):
    if i <= start:
        continue
    m = re.match(r"strata decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = (.*)", line)
    if m:
        w = int(m.group(1)); cur = w if w >= minw else None
        if cur:
            W += w; tok += w * float(m.group(3))
            d = {"ms/window": float(m.group(4)), "avg T": float(m.group(2))}
            for k in ("verify", "GPU-reach wait", "per-layer host", "commit/emit", "draft", "VRAM hits", "CPU experts"):
                mm = re.search(re.escape(k) + r" ([\d.]+)", m.group(5))
                if mm: d[k] = float(mm.group(1))
            for k, v in d.items(): tim[k] = tim.get(k, 0.0) + w * v
        continue
    m = re.match(r"strata decode GPU stages(, stage 1)? \(ms/window\): (.*)", line)
    if m and cur:
        s = 1 if m.group(1) else 0
        for part in m.group(2).split("|"):      # "GDN layers: ..." | "QSA layers: ..." | "total N ms/window over W windows"
            part = part.strip()
            pre = "GDN " if part.startswith("GDN layers:") else "QSA " if part.startswith("QSA layers:") else ""
            if not pre:
                mm = re.match(r"total ([\d.]+)", part)
                if mm: st[s]["TOTAL (engine)"] = st[s].get("TOTAL (engine)", 0.0) + cur * float(mm.group(1))
                continue
            for k, v in num_pairs(part.split(":", 1)[1]).items():
                st[s][pre + k] = st[s].get(pre + k, 0.0) + cur * v
if not W:
    sys.exit("no decode timing lines with >= %d windows" % minw)
res = {"label": label, "windows": W, "tokens/window": tok / W, "timing": {k: v / W for k, v in tim.items()},
       "stage0": {k: v / W for k, v in st[0].items()}, "stage1": {k: v / W for k, v in st[1].items()}}
res["tok/s (windows only)"] = 1000.0 * res["tokens/window"] / res["timing"]["ms/window"]
print(f"== {label}: {W} windows, {res['tokens/window']:.2f} tokens/window, {res['timing']['ms/window']:.2f} ms/window "
      f"-> {res['tok/s (windows only)']:.1f} tok/s")
print("   " + "  ".join(f"{k} {v:.2f}" for k, v in res["timing"].items()))
keys = list(dict.fromkeys(list(res["stage0"]) + list(res["stage1"])))
print(f"   {'stage (ms/window)':28s} {'card0':>7s} {'card1':>7s} {'both':>7s}")
for k in keys:
    x, y = res["stage0"].get(k, 0.0), res["stage1"].get(k, 0.0)
    print(f"   {k:28s} {x:7.2f} {y:7.2f} {x + y:7.2f}")
# the same stage summed over both layer kinds and both cards
comb = {}
for s_ in (res["stage0"], res["stage1"]):
    for k, v in s_.items():
        if k.startswith(("GDN ", "QSA ")): comb[k[4:]] = comb.get(k[4:], 0.0) + v
res["combined"] = comb
print("   by stage, GDN+QSA, both cards: " + "  ".join(f"{k} {v:.2f}" for k, v in sorted(comb.items(), key=lambda t: -t[1]) if v >= 0.3))
if "--json" in a:
    json.dump(res, open(a[a.index("--json") + 1], "w"), indent=1)
