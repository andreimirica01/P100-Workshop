# qwen4-35b-3xp100

The production engine for **Qwen4-35B-A3B**. A three-card split engine: every layer of the model is split across all three P100s, each card holding part of every expert, with MTP and n-gram lookup drafting and an adaptive draft-chain length. Qwen4-35B support is our own branch on top of the fork.

<img src="../../docs/cards/qwen4-35b-3xp100.svg" alt="qwen4-35b-3xp100 engine card" width="100%">

| | |
|---|---|
| **Serves** | Qwen4-35B-A3B Q8_0 (**production**) |
| **GPUs** | 3, all cards on every layer |
| **Forked from** | [Kenzu/qwen3.8-flash-next-2x-p100](https://github.com/Kenzu/qwen3.8-flash-next-2x-p100), branch `x99-p100` @ `7805ab9`: a three-card build of Megla123's P100 port of the Strata/sFNX split engine |
| **Our changes** | [`patches/qwen4-35b/`](patches/qwen4-35b/) (production), [`patches/qwen4-35b-speedup/`](patches/qwen4-35b-speedup/), [`patches/looped-adapter-port/`](patches/looped-adapter-port/) |
| **Launch** | [`deploy/`](deploy/): systemd unit and engine profile (secrets redacted) |
| **Sibling** | The same fork, unmodified, serves Qwen3.8 Flash Next on three cards: [qwen3.8-flashnext-3xp100](../qwen3.8-flashnext-3xp100/) |
| **License** | MIT (see [THIRD-PARTY-NOTICES.md](../../THIRD-PARTY-NOTICES.md)) |

## Performance on this machine

llmbench, 2026-12-07: greedy, thinking off, all cards at 1569 MHz with an undervolt and a 150 W cap. Method and every chart: [docs/benchmark.md](../../docs/benchmark.md).

| Model | Quant | GPUs | Writing | Reading 1k / 8k / 32k | Coding | Terminal | Reasoning | GPU W writing | Load |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | Q8_0 | 3 | **105.2 tok/s** | 654 / 1,808 / 1,981 tok/s | 100 % | 100 % | 94 % | 345 W | 130 s |

Since 2026-12-07 the 35B runs Unsloth's updated MTP draft head (+1.8 % writing, +6.7 % code); see [the MTP study](../../docs/benchmark.md#mtp-update-unsloth-dec-7).

## Our branch: Qwen4-35B-A3B (production)

Series in [`patches/qwen4-35b/`](patches/qwen4-35b/), applied on top of the fork point `7805ab9`:

1. **`FNX_EC_STAT`:** per-request expert-cache hit rate. Card 0 counts each decode window's distinct routed experts and how many had to be copied in, and reports hits and lookups on the `DONE` line. Counting only: no change to the math, decode speed unchanged (92 % hit rate on test prompts).
2. **Qwen4-35B-A3B geometry (`FNX_35B`):** compile-time geometry for the 35B (hidden 2048, 40 layers, 256 experts), padded to what the kernels expect, plus a load-time rewrite of the tensors.
3. **35B build:** attention padded to 24 heads, hyper-connection row groups, KV slots, and `engine/tools/mtp_35b.py`, which converts the GGUF's MTP layer into the engine's draft format.
4. **Ported upstream improvements**, all opt-in and bit-identical when off:
   - a learned MTP chain-stop rule (`FNX_DRAFT_STOP_ISO`, `FNX_DRAFT_TRACE`);
   - a GCLOCK expert cache (`FNX_CLOCK_K`);
   - a staged selection kernel (`FNX_QSA_STAGE`), `FNX_NUMA_RING` and `FNX_PF_STAGE_USED`.
5. **Missing experts on the CPU** (opt-in, ported): `FNX_CPU_EXPERTS=1` computes the routed experts that aren't in VRAM on the CPU from their RAM copies. `FNX_CPU_EXACT=1` makes that bit-exact with the cards.
6. **hc read's widest slice 320:** a wider read ran past the end of the down weights. With the fix, greedy output matches llama.cpp, and the engine writes about 98 tok/s with MTP (before the later speedups and the overclock).

**Production profile:** [`deploy/profile-server-3gpu-35b.json`](deploy/profile-server-3gpu-35b.json):
- Q8_0 GGUF with its MTP layer;
- `--spec 4 --lookup 15`;
- 512k context;
- expert routing profile, `FNX_EXPERT_DYN_GIB=31`, `FNX_CLOCK_K=3`, `FNX_QSA_STAGE=1`.

**Speedup series:** [`patches/qwen4-35b-speedup/`](patches/qwen4-35b-speedup/) (0007–0012) ports the upstream Qwen4-35B kernel work of 4–5 December, with its gates adapted to our build. It's built into a separate directory and **not deployed yet**. The analysis is in [`SPEEDUP-2026-12-06.md`](SPEEDUP-2026-12-06.md).

## Work in progress: Looped Flash Next adapter

[`patches/looped-adapter-port/`](patches/looped-adapter-port/) ports a "looped" Qwen3.8 Flash Next (a recurrent core run for several passes) into the split engine's decode and prompt paths. Not deployed. It's inspired by alesha-pro's Strata fork; see [`../api-server/LOOPED.md`](../api-server/LOOPED.md).
