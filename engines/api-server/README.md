# api-server

**Not a model engine.** This is the OpenAI-compatible HTTP server that sits in front of the split engines ([qwen4-35b-3xp100](../qwen4-35b-3xp100/), [qwen3.8-flashnext-3xp100](../qwen3.8-flashnext-3xp100/), [qwen3.8-flashnext-2xp100](../qwen3.8-flashnext-2xp100/)). It takes the API requests (`/v1/chat/completions`), applies the chat template and tokenizer, streams the answers back, and hands the actual computation to the engine. This page also covers our earlier work on the project's original engine: a dp4a correctness fix and sm60 (Pascal) kernel experiments.

<img src="../../docs/cards/api-server.svg" alt="api-server engine card" width="100%">

| | |
|---|---|
| **Role** | The HTTP/OpenAI front end of the split engines (**in production**); the original engine itself is retired |
| **Forked from** | [Niko1221/Strata](https://github.com/Niko1221/Strata) `main` @ `ffa80d73`; the server is Strata v0.2.9 (`c62d5e3`) |
| **Our changes** | [`patches/`](patches/): a dp4a fix, sm60 kernel work, server statistics |
| **License** | MIT (see [THIRD-PARTY-NOTICES.md](../../THIRD-PARTY-NOTICES.md)) |


## Our changes

1. **[`patches/production-dp4a.diff`](patches/production-dp4a.diff):** in the P100 emulation of DP4A (4× `vmad`), the accumulator's inline-assembly constraint changes from `"+r"` to `"+&r"` (early clobber). That stops the compiler from giving an input the same register as the accumulator.
2. **[`patches/strata-opt-sm60-kernels.diff`](patches/strata-opt-sm60-kernels.diff):** the same fix, plus sm60 kernel work: exact sign handling, IQ2_XS in mode 8, sign tables, an hc-down kernel and dense variants.
   - **Result:** gate/up for all 48 layers is 28.8 % faster (11.66 → 8.31 ms), about **+5 % tok/s**, and bit-exact.
   - **Status:** never deployed; the original engine was retired first.
   - **Write-up:** [`sm60-kernel-work/REPORT-2026-11-13.md`](sm60-kernel-work/REPORT-2026-11-13.md).
3. **[`patches/strata-v0.2.9-server-stats.diff`](patches/strata-v0.2.9-server-stats.diff):** the server sums the per-request draft acceptance and expert-cache hits. Its monitor page shows "expert cache X % hit · drafts Y % accepted", which pairs with `FNX_EC_STAT` in [qwen4-35b-3xp100](../qwen4-35b-3xp100/).

**[`sm60-kernel-work/`](sm60-kernel-work/)** holds:
- the patch scripts;
- micro-benchmarks for memory bandwidth, peer-to-peer sync and sm60 instruction rates;
- the A/B and hash-check scripts.

[LOOPED.md](LOOPED.md) covers the "looped" Flash Next reference behind the work-in-progress adapter.
