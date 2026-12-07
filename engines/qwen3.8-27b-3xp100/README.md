# qwen3.8-27b-3xp100

The dense Qwen3.8-27B on a P100-optimized llama.cpp, with the model's tensors split across all three cards over peer-to-peer and MTP drafting. Stock llama.cpp is kept beside it as the correctness reference.

<img src="../../docs/cards/qwen3.8-27b-3xp100.svg" alt="qwen3.8-27b-3xp100 engine card" width="100%">

| | |
|---|---|
| **Serves** | Qwen3.8-27B abliterated (huihui-ai), Q6_K_L |
| **GPUs** | 3 (`-sm tensor` over peer-to-peer) |
| **Forked from** | [Kmic-68/llama.cpp](https://github.com/Kmic-68/llama.cpp) `p100-optimizations` @ `bbad6fc`, a P100 fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) (reference: `master` @ `ead9f32`) |
| **Our changes** | None in code; the launch recipe |
| **Launch** | [`deploy/`](deploy/): unit and the `llama27b-start` wrapper |
| **License** | MIT (see [THIRD-PARTY-NOTICES.md](../../THIRD-PARTY-NOTICES.md)) |

## Performance on this machine

llmbench, 2026-12-07: greedy, thinking off, all cards at 1569 MHz with an undervolt and a 150 W cap. Method and every chart: [docs/benchmark.md](../../docs/benchmark.md).

| Model | Quant | GPUs | Writing | Reading 1k / 8k / 32k | Coding | Terminal | Reasoning | GPU W writing | Load |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B abliterated | Q6_K_L | 3 | **51.2 tok/s** | 279 / 320 / 377 tok/s | 100 % | 95 % | 88 % | 447 W | 21 s |

**Stability:** with the overclock on, this engine's three-card tensor split reset the machine twice on 32k-token prompts. Run long prompts at stock clocks; see the [stability notes](../../docs/optimization.md#stability-notes).

## Launch recipe

[`deploy/llama27b-start`](deploy/llama27b-start):
- **Parallelism:** `-sm tensor` (the model's tensors split over the three cards) with MTP drafting (up to 4 drafts, minimum probability 0.2).
- **Memory:** 131,072 tokens of context with a q4_0 KV cache, plus a 32 GiB RAM prompt cache.
- **Sampling:** temperature 0.7 by default; the dashboard can override it.
- **Kernel requirement:** `iommu=pt` on the kernel command line, for peer-to-peer.

What the fork adds over stock llama.cpp is described in [FORK.md](FORK.md).
