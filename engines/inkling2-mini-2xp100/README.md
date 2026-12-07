# inkling2-mini-2xp100

Inkling 2 Mini on its own engine: the whole model in VRAM on two cards, NVFP4/Q8 experts, DSpark and MTP drafting, 256k context. We add a runtime refusal-direction ablation and an API-key gateway.

<img src="../../docs/cards/inkling2-mini-2xp100.svg" alt="inkling2-mini-2xp100 engine card" width="100%">

| | |
|---|---|
| **Serves** | Inkling 2 Mini, NVFP4-Q8_0, ablated at runtime |
| **GPUs** | 2 |
| **Forked from** | Megla123's Inkling 2 engine in [Scream-P100](https://github.com/Megla123/Scream-P100), branch `inkling2` @ `7c743d4` (development has since moved to `main`) |
| **Our changes** | [`patches/refusal-ablation.diff`](patches/refusal-ablation.diff), the [`api-gate/`](api-gate/) proxy |
| **Launch** | [`deploy/`](deploy/): unit and the ablation drop-in |
| **License** | MIT (see [THIRD-PARTY-NOTICES.md](../../THIRD-PARTY-NOTICES.md)) |

## Performance on this machine

llmbench, 2026-12-07: greedy, thinking off, all cards at 1569 MHz with an undervolt and a 150 W cap. Method and every chart: [docs/benchmark.md](../../docs/benchmark.md).

| Model | Quant | GPUs | Writing | Reading 1k / 8k / 32k | Coding | Terminal | Reasoning | GPU W writing | Load |
|---|---|---|---|---|---|---|---|---|---|
| Inkling 2 Mini abliterated | NVFP4-Q8_0 | 2 | **76.5 tok/s** | 741 / 856 / 764 tok/s | 100 % | 95 % | 89 % | 316 W | 106 s |

The fork's newer `main` engine reports about 97 tok/s writing on its own machine; we run the 23 Nov tree.

## Our change: refusal-direction ablation

[`patches/refusal-ablation.diff`](patches/refusal-ablation.diff), applied to the engine's CUDA core and its Python server:

- **The kernel:** `k_ablate` computes `y -= s · q · (q · y)` on the residual writes (attention output and expert combine), one block per row. It's the runtime equivalent of the rank-1 weight edit `W' = W − s·q·qᵀ·W` that an abliteration applies, so no weights change.
- **`INK2_ABL=<f32 file>`:** the direction `q`, followed by per-layer strengths for attention and experts.
- **`INK2_ABL_X`:** the default strength (0 if unset). Production sets 1.
- **Per request:** `abliterate` (true, false or a number), at the top level or in `chat_template_kwargs`. A model name ending in `-abl` means 1.0. Changing the strength drops the conversation cache.

## API gate

The engine's own server listens on localhost without authentication. [`api-gate/`](api-gate/) is a small proxy on port 8080:
- it checks `Authorization: Bearer` or `x-api-key` in constant time against the same key the other engines use;
- it strips hop-by-hop and auth headers before forwarding.
