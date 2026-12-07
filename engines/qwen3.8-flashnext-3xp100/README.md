# qwen3.8-flashnext-3xp100

Qwen3.8 Flash Next on all three cards with the split engine, in two quantizations. It runs the fork's unmodified three-card build; our part is the configuration.

<img src="../../docs/cards/qwen3.8-flashnext-3xp100.svg" alt="qwen3.8-flashnext-3xp100 engine card" width="100%">

| | |
|---|---|
| **Serves** | Qwen3.8 Flash Next abliterated IQ3_S, Qwen3.8 Flash Next UD-Q4_K_XL |
| **GPUs** | 3, all cards on every layer |
| **Forked from** | [Kenzu/qwen3.8-flash-next-2x-p100](https://github.com/Kenzu/qwen3.8-flash-next-2x-p100), branch `x99-p100` @ `7805ab9` (unmodified build) |
| **Our changes** | None in code; configuration only |
| **Launch** | [`deploy/`](deploy/): two units and two profiles (secrets redacted) |
| **Sibling** | Our Qwen4-35B branch of the same fork: [qwen4-35b-3xp100](../qwen4-35b-3xp100/) |
| **License** | MIT (see [THIRD-PARTY-NOTICES.md](../../THIRD-PARTY-NOTICES.md)) |

## Performance on this machine

llmbench, 2026-12-07: greedy, thinking off, all cards at 1569 MHz with an undervolt and a 150 W cap. Method and every chart: [docs/benchmark.md](../../docs/benchmark.md).

| Model | Quant | GPUs | Writing | Reading 1k / 8k / 32k | Coding | Terminal | Reasoning | GPU W writing | Load |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8 Flash Next abliterated | IQ3_S | 3 | **83.0 tok/s** | 351 / 1,019 / 1,092 tok/s | 98 % | 100 % | 93 % | 405 W | 236 s |
| Qwen3.8 Flash Next | UD-Q4_K_XL | 3 | **65.8 tok/s** | 194 / 947 / 1,066 tok/s | 100 % | 100 % | 93 % | 359 W | 181 s |

## Configuration

| Profile | Model | Notes |
|---|---|---|
| [`deploy/profile-server-3gpu-abl.json`](deploy/profile-server-3gpu-abl.json) | Flash Next abliterated, IQ3_S | 79 GB of weights: the fastest Flash Next here |
| [`deploy/profile-server-3gpu-q4xl.json`](deploy/profile-server-3gpu-q4xl.json) | Flash Next, Unsloth UD-Q4_K_XL | 105 GB of weights: higher precision, slower |

Neither model fits in the cards' 48 GB: both keep an expert cache in VRAM and stream the other experts from RAM, with MTP and n-gram lookup drafting.
