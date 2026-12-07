# qwen3.8-flashnext-2xp100

Qwen3.8 Flash Next on two cards with the split engine, steered by a refusal-projection control vector. The engine is unmodified; our part is the configuration.

<img src="../../docs/cards/qwen3.8-flashnext-2xp100.svg" alt="qwen3.8-flashnext-2xp100 engine card" width="100%">

| | |
|---|---|
| **Serves** | Qwen3.8 Flash Next UD-Q4_K_XL + refusal-projection control vector |
| **GPUs** | 2 |
| **Forked from** | [Megla123/qwen3.8-flash-next-2x-p100](https://github.com/Megla123/qwen3.8-flash-next-2x-p100) `main` @ `889f1c6` (now part of [Scream-P100](https://github.com/Megla123/Scream-P100)) |
| **Our changes** | None in code; configuration only |
| **Launch** | [`deploy/`](deploy/): unit, drop-ins and profiles |
| **License** | MIT (see [THIRD-PARTY-NOTICES.md](../../THIRD-PARTY-NOTICES.md)) |

## Performance on this machine

llmbench, 2026-12-07: greedy, thinking off, all cards at 1569 MHz with an undervolt and a 150 W cap. Method and every chart: [docs/benchmark.md](../../docs/benchmark.md).

| Model | Quant | GPUs | Writing | Reading 1k / 8k / 32k | Coding | Terminal | Reasoning | GPU W writing | Load |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8 Flash Next + refusal vector | UD-Q4_K_XL | 2 | **41.9 tok/s** | 135 / 806 / 922 tok/s | 95 % | 100 % | 91 % | 244 W | 196 s |

## Configuration

[`deploy/profile-server-q4xl-cvec.json`](deploy/profile-server-q4xl-cvec.json) and the drop-in [`deploy/engine-q4xl.conf`](deploy/engine-q4xl.conf) set up:
- **The model:** Unsloth's UD-Q4_K_XL weights.
- **The control vector:** a refusal-projection vector (by Cudecnik) applied through `FNX_CVEC` (mode `project`, layers 4–44).

**Measured:**
- **Refusals:** 0 of 12 test prompts refused with the vector, against 11 of 12 without.
- **Speed cost:** 47.6 against 49.6 tok/s on code.

**Undo:** delete `engine-q4xl.conf` and rename `engine-pf96.conf.off` back. That restores the earlier IQ3_S profile.
