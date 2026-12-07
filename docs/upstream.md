# Upstream news

What's new in the projects our engines are forked from. The main one is Megla123's [Scream-P100](https://github.com/Megla123/Scream-P100), the home of the P100 split engine (behind [qwen4-35b-3xp100](../engines/qwen4-35b-3xp100/) and [qwen3.8-flashnext-2xp100](../engines/qwen3.8-flashnext-2xp100/)) and of the Inkling 2 engine (behind [inkling2-mini-2xp100](../engines/inkling2-mini-2xp100/)). We keep a clean checkout as the reference for porting upstream work.

| | |
|---|---|
| **Upstream** | [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100), `main` |
| **Our checkout** | `9d9d237` (2026-12-03) |
| **Our changes** | None. Ported work lives in [qwen4-35b-3xp100](../engines/qwen4-35b-3xp100/) |

## Scream-P100 (checked 2026-12-07)

- **Official Qwen4-35B-A3B support** (4 Dec): UD-Q4_K_XL on two cards. Upstream reports 145 tok/s writing and 1,681 tok/s reading at 125 W a card on its machine. The 4–5 Dec kernel speedups are ported as [`qwen4-35b-3xp100/patches/qwen4-35b-speedup/`](../engines/qwen4-35b-3xp100/patches/qwen4-35b-speedup/) (not yet deployed).
- **q4e** (6–7 Dec): a new engine written from scratch for Qwen4-35B-A3B that serves up to four conversations at once, each answer bit-identical to the conversation alone. Upstream reports 147 tok/s for one chat and 222 tok/s for four at 185 W a card. Two cards only; not yet tested here.
- **Inkling 2 Mini engine moved to `main`** (29 Nov). Upstream reports 97 tok/s writing; ours runs the 23 Nov tree at 76.5 tok/s.
- **Smaller opt-in switches** (7 Dec): four-card q35 builds, exact int8 KV pages, a CPU path for the Q8_0 file.
