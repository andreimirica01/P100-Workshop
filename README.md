# P100 Workshop

**Running 2026's open LLMs on three 2016-era NVIDIA Tesla P100s.**

P100 Workshop documents one home server that serves modern MoE and dense models at production speed on Pascal (`sm_60`) GPUs, the generation every current inference engine has left behind. No tensor cores, no `dp4a`, no BF16, no FP8, no FlashAttention-2.

The repository contains:
- the **engines** we run: upstream origin, exact commits, our patches and the launch configuration;
- the **hardware** and every **hardware optimization**, with its measured effect;
- a **benchmark** of every model on the machine: speed, power, coding, a terminal agent and reasoning.

Model weights, binaries and machine-specific secrets are not included.

![P100 Workshop: a Fujitsu CELSIUS R940 with two Tesla P100 PCIe cards and a Tesla P100 SXM2 on a PCIe adapter](docs/images/server.jpg)

*The machine: Fujitsu CELSIUS R940, 2× Xeon E5-2699 v3, 128 GB RAM, 2× Tesla P100 PCIe 16 GB and 1× Tesla P100 SXM2 16 GB on a PCIe adapter with a 3D-printed duct. Details in [docs/hardware.md](docs/hardware.md).*

---

## Headline results (December 2026)

The production setup: all three cards at **1569 MHz with an undervolt**, capped at **150 W each**. Greedy decoding, thinking off, the same prompts for every model ([method](docs/benchmark.md#method)).

| Model | Quant | Engine | GPUs | Writing | Reading (8k prompt) | Reasoning (81 Q) | GPU power |
|---|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (production) | Q8_0 + MTP | [qwen4-35b-3xp100](engines/qwen4-35b-3xp100/) | 3 | **105.2 tok/s** | **1,808 tok/s** | **94 %** | 345 W |
| Qwen3.8 Flash Next, abliterated | IQ3_S | [qwen3.8-flashnext-3xp100](engines/qwen3.8-flashnext-3xp100/) | 3 | 83.0 tok/s | 1,019 tok/s | 93 % | 405 W |
| Inkling 2 Mini, abliterated | NVFP4-Q8_0 | [inkling2-mini-2xp100](engines/inkling2-mini-2xp100/) | 2 | 76.5 tok/s | 856 tok/s | 89 % | 316 W |
| Qwen3.8 Flash Next | UD-Q4_K_XL | [qwen3.8-flashnext-3xp100](engines/qwen3.8-flashnext-3xp100/) | 3 | 65.8 tok/s | 947 tok/s | 93 % | 359 W |
| Qwen3.8-27B (dense), abliterated | Q6_K_L | [qwen3.8-27b-3xp100](engines/qwen3.8-27b-3xp100/) | 3 | 51.2 tok/s | 320 tok/s | 88 % | 447 W |
| Qwen3.8 Flash Next + refusal vector | UD-Q4_K_XL | [qwen3.8-flashnext-2xp100](engines/qwen3.8-flashnext-2xp100/) | 2 | 41.9 tok/s | 806 tok/s | 91 % | 244 W |

<img src="bench/charts/writing-speed.svg" alt="Writing speed per model" width="100%">

**What the hardware work bought** ([docs/optimization.md](docs/optimization.md)):
- **Overclock + undervolt** on all three cards: writing **+10.6 %**, code edits **+10.7 %** on the production model.
- **Idle clocks:** **113 W → 85 W** for three idle cards, with full clocks back within a fraction of a second.
- **Cooling:** the hottest card stays at **56 °C** in a 10-minute full-load soak, with an ESP32-driven fan curve.

---

## Engines

Engines are named **model family + model + cards** (for example `qwen4-35b-3xp100`: Qwen4, 35B, three P100s). Each has its own page: what it is, what it's forked from, exactly what we changed, how it's launched, and how it performs here.

<img src="docs/cards/qwen4-35b-3xp100.svg" alt="qwen4-35b-3xp100 engine card" width="100%">
<img src="docs/cards/qwen3.8-flashnext-3xp100.svg" alt="qwen3.8-flashnext-3xp100 engine card" width="100%">
<img src="docs/cards/inkling2-mini-2xp100.svg" alt="inkling2-mini-2xp100 engine card" width="100%">
<img src="docs/cards/qwen3.8-27b-3xp100.svg" alt="qwen3.8-27b-3xp100 engine card" width="100%">
<img src="docs/cards/qwen3.8-flashnext-2xp100.svg" alt="qwen3.8-flashnext-2xp100 engine card" width="100%">

| Engine | What it is | Our changes | Forked from | Status |
|---|---|---|---|---|
| [**qwen4-35b-3xp100**](engines/qwen4-35b-3xp100/) | Split engine, every layer on all 3 cards | Our Qwen4-35B-A3B branch (geometry, MTP conversion), ported upstream improvements, expert-cache statistics | Kenzu's three-card build of Megla123's P100 split engine | **Production** |
| [**qwen3.8-flashnext-3xp100**](engines/qwen3.8-flashnext-3xp100/) | The same split engine, unmodified | Configuration: Flash Next IQ3_S and UD-Q4_K_XL profiles | Kenzu's three-card build | Selectable |
| [**qwen3.8-flashnext-2xp100**](engines/qwen3.8-flashnext-2xp100/) | Split engine on 2 cards | Configuration: UD-Q4_K_XL + refusal-projection control vector | Megla123's qwen3.8-flash-next-2x-p100 | Selectable |
| [**inkling2-mini-2xp100**](engines/inkling2-mini-2xp100/) | Inkling 2 Mini's own engine, whole model in VRAM | Runtime refusal-direction ablation; an API gate | Megla123's Inkling 2 engine (Scream-P100) | Selectable |
| [**qwen3.8-27b-3xp100**](engines/qwen3.8-27b-3xp100/) | P100-optimized llama.cpp, tensor split | Launch recipe (tensor split, MTP drafting, 128k) | Kmic-68's llama.cpp P100 fork | Selectable |
| [**api-server**](engines/api-server/) | Not a model engine: the OpenAI-compatible HTTP server in front of the split engines | dp4a fix, sm60 kernel work, server statistics | Niko1221's Strata | In production as the server |

Upstream news we follow: [docs/upstream.md](docs/upstream.md).

---

## Documentation

| Page | Contents |
|---|---|
| [docs/hardware.md](docs/hardware.md) | The machine, PCIe topology, cooling, power, operations |
| [docs/optimization.md](docs/optimization.md) | Overclock + undervolt, idle clocks, power caps, stability notes, what did not help |
| [docs/benchmark.md](docs/benchmark.md) | Method, every chart and number, per-model cards, the MTP study |
| [docs/upstream.md](docs/upstream.md) | News from the projects our engines are forked from |
| [engines/](engines/) | One folder per engine: README, patches, launch configuration (`deploy/`) |
| [deploy/](deploy/) | Machine-wide services: model switch, GPU tuning, idle clocks, update check |
| [CREDITS.md](CREDITS.md) | The projects and models this work builds on |

## Lessons

1. **Use an engine built for the hardware.** Split engines (inspired by Strata and sFNX) run every layer on all cards at once. For Qwen4-35B-A3B on two P100s, upstream reports llama.cpp at 42 tok/s and the split engine at 145 tok/s.
2. **The slowest card sets the pace.** Overclocking two of three cards gave +6.5 %; adding the third gave +10.6 %.
3. **Drafting is limited by verification, not by the draft head.** A better MTP head lifts acceptance a lot (0.37 → 0.76 at draft 3 on code), but each extra drafted token costs about 3.5 ms to verify on three P100s, so 1–2 drafts stay optimal for prose.
4. **Idle is not free.** Engines that poll the GPU keep it at full clock; a small NVML script saves 28 W at idle.
5. **Power spikes are real under a cap.** Cards capped at 150 W spike to 220–240 W for short moments. One workload (llama.cpp's three-card tensor split on 32k prompts) reset the machine with the overclock on, and runs safely at stock clocks.

## License

- **Our own work is [MIT](LICENSE):** the documentation, scripts, charts, and our changes in the patches.
- **The patches modify other people's engines.** Every engine we forked is MIT-licensed. The upstream code inside each patch keeps its authors' copyright, which is listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) and [CREDITS.md](CREDITS.md).
- **Model weights are not included,** and each model is under its publisher's license.

## Disclaimer

Overclocking and running hardware outside vendor specifications can damage hardware and corrupt results. The clock and voltage tooling used here was shared privately by its author and is **not** included or described step by step.
