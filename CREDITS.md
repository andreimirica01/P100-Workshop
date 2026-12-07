# Credits

P100 Workshop stands on other people's work. This page lists what we used, and what we took from each.

## Engines

| Project | Author | What we use |
|---|---|---|
| [Strata](https://github.com/Niko1221/Strata) | Niko1221 | The engine, OpenAI-compatible server and web app the split engines grew out of; its v0.2.9 server fronts every split engine here |
| [sFNX](https://github.com/johnfink8/sfnx) | johnfink8 | The all-cards split engine design (every layer split across every card) |
| [Scream-P100](https://github.com/Megla123/Scream-P100) / [qwen3.8-flash-next-2x-p100](https://github.com/Megla123/qwen3.8-flash-next-2x-p100) | Megla123 | The P100 port of the split engine, the Inkling 2 Mini engine, and the Qwen4-35B-A3B work our ports follow |
| [qwen3.8-flash-next-2x-p100 (`x99-p100`)](https://github.com/Kenzu/qwen3.8-flash-next-2x-p100) | Kenzu | The three-card build our production engine is based on |
| [llama.cpp `p100-optimizations`](https://github.com/Kmic-68/llama.cpp) | Kmic-68 | The P100 llama.cpp fork that serves the dense 27B |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | ggml-org | The reference implementation for correctness checks, and `gguf-py` |
| [Strata, `feat/looped-qwen4exp`](https://github.com/alesha-pro/Strata) | alesha-pro | The Looped Flash-Next reference for our WIP adapter port |
| Learned MTP chain-stop rule | Keoian (Mechageo) | Ported into the split engine as an opt-in switch |

## Models

| Model | Source |
|---|---|
| Qwen4-35B-A3B, Qwen3.8 Flash Next, Qwen3.8-27B | Qwen (Alibaba) |
| GGUF quantizations and the updated MTP draft head | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| Qwen3.8-27B abliterated (Q6_K_L) | huihui-ai |
| Qwen3.8 Flash Next abliterated (GSQ-RCO IQ3_S) | its GGUF publisher on Hugging Face |
| Flash Next refusal-projection control vector | Cudecnik |
| Inkling 2 Mini | Thinking Machines |

## Hardware tooling

The GPU clock and voltage tool behind the overclock and undervolt was shared privately by its author. At the author's request it is not published, linked or described step by step here.

## Inspiration for this repository

- [Scream-P100](https://github.com/Megla123/Scream-P100) by Megla123: engines at a glance, measured on one machine.
- [P100 Laboratory](https://github.com/Scriptery69/P100-Laboratory) by Scriptery69: a research log for P100 inference, including what did not work.
