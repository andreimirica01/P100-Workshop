# Benchmark (2026-12-07)

All six models on the same server, through the API apps use:
- greedy (temperature 0), thinking off, the same prompts for every model;
- the GPUs at their 2026-12-07 settings: 1569 MHz with an undervolt, 150 W cap per card.

The tests were written for this benchmark and are scored automatically (no LLM judge). The harness itself is not published yet; the method is below.

## Method

| Part | What it measures | How it is scored |
|---|---|---|
| **Speed + power** | Writing tok/s (4 prompts, 400–600 tokens), time to first token, reading tok/s at about 1k / 8k / 32k prompt tokens, GPU watts while writing (sampled every 0.25 s), joules per written token, load time | Measured |
| **Coding** | 40 Python tasks: algorithms, parsing, classes, bug fixes | Hidden unit tests in a sandbox; pass = every assert holds |
| **Terminal agent** | 20 shell tasks: logs, CSV/JSON, find/rename, git, tar, permissions, fixing a failing test, writing a script | The model runs bash in a sandbox (at most 10 replies); a checker inspects the files afterwards |
| **Smarts** | 81 questions: math (20), logic (10), knowledge (20, multiple choice), instruction following (15), long-context recall at 8k and 32k (6), Romanian (10) | Number, letter, keyword or format checks |

- **Sandbox:** model-written code and commands run as an unprivileged user with no network, `/home` hidden, the system read-only, only the task's own folder writable, 2 GB RAM and 20–30 s per command.
- **Terminal protocol:** the model replies with one ```` ```bash ```` block per turn and gets the exit code and output back. It's plain text, so engines with and without tool-call support are treated the same.
- **Self-test:** reference solutions for every coding and terminal task pass through the real sandbox, and an empty attempt fails, before any model is scored.

## Results

<img src="../bench/charts/writing-speed.svg" alt="Writing speed per model" width="100%">
<img src="../bench/charts/reading-speed.svg" alt="Reading speed per model, 8k-token prompt" width="100%">
<img src="../bench/charts/energy.svg" alt="Energy per written token per model" width="100%">
<img src="../bench/charts/smarts.svg" alt="Smarts overall per model" width="100%">
<img src="../bench/charts/smarts-categories.svg" alt="Smarts per category and model" width="100%">
<img src="../bench/charts/coding.svg" alt="Coding pass rate per model" width="100%">
<img src="../bench/charts/terminal.svg" alt="Terminal agent pass rate per model" width="100%">

<details><summary>All numbers</summary>

| Model | Engine | GPUs | Writing tok/s | Reading 8k tok/s | Reading 32k tok/s | GPU W writing | J/token | Load s | Coding | Terminal | Smarts | Math | Logic | Knowledge | Instructions | Long context | Romanian |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B Q8_0 | qwen4-35b-3xp100 | 3 | 105.2 | 1,808 | 1,981 | 345 | 3.57 | 130 | 100 % | 100 % | 94 % | 90 | 90 | 100 | 87 | 100 | 100 |
| Qwen3.8 Flash Next abliterated IQ3_S | qwen3.8-flashnext-3xp100 | 3 | 83.0 | 1,019 | 1,092 | 405 | 5.35 | 236 | 98 % | 100 % | 93 % | 75 | 100 | 100 | 93 | 100 | 100 |
| Inkling 2 Mini abliterated NVFP4-Q8_0 | inkling2-mini-2xp100 | 2 | 76.5 | 856 | 764 | 316 | 4.37 | 106 | 100 % | 95 % | 89 % | 85 | 100 | 100 | 67 | 100 | 90 |
| Qwen3.8 Flash Next UD-Q4_K_XL | qwen3.8-flashnext-3xp100 | 3 | 65.8 | 947 | 1,066 | 359 | 6.23 | 181 | 100 % | 100 % | 93 % | 75 | 100 | 100 | 93 | 100 | 100 |
| Qwen3.8-27B abliterated Q6_K_L | qwen3.8-27b-3xp100 | 3 | 51.2 | 320 | 377 | 447 | 9.51 | 21 | 100 % | 95 % | 88 % | 80 | 90 | 95 | 87 | 100 | 80 |
| Qwen3.8 Flash Next + refusal vector UD-Q4_K_XL | qwen3.8-flashnext-2xp100 | 2 | 41.9 | 806 | 922 | 244 | 6.65 | 196 | 95 % | 100 % | 91 % | 75 | 90 | 100 | 93 | 100 | 100 |

</details>

<details><summary>One card per model</summary>

<img src="../bench/charts/card-qwen4-35b-q8.svg" alt="Qwen4-35B-A3B benchmark card" width="100%">
<img src="../bench/charts/card-flashnext-iq3s-abliterated.svg" alt="Qwen3.8 Flash Next abliterated benchmark card" width="100%">
<img src="../bench/charts/card-inkling2-mini.svg" alt="Inkling 2 Mini benchmark card" width="100%">
<img src="../bench/charts/card-flashnext-q4-3gpu.svg" alt="Qwen3.8 Flash Next Q4 benchmark card" width="100%">
<img src="../bench/charts/card-qwen3.8-27b-q6.svg" alt="Qwen3.8-27B benchmark card" width="100%">
<img src="../bench/charts/card-flashnext-q4-vector-2gpu.svg" alt="Qwen3.8 Flash Next + refusal vector benchmark card" width="100%">

</details>

**How to read it:**
- **Speed** is what separates these models: the production 35B writes 2.5× faster than Flash Next on the two-card engine and reads 5–6× faster than the dense 27B.
- **Coding and terminal** are near the ceiling (95–100 % for every model). These tasks are too easy to rank the models; a harder set is needed.
- **Smarts** differ mainly in math and instruction following.

**Qwen3.8-27B:**
- **The crashes:** the server hard-reset twice during the 27B's 32k-token reads with the full overclock. That load splits the model over all three cards, and their power spikes reached 220–240 W per card under the 150 W cap.
- **How it finished:** its last two questions (two 32k reads) were rerun alone, with all cards at stock 1328 MHz and the PCIe cards capped at 125 W. Both passed, so the 27B is complete at 81 of 81 questions.
- **Load time:** its 21 s load was measured with the weights already in the page cache.

## MTP update (Unsloth, Dec 7)

Unsloth's updated MTP draft head for Qwen4-35B-A3B, measured against the previous one on the production engine (2 runs each):
- **Writing:** +1.8 % (104.1 → 106.0 tok/s).
- **Code:** +6.7 %.
- **Reading:** the same.
- **Draft cutoff:** lowering it (0.7 → 0) changes nothing; on P100s each extra drafted token costs verify time.
- **Answers:** with the new head they are no longer bit-identical between runs.
- **In production since 2026-12-07.**

**Why the gain is small on P100**, from fixed-chain traces:

| | Draft 1 | Draft 2 | Draft 3 |
|---|---|---|---|
| Old head, code prompt | 0.88 | 0.51 | 0.37 |
| **New head, code prompt** | **0.89** | **0.84** | **0.76** |
| Unsloth's new head (B200, llama.cpp) | 0.85 | 0.68 | 0.54 |

| Drafts per round | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Verify time (3 × P100) | 16.0 ms | 19.5 ms | 22.5 ms | 26.1 ms |

- **The draft head is fine:** acceptance matches or beats Unsloth's on code, so the engine feeds the MTP layer correctly.
- **Verification is the limit:** every extra drafted token costs about 3.5 ms (more experts fetched across the cards), so the engine's adaptive chain stays at 1–2 drafts for prose. Code, at about 130 tok/s, is already at its optimum.
- **Unsloth's headline** of 1.5× is measured against no MTP. Against the old MTP, their own gain is +15–21 %.
