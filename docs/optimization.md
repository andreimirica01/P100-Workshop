# Hardware optimization

What was changed on the machine itself, and what each change measured. Engine-level work (kernels, drafting, patches) lives in each engine's page under [`engines/`](../engines/).

## Summary

| Change | Effect (production Qwen4-35B-A3B, 3 cards) |
|---|---|
| GPU overclock to 1569 MHz + undervolt, all three cards | Writing **+10.6 %**, code edits **+10.7 %**; GPU power while writing +34 % |
| Idle clocks (544 MHz after 5 s idle) | Idle draw **113 W → 85 W** for the three cards; full clocks back within a fraction of a second |
| 150 W power cap per card | Keeps three cards, two CPUs and 128 GB of RAM inside one 1000 W supply |
| ESP32 fan control + 3D-printed duct | Hottest card **56 °C** in a 10-minute full-load soak |
| Pinned kernel + driver, updates on review only | No surprise kernel without matching GPU modules |

## GPU clocks and voltage

The stock boost clocks are 1328 MHz on the PCIe P100 and 1480 MHz on the SXM2. All three now run up to **1569 MHz**, with the voltage/frequency curve shifted for an **undervolt**.
- **How it's applied:** at driver load, in RAM. Nothing is flashed, and a reboot into the stock driver undoes it.
- **The tool:** it was shared privately by its author and is **not included or described step by step here**.

**Results** (llmbench speed set on a fresh engine, greedy, 150 W cap per card):

| Setting | Writing | Code edits | Long read | GPU W while writing | J per token |
|---|---|---|---|---|---|
| Stock clocks | 94.5 tok/s | 183.4 tok/s | 1,803 tok/s | 263 W | 2.81 |
| PCIe cards 1569 + undervolt, SXM2 stock 1480 | 100.7 (+6.5 %) | 195.4 (+6.5 %) | 1,796 | 342 W | 3.43 |
| **All three 1569 + undervolt** | **104.5 (+10.6 %)** | **203.0 (+10.7 %)** | **1,836** | 354 W | 3.41 |

- **Every card must be raised.** The split engine runs every layer across all three cards, so the slowest card sets the pace: overclocking only the two PCIe cards gave +6.5 %, and adding the SXM2 gave the rest.
- **The undervolt mattered most on the SXM2.** At 1569 MHz it needs 1019 mV on the stock curve and **981 mV** with the undervolt (its limit is 1069 mV). Under load it then holds about 2 % higher clocks at the same 150 W.
- **Long reads don't speed up:** they sit at the 150 W cap either way.

**Validation at every step:**
- **Correctness check:** a deterministic full-load test (a tiled 4096³ SGEMM plus a half-precision FMA chain) hashed every round. Every round on every card must give the stock reference hash.
- **Errors:** 0 Xid and 0 ECC errors.
- **Soak:** a final 10-minute soak, about 8,200–8,500 rounds per card, all identical.

## Idle clocks

The model engines keep a thread polling the GPU, so the driver's own idle detection never lowers the clocks; the cards sat at full clock with nothing to do. [`deploy/gpu_idle_clocks.py`](../deploy/gpu_idle_clocks.py) (NVML through `ctypes`, standard library only) fixes that:

- It checks the load every 100 ms.
- With no load for 5 s it sets **544 MHz** on all cards. Any load on any card sets each card's own top clock at once.
- On exit or on any NVML error, the cards go back to their top clock, so a fault never leaves them slow.

| | Card 0 | Card 1 | Card 2 | All three |
|---|---|---|---|---|
| Idle at full clock (1328 MHz) | 42 W | 35 W | 37 W | 113 W |
| **Idle at 544 MHz** | 31 W | 26 W | 27 W | **85 W** |

The cost is about 70 ms on the first answer after an idle period, and none on writing speed.

## Power

- **Cap:** **150 W per card** (`nvidia-smi -pl 150`), with persistence mode on.
- **Persistence matters:** without it, every `nvidia-smi` call re-initializes the cards at their 250 / 300 W defaults, which is too much for one 1000 W supply.
- **Energy:** at the production settings, the 35B writes at about 3.4–3.6 J per token for all three cards. Energy per token for every model is in the [benchmark](benchmark.md).

## Stability notes

These are documented honestly, because they are what someone with the same hardware needs to know.

- **Where the overclock holds:** the split engines (Qwen4-35B, Flash Next, Inkling 2) completed every benchmark at 1569 MHz with the undervolt.
- **Where it doesn't:** **llama.cpp with the model split across all three cards (`-sm tensor`), reading a 32k-token prompt**, reset the machine twice, with no log entry and no driver or hardware error.
- **What the power log showed** (4 samples a second, written to disk with sync):
  - single cards spiking to **220–241 W** despite the 150 W cap;
  - often all three at once, about 520–590 W together;
  - temperatures normal (42–46 °C).
  - The cause is either those synchronized spikes or the overclock under this load.
- **Workaround:** for that kind of job, set stock clocks and cap the PCIe cards at 125 W (their minimum) for its duration. With that, the same two 32k reads completed normally.
- **The first incident** happened while idle at full clock with the idle-clock service off. It hasn't recurred since the idle service runs with the overclock.

## Cooling

See [hardware.md](hardware.md#cooling): passive PCIe cards in the chassis airflow, a 120 mm fan with a 3D-printed duct on the SXM2, and an ESP32 fan curve driven by the GPU temperatures.

## System settings

- **`iommu=pt`** on the kernel command line, which llama.cpp's peer-to-peer tensor split needs.
- **Pinned kernel and driver:** the kernel and the NVIDIA 580.196.07 driver packages are held. A kernel update is a planned step: new kernel, its GPU modules, a rebuild and a reboot check, never an automatic one.
- **Updates on review:** automatic updates are off. A daily check reports new packages, and they are installed after review.

## What did not help

- **Retuning MTP drafting for Unsloth's Dec 7 MTP head** (see [benchmark.md](benchmark.md#mtp-update-unsloth-dec-7)).
  - **Acceptance improves:** on code, drafts 1–3 go from 0.88 / 0.51 / 0.37 to **0.89 / 0.84 / 0.76**, which matches or beats Unsloth's numbers.
  - **The cost of each extra draft decides:** each extra drafted token costs about 3.5 ms of verification on three P100s (16.0 / 19.5 / 22.5 / 26.1 ms for 1–4 drafts). So 1–2 drafts remain optimal for prose.
  - **Net result:** +1.8 % writing, +6.7 % on code. Lowering the draft-confidence cutoff (0.7 → 0) or forcing longer chains changed nothing or made it slower.
