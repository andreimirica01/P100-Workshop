# Hardware

One workstation, three Pascal GPUs, no tensor cores. Everything in this repository was measured on this machine.

![The P100 Workshop machine with the side panel off](images/server-annotated.jpg)

## The machine

| Part | Details |
|---|---|
| **Chassis and board** | Fujitsu CELSIUS R940 workstation, board D3358-A1 |
| **CPUs** | 2× Intel Xeon E5-2699 v3 (Haswell-EP): 18 cores / 36 threads each, **36 cores / 72 threads** in total |
| **Memory** | **128 GB** DDR4 ECC (16 × 8 GB); experts and caches that do not fit on the GPUs live here |
| **GPU 0** | NVIDIA **Tesla P100 SXM2 16 GB**, on a PCIe adapter board, through a riser cable; PCIe 3.0 **x8** |
| **GPU 1, GPU 2** | NVIDIA **Tesla P100 PCIe 16 GB** (passively cooled); PCIe 3.0 **x16** each |
| **GPU memory** | 3 × 16 GB HBM2 at 715 MHz (about 732 GB/s per card), **48 GB** in total |
| **Power supply** | 1000 W (Fujitsu S26113-E587-V70) for the whole machine, GPUs included |
| **Storage** | Intel D3-S4510 480 GB SATA SSD |
| **Software** | Ubuntu 26.04, Linux 7.0, NVIDIA driver 580.196.07, CUDA 12.4 / 12.8 toolchains |

## Topology

```
            CPU 0 (18 cores)                         CPU 1 (18 cores)
   ┌─────────────┼──────────────┐                        │
 GPU 0         GPU 1          GPU 2                  (no GPUs)
 P100 SXM2     P100 PCIe      P100 PCIe
 x8, adapter   x16            x16
```

- All three cards hang off **CPU 0's PCIe root complex** (`nvidia-smi topo -m`: `PHB` between every pair). Peer-to-peer traffic crosses the host bridge, and the split engines run their per-layer card-to-card exchange through it.
- The SXM2 card has the same GP100 chip as the PCIe ones, but a higher stock boost clock (1480 MHz against 1328) and a 300 W design limit. On its adapter it links at PCIe 3.0 x8.
- **What Pascal (`sm_60`) lacks** compared with modern GPUs: tensor cores, native `dp4a`, BF16, FP8 and FlashAttention-2. Every engine here uses kernels written for that.

## Cooling

- **PCIe P100s:** passive heatsinks, cooled by the chassis airflow.
- **SXM2 P100:** a 120 mm fan feeds its heatsink through a **3D-printed duct** (item 3 in the photo).
- **Fan control:** an **ESP32** (MicroPython) drives a 120 mm PWM fan from the GPU temperatures, which the server reads from `nvidia-smi` every 2 s. It has a small web page with the current curve and readings.
  - The curve: 25 % at 40 °C or below, rising linearly to 100 % at 75 °C.
  - It speeds up at once and slows down by 2 % per second.
  - Failsafe: the fan goes to 100 % if no temperature arrives for 10 s, or if the ESP32 stops.
- **Result:** during the 10-minute full-load soak at 150 W per card, the hottest card stayed at **56 °C**.

## Power

- **Cap:** each card is capped at **150 W** (the PCIe cards' default is 250 W and the SXM2's 300 W). A 1000 W supply must also carry two 145 W CPUs, 128 GB of RAM and the fans.
- **Idle:** the cards drop to 544 MHz when no model is working, about **85 W for all three**. See [optimization.md](optimization.md#idle-clocks).
- **Spikes:** brief per-card spikes above the cap are real. See [optimization.md](optimization.md#stability-notes).

## Operations

- **Remote power:** wake-on-LAN through a Raspberry Pi, and a power and status panel on the home dashboard.
- **Model switch:** one model serves the OpenAI-compatible API on port 8080 at a time. A small switch service starts and stops the engines; see [`deploy/`](../deploy/).
- **Updates:** automatic updates are off. The kernel and the NVIDIA driver are pinned, because the GPU stack depends on that exact pair. A daily check reports new updates, and they are installed only after a manual review.
