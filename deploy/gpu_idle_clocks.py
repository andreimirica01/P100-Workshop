#!/usr/bin/env python3
"""Low SM clock while the Tesla P100s are idle, each card's top clock the moment any card works. Runs as root (service
gpu-idle-clocks), NVML through ctypes, standard library only.

Why: the model engines keep a CUDA context with a thread polling ~10,000 times a second, so the driver's own idle
detection almost never lowers the clock: the cards sit at the full application clock at 0 % load. Measured
2026-11-15, both cards idle: 1328 MHz 83.6 W, 1189 MHz 73.0 W, 544 MHz 61.5 W.

How: every POLL s, read each card's load. Any load on any card -> every card to its own TOP application clock at once
(the split engine uses all cards for every layer). All at 0 % for IDLE_S s -> LOW on all. Memory stays at 715 MHz
(HBM2 on the P100 has only that clock). On exit or any NVML error the cards go back to TOP, so a fault never leaves
them slow.

TOP per card = the highest supported graphics clock at MEM, read from the driver when this starts (never below
TOP_MIN). Stock: 1328 MHz on the PCIe P100s, 1480 on the SXM2. With the overclock described in docs/optimization.md:
1569 on all three. So this service must start after whatever raises the cards' boost target.
"""
import ctypes
import signal
import sys
import time

MEM, TOP_MIN, LOW = 715, 1328, 544  # MHz
POLL = 0.1                          # s between load checks
IDLE_S = 5.0                        # s of no load on all cards before going LOW
REPORT_S = 3600.0                   # s between summary lines in the journal

nv = ctypes.CDLL("libnvidia-ml.so.1")


class Util(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class Card:
    def __init__(self, handle, top):
        self.h, self.top = handle, top


def ok(r, what):
    if r != 0:
        raise RuntimeError(f"{what}: NVML error {r}")


def top_clock(h):
    n = ctypes.c_uint(128)
    arr = (ctypes.c_uint * 128)()
    ok(nv.nvmlDeviceGetSupportedGraphicsClocks(h, MEM, ctypes.byref(n), arr), "supported clocks")
    return max([TOP_MIN] + list(arr[:n.value]))


def p100s():
    n = ctypes.c_uint()
    ok(nv.nvmlDeviceGetCount_v2(ctypes.byref(n)), "count")
    out = []
    for i in range(n.value):
        h = ctypes.c_void_p()
        ok(nv.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)), "handle")
        name = ctypes.create_string_buffer(96)
        ok(nv.nvmlDeviceGetName(h, name, 96), "name")
        if b"P100" in name.value:
            out.append(Card(h, top_clock(h)))
    return out


def set_top(cards):
    for c in cards:
        ok(nv.nvmlDeviceSetApplicationsClocks(c.h, MEM, c.top), f"set {c.top} MHz")


def set_low(cards):
    for c in cards:
        ok(nv.nvmlDeviceSetApplicationsClocks(c.h, MEM, LOW), f"set {LOW} MHz")


def busy(cards):
    u = Util()
    for c in cards:
        ok(nv.nvmlDeviceGetUtilizationRates(c.h, ctypes.byref(u)), "utilization")
        if u.gpu > 0:
            return True
    return False


def main():
    ok(nv.nvmlInit_v2(), "init")
    cards = p100s()
    if not cards:
        print("no Tesla P100 found; nothing to do", flush=True)
        while True:
            time.sleep(3600)
    stop = []
    signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
    signal.signal(signal.SIGINT, lambda *a: stop.append(1))
    low, last_busy = False, time.monotonic()
    set_top(cards)
    tops = "/".join(str(c.top) for c in cards)
    print(f"{len(cards)} P100s: {tops} MHz under load, {LOW} MHz after {IDLE_S:.0f} s idle (poll {POLL * 1000:.0f} ms)",
          flush=True)
    t_report, low_s, ups = time.monotonic(), 0.0, 0
    prev = time.monotonic()
    try:
        while not stop:
            now = time.monotonic()
            if low:
                low_s += now - prev
            prev = now
            try:
                if busy(cards):
                    last_busy = now
                    if low:
                        set_top(cards)
                        low, ups = False, ups + 1
                elif not low and now - last_busy >= IDLE_S:
                    set_low(cards)
                    low = True
            except RuntimeError as e:          # never stay slow on an error
                print(f"{e}; back to {tops} MHz", flush=True)
                try:
                    set_top(cards)
                except RuntimeError:
                    pass
                low, last_busy = False, now
                time.sleep(5)
            if now - t_report >= REPORT_S:
                print(f"last {REPORT_S / 60:.0f} min: {low_s / (now - t_report):.0%} at {LOW} MHz, {ups} wake-ups", flush=True)
                t_report, low_s, ups = now, 0.0, 0
            time.sleep(POLL)
    finally:
        try:
            set_top(cards)
        except RuntimeError:
            pass
        nv.nvmlShutdown()
        print(f"stopped; clocks back to {tops} MHz", flush=True)


if __name__ == "__main__":
    sys.exit(main())
