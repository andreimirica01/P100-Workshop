# deploy: machine-wide services

The services that run the machine itself, independent of any one engine. Each engine's own launch files (units, profiles, wrappers) are in `engines/<engine>/deploy/`.

| File | What it does |
|---|---|
| [`gpu_idle_clocks.py`](gpu_idle_clocks.py) | 544 MHz on every card after 5 s of no load; each card's top clock the moment any card works. NVML through `ctypes`, standard library only. See [optimization.md](../docs/optimization.md#idle-clocks) |
| [`systemd/gpu-idle-clocks.service.txt`](systemd/gpu-idle-clocks.service.txt) | Its unit |
| [`systemd/gpu-tune.service.txt`](systemd/gpu-tune.service.txt) | At boot: persistence mode, application clocks, 150 W power cap per card |
| [`systemd/ai-switch.service.txt`](systemd/ai-switch.service.txt), [`systemd/zz-ai-switch-settings.conf`](systemd/zz-ai-switch-settings.conf) | The model switch: one engine serves port 8080 at a time, and the switch starts and stops them |
| [`systemd/ai-updates-check.service.txt`](systemd/ai-updates-check.service.txt) | A daily check that reports new packages; nothing is installed automatically, and the kernel and driver are pinned |

Files named `*.txt` are `systemctl cat` output: the unit plus its drop-ins. Paths and user names are shown as `<user>`, and API keys and auth headers in profiles as `<REDACTED>`.
