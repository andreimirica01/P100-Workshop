#!/bin/bash
# installs the Qwen4-35B-A3B service and lets ai-switch start/stop it without a password. Run: sudo bash install.sh
set -euo pipefail
cd "$(dirname "$0")"
visudo -cf ai-switch-35b.sudoers
install -m 0440 -o root -g root ai-switch-35b.sudoers /etc/sudoers.d/ai-switch-35b
install -m 0644 strata-split3-35b.service /etc/systemd/system/strata-split3-35b.service
systemctl daemon-reload
systemctl restart ai-switch   # its page lists the 35B now (ai_switch.py edited; the running model is not touched)
echo "installed: strata-split3-35b (not started; pick it on the ai-switch page or: sudo systemctl start strata-split3-35b)"
