#!/bin/bash
# run_variant.sh: start one engine variant on port 8080 from a COPY of the production config, run ab_hash.py and
# stage_report.py against it, stop it.  Never edits ~/Strata/strata-swift-iq3_xxs.json or engine-cuda12.
# The caller stops strata.service first and restarts it at the end (see ab_session.sh).
# usage: run_variant.sh LABEL prod|opt|signs [--base LABEL0] [NAME=VALUE ...]      (env switches for the engine)
set -u
LABEL=$1; ENG=$2; shift 2
BASE=(); if [ "${1:-}" = "--base" ]; then BASE=(--base "$2"); shift 2; fi
R=$HOME/ai-server-config/results; mkdir -p "$R" "$HOME/Strata/opt-configs"
CFG=$HOME/Strata/opt-configs/$LABEL.json; LOG=$R/engine-$LABEL.log; SLOG=$R/server-$LABEL.log
case $ENG in prod) EXE=$HOME/Strata/engine-cuda12/strata;; opt) EXE=$HOME/Strata/engine-opt/strata;; signs) EXE=$HOME/Strata/engine-opt/signs-only/strata;; v3) EXE=$HOME/Strata/engine-opt/v3/strata;; hc) EXE=$HOME/Strata/engine-opt/hc/strata;; dense) EXE=$HOME/Strata/engine-opt/dense/strata;; dense2) EXE=$HOME/Strata/engine-opt/dense2/strata;; orig) EXE=$HOME/Strata/engine-opt/orig/strata; export CFGSRC=$HOME/Strata/strata-swift-iq3_xxs.json.before-v3;; *) echo "engine?"; exit 2;; esac
python3 - "$CFG" "$EXE" "$LOG" "$@" <<'PY'
import json, sys
import os
cfg = json.load(open(os.environ.get("CFGSRC", "/home/<user>/Strata/strata-swift-iq3_xxs.json")))
out, exe, log, envs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
cfg["exe"], cfg["log"] = exe, log
# the test server listens on localhost only and carries no secrets: the API key and the MCP token are NOT copied
for k in ("api_key", "mcp_servers", "mcp"): cfg.pop(k, None)
cfg["host"] = "127.0.0.1"
e = cfg.setdefault("env", {})
e.update({"STRATA_DECODE_TIMING": "1", "STRATA_VERIFY_PROFILE": "1"})
for kv in envs:
    k, v = kv.split("=", 1); e[k] = v
json.dump(cfg, open(out, "w"), indent=1)
PY
chmod 600 "$CFG"; : > "$LOG"
cd "$HOME/Strata" && setsid "$HOME/Strata/.venv/bin/python" serve/server.py --engine strata --config "$CFG" --port 8080 > "$SLOG" 2>&1 &
PID=$!
ok=0
for i in $(seq 1 180); do
    kill -0 $PID 2>/dev/null || break
    grep -q "^ready: http" "$SLOG" && { ok=1; break; }
    sleep 5
done
if [ $ok = 1 ]; then
    python3 "$HOME/ai-server-config/scripts/ab_hash.py" "$LABEL" "${BASE[@]}" > "$R/ab-$LABEL.txt" 2>&1
    python3 "$HOME/ai-server-config/scripts/stage_report.py" "$LOG" --label "$LABEL" --json "$R/stages-$LABEL.json" > "$R/stages-$LABEL.txt" 2>&1
    tail -1 "$R/ab-$LABEL.txt"; head -2 "$R/stages-$LABEL.txt"
else
    echo "RESULT $LABEL: ENGINE DID NOT START (see $SLOG)"; tail -5 "$SLOG"
fi
# stop: SIGTERM to the server (it stops the engine and the vision helper), then make sure nothing of ours is left
kill -TERM $PID 2>/dev/null
for i in $(seq 1 30); do kill -0 $PID 2>/dev/null || break; sleep 2; done
kill -KILL $PID 2>/dev/null
pkill -KILL -f "opt-configs/$LABEL.json" 2>/dev/null
for i in $(seq 1 20); do pgrep -f "strata --serve" > /dev/null || break; sleep 1; done
pkill -KILL -f "strata --serve" 2>/dev/null
sleep 2
