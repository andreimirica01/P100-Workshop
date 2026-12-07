#!/bin/sh
cd "/home/<user>/engines/strata/Strata"
exec "/home/<user>/engines/strata/Strata/.venv/bin/python" "/home/<user>/engines/strata/Strata/serve/server.py" "--engine" "strata" "--config" "/home/<user>/engines/strata/Strata/strata-swift-iq3_xxs.json" "--port" "8080"
