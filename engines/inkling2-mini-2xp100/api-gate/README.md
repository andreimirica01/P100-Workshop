# API gate

The Inkling engine's own server (`ink2_server.py`) listens on 127.0.0.1:8081 with no authentication. This gate (`inkling_gate.py`) listens on port 8080 and:
- checks `Authorization: Bearer` or `x-api-key` in constant time against the API key file the other engines also use;
- strips hop-by-hop and auth headers, then proxies to :8081;
- adds `api_key: true` to `/health`.

Unit: [`../deploy/inkling2-gate.service.txt`](../deploy/inkling2-gate.service.txt).
