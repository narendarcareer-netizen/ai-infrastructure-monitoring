#!/usr/bin/env bash
# Smoke test against a running monitoring service.
# Usage: ./scripts/smoke_test.sh [base-url]   (default http://127.0.0.1:8000)
set -euo pipefail
BASE="${1:-http://127.0.0.1:8000}"

echo "== /health =="
curl -sf "$BASE/health"
echo
echo "== /ready =="
curl -sf "$BASE/ready"
echo
echo "== /api/gpu =="
curl -sf "$BASE/api/gpu"
echo
echo "== /api/summary =="
curl -sf "$BASE/api/summary"
echo
echo "== /metrics (key series) =="
curl -sf "$BASE/metrics" | grep -E "^(inference_target_up|gpu_utilization_percent|http_requests_total)" | head -n 10
echo "Smoke test passed."
