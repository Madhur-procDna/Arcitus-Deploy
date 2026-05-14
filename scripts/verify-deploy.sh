#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
echo "== Frontend: npm ci + production build =="
cd "$ROOT/Frontendd"
npm ci
npm run build
echo "== Backend: Python compile check (Backend/src) =="
cd "$ROOT/Backend/src"
python -m compileall -q .
echo ""
echo "Preflight OK. Next: cd deploy && docker compose build"
