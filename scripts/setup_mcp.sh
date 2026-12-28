#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ ! -x .venv-mcp/bin/python ]]; then
    python3 -m venv .venv-mcp
fi
.venv-mcp/bin/python -m pip install -r scripts/requirements-mcp.txt
.venv-mcp/bin/python -m pip check
.venv-mcp/bin/python tests/test_mcp.py
