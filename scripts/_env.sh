#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://us.api.openai.com/v1}"
export PYTHONDONTWRITEBYTECODE=1
