#!/usr/bin/env bash
# Recreate the workspace layout the revision scripts were run in: they expect the V1 release
# (this repository's root) at revision/AutoNumerics_V1/release.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$here/AutoNumerics_V1"
ln -sfn ../.. "$here/AutoNumerics_V1/release"
test -f "$here/AutoNumerics_V1/release/benchmarks/benchmark_200_v1.json"
echo "Layout ready: $here/AutoNumerics_V1/release -> repository root"
