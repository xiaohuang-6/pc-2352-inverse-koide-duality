#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ -n "${PYTHONOPTIMIZE:-}" ]]; then
  echo "REFUSED: PYTHONOPTIMIZE is set" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TMPDIR_BUILD="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_BUILD"' EXIT

# 1. Compile zero-dependency ISO C++17 cross-check with -Werror and compare byte-for-byte
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror "$SCRIPT_DIR/src/crosscheck.cpp" -o "$TMPDIR_BUILD/crosscheck"
"$TMPDIR_BUILD/crosscheck" "$TMPDIR_BUILD/cpp_crosscheck.json"

if [[ -f "$SCRIPT_DIR/data/cpp_crosscheck.json" ]]; then
  diff -u "$SCRIPT_DIR/data/cpp_crosscheck.json" "$TMPDIR_BUILD/cpp_crosscheck.json"
  echo "CPP17_DETERMINISTIC_REBUILD=BYTE_IDENTICAL"
else
  cp "$TMPDIR_BUILD/cpp_crosscheck.json" "$SCRIPT_DIR/data/cpp_crosscheck.json"
  echo "CPP17_INITIAL_GENERATE=OK"
fi

# 2. Run strict Python verifier (refuses -O / PYTHONOPTIMIZE)
python3 -B "$SCRIPT_DIR/verify.py" "$@"
