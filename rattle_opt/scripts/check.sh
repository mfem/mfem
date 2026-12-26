#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
RATTLE_DSP="${RATTLE_DSP:-$HOME/rattle}"
cd "$ROOT"
mkdir -p "$ROOT/build"
if [ -f "$ROOT/oracle/gen_oracle.cpp" ] && [ -f "$ROOT/oracle/SHA256SUMS.txt" ]; then
  MISSING_ORACLE=0
  while read -r _ fname; do
    if [ -n "$fname" ] && [ ! -f "$ROOT/oracle/$fname" ]; then
      MISSING_ORACLE=1
      break
    fi
  done < "$ROOT/oracle/SHA256SUMS.txt"
  if [ "$MISSING_ORACLE" -eq 1 ]; then
    echo "Generating missing oracle fixtures from oracle/gen_oracle.cpp..."
    g++ -O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off \
        "$ROOT/oracle/gen_oracle.cpp" -lm -o "$ROOT/build/gen_oracle"
    "$ROOT/build/gen_oracle" "$ROOT/oracle"
  fi
fi

bazel test --override_module=rattle="$RATTLE_DSP/rattle" --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" --disk_cache="$CACHE" --nocache_test_results //mfem_kernels:all
bazel build --override_module=rattle="$RATTLE_DSP/rattle" --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" --disk_cache="$CACHE" //:mfem_bridge //:libmfem_rattle.so
mkdir -p build
cp -f bazel-bin/libmfem_rattle.so build/libmfem_rattle.so

if grep -rnE '^\s*axiom\b|\bpostulate\b|\bsorry\b|\bunproved\b|proved\s*=\s*False' \
    --include='*.antt' --include='BUILD.bazel' mfem_kernels src proofs BUILD.bazel; then
  exit 1
fi
if grep -rn 'unsafe' mfem_kernels/src/; then
  exit 1
fi
dup_out="$(python3 "$RATTLE_DSP/docs/dsp/tools/dup_scan.py" --min 2 --extra "$ROOT")"
if printf '%s\n' "$dup_out" | grep -q "DUPLICATE"; then
  printf '%s\n' "$dup_out" | grep "DUPLICATE" >&2
  exit 1
fi

export_cnt="$(nm -D --defined-only build/libmfem_rattle.so | grep -c ' T mfem_rattle_')"
if [ "$export_cnt" -ne 8 ]; then
  echo "ERROR: expected 8 exported mfem_rattle_* symbols, got $export_cnt" >&2
  exit 1
fi
for sym in $(nm --defined-only build/libmfem_rattle.so | awk '/mfem_kernels::|mfem_bridge::/{print $3}' | sort -u); do
  u="$(objdump -d --disassemble="$sym" build/libmfem_rattle.so | grep -c '\bud2\b' || true)"
  if [ "$u" -ne 0 ]; then
    echo "ERROR: found $u ud2 traps in $sym" >&2
    exit 1
  fi
done
ymm_cnt="$(objdump -d build/libmfem_rattle.so | grep -c '%ymm' || true)"
if [ "$ymm_cnt" -eq 0 ]; then
  echo "ERROR: no %ymm AVX2 vector instructions found in libmfem_rattle.so" >&2
  exit 1
fi

g++ -O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
    -Iinclude c_harness/test_rattle_ffi.cpp -Lbuild -Wl,-rpath,"$ROOT/build" -lmfem_rattle -lm \
    -o build/test_rattle_ffi
taskset -c 0 ./build/test_rattle_ffi --oracle-dir oracle --rounds 5
echo "MFEM RATTLECAGE ALL GATES PASSED"
