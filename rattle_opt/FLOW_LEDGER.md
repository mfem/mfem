# MFEM Rattlecage Flow Ledger (`rattle_opt/FLOW_LEDGER.md`)

- **Upstream:** `mfem/mfem` (`4cd8e52`, MFEM `4.10.1`, `BSD-3-Clause`, permissive)
- **Host:** Linux x86-64 (Zen 4, AVX2/FMA/AVX-512), GCC 16.2.1 (`-O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off`), Rattle + AnTT (`x86_64-linux`)
- **Proved Crate:** `//mfem_kernels:mfem_kernels` (`#![total]`, `proved = True`, **0 axioms**, **0 `postulate`/`sorry`**, **0 `unsafe`**, **0 `dup_scan` duplicates**)
- **Shared Library:** `build/libmfem_rattle.so` (`//:libmfem_rattle.so`, `o3 = True, whole_program = True`)
  - **8/8 C ABI symbols exported (`nm -D`):** `mfem_rattle_pa_mass_3d_q4_{base,opt}`, `mfem_rattle_pa_diffusion_3d_q4_{base,opt}`, `mfem_rattle_vec_axpy_f64_{base,opt}`, `mfem_rattle_vec_dot_f64_{base,opt}`
  - **`ud2` audit:** **0 `ud2`** traps across all 8 exported `mfem_rattle_*` symbols and all internal `mfem_kernels::*` and `mfem_bridge::*` symbols (the only 2 `ud2` bytes in the image are the unreferenced Rattle runtime `_overflow`/`_panic` stubs)
  - **SIMD vectorization (`objdump -d`):** **2,292 `%ymm` references**, **622 `vfmadd*` instructions**
    - `mfem_kernels::pa_mass_3d_q4_opt`: `582` `%ymm`, `234` `vfmadd`, `0` `ud2`
    - `mfem_kernels::pa_diffusion_3d_q4_opt`: `875` `%ymm`, `378` `vfmadd`, `0` `ud2`
    - `mfem_kernels::vec_axpy_f64_opt`: `46` `%ymm`, `0` `ud2` (non-FMA `vmulpd`+`vaddpd` for 0-ULP bit-exactness)
    - `mfem_kernels::vec_dot_f64_opt`: `36` `%ymm`, `10` `vfmadd`, `0` `ud2`
- **Planted-Bug Rejection:** Swapping `axpy_f64x4(vy, va, vx)` to `axpy_f64x4(vx, va, vy)` in `mfem_kernels/src/lib.rt` (`vec_axpy_f64_opt`) was rejected **RED** (exit 1) by `bazel test //mfem_kernels:all` at `mfem_kernels/proofs/Lib.antt:47` with a counterexample; reverted cleanly and verified **GREEN** (exit 0).

## Proof Inventory (`mfem_kernels/`)

| Kernel | Contract Proved | Invariants / Lemmas | Axioms |
|---|---|---|---|
| `pa_mass_3d_q4_{base,opt}` | `#![total]`, bounds safety, `length y.new ≡ length y.old` | `mass_base_*`, `mass_opt_*` (`Invariants.antt`) | 0 |
| `pa_diffusion_3d_q4_{base,opt}` | `#![total]`, bounds safety, `length y.new ≡ length y.old` | `diff_base_*`, `diff_opt_*` (`Invariants.antt`) | 0 |
| `vec_axpy_f64_{base,opt}` | `#![total]`, `length y.new ≡ length y.old`, **lane-for-lane bit-exact IEEE-754 equivalence** (`clane_f64 y.new k ≡ add binary64 (lane_f64 y.old k) (mul binary64 alpha (lane_f64 x.now k))`) | `axpy_f64x4-returns`, `vec_axpy_f64_opt-axpy_opt_main-preserved` via `Rattle.dsp_core.specs.Lemmas.SimdLanes64` (`simd_mul64`, `simd_add64_rc`) & `splat_lane_eq` | 0 |
| `vec_dot_f64_{base,opt}` | `#![total]`, bounds safety (4× `f64x4` FMA accumulators + tail) | `dot_base`, `dot_opt_{unroll,main,tail}` | 0 |

## Pinned CPU-0 Parity & Benchmark Table (`taskset -c 0`, 25 rounds, lower is better)

- PA Mass & Diffusion: `NE = 512`, `D1D = 4`, `Q1D = 4` (`64` DOFs/elem, `32,768` total DOFs)
- Vector AXPY & Dot: `N = 65,536` `f64` elements

| Kernel | Shipped C++ (`gen_oracle`, `-march=znver4`) | Rattle-Base FFI | Rattle-Opt FFI (`libmfem_rattle.so`) | Opt vs Base | Parity vs Frozen Oracle |
|---|---:|---:|---:|---:|---|
| `pa_mass_3d_q4` (pure) | 42.82 us (83.63 ns/el) | 167.16 us (326.49 ns/el) | **56.03 us (109.44 ns/el)** | **2.98×** | PASS (`base` 0 ULP, `opt` `max_rel=8.804e-16`, `fnv=0xce097e471255486f`) |
| `pa_diffusion_3d_q4` (pure) | 129.45 us (252.84 ns/el) | 282.31 us (551.39 ns/el) | **177.35 us (346.39 ns/el)** | **1.59×** | PASS (`base` 0 ULP, `opt` `max_rel=1.776e-15`, `fnv=0x593d5220fa712201`) |
| `vec_axpy_f64` | 12.02 us (0.1835 ns/e) | 12.38 us (0.19 ns/e) | **11.16 us (0.17 ns/e)** | **1.11×** (1.08× vs C++) | PASS (**0 ULP bit-exact**, `fnv=0x1c3cfc821648b0da`) |
| `vec_dot_f64` | 38.48 us (0.5872 ns/e) | 39.17 us (0.60 ns/e) | **8.29 us (0.13 ns/e)** | **4.73×** (**4.64× vs C++**) | PASS (`base` 0 ULP, `opt` `rel=1.002e-14`) |
