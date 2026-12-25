# MFEM Rattlecage Flow Ledger (`rattle_opt/FLOW_LEDGER.md`)

- **Upstream:** `mfem/mfem` (`4cd8e52`, MFEM `4.10.1`, `BSD-3-Clause`, permissive)
- **Host:** Linux x86-64 (Zen 4, AVX2/FMA/AVX-512), GCC 16.2.1 (`-O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off`), Rattle + AnTT (`x86_64-linux`)
- **Proved Crate:** `//mfem_kernels:mfem_kernels` (`#![total]`, `proved = True`, **0 axioms**, **0 `postulate`/`sorry`**, **0 `unsafe`**, **0 `dup_scan` duplicates**)
- **Shared Library:** `build/libmfem_rattle.so` (`//:libmfem_rattle.so`, `o3 = True, whole_program = True`)
  - **8/8 C ABI symbols exported (`nm -D`):** `mfem_rattle_pa_mass_3d_q4_{base,opt}`, `mfem_rattle_pa_diffusion_3d_q4_{base,opt}`, `mfem_rattle_vec_axpy_f64_{base,opt}`, `mfem_rattle_vec_dot_f64_{base,opt}`
  - **`ud2` audit:** **0 `ud2`** traps across all 8 exported `mfem_rattle_*` symbols and all internal `mfem_kernels::*` and `mfem_bridge::*` symbols (the only 2 `ud2` bytes in the image are the unreferenced Rattle runtime `_overflow`/`_panic` stubs)
  - **SIMD vectorization (`objdump -d`):** **2,365 `%ymm` references**, **1,747 `vfmadd*` instructions**
- **Planted-Bug Rejections:**
  - `vec_axpy_f64_opt` (`mfem_kernels/src/lib.rt`): swapping `axpy_f64x4(vy, va, vx)` to `axpy_f64x4(vx, va, vy)` was rejected **RED** (exit 1) by `bazel test //mfem_kernels:all` at `mfem_kernels/proofs/Lib.antt:47` with a counterexample; reverted cleanly and verified **GREEN** (exit 0).
  - `mass_opt_mid` (`mfem_kernels/src/lib.rt:486`): corrupting basis index `b[qz + 4]` → `b[qz + 8]` was rejected **RED** (exit 1) by `bazel test //mfem_kernels:all` at `mfem_kernels/proofs/Lib.antt:1002:86` (`computed as far as they go, the two types differ only where one has 4 (expected) and the other has 8 (found)`); reverted cleanly and verified **GREEN** (exit 0).
  - `lin4_near` (`mfem_kernels/proofs/Lib.antt:2129`): tightening the error coefficient `whole 10` → `whole 9` was rejected **RED** (exit 1) by `bazel test //mfem_kernels:all` at `mfem_kernels/proofs/Lib.antt:2145:22` (`NotByTheseFacts` on `linear`); reverted cleanly and verified **GREEN** (exit 0).

## Proof Inventory (`mfem_kernels/`)

Zero `dsp_core` duplicates (`dup_scan.py --min 2 --extra .../rattle_opt` reports 0 `DUPLICATE` lines):
- `mfem_kernels/specs/Lib.antt` re-exports `clane_f64`, `lane_f64`, `zero64` from `Rattle.dsp_core.specs.Lanes` and `dot_lane4_q`, `dot_seq_q` from `Rattle.dsp_core.specs.Dot`.
- `mfem_kernels/proofs/Lib.antt` imports/re-exports `dot_4way_assoc_q`, `dot_4way_eq_seq_q` from `Rattle.dsp_core.specs.Lemmas.DotAlgebra` and `elem_lane_f64` from `Rattle.dsp_core.specs.Lemmas.SimdLanes64` (removing all local copies).
- `mfem_kernels/src/lib.rt` imports `load_f64x4` and `store_f64x4` directly from `dsp_core` (removing local definitions and `core::slice::{chunk_at_mut, copy_chunk_at}` imports; dropped redundant `k < length s.old` trailing `omega` arguments from `store_f64x4*.ensures.after` calls in `proofs/Lib.antt`).

| Kernel / Theorem | Contract Proved | Specs / Invariants / Lemmas | Axioms |
|---|---|---|---|
| `pa_mass_3d_q4_{base,opt}` | `#![total]`, `length y.new ≡ length y.old`, **exact 6-stage IEEE-754 binary64 element-wise functional contract** (`clane_f64 y.new (e*64 + dz*16 + dy*4 + dx) ≡ mass_q3_elem_spec ...`), `before`/`after` frame preservation; **`base` and `opt` prove the exact same spec** | Specs: `lin4_spec`, `b_at`, `v4_lane`, `v4_clane`, `mass_s1 .. mass_s6`, `mass_q3_elem_spec`. Proofs: `mass_base_{fwd_xy,z_and_bwd_x,bwd_yz}-*`, `pa_mass_3d_q4_base-mass_base_e-preserved`, `mass_opt_{fwd,mid,bwd}-*`, `pa_mass_3d_q4_opt-mass_opt_e-preserved` | 0 |
| `pa_diffusion_3d_q4_{base,opt}` | `#![total]`, `length y.new ≡ length y.old`, **exact 6-stage IEEE-754 binary64 element-wise functional contract** (`clane_f64 y.new (e*64 + dz*16 + dy*4 + dx) ≡ diff_q3_elem_spec ...`), `before`/`after` frame preservation; **`base` and `opt` prove the exact same spec** | Specs: `diff_dqq0..2`, `diff_gx/gy/gz`, `symm_matvec_r0..2`, `diff_qqq0..2`, `diff_qqd0..2`, `diff_qdd01`, `diff_qdd2`, `diff_s6`, `diff_q3_elem_spec`. Proofs: `diff_base_{fwd_xy,z_metric_bwd_x,bwd_yz}-*`, `pa_diffusion_3d_q4_base-diff_base_e-preserved`, `diff_opt_{fwd,mid,bwd}-*`, `pa_diffusion_3d_q4_opt-diff_opt_e-preserved` | 0 |
| `symm3_bilinear_sym_q` | **Exact `ℚ` symmetric 3×3 metric bilinear symmetry theorem** (`uᵀ D v ≡ vᵀ D u` for any symmetric 6-entry `D = (d00,d01,d02,d11,d12,d22)`) | Spec: `symm3_quad_q`. Proof: `symm3_bilinear_sym_q` (`RattleFloats.Solve.Rat.ring`) | 0 |
| `vec_axpy_f64_{base,opt}` | `#![total]`, `length y.new ≡ length y.old`, **lane-for-lane bit-exact IEEE-754 equivalence** (`clane_f64 y.new k ≡ add binary64 (lane_f64 y.old k) (mul binary64 alpha (lane_f64 x.now k))`) | `axpy_f64x4-returns`, `vec_axpy_f64_opt-axpy_opt_main-preserved` via `Rattle.dsp_core.specs.Lemmas.SimdLanes64` (`simd_mul64`, `simd_add64_rc`) & `splat_lane_eq` | 0 |
| `vec_dot_f64_{base,opt}` | `#![total]`, **exact IEEE-754 binary64 accumulator contracts** (`dot_seq_f64` for `base`, `dot_opt_f64` for 4× `f64x4` unrolled FMA + main + non-FMA tail `opt`) | Specs: `dot_seq_f64`, `dot_lane16_fma`, `dot_combine4_fma`, `dot_lane4_fma`, `dot_tail_nofma`, `dot_opt_f64`. Proofs: `vec_dot_f64_base-dot_base-preserved`, `vec_dot_f64_opt-dot_opt_{unroll,main,tail}-preserved` | 0 |
| `dot_4way_eq_seq_q` | **Exact `ℚ` 4-way SIMD dot equivalence theorem** (`dot_lane4_q` sum over 4 lanes equals `dot_seq_q` over `b * 4` elements) | Specs: `dot_seq_q`, `dot_lane4_q` (re-exported from `dsp_core`). Proofs: `dot_4way_assoc_q`, `dot_4way_eq_seq_q` (re-exported from `Rattle.dsp_core.specs.Lemmas.DotAlgebra`) | 0 |
| `lin4_near` | **Regime C `ℝ` forward rounding error bound** on `lin4_spec a0 b0 a1 b1 a2 b2 a3 b3` (1 mul + 3 FMAs, `binary64`): `Near (whole 4 * (s * t)) (whole 10 * ulp binary64 * (s * t))` under `tiny ≤ s * t` and `whole 4 * (s * t) ≤ huge` | `Estimate.{add_product, mul, given, check}`, `Near-self`, `ErrorLinear.linear` (4+ facts combined with `&`) | 0 |
| `vec_axpy_elem_near` | **Regime C `ℝ` forward rounding error bound** on unfused `add binary64 y (mul binary64 alpha x)` (2 roundings, `binary64`): `Near (s_y + s_alpha * s_x) (ulp binary64 * (s_y + whole 2 * (s_alpha * s_x)))` under `whole 2 * tiny ≤ s_alpha * s_x` and `s_y + s_alpha * s_x ≤ huge` | `Estimate.{add, mul, given, check}`, `Near-self`, `ErrorLinear.linear` | 0 |

## Pinned CPU-0 Parity & Benchmark Table (`taskset -c 0`, 5 rounds via `scripts/check.sh`, lower is better)

- PA Mass & Diffusion: `NE = 512`, `D1D = 4`, `Q1D = 4` (`64` DOFs/elem, `32,768` total DOFs)
- Vector AXPY & Dot: `N = 65,536` `f64` elements
- `base` and `opt` on both `pa_mass_3d_q4` and `pa_diffusion_3d_q4` now use identical FMA operand order and prove the exact same IEEE-754 spec (**0 ULP `base vs opt`**).

| Kernel | Shipped C++ (`gen_oracle`, `-march=znver4`, prior 25-rd ref) | Rattle-Base FFI | Rattle-Opt FFI (`libmfem_rattle.so`) | Opt vs Base | Parity vs Frozen Oracle |
|---|---:|---:|---:|---:|---|
| `pa_mass_3d_q4` (pure) | 42.82 us (83.63 ns/el) | 141.25 us (275.87 ns/el) | **52.46 us (102.46 ns/el)** | **2.69×** | PASS (`base vs opt` **0 ULP**, `opt vs ref` `max_rel=8.804e-16`, `max_ulp=16384`, `fnv=0xce097e471255486f`) |
| `pa_diffusion_3d_q4` (pure) | 129.45 us (252.84 ns/el) | 208.37 us (406.98 ns/el) | **161.91 us (316.22 ns/el)** | **1.29×** | PASS (`base vs opt` **0 ULP**, `opt vs ref` `max_rel=1.776e-15`, `max_ulp=73728`, `fnv=0x593d5220fa712201`) |
| `vec_axpy_f64` | 12.02 us (0.1835 ns/e) | 10.61 us (0.16 ns/e) | **10.62 us (0.16 ns/e)** | **1.00×** | PASS (**0 ULP bit-exact**, `fnv=0x1c3cfc821648b0da`) |
| `vec_dot_f64` | 38.48 us (0.5872 ns/e) | 40.51 us (0.62 ns/e) | **8.58 us (0.13 ns/e)** | **4.72×** | PASS (`base=385.718857894338`, `opt=385.718857894342`, `ref=385.718857894338`, `rel_o=1.002e-14`) |
