# MFEM Target Sheet (`rattle_opt/TARGET_SHEET.md`)

## 1. Repository & Upstream Policy

- **Upstream URL:** `https://github.com/mfem/mfem.git`
- **Base Commit:** `4cd8e52` (`origin/master`, MFEM `4.10.1`, grafted shallow clone)
- **Local Branch:** `rattle-opt`
- **PR Base Branch:** `master` (upstream merges approved PRs into `next`, then `master`; see `CONTRIBUTING.md`)
- **Root License:** `BSD-3-Clause` (`LICENSE`: Lawrence Livermore National Security, LLC, 2010–2026; permissive, NOT copyleft)
- **Third-Party Notices (`NOTICE`):** AmgXWrapper (MIT), Catch++ (Boost 1.0), Gecko (BSD-3), gslib (BSD-3), Picojson (custom 2-clause), TinyXML2 (zlib), Zstr (MIT). None are in our target PA kernel paths.
- **Per-File License Headers Verified (all `BSD-3-Clause`, LLNL-CODE-806117):**
  - `fem/integ/bilininteg_mass_pa.cpp`
  - `fem/integ/bilininteg_mass_kernels.hpp`
  - `fem/integ/bilininteg_mass_kernels.cpp`
  - `fem/integ/bilininteg_mass_pa_simplices.hpp`
  - `fem/integ/bilininteg_diffusion_pa.cpp`
  - `fem/integ/bilininteg_diffusion_kernels.hpp`
  - `fem/integ/bilininteg_diffusion_kernels.cpp`
  - `fem/integ/bilininteg_diffusion_pa_simplices.hpp`
  - `linalg/vector.cpp`
  - `linalg/solvers.cpp`
  - `linalg/dtensor.hpp`
  - `general/forall.hpp`
  - `general/reducers.hpp`
  - `config/config.hpp`
- **Formatter & Linter:** Artistic Style (`astyle` 3.1) with `config/mfem.astylerc`.
- **Compiler Standard & Warning Gates:** C++17 required (`CMAKE_CXX_STANDARD 17`, `CMAKE_CXX_EXTENSIONS OFF`); out-of-source CMake builds required (`CMakeLists.txt` prohibits in-source builds).
- **AI Policy (`CONTRIBUTING.md`):** AI-assisted contributions are allowed and must be disclosed (e.g., `AI-assisted` PR label). Author remains responsible for correctness, licensing, and attribution. DCO affirmation required on PRs.
- **Coding Conventions (read from target files):**
  - 3-space indentation, Allman braces, `CamelCase` classes/methods, `snake_case` locals/parameters, `real_t` (`double` default, `float` if `MFEM_USE_SINGLE`).
  - Column-major tensor indexing via `DeviceTensor` / `Reshape` (`linalg/dtensor.hpp`): `T(i, j, k, e) = data[i + S0 * (j + S1 * (k + S2 * e))]`.
  - Error checks via `MFEM_ASSERT` / `MFEM_VERIFY` / `MFEM_ABORT`.
  - Loop portability via `mfem::forall`, `mfem::forall_2D_batch`, `mfem::forall_3D`, `MFEM_FOREACH_THREAD`, `MFEM_HOST_DEVICE`.
- **Work in Flight (upstream `mfem/mfem`, checked 2026-12-25 via `gh pr list`):**
  - `#5852 [OPEN]` *Add NBZ element batching and Q=D+2 specializations for 3D PA diffusion* — directly touches `bilininteg_diffusion_kernels.{hpp,cpp}`; coordinate before proposing upstream PA diffusion edits.
  - `#5843 [OPEN]` *Fuse Jacobi application for separate owned vectors `[jacobi-fused-apply-dev]`*
  - `#5836 [MERGED]` *Fix few sample-runs inconsistencies* (our base commit `4cd8e52`)
  - `#5831 [OPEN]` *Skip zeroing the PA E-vector: overwrite-mode mass apply* — touches PA mass apply semantics (overwrite vs `+=` accumulate); our oracle tests `ACCUMULATE = true` (`+=` onto non-zero `Y0`).
  - `#5830 [OPEN]` *OperatorJacobiSmoother: compute y = D^-1 x in one pass*
  - `#5824 [OPEN]` *Use direct and compile-time stride thread loops*

## 2. Intended Execution Environments & Build Matrix

| Target / Preset | Hot-Path Backend | Compiler / Arch | Default FP Contraction | Stack Constraints | Verification Method |
|---|---|---|---|---|---|
| Linux x86-64 GCC Release (Default) | CPU Serial (`forall` / `forall_3D` -> sequential loops), `real_t = double` | GCC 16.2.1 (`-O3 -std=c++20 -march=znver4`) | `-ffp-contract=fast` (audited strictly at `-ffp-contract=off`) | 8 MB Linux stack; watch fallback `DofQuadLimits_CPU::MAX_D1D = 24` (~331 KB frame in `PADiffusionApply3D`) | **Native (run + pinned CPU-0 bench)** |
| Linux x86-64 Clang Release | CPU Serial / OpenMP, `real_t = double` | Clang 23.1.5 (`-O3 -march=znver4`) | `-ffp-contract=on` (audited at `-ffp-contract=off`) | 8 MB Linux stack | **Native (run + pinned CPU-0 bench)** |
| Linux x86-64 Rattle FFI | Proved `libmfem_rattle.so` (`-O3`, AVX2/FMA) | Rattle + AnTT (`x86_64-linux`, 0 axioms) | Explicit FMA / non-contracted per Regime B | Flat stack, 0 inner-loop `%rsp` spills | **Native (run + pinned CPU-0 bench)** |
| Linux x86-64 Zig Rewrite | Native `@Vector` AVX2/FMA (`ReleaseFast`) | Zig (`x86_64-linux`) | Explicit `@mulAdd` or strict mul+add | Flat stack | **Native (run + pinned CPU-0 bench)** |
| ARM64 Linux (Emulated) | Portable C++ / Zig (`aarch64-linux-musl`) | `zig c++` + `qemu-aarch64-static` | Default ON vs `-ffp-contract=off` | 8 MB | **Emulated (correctness only — no timing)** |
| GPU (CUDA/HIP/OCCA/CEED) | `SmemPA*` shared-memory kernels / `libCEED` | nvcc / hipcc | Device FMA | Shared memory & block thread limits | **Not tested in Step 1** |

## 3. Configuration Options

| Option | Default | Effect on Output | Effect on Speed / Memory | Upstream Tests |
|---|---|---|---|---|
| `MFEM_PRECISION` | `double` (`f64`) | `double` vs `float` (`MFEM_USE_DOUBLE` / `MFEM_USE_SINGLE`) | 2× bandwidth & register pressure delta | Default CI builds `double` |
| `MFEM_USE_OPENMP` | `OFF` | Enables OpenMP backend; `MFEM_USE_OPENMP_DETERMINISTIC_DOT` uses fixed chunk reduction | Multi-core CPU scaling | OpenMP CI |
| `MFEM_USE_LEGACY_OPENMP` | `OFF` | Switches `add()` to `#pragma omp parallel for` | Legacy OMP path | Legacy OMP tests |
| `MFEM_USE_MPI` | `OFF` | Distributed `InnerProduct` / `ParBilinearForm` | Multi-node scaling | Parallel CI |
| `MFEM_USE_SIMD` | `OFF` | Enables MFEM SIMD intrinsics (orthogonal to `SmemPA*`) | Used in some batched kernels | SIMD unit tests |
| `MFEM_USE_CEED` | `OFF` | Bypasses MFEM `ApplyPAKernels` via `ceedOp->AddMult` | External libCEED backend | CEED CI |
| `MFEM_USE_OCCA` | `OFF` | Bypasses MFEM `ApplyPAKernels` via `OccaPA*` | External OCCA backend | OCCA CI |
| `MFEM_USE_RAJA` | `OFF` | Routes `mfem::forall` through RAJA | Loop launch backend | RAJA CI |
| `MFEM_USE_LAPACK` | `OFF` | Enables LAPACK for dense solvers (not PA apply) | Dense LU/SVD only | LAPACK tests |
| FP contraction flags | Compiler default | `-ffp-contract=off` guarantees 0-ULP reproducible scalar/SIMD reference | Minor FMA delta | Audited explicitly in `gen_oracle.cpp` |

**Default configuration:** `MFEM_PRECISION=double`, `MFEM_USE_OPENMP=OFF`, `MFEM_USE_MPI=OFF`, `MFEM_USE_CEED=OFF`, `MFEM_USE_OCCA=OFF`, `MFEM_USE_RAJA=OFF`, `MFEM_USE_SIMD=OFF`.

## 4. Shipped-Build Impact Truth Table

| Target Kernel / File | Executed in Default CPU Build (`D1D=4, Q1D=4`)? | Bypassed When |
|---|---|---|
| `MassIntegrator::AddMultPA` (`fem/integ/bilininteg_mass_pa.cpp`) -> `SmemPAMassApply3D<4,4,2>` (`fem/integ/bilininteg_mass_kernels.hpp:810-1042, 1129-1158, 1417`) | **YES** (`AddSpecialization<3,4,4>()` registered at `bilininteg_mass_kernels.cpp:52`) | `MFEM_USE_CEED`, `MFEM_USE_OCCA`, or `UsesRaggedTensorBasis()` (simplices) |
| `MassIntegrator::ApplyPAKernels::Fallback` -> `PAMassApply3D_Element` (`bilininteg_mass_kernels.hpp:659-806`) | Only for unregistered `(D1D, Q1D)` pairs | Registered specializations including `<3,4,4>` |
| `DiffusionIntegrator::AddMultPA` (`fem/integ/bilininteg_diffusion_pa.cpp`) -> `SmemPADiffusionApply3D<4,4>` (`fem/integ/bilininteg_diffusion_kernels.hpp:990-1215, 1230`) | **YES** (`AddSpecialization<3,4,4>()` registered at `bilininteg_diffusion_kernels.cpp:67`) | `MFEM_USE_CEED`, `MFEM_USE_OCCA`, or `UsesRaggedTensorBasis()` (simplices) |
| `DiffusionIntegrator::ApplyPAKernels::Fallback` -> `PADiffusionApply3D` (`bilininteg_diffusion_kernels.hpp:797-986`) | Only for unregistered `(D1D, Q1D)` pairs | Registered specializations including `<3,4,4>` |
| `Vector::Add` (`linalg/vector.cpp:330-343`, `axpy: y[i] += a * x[i]`) | **YES** (called by `CGSolver::Mult` in `linalg/solvers.cpp:957-958` via `add()`) | Never on CPU (unless `a == 0.0`) |
| `Vector::operator*` (`linalg/vector.cpp:1083-1156`, `dot: sum x[i]*y[i]`) | **YES** (called by `CGSolver::Mult` via `IterativeSolver::Dot` at `linalg/solvers.cpp:58-74, 895, 931`) | `MFEM_USE_OCCA` (device) or custom `dot_oper` |

## 5. Numerical & Cross-Backend API Contract

All oracle inputs and references are generated by `rattle_opt/oracle/gen_oracle.cpp` compiled with `g++ -O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off` and executed pinned on `taskset -c 0`.

1. **Track 1 — `PAMassApply3D` (`D1D=4, Q1D=4, NE=512, f64`, 64 DOFs/elem, 64 quad pts/elem, `ACCUMULATE = true`):**
   - Exact reference: `SmemPAMassApply3D_Element<4,4,2,true>` loop order (`dx->qx` into `DDQ`, `dy->qy` into `DQQ`, `dz->qz` scaled by `D(qx,qy,qz,e)` into `QQQ`, then `qx->dx` into `QQD`, `qy->dy` into `QDD`, `qz->dz` accumulated `Y += u[dz]`).
   - Basis: authentic Q3 4-point Gauss-Lobatto-Legendre Lagrange interpolation evaluated at 4-point Gauss-Legendre quadrature nodes on `[-1, 1]`.
   - Column-major tensors: `B(Q1D, D1D)`, `Bt(D1D, Q1D)`, `D(Q1D, Q1D, Q1D, NE)`, `X(D1D, D1D, D1D, NE)`, `Y(D1D, D1D, D1D, NE)`.
   - Regime B (`-ffp-contract=off`): `0 ULP` bit-exact match for the same summation order; cross-checked against fallback `PAMassApply3D_Element` (same mathematical operator, different contraction loop order -> small rounding drift recorded in oracle output).
   - Regime C (independent / FMA-reordered): bounded relative error `<= 1e-13` vs exact summation.

2. **Track 2 — `PADiffusionApply3D` (`D1D=4, Q1D=4, NE=512, f64, symmetric=true`, 64 DOFs/elem, 64 quad pts/elem, `ACCUMULATE = true`):**
   - Exact reference: `SmemPADiffusionApply3D<4,4>` (`bilininteg_diffusion_kernels.hpp:990-1215`) loop order with symmetric 3×3 `pa_data` metric tensor `D(q, c, e)` where `c ∈ {0:d00, 1:d01, 2:d02, 3:d11, 4:d12, 5:d22}` and `q = qx + Q1D*(qy + Q1D*qz)`.
   - Basis: same Q3 GLL→GL matrices `B`, `G = dB/dξ`, `Bt = B^T`, `Gt = G^T`.
   - Metric tensor `D` is strictly symmetric positive definite (`SPD`) at every quadrature point (generated deterministically as `M M^T + c I`).
   - Regime B (`-ffp-contract=off`): `0 ULP` bit-exact match for the same summation order; cross-checked against fallback `PADiffusionApply3D` (`bilininteg_diffusion_kernels.hpp:797-986`).
   - Regime C (independent / FMA-reordered): bounded relative error `<= 1e-13`.

3. **Track 3 — Vector `axpy` + `dot` (`f64`, `N=65536`):**
   - `axpy`: `y[i] = y0[i] + alpha * x[i]` (`linalg/vector.cpp:340`). Regime B (`-ffp-contract=off`): `0 ULP` bit-exact. Under `-ffp-contract=fast/on`, `fma(alpha, x[i], y0[i])` differs by at most `1 ULP` (Regime B/C contract explicitly distinguishes contracted vs non-contracted).
   - `dot`: `sum_{i=0}^{N-1} x[i] * y0[i]` (`linalg/vector.cpp:1104-1108`, sequential `SumReducer`). Regime B (`-ffp-contract=off`, sequential order): `0 ULP` bit-exact. SIMD multi-accumulator / FMA reassociation is Regime C (bounded by `<= 1e-12` relative error against sequential reference and extended-precision sum).

## 6. Stack Frame Budget

- **Hard fail:** any modified function growing by `> 32 KB`, or wrapper frame `> 4 KB`.
- **Warn:** any modified function growing by `> 8 KB`.
- **Notable upstream baseline fact:** `DofQuadLimits_CPU::MAX_D1D = MAX_Q1D = 24` (`general/forall.hpp:78-79`), so the *fallback* `PAMassApply3D_Element` allocates `sol_xyz[24][24][24]` (~110 KB) and `PADiffusionApply3D` allocates `grad[24][24][24][3]` (~331 KB) on the stack, whereas the `<3,4,4>` specialized `SmemPAMassApply3D<4,4,2>` and `SmemPADiffusionApply3D<4,4>` only size arrays to `4×4×4` (~1–3 KB). Any C++ backport must preserve small stack frames for `SmemPA*`.
- Audit via `g++ -O3 -std=c++20 -march=znver4 -fstack-usage` when touching C++ translation units.

## 7. Role of Rattle on Each Target

- **x86-64 Linux:** 0-axiom proved Rattle kernels compiled to a shared library (`libmfem_rattle.so`), acting as verified oracle and AVX2/FMA throughput ceiling via C++ FFI.
- **ARM64 / macOS / GPU / pure C++ / pure Zig:** Native-language backports ship with zero Rattle runtime dependency.
