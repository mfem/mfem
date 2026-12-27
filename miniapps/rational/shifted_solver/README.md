# Legacy-assembled shifted elliptic solver

`hybrid::LegacyShiftedSolver` is an independent, MPI-enabled MFEM component for
one shifted solve, with reusable setup for repeated right-hand sides. It does
not use `mfem::spde::SPDESolver` or construct a tensor from GRF parameters. It is
separate from the standalone rational-coefficient package.

See [API.md](API.md) for the class interface, ownership, options, and failure
semantics, and [P1_AMG.md](P1_AMG.md) for the high-order V-cycle and its smoother
convergence argument.

## Supplied coefficient and operator

The **caller supplies the diffusion coefficient** through either constructor
overload:

- `mfem::MatrixCoefficient &diffusion`: the complete anisotropic tensor `D(x)`.
- `mfem::Coefficient &diffusion`: a scalar `a(x)`, representing `D(x) = a(x) I`.

Constant, spatially varying, piecewise-defined, and user-derived MFEM coefficients
are supported. The solver does not infer correlation lengths, rotations,
smoothness, or normalization. It borrows the coefficient and finite-element
space; both must outlive it. Supply one diffusion coefficient, not both; the
constant reaction coefficient remains a separate argument.

For scalar H1 volume elements, it assembles

```text
K_D[i,j] = integral grad(phi_i)^T D(x) grad(phi_j)
M[i,j]   = integral phi_i phi_j
A_sigma = K_D + (reaction + sigma) M
A_sigma solution = true_load
```

`reaction` is a positive scalar and `sigma` is nonnegative. Boundary conditions
default to homogeneous natural Neumann, `n . D grad(u) = 0`. An explicit
essential true-DOF list imposes zero Dirichlet values, as described below.
Nonzero Dirichlet values and surface meshes are not implemented.
A supplied tensor must be finite, symmetric,
and positive definite; a supplied scalar must be finite and strictly positive.
These properties are checked at diffusion assembly quadrature points without
replacing or rescaling the values. This is not a certificate of uniform
ellipticity between quadrature points. Each overload uses the corresponding
native MFEM diffusion integrator; the scalar overload needs no tensor adapter.

For the SISC isotropic model, supply the scalar `a = 1` (or the tensor `D = I`)
and `reaction = kappa^2`:

```cpp
mfem::ConstantCoefficient diffusion(1.0);
hybrid::LegacyShiftedSolver solver(space, diffusion, kappa * kappa);
solver.Assemble();
solver.SetShift(0.5);
auto info = solver.Solve(true_load, true_solution);
```

A positive `mfem::FunctionCoefficient` can be passed in exactly the same way
for spatially or temporally varying isotropic diffusion. Set its time on the
caller-owned coefficient; the solver does not change it. After coefficient or
time changes, call `Assemble()` and `SetShift()` again.

For anisotropy, retain the matrix-coefficient interface shown below. To represent
Duswald2024 equation (9), the caller supplies `D(x) = Theta(x)/(2 nu)` and uses
`reaction = 1`. That scaling belongs to the application, **not this class**.
In particular, neither overload divides a supplied coefficient by `2 nu`.

```cpp
mfem::MatrixFunctionCoefficient diffusion(
   2, [](const mfem::Vector &position, mfem::DenseMatrix &tensor)
   {
      tensor.SetSize(2);
      tensor(0, 0) = 0.1 + 0.1 * position(0);
      tensor(1, 1) = 1.0 + 0.1 * position(1);
      tensor(0, 1) = tensor(1, 0) = 0.05;
   });

hybrid::LegacyShiftedSolver solver(space, diffusion, 1.0);
solver.Assemble();
solver.SetShift(0.5);
auto info = solver.Solve(true_load, true_solution);
```

## Zero Dirichlet values from true DOFs

Supply your own zero-based, rank-local **true-DOF** list, not element-local or
global MPI indices:

```cpp
hybrid::LegacyShiftedSolver solver(space, diffusion, reaction, options);
solver.SetEssentialTrueDofs(essential_true_dofs);
solver.Assemble();
solver.SetShift(shift);
auto info = solver.Solve(true_load, true_solution);
```

The setter is collective: every rank calls it, including ranks with an empty
list. It copies, sorts, and deduplicates the list, so caller storage need not
outlive the call. Boundary DOFs and arbitrary interior DOFs are supported.
An empty list on every rank clears the constraints and restores the default
Neumann behavior. Unselected boundary DOFs retain natural boundary conditions.

Each shifted matrix has symmetric row/column elimination with unit
essential diagonals, using component masks cached once per assembly. The solver
zeros those entries in an internal load copy
and in the returned solution; the caller's load and the original stiffness and
consistent mass matrices are unchanged. Residuals and stopping tolerances use
the constrained load, not the discarded essential entries. No extra mass
multiplication or boundary lifting is required for zero prescribed values.

Calling the setter invalidates assembly and all shifted setup, even for the
same list; call `Assemble()` and `SetShift()` again. After mesh/space changes,
active constraints require a freshly supplied list on every rank before
reassembly. Coefficient/time changes alone do not invalidate the indices.
The positive-reaction requirement is unchanged.

All three preconditioners support the list. The P1 cycle conservatively disables
coarse basis functions touching a constrained fine DOF, rather than interpreting
fine indices as coarse indices. See [P1_AMG.md](P1_AMG.md) for the construction
and its potential loss of coarse-space effectiveness for arbitrary constraints.

## Preconditioner choices

Both coefficient overloads support the same preconditioners. The existing
default remains BoomerAMG applied directly to the assembled matrix. For
high-order discretizations, select a two-level p-to-P1 V-cycle:

```cpp
hybrid::ShiftedSolverOptions options;
options.preconditioner = hybrid::ShiftedPreconditioner::P1AMGVcycle;
options.chebyshev_degree = 3;
hybrid::LegacyShiftedSolver solver(space, diffusion, 1.0, options);
```

This uses degree-3 Chebyshev pre/post smoothing, a true-DOF interpolation from
order-one H1 on the **same mesh**, a Galerkin coarse matrix, and one fixed AMG
V-cycle on that coarse matrix. P1 means Q1 on quadrilaterals/hexahedra; this is
not a low-order-refined mesh. A global absolute-row-sum bound makes the fine
smoother convergent in exact arithmetic for the SPD shifted system, rather than
relying on an unverified power-method eigenvalue estimate. Degrees 1 through 5
are supported. The P1 option currently requires a conforming, uniform-order
space. Read [P1_AMG.md](P1_AMG.md) for details and limitations.

For a low-setup-cost baseline, select diagonal (Jacobi) preconditioning:

```cpp
hybrid::ShiftedSolverOptions options;
options.preconditioner = hybrid::ShiftedPreconditioner::Diagonal;
hybrid::LegacyShiftedSolver solver(space, diffusion, 1.0, options);
```

This uses `mfem::HypreDiagScale` with hypre PCG, applying
`z[i] = residual[i] / A_sigma[i,i]` on the assembled true-DOF system. The diagonal
includes both stiffness and `(reaction + sigma) M`; it is not mass lumping and
does not change the operator. No AMG hierarchy or P1 transfer is constructed.
Each new shift updates the scaling through the current shifted matrix; repeated
selection of the same shift and repeated RHS reuse setup. `chebyshev_degree` is
ignored. This is inexpensive per application, but diffusion-dominated or strongly
anisotropic problems can need many more iterations than AMG. It is a useful
baseline for mass-dominated shifts, not a guarantee of the fastest solve.

## CPU and GPU execution

MFEM's `AssemblyLevel::LEGACY` always performs element assembly on the **host**.
This class retains that requested baseline on both architectures. Its assembled
true-DOF matrices, BoomerAMG or diagonal preconditioner, and PCG solve use hypre's
CPU or GPU execution policy, selected by the application's MFEM `Device`.
The P1 option uses MFEM CG with GPU-capable matrix/vector and Chebyshev
operations, and hypre AMG on its coarse matrix. Its p-transfer assembly, union
graph construction, and component row-sum scans run once on the host during
assembly. Shift-dependent value updates and row-bound evaluation use native
backend-capable MFEM vector operations, without another host CSR scan;
application stays in the configured backend, subject to hypre/MPI's own host work.

| Device | Required build | Assembly | Matrix operations / solve |
| --- | --- | --- | --- |
| `cpu` | MPI MFEM + hypre | CPU | CPU |
| `cuda` | CUDA MFEM + CUDA hypre >= 2.31 | CPU | NVIDIA GPU |
| `hip` | HIP MFEM + HIP hypre >= 2.31 | CPU | AMD GPU |

This is **not GPU element assembly** and does not add partial assembly. Arbitrary
coefficient callbacks are evaluated on the CPU, so callers need not implement a
device-side `Eval`. MFEM/hypre manage matrix/vector transfers. Some setup work
and MPI communication still execute on the host.

Initialize MPI and hypre, then configure one MFEM `Device` before constructing
meshes and solvers, as in `examples/single_shift.cpp`. Keep
`mfem::Hypre::configure_runtime_policy_from_mfem = true`. The solver rejects a
GPU request with CPU-only hypre instead of silently claiming GPU execution.
Use matching CUDA/HIP builds and a compatible MPI installation; configure GPU
visibility/rank binding through your launcher. Device selection is application
global, not a per-solve switch.

## Reuse and sampling contract

- `Assemble()` builds invariant stiffness and consistent mass matrices with
  MFEM's default integrator quadrature. Structural zeros are retained, and an
  explicit union graph aligns the component entries, including differing MPI
  remote-column maps. It caches constrained values, diagonals, and absolute row
  sums. In P1 mode, two Galerkin products cache the coarse stiffness and mass.
  Legacy does not imply exact quadrature, and no mass lumping is performed.
- `SetShift()` updates the fine and optional coarse matrix values in their
  existing storage, directly from immutable components rather than shift
  increments. It refreshes diagonal scaling or AMG, and in P1 mode the safe
  Chebyshev bound/polynomial and coarse AMG setup. No new sparse products or
  essential elimination are needed. Calling it again with the same shift
  preserves all setup; there is no unbounded cache of preconditioners.
- `Solve()` takes rank-local **true-DOF load entries**, leaves the input unchanged,
  and writes true-DOF field coefficients into a separate, nonaliasing vector.
  Every solve starts from zero. A zero load returns zero without iterating.
- Call `ParLinearForm::ParallelAssemble(true_load)` for an FE load, and
  `ParGridFunction::SetFromTrueDofs(true_solution)` to recover the field. Do not
  use field restriction in place of transpose load assembly, or multiply an
  already assembled stochastic load by `M` again.
- Call `Assemble()` again after changing the coefficient, its time, geometry,
  or FE space, then call `SetShift()`. Space/mesh sequence changes are detected;
  arbitrary in-place coefficient changes cannot be detected automatically.
  Active essential lists must be resupplied after mesh/space DOF changes.
- Assembly, shift selection, and solves are collective over the space's MPI
  communicator. Parameters and call order must agree on every rank. Instances
  are not thread-safe. Matrix accessor references are invalidated by reassembly
  or a successful essential-list setter. A shift change preserves the system
  matrix reference but changes the values it observes.

`ShiftedSolveInfo::converged` is based on an explicitly recomputed global
Euclidean residual, not just the recursively updated PCG residual:
`norm(A_sigma solution - load) <= max(atol, rtol * norm(load))`. It is **not** a
solution-error or covariance-error certificate. Setup and solve timings report
maximum wall time across ranks; solve timing includes residual verification.
For detailed GPU kernel timing, use a device profiler.

The future sampler should reuse the same stochastic load for every rational
term and handle weights, amplitude, and accumulation outside this class.
Tolerance-stopped PCG is not a fixed linear map of its load, even with a fixed
iteration cap. Exact Gaussian/fixed-map arguments therefore require a direct
or fixed-polynomial reference solver, or a separate solver-error analysis.
All options use outer PCG; a fixed V-cycle preconditioner does not make a
tolerance-stopped outer solve a fixed linear sampling map. There is no direct
backend yet. Strong anisotropy can require a stronger hierarchy or smoother;
convergent smoothing does not promise mesh-, order-, or anisotropy-independent
iteration counts.

## Build and validate

Use an existing double-precision, MPI-enabled MFEM CMake build or installation:

Use matching MFEM headers and libraries built from this checkout. The P1 option
uses its assembled `PRefinementTransferOperator` and
`IterativeSolverController` APIs; older installations lacking these interfaces
are not supported by this component.

```sh
cmake -S mfem/miniapps/rational/shifted_solver -B build/shifted-solver \
  -DMFEM_DIR="$PWD/build/local" \
  -DCMAKE_CXX_COMPILER="$PETSC_DIR/bin/mpicxx" \
  -DMPIEXEC_EXECUTABLE="$PETSC_DIR/bin/mpiexec" \
  '-DMPIEXEC_PREFLAGS=-launcher;fork;-rmk;user'
cmake --build build/shifted-solver --parallel 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ctest --test-dir build/shifted-solver --output-on-failure
```

Source the environment matching MFEM first (here `set_up_local.sh`). The launcher
flags above are specific to the local MPICH build, not a general GPU launcher.

Run `ctest --test-dir build/shifted-solver -R '^sec73_patch_q(1|2|4|6)_np2$' -V`
for the Section 7.3 patch checks. Two hexes share a face, one per rank, with
Neumann boundaries. At each degree the test compares every true-DOF column
of the partial-assembly operator with independently overintegrated `K + 4M`.
It also injects one unit normal coordinate on one rank at a time through the
staged quadrature and dense element-Cholesky load paths. For each path it
checks the full `HHᵀ` against the overintegrated mass on each element and
after true-DOF assembly, including the shared face. The matrix checks use a
relative Frobenius tolerance of `1e-12`. On a separate `2³` mesh with a displaced
interior vertex, the test also compares an actual dense draw with independently
integrated and factored physical element masses, including shared-DOF assembly.

For each sampler separately, the test then generates draws `A, B, A` at a
fixed seed and partition. It checks each generated normal against its assigned
Philox counter `(local pair, rank, draw low, draw high)` and Box–Muller component
(cosine or sine). The draw IDs differ only in their high word. The assembled
load must change for `B`, and both the normal buffer and the assembled true
load must replay bit for bit for `A`. These RNG checks are separate from field recovery.

The `p=2` test checks the direct `2 → 1` transfer. The `p=4` and `p=6` tests
check `4 → 2 → 1` and `6 → 3 → 1`, as well as `4 → 1` and `6 → 1`. On the same mesh, MFEM's
`TrueTransferOperator` prolongs coarse true DOFs and its transpose restricts
fine residuals. For every coarse true-DOF column the test compares `Pᵀ A_f P`,
using fine partial assembly, with independently overintegrated coarse `K + 4M`.
It requires a relative Frobenius error of at most `1e-12` and checks that
prolonging the Neumann constant changes no fine value by more than `1e-12`.

On `Q2`, `Q3`, `Q4` and `Q6`, the smoother setup takes the diagonal from PA,
adds a roundoff allowance to the absolute element row sums, scatter-adds
them to their true-DOF owners, and computes `U = max_i s_i/D_ii` on the level
communicator. The test checks the diagonal and the row inequalities against
every column of the actual PA operator, including off-rank columns.

The test covers the two Jacobi smoothers, the three degree-two Chebyshev
smoothers and both fourth-kind variants at polynomial degree four. For each
it forms every column of the one-pass error map `E = I − S A` and checks positive
definiteness of `(1 − 1e-12) A − Eᵀ A E`: the squared energy decreases for
every nonzero patch error, not just selected modes. Dense matrices and the
positivity factorization are test diagnostics only; they are not field solvers.
With the residual formed from an existing error, each Jacobi pass uses one PA
application and a polynomial pass uses one per polynomial degree. These are
work counts, not timings.

`hybrid::Sec73PMultigrid` in `include/sec73_pmultigrid.hpp` is the Section 7.3
preconditioner, separate from the legacy assembled `P1AMGVcycle`. Pass it the
already assembled Neumann `K + 4M` fine PA form, its true-DOF operator,
identical `Sec73CycleOptions` on all ranks and a `Sec73Q1Components` built on
the same mesh. The fine form, operator, space and components must outlive the
cycle and remain unchanged. The components hold the `Q1` space, assembled
stiffness and either a consistent mass matrix (default) or the true-DOF
row sums `m = M1*1` (`Sec73Q1Components(mesh, true)`). The cycle forms
`K1 + 4 M1` or `K1 + 4 diag(m)` without element integration, then constructs
one zero-start BoomerAMG V-cycle, with HMIS coarsening and no aggressive
levels. It checks the effective relaxation and sweep counts **after setup**
and rejects a single-level hierarchy or a direct/sequential coarse fallback.

For an explicit hierarchy, set `options.levels = {8, 5, 3, 1}` (or pass
`--levels 8-5-3-1` to `sec73_pilot` or `sec73_pilot_mpi`). Orders run from
the fine degree down to 1 and must decrease strictly. Each intermediate level
rediscretizes the same PA operator, with true-DOF interpolation and its
transpose between adjacent orders. The explicit list overrides `--middle` /
`--no-middle`; omitting it preserves the original hierarchy. The `hierarchy`
column records the resolved list.

To stop p-coarsening at Q2 or Q3, explicitly select the assembled AMG input:
`--levels 8-5-2 --amg-order 2` or `--levels 8-5-3 --amg-order 3`.
Use `--lumped-coarse-mass` for `Kc + 4 diag(Mc*1)` on that order's original
mesh, not a low-order refined mesh. Only Q8 and Q5 then use PA and polynomial
smoothing; there is no Q1 FE level. The AMG settings and the fine residual
are unchanged. Non-Q1 production rows label the mass and the separately
timed component preparation `coarse_mass` and `coarse_preassembly_s`, and
record the assembled space size as `amg_true_dofs`. Q1 remains the default.

The patch test compares the complete `Q1` action with an independent iteration
using hypre's interpolation, transpose restriction, Galerkin products and
explicit all-point ℓ1-Jacobi updates. The eight-unknown terminal grid makes
four sweeps distinguishable from one. With one or two down/up AMG sweeps,
the test checks full p-cycle columns for symmetry, positive definiteness and
zero-start superposition. The Q8 patch also checks all four explicit hierarchies
from the sensitivity study with row-lumped Q1 mass, and rejects order lists
that differ across ranks. At `Q4` and `Q6` it checks all seven smoother/degree
combinations with and without an intermediate level, using one or two passes
on each of descent and ascent. A counter on the fine PA operator verifies the
work per complete V-cycle: twice the pass count for Jacobi, multiplied by the
polynomial degree for Chebyshev. The `Q1`-only cycle uses no fine PA products.

`hybrid::Sec73PCG` in `include/sec73_pcg.hpp` takes the space communicator,
fine PA true-DOF operator and fixed p-cycle. All three must outlive the solver.
Call `Solve(rhs, solution)` collectively with an already assembled true load
and nonoverlapping output. It starts every field from zero, reuses its work
vectors, and returns status, completed iterations, restarts and the explicit
relative residual (`NaN` for invalid input data). Only `Converged` is usable.
A small recursive residual triggers a fresh fine PA product and global norm;
if the check fails, PCG restarts at the current field. Restarts share the
200-iteration cap. A nonpositive curvature or preconditioned product is a
failure, not a stopping criterion.

For each patch cycle the test recovers the same discrete field at its degree,
with a positive, nonconstant trace on the shared face. It constructs the RHS
from independently overintegrated stiffness and consistent mass, then checks
both the PA relative residual (`≤ 1e-8`) and the relative consistent-mass field
error (`≤ 1e-6`). This is a correctness gate, not a smoother timing. Run
`ctest --test-dir build/shifted-solver -R '^sec73_' -V` to include the separate
PCG controls: zero RHS, breakdowns and injected false stops that exercise
the restart and iteration cap independently of the patch operators.

**Replay identical loads for tuning.** `sec73_replay` uses two CPU ranks on a
lexicographic `16³` hex mesh split at `x=1/2`. Generate a block once, verify
it in a fresh process, then start one fresh replay process per candidate:

```sh
mpi=("$PETSC_DIR/bin/mpiexec" -launcher fork -rmk user -n 2)
driver=(build/shifted-solver/sec73_replay --directory build/sec73-inputs --order 4 --block 0)
"${mpi[@]}" "${driver[@]}" --mode generate
"${mpi[@]}" "${driver[@]}" --mode verify
"${mpi[@]}" "${driver[@]}" --mode replay --smoother fourth --amg-sweeps 1
```

`generate` refuses to overwrite a block. Its two native FP64 shards contain
four true-DOF loads from the staged Q root, not fields or local element loads.
Each shard records the mesh, polynomial order, rank ownership and layout,
seed, draw IDs and a checksum per payload. `verify` checks against fresh,
bitwise-identical draws; `replay` checks the shards but never regenerates or
reassembles a load. Block 0 is the screen; blocks 1–3 use independent draw
IDs for confirmation. The tuning seed is reserved for these runs.

Replay CSVs contain one row per field. `score_s` is the maximum whole-window
rank time for setup and four solves divided by four (not valid if any field
fails). The same `setup_s`, `total_s` and score repeat on all four rows; do
not sum them. `solve_s` and `setup_s` come from the whole-window critical rank.
`sum_peak_rss_kib` sums the two Linux process high-water marks conservatively.
`pa_per_high_level_per_cycle` counts PA applications on **each** noncoarse
level, excluding outer PCG. The commands above exercise the driver; use the
study's allocation- and affinity-checked `screen.py` for actual timings.

The regression executable covers supplied constant and spatially varying scalar
and matrix coefficients, all three preconditioners, 2D/3D,
triangles/quads/tetrahedra/hexes, H1 orders 1/2/3, independent combined-form
assembly, zero and positive shifts, repeated/zero RHS, Neumann constant modes,
reassembly, stale spaces, and explicit nonconvergence. Scalar tests compare
against independent isotropic-tensor assembly, including after scalar value
and coefficient-time changes. A one-step PCG check verifies diagonal scaling
against the current shifted matrix, including after a large shift change.
Essential-DOF tests cover copied/unsorted/duplicate lists, one-rank-only interior
constraints, all/none constrained, input-load preservation, exact zero boundary
values, stale lists, collective validation, and constrained P1 algebra.
Shift-cache tests verify fixed fine/coarse matrix storage, differing component
graphs and remote-column maps, nonmonotone shifts, transpose freshness, coarse
Galerkin equivalence with arbitrary/all constraints, and cached-bound smoothing.
They also cover empty MPI partitions and run with MFEM's CPU-executed `debug`
memory backend to check memory synchronization; this does not replace GPU testing.
Additional high-order P1 tests verify Galerkin consistency, constant-preserving
transfer, fixed linearity, symmetry, positive quadratic forms, and energy
contraction for every supported Chebyshev degree and several shifts. CPU tests
run with one and two ranks. The example tests also cover order four in 2D/3D.

`single_shift` uses a caller-defined **spatially varying** matrix coefficient and
a discrete manufactured solution. It prints CSV diagnostics for two right-hand
sides sharing one shifted setup; it does not generate a GRF yet.

```sh
build/shifted-solver/single_shift --device cpu --shift 0.5
build/shifted-solver/single_shift --device cpu --dimension 3 --cells 4
build/shifted-solver/single_shift --device cpu --order 4 \
  --preconditioner p1-amg --smoother-degree 3
build/shifted-solver/single_shift --device cpu --order 4 \
  --preconditioner diagonal --shift 1e4
build/shifted-solver/single_shift --device cpu --order 4 \
  --preconditioner p1-amg --dirichlet
```

The example's `--dirichlet` flag obtains all boundary true DOFs from MFEM and
passes the list to the solver; `--neumann` is the default. The manufactured
solution is zeroed at the selected DOFs before constructing its load.
If every DOF is constrained, the reference solution and reported error are zero;
the example uses the absolute error norm when the reference norm vanishes.
The CSV includes `preconditioner`, `coarse_true_dofs`,
`smoother_scaled_upper_bound`, and `dirichlet`; the two P1 diagnostics are zero
for direct AMG and diagonal scaling. Timings include the selected setup and
reuse the same preconditioner for the second RHS.

For a GPU build, point `MFEM_DIR` at the matching CUDA/HIP MFEM instead and use
the matching compiler/MPI environment. Run `single_shift --device cuda` (or
`hip`). Opt into the same regression suite on a GPU by configuring
`-DSHIFTED_SOLVER_GPU_DEVICE=cuda` or `hip`; GPU tests are not registered by
default. A CPU-only build cannot be converted into a GPU build by a CLI flag.

## Native C++ interface

For Section 7.3, include `sec73_pmultigrid.hpp` and `sec73_pcg.hpp` and link
`hybrid::shifted_solver`. Here `form` is the partially assembled Neumann
`K + 4M` form on the study's hex mesh, `fine` is its true-DOF `mfem::Operator &`,
and `space` is its parallel finite element space. The confirmed `Q4` setup is:

```cpp
hybrid::Sec73CycleOptions options;
options.smoother = hybrid::Sec73Smoother::OptimizedFourth;
options.polynomial_degree = 2;
options.intermediate_level = true;
options.smoothing_passes = 1;
options.amg_sweeps = 2;

hybrid::Sec73Q1Components components(*space.GetParMesh());
hybrid::Sec73PMultigrid cycle(form, fine, options, components);
hybrid::Sec73PCG solver(space.GetComm(), fine, cycle);
mfem::Vector rhs(space.GetTrueVSize()), field(rhs.Size());
for (const auto draw_id : draw_ids)
{
   root.Draw(draw_id, rhs);
   const auto result = solver.Solve(rhs, field);
   MFEM_VERIFY(result.status == hybrid::Sec73PCGStatus::Converged,
               "Field failed the solver check.");
}
```

Here `root` is a `sec73::LoadRoot &` from `examples/sec73_pilot_roots.hpp`
(`QuadratureRoot` or `DenseRoot`); callers with an assembled true-DOF load can
call `Solve` directly. The `Q4 → Q2 → Q1` cycle uses one pre- and one post-pass
and BoomerAMG on `Q1` (no direct solve or LOR). For the confirmed `Q6 → Q3 → Q1`
cycle, change only the smoother's `polynomial_degree` to `4` on the `Q6` space.
On the `Q2` space the cycle goes directly to `Q1`; the production profile
prescribes the `Q4` smoother settings rather than tuning `Q2` separately.
Reuse the cycle and PCG solver across loads. Construct both anew to change settings.

### Configure a pilot run without recompiling

```sh
mpiexec -n 2 build/shifted-solver/sec73_pilot --mode pilot --root Q --order 4 \
  --smoother opt-fourth --poly 2 --middle --passes 1 --amg-sweeps 2
```

The C++ executable runs one configuration without Python or JSON. Use `--root D`
in place of `--root Q` to change only the sampler. Use `--mode gate` with
`--directory PATH_TO_LOADS` to check a saved input instead of timing fresh draws.
The separate study launcher handles cross-process comparisons and archiving.

`--root Q-fused` selects CPU element-fused quadrature instead of the default
staged `Q`. It uses the same random draws, physical quadrature weights and
true-DOF assembly; only the three local tensor contractions change. The fused
kernel uses element-local scratch instead of two mesh-sized work vectors. The
CSV labels this arm `Q-fused` / `fused-quadrature`. Its gate checks the assembled
load against the saved staged load to roundoff (not bitwise). To time the
sampler without the solver, use `white_noise_bench -d cpu -g hex -m fused`
(`-m fast` for the staged control). Fusion supports Q1–Q10 with `p+1`
quadrature points per axis; it does not require congruent elements.

Independently of the sampler, `--fused-pa` selects MFEM's `DiffusionMassIntegrator`
for the fine and intermediate PA operators. `--separate-pa` (default) uses one
`DiffusionIntegrator` and one `MassIntegrator`. Both use the same quadrature
and coefficients. The CSV column `pa_impl` records `fused` or `separate`.
`--lumped-q1-mass` assembles the Q1 basis integrals as one vector, sums
shared DOFs, and shifts only the diagonal of a stiffness copy before AMG.
It preserves the action of mass on constants, unlike simply extracting
`diag(M1)`. The fine operator, explicit residual and sampler covariance
still use consistent mass at every order. `--consistent-q1-mass` retains
the original coarse matrix. `q1_mass` records the choice.

### Four-field production timing

Use `--mode production --block ID` with the same solver flags on the ordinary
`sec73_pilot`. For example, this runs **one cell**, not a full study block:

```sh
mpiexec -n 2 build/shifted-solver/sec73_pilot --mode production --block 0 --root Q-fused --order 4 --fused-pa --lumped-q1-mass \
  --smoother opt-fourth --poly 2 --middle --passes 1 --amg-sweeps 2
```

Without a `--cells` override the production driver uses `48/p` cells per axis:
`48³`, `24³`, `12³`, `8³`, `6³` hexes at `p=1,2,4,6,8` give `49³` fine true DOFs each.
The manuscript's Q8 pair uses `--levels 8-5-3-1`, selected for steady solve time with the `p=6` smoother and AMG settings. The raw CSV
records MFEM's `global_true_dofs` and the separate rank-local `q1_preassembly_s`
(Q1 space, stiffness and selected mass). This preparation precedes all three
field windows; the shift and AMG construction are inside `cold_pc_setup_ms`.

`--root D` uses the same per-element CPU mass assembly, factorization and
triangular apply as `white_noise_bench --method cholesky`. Each owned element
keeps its own physical factor across fields, even on a congruent mesh. The
`sampler_impl` column identifies this baseline as `element-cholesky`.
`--root D-reference` is only for reproducing historical diagnostics on the
congruent mesh; it is not accepted in production.

One sampler, PA operator and solver serve four fields: cold (slot 0), warm-up
(1), and steady (2–3). Ranks align before setup and again before slot 2; that
second barrier is inside the four-field total but outside the steady window.
There are no timing reductions or output between fields. Each whole window
selects its own slowest rank (lowest rank on a tie):

| Summary column | What it measures |
|---|---|
| `f_ms` | From setup through the first accepted field. `cold_setup_ms` is included; `cold_pc_setup_ms` is part of setup. |
| `w_ms_per_field` | Direct elapsed time for slots 2–3 divided by two. `l_ms_per_field`, `v_ms_per_field` and `o_ms_per_field` are load, solve and remaining time from that same rank. |
| `a4_ms_per_field` | From setup through field four divided by four, including warm-up and steady-start alignment. |

The CSV contains eight raw rank/field rows, not eight samples. `elapsed_s`
in slots 0 and 3 gives each rank's raw cold and four-field windows;
`rank_steady_s` gives its whole two-field steady window. Cell summary columns
are populated **once**, on rank 0/slot 0, regardless of which ranks won the
windows. A failed field (including warm-up), invalid timing or memory-cap
violation leaves the raw records, sets `cell_valid=0`, suppresses the summary,
and returns a nonzero exit code.

Production uses seed `202612220074`, rank-local RNG streams and draw ID
`(3 << 56) | (order << 48) | (dense << 40) | (cells << 32) | (block << 2) | slot`
(unsigned 64-bit arithmetic). Tuning uses tag 1; pilot and MPI replay use tag 2.
Supply the **same block ID** (0–11) to all eight cells in an allocation. Q and D
still have distinct draws; changing the number of cells also changes the draw ID.
Repeating a tuple reproduces its draw and is **not** an independent block.
The driver does not choose a block count, enforce the archived solver lock,
or certify independent allocations. Use the equal-DOF profile, fixed placement
and preregistered launch order for official measurements.

### MPI diagnostic replay

Use the separately linked `sec73_pilot_mpi` to trace MPI without interposing on
the ordinary `sec73_pilot` or the solver library. The diagnostic uses static
double-precision MFEM on Linux, the GNU C++ ABI and a linker supporting `--wrap`.

```sh
cmake -S shifted_solver -B build/shifted-solver -DSEC73_MPI_DIAGNOSTICS=ON
cmake --build build/shifted-solver --target sec73_pilot_mpi sec73_pilot
mpiexec -n 2 build/shifted-solver/sec73_pilot_mpi --mode mpi-replay --root Q --order 4 \
  --smoother opt-fourth --poly 2 --middle --passes 1 --amg-sweeps 2
```

The first three draws reuse pilot IDs; slot 3 adds a fourth **pilot-domain**
draw, not a production sample. One setup serves all four. The CSV reports one
setup row and four exclusive owners per field on each rank: load assembly,
outer fine operator (including the explicit residual check), preconditioner
(including its internal fine-level operations), and the remaining PCG reductions.
`mpi_ms` measures time inside the intercepted communication calls; `wait_ms`
is the subset in blocking calls and completion/poll calls. Neither is pure
network latency. Request launch time is counted, not elapsed time between
posting and completion. MPI bookkeeping and the two alignment barriers are
not phase traffic. Reductions for reporting occur after the four fields.

Use `cold_rank`, `steady_rank`, or `four_rank` to select **one rank for the whole
window**. `steady_s` spans slots 2 and 3 together; `four_s` includes setup and
the steady-start alignment. These instrumented times are not production data.
Positive controls check the dense factor count (one per owned element, or one
per rank in archived reference mode), Q's cold geometry-weight request,
parallel form assembly and actual BoomerAMG setup. The replay exits nonzero if
any of these recur on a warm or steady field, if the multigrid workspace is not
ready for reuse, or if a residual fails. This checks specific setup paths, not
every allocation performed by MFEM or MPI.
