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
