# Shifted-solver API

Include `legacy_shifted_solver.hpp` and link CMake target
`hybrid::shifted_solver`. The component requires double-precision, MPI-enabled
MFEM. A single MPI rank is supported; a separate serial MFEM implementation is
not provided.

## Constructor and operator

```cpp
hybrid::LegacyShiftedSolver solver(
   space, diffusion, reaction, options);
```

Two constructor overloads accept either a matrix or a scalar diffusion
coefficient. All other arguments and lifecycle methods are identical.

| Argument | Meaning |
| --- | --- |
| `mfem::ParFiniteElementSpace &space` | Borrowed scalar H1 volume space in dimensions 1–3. |
| `mfem::MatrixCoefficient &diffusion` | Borrowed, complete SPD tensor `D(x)`; may vary in space or time. |
| `mfem::Coefficient &diffusion` | Alternative overload: borrowed positive scalar `a(x)`, equivalent to `D(x) = a(x) I`; may vary in space or time. |
| `mfem::real_t reaction` | Constant positive reaction coefficient. |
| `const ShiftedSolverOptions &options` | Configuration copied into the solver; optional. |

The system is `A_sigma = K_D + (reaction + sigma) M`, with homogeneous natural
Neumann boundary conditions by default and optional zero essential constraints.
`M` is the consistent mass matrix, not the identity
or a lumped mass matrix. Supply one diffusion coefficient through the desired
overload; `reaction` is separate and remains a constant scalar. The supplied
coefficient is evaluated through MFEM's matching native scalar or matrix legacy
diffusion integrator and is not constructed, replaced, or rescaled by the solver.
The matrix must be finite, symmetric, and positive definite; the scalar must be
finite and strictly positive. Validation occurs at assembly quadrature points.
A coefficient derived from GRF length scales or orientations must be constructed
by the caller. For Duswald2024's parameterization, any factor `1/(2 nu)` is
already part of the supplied `D(x)`.

The space, its mesh/FE collection, and the coefficient must outlive the solver.
The class owns its matrices, preconditioners, and work vectors, is noncopyable,
and is not thread-safe. It does not own an MPI communicator or configure the
application-global MFEM device.

Both overloads support all three preconditioners and the same CPU/GPU solve paths.
Coefficient evaluation and legacy element assembly remain on the CPU in either
case; no device-side scalar or matrix coefficient callback is required.

## Options

| `ShiftedSolverOptions` member | Default | Contract |
| --- | --- | --- |
| `relative_tolerance` | `1e-12` | Finite and strictly between 0 and 1. |
| `absolute_tolerance` | `0` | Finite and nonnegative. |
| `maximum_iterations` | `2000` | Positive outer PCG iteration cap. |
| `print_level` | `0` | Backend solver verbosity. |
| `preconditioner` | `ShiftedPreconditioner::BoomerAMG` | Direct AMG, `ShiftedPreconditioner::P1AMGVcycle`, or `ShiftedPreconditioner::Diagonal`. |
| `chebyshev_degree` | `3` | Degree 1–5 for each fine pre/post smoother application; ignored for direct AMG and diagonal scaling. |

Direct AMG and diagonal scaling use hypre PCG. `Diagonal` uses
`mfem::HypreDiagScale`, applying `diag(A_sigma)^(-1)` without AMG setup or a
coarse space. It uses the full shifted true-DOF diagonal, not just the mass or
stiffness diagonal, and does not lump the mass matrix. Its scaling follows each
new shift; the same shift and repeated RHS reuse setup. The P1 option uses MFEM
CG and an explicit Euclidean-residual controller instead of MFEM CG's default
preconditioned-residual stopping norm. All options start from zero and report
success only after explicitly recomputing the global Euclidean residual. Outer
iteration caps and tolerance choices do not change the fixed amount of work
inside each P1 V-cycle.

Diagonal PCG additionally asks hypre to recompute the true residual when checking
internal convergence. It does not use the direct-AMG path's periodic residual
replacement, which can substantially degrade convergence with Jacobi scaling.

## Lifecycle

| Method | Effect |
| --- | --- |
| `SetEssentialTrueDofs(list)` | Copy/validate zero-valued essential true DOFs; invalidate assembly and setup. An all-rank empty list clears constraints. |
| `Assemble()` | Assemble invariant `K_D` and `M`, prepare a fixed union graph and constrained component values; in P1 mode also cache the transfer and coarse Galerkin pair. Invalidate any selected shift. |
| `SetShift(sigma)` | Require finite `sigma >= 0`; update matrix values in place and rebuild the selected numerical preconditioner. Reuse setup when the same shift is selected again. |
| `Solve(true_load, true_solution)` | Apply the selected zero-start iterative solve. Require a selected shift. Size/write the output without modifying the load. |
| `MassMatrix()` | Read-only access to uneliminated consistent `M`, available after `Assemble()`. |
| `SystemMatrix()` | Read-only access to the current shifted matrix after essential elimination, available after `SetShift()`. |

The setter, assembly, shift selection, and solve are collective on the space's
communicator. Configuration and call order must agree on every rank; DOF lists
and vector entries are rank-local. Inputs and outputs contain
the rank-local portions of the **true-DOF** vectors. Input and output storage
must not alias, including through different MFEM vector views.

```cpp
solver.Assemble();
solver.SetShift(shift);
load_form.ParallelAssemble(true_load);
auto info = solver.Solve(true_load, true_solution);
if (!info.converged) { throw std::runtime_error("Shifted solve failed"); }
field.SetFromTrueDofs(true_solution);
```

An assembled stochastic load is a dual vector: do not multiply it by `M`
again. The solver does not generate noise or apply rational weights or field
amplitude. Multiple rational terms belonging to one sample must receive the
same realization of the load.

Reassemble after changing the coefficient, its time, geometry, or FE space,
then select a shift again. The solver neither owns nor resets the coefficient's
time; call `diffusion.SetTime(time)` yourself for time-dependent coefficients.
Sequence checks detect space/mesh updates but cannot
detect arbitrary in-place coefficient changes. Changing only the shift reuses
the fine matrix object, CSR graph, and value storage. In P1 mode it also reuses
the coarse space, transfer, projected stiffness/mass values, and coarse matrix
storage. The smoother and AMG numerical setup are rebuilt; AMG hierarchies are
not reused across different shifts. Reassembly and successful essential-list
setters invalidate all matrix references. A `SystemMatrix()` reference survives
shift changes but observes the **new values**, not a snapshot of the old shift.
Keep only one current shift's setup per instance.

## Essential true-DOF lists

```cpp
solver.SetEssentialTrueDofs(essential_true_dofs);
solver.Assemble();
solver.SetShift(shift);
auto info = solver.Solve(true_load, true_solution);
```

Entries must be zero-based indices in `[0, space.GetTrueVSize())` on the calling
rank, not global MPI indices or local element/FE-vector indices. Lists are copied,
sorted, and deduplicated. Invalid indices on any rank cause
`std::invalid_argument` on every rank and leave the previous valid setup intact.
Every rank calls the setter, even if its list is empty. Interior constraints are
allowed; a boundary marker is not required. Only homogeneous values are supported.

A successful setter invalidates all matrices, preconditioners, and their borrowed
references, including when the list is unchanged. The original `K_D` and `M` are
reassembled unchanged. Essential elimination is cached once per assembly:
the affine stiffness component has unit essential diagonals, while the mass
component has zero essential rows and columns. Thus all shifted systems retain
unit essential diagonals without another elimination pass. The load is copied
and its essential entries zeroed without modifying the caller's vector. Returned
essential solution entries are exactly zero. A load supported only on essential
DOFs therefore returns an immediate zero solution.

Residual diagnostics and tolerances refer to the eliminated system and the
constrained load. With `Q` the projector onto free true DOFs, these are
`Q A_sigma Q + (I-Q)` and `Q true_load`. They do not measure boundary reaction
forces against the original uneliminated PDE rows.

After a mesh/space sequence change, `Assemble()` rejects an active stale list.
Resupply updated indices on every rank, including locally empty ranks. Geometry
or coefficient changes that do not change those sequences can reuse the list.
An all-rank empty list disables this stale-index requirement. Reaction remains
strictly positive even when Dirichlet conditions would remove the nullspace.

Direct AMG and diagonal scaling operate on the eliminated system. P1 uses a
constraint-preserving transfer and an identity extension of the constrained
Galerkin coarse matrix; see [P1_AMG.md](P1_AMG.md).

## Diagnostics and failures

`ShiftedSolveInfo` contains:

- `converged`: whether the independently recomputed residual satisfies
  `norm(system solution - load) <= max(atol, rtol * norm(load))`, using the
  eliminated system and constrained load when essential DOFs are supplied.
- `iterations`: outer iteration count, not smoothing or AMG iteration counts.
- `absolute_residual`, `relative_residual`: global Euclidean residual norms,
  the latter divided by the load norm.
- `solve_seconds`: maximum elapsed time over ranks, including residual checking.

A zero load produces a zero solution, zero iterations, and zero residuals.
A nonzero load already within the absolute tolerance also returns the zero
solution, with relative residual one. PCG solves a power-of-two scaled system
to avoid overflow or underflow from squaring the load; the returned solution,
absolute tolerance, and recomputed residual are in the original system's units.
An exhausted iteration budget returns `converged = false`; callers must check
it. Neither a small residual nor convergence certifies solution, rational,
or covariance error.

`AssemblyCount()` and `SetupCount()` are cumulative. `AssemblySeconds()` and
`SetupSeconds()` describe the latest corresponding operation, taking the
maximum across ranks. `UsesGPU()` reports hypre's runtime execution policy.
`CoarseTrueSize()` gives the global order-one true-DOF count in P1 mode, or zero
for direct AMG or diagonal scaling. `SmootherEigenvalueUpperBound()` gives the
current scaled row-sum upper bound in P1 mode, or zero for the other options;
it requires a selected shift. These are setup diagnostics, not eigenvalue
estimates of the unscaled
PDE operator.

Invalid parameters generally throw `std::invalid_argument`; missing/stale
setup throws `std::logic_error`. Invalid scalar or tensor values at quadrature points,
nonfinite arithmetic, and low-level MFEM/hypre failures use MFEM's error path
and can abort MPI. This is not a recoverable exception-only API. Nonconvergence
is handled separately and does not leave hypre's expected convergence-error
flag set.

See [README.md](README.md) for backend prerequisites and build commands and
[P1_AMG.md](P1_AMG.md) for the high-order preconditioner. GPU execution requires
an appropriate MFEM/hypre build and has not been validated on the CPU-only
development host.
