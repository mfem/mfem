# P1-AMG V-cycle for high-order shifted systems

## Selection and scope

```cpp
hybrid::ShiftedSolverOptions options;
options.preconditioner = hybrid::ShiftedPreconditioner::P1AMGVcycle;
options.chebyshev_degree = 3;
hybrid::LegacyShiftedSolver solver(space, diffusion, reaction, options);
solver.Assemble();
solver.SetShift(shift);
```

Or run:

```sh
build/shifted-solver/single_shift --device cpu --order 4 \
  --preconditioner p1-amg --smoother-degree 3
```

This is a **two-level p-multigrid V-cycle**: the high-order space is connected
directly to an order-one space, whose inverse is approximated by AMG. It does
not create intermediate p-levels or geometric h-levels. The first implementation
supports conforming, uniform-order scalar H1 volume spaces on the same parallel
mesh. On simplices the coarse space is P1; on tensor-product cells it is Q1.
The original geometry is retained, including its mapping. This is not MFEM's
low-order-refined (LOR) discretization. Selecting it for order one is allowed,
although there is then no coarse dimension reduction.

The input remains the complete caller-supplied `mfem::MatrixCoefficient` or
scalar `mfem::Coefficient` (interpreted as `D(x) = a(x) I`). Both use the same
V-cycle. There is no separate constant-coefficient approximation on the coarse
level.

## Hierarchy and cycle

Without essential constraints, let `A = K_D + (reaction + shift) M` be the
assembled high-order true-DOF matrix.
An assembled `mfem::PRefinementTransferOperator` provides interpolation `P`
from order-one true DOFs to high-order true DOFs. Residuals restrict with `P^T`,
not with field injection. The coarse matrix is

```text
A_c = P^T A P.
```

The shifted solver projects the two components **once per assembly**:

```text
K_c = P^T K_D P,   M_c = P^T M P,
A_c = K_c + (reaction + shift) M_c.
```

The Galerkin product inherits the fine discretization, coefficient, and
quadrature. Directly assembling stiffness and mass on P1/Q1 can be cheaper
at startup and gives the same matrices for nested spaces when both levels
integrate the same bilinear forms consistently (for example, with exact
quadrature). Variable coefficients and curved geometry do not themselves break
that equivalence, but default order-dependent quadrature can. Arbitrary fine
constraints also require the same constrained coarse space. This implementation
keeps the Galerkin contract rather than introducing a different discretization.
Both approaches permit cheap affine updates after the initial pair is built;
direct coarse assembly is not a further per-shift saving here.

For each preconditioner application to load `b`, start from zero:

1. Pre-smooth: `x = S b`.
2. Form and restrict the residual: `r_c = P^T (b - A x)`.
3. Apply **one fixed BoomerAMG V-cycle**: `e_c = B_c r_c`.
4. Correct: `x += P e_c`.
5. Post-smooth: `x += S^T (b - A x)`.

Here `S` is the same fixed-degree diagonally scaled Chebyshev inverse
polynomial for pre- and post-smoothing. There are no inner tolerance-stopped
CG solves. Coarse AMG uses one cycle, zero tolerance, zero initial iterate,
one l1-Jacobi relaxation sweep on the noncoarsest AMG levels (hypre type 18),
and Gaussian elimination on the coarsest AMG level (type 9). The fixed symmetric
relaxation choice is the same for CPU and GPU builds.

The resulting action is fixed and linear for a fixed setup. In exact arithmetic,
with symmetric positive coarse AMG action, its inverse-preconditioner matrix is

```text
B = 2 S - S A S + (I - S A) P B_c P^T (I - A S).
```

This expression is symmetric. The convergent fine smoother makes
`2 S - S A S` positive definite, and the coarse term is positive semidefinite,
so this is an SPD preconditioner appropriate for PCG. The configured AMG path
is intended for SPD coarse matrices; tests also check symmetry, positive
quadratic forms, and linearity numerically rather than assuming these from
observed outer convergence alone.

## Essential fine true DOFs

The shifted solver passes its copied essential list to
`P1AMGVcycle(space, degree, essential_true_dofs)`. Fine true-DOF indices are never
interpreted as coarse indices. Let `P_0` denote the original assembled transfer.
The implementation marks a coarse DOF whenever its basis function has any
nonzero transfer entry at an essential fine DOF. This is computed using
`abs(P_0)^T` on the fine essential indicator, including MPI remote columns;
opposite signs cannot cancel a constraint. No small-entry tolerance is used.

Let `Q_f` and `Q_c` project onto the remaining fine and coarse DOFs. The transfer
returned by `Prolongation()` is

```text
P = Q_f P_0 Q_c.
```

All retained columns already vanish on the constrained fine rows. They are a
subset of the original independent columns, so the active coarse space retains
full column rank. The fine shifted matrix has symmetric essential elimination
with unit diagonals. The coarse operator is formed as

```text
A_c = Q_c (P_0^T A P_0) Q_c + (I - Q_c)
    = P^T A P + (I - Q_c).
```

The identity extension avoids singular zero coarse rows, even when every coarse
DOF is disabled. Restriction and prolongation use the constrained `P`; coarse
essential loads and fine essential corrections are zero. For a load with zero
essential entries, smoothing also preserves those zeros. The symmetry,
positivity, and smoothing argument apply to the eliminated fine SPD system.

This construction accepts arbitrary fine lists without a boundary marker or a
second coarse list. It is deliberately conservative: interior constraints or
tiny nonzero interpolation entries can disable more coarse functions than an
optimal constraint-adapted basis would. In the extreme the coarse correction
vanishes and only fine pre/post smoothing remains; convergence rates may suffer.
It does not alter the fine constrained PDE or approximate its prescribed values.

`EssentialCoarseTrueDofs()` exposes the local disabled coarse indices for audits.
`CoarseTrueSize()` includes those identity-extended DOFs, not just active ones.
An empty fine list on all ranks retains the original unconstrained hierarchy.

The cached pair uses unit identity entries only in the stiffness component;
coarse mass entries on disabled rows/columns are zero. The coarse identity is
therefore never multiplied by `reaction + shift`.

## Why the fine smoother converges

Define `D_a = diag(A)` and the symmetric scaled matrix
`H = D_a^(-1/2) A D_a^(-1/2)`. The positive reaction and SPD diffusion give an
SPD assembled operator when the quadrature is stable. For the shifted family,
let `K_hat` and `M_hat` be the constrained components (unit essential diagonals
only in `K_hat`), and `c = reaction + shift`. Assembly caches
`s_K[i] = sum_j abs(K_hat[i,j])`, `s_M[i] = sum_j abs(M_hat[i,j])`, and their
diagonals. Each new shift evaluates

```text
U >= max_i (s_K[i] + c s_M[i]) / (K_hat[i,i] + c M_hat[i,i])
  >= max_i (sum_j abs(A[i,j])) / A[i,i].
```

The sum includes **both local and remote-column blocks** on every MPI rank,
followed by a global maximum. By similarity of `H` and `D_a^(-1) A` and the
induced infinity-norm bound, `lambda_max(H) <= U`. The implementation accumulates
component row sums once in extended precision and inflates them and the result
for floating-point roundoff. This is a conservative floating-point bound, not interval arithmetic.
It does not use an unconverged power iteration or a Ritz value as an upper
bound. Shift-dependent evaluation costs O(local true DOFs), not O(local nonzeros),
and uses backend-native vector operations and a global maximum. For `c > 1`,
the numerator and denominator are both scaled by `1/c` to avoid unnecessary
overflow. The triangle-inequality bound can be looser than scanning the combined
matrix when component entries cancel, so it may change iteration counts.
Standalone `SetOperator(A)` retains the direct row-scan bound.

MFEM's `OperatorChebyshevSmoother`, given `U`, constructs its degree-`m` inverse
polynomial using the interval

```text
alpha = 0.3 U, beta = 1.2 U, theta = (alpha + beta)/2,
delta = (beta - alpha)/2,
q_m(lambda) = T_m((theta - lambda)/delta) / T_m(theta/delta).
```

`q_m` is the corresponding error polynomial. For
`alpha <= lambda <= beta`, the numerator has absolute value at most one,
while the denominator is greater than one. For `0 < lambda < alpha`,
monotonicity of `T_m` above one gives `0 < q_m(lambda) < 1`. Consequently
`abs(q_m(lambda)) < 1` for **every** positive eigenvalue up to `U`, not merely
for those within the smoothing band. The complete polynomial smoothing step
therefore contracts the `A`-energy norm in exact arithmetic. The value
`alpha` is a smoothing-band endpoint, **not a claimed lower spectral bound**.

The implementation supports MFEM's degrees 1–5, defaulting to 3. A degree-one
step is safely damped Jacobi; higher degrees accelerate suppression of the
upper part of the scaled spectrum. Pre- and post-smoothing always use the same
degree. Intermediate terms of a polynomial need not themselves contract; the
guarantee concerns the complete smoothing step.

## Reuse, backend, and cost

`Assemble()` creates the coarse space, assembled transfer, and two coarse
Galerkin projections once. Fine and coarse components are aligned to fixed
union graphs with essential elimination cached. Each new shift updates only
the matrix values, bound, Chebyshev polynomial, and numerical AMG setup; it
does not rebuild sparse graphs, repeat elimination, or perform another RAP.
The updates use immutable component arrays, so nonmonotone shifts do not
accumulate incremental-update error. Cached hypre transposes are invalidated
when values change. Repeated RHS and identical shifts reuse all setup.
Reassembly replaces all caches after a mesh/space/coefficient change. The two
initial projections and extra component storage trade startup/memory cost for
cheaper repeated shifts; AMG hierarchy reuse is not implemented.

For standalone use, `SetOperator(A)` still accepts a matching constrained SPD
matrix and builds its coarse Galerkin operator. The optimized expert interface
is `SetOperatorPair(K, M)` followed by
`SetShiftedOperator(A, c, diagonal, upper_bound)`: the uneliminated components
must belong to this fine space, and the borrowed `A` must be their constrained
affine combination with positive `c`. Supply its exact diagonal and a valid
scaled spectral upper bound. The pair is projected/copied, while `A` must
outlive applications. A later generic `SetOperator()` discards the pair cache.
When attaching an explicitly prepared cycle to MFEM CG, set CG's operator
**before** its preconditioner, avoiding an automatic generic `SetOperator()`.

Legacy element assembly, p-transfer assembly, graph alignment, and one-time
component row-sum scans run on the host. Affine value updates, per-shift bound
evaluation, matrix products, V-cycle applications, and outer CG use the
configured MFEM/hypre CPU or GPU backend, with the host work required by MPI
and hypre. The class adds no application-specific device kernels or
device-side coefficient callback requirement. GPU execution needs matching
CUDA/HIP-enabled MFEM and hypre >= 2.31; it has not been exercised on the
CPU-only development host.

Additional storage consists of the P1 space, transfer matrix, current Galerkin
coarse matrix and AMG hierarchy, aligned immutable component value arrays on
both levels, cached row sums/diagonals, and fine/coarse work vectors.
A degree-`m` pre/post pair performs `2(m-1)` fine matrix products
inside smoothing plus two residual matrix products, in addition to transfers
and coarse AMG. This can reduce expensive high-order AMG setup, but does not
guarantee a speedup for every problem.

Convergent smoothing alone does not imply mesh-, p-, or anisotropy-independent
iteration counts. A conservative row bound can be pessimistic; strong or
misaligned anisotropy may need line/block smoothers or a richer coarse space.
Those methods, nonconforming/variable-order p-transfers, and intermediate
p-levels are outside this option's initial scope.

## Standalone preconditioner and validation

`p1_amg_vcycle.hpp` exposes `hybrid::P1AMGVcycle(space, degree, essential_dofs)`
as an `mfem::Solver`; the last argument defaults to an empty list and is copied
and collectively validated. Call `SetOperator(A)` before applying it. With
essential DOFs, `A` must already have the matching symmetric row/column
elimination and unit essential diagonals. It borrows the fine
space and matrix, which must remain unchanged/alive while in use. `Mult()`
requires correctly sized nonaliasing vectors and overwrites the output from
zero. It uses a two-level `mfem::Multigrid` V-cycle with one pre-smoothing
and one transpose post-smoothing step. `MultTranspose()` applies the same symmetric cycle. Recreate the object
after mesh/space topology changes; rebind with `SetOperator()` after replacing
the matrix. It is not thread-safe.

Read-only `Prolongation()`, `CoarseMatrix()`, `FineSmoother()`,
`ScaledEigenvalueUpperBound()`, and `CoarseTrueSize()` support numerical audits.
Coarse-matrix and smoother references are invalidated by `SetOperator()`.

The tests exercise 2D/3D, simplicial/tensor-product cells, spatially varying
anisotropy, several shifts, and every supported smoother degree. They check
constant-preserving interpolation, the Galerkin identity, V-cycle linearity,
symmetry, positive quadratic forms, and smoother energy contraction. Full
solve tests cover all three preconditioners, setup reuse, reassembly, and
iteration limits with one and two MPI ranks. Opt-in GPU tests use the same checks.
Additional essential-DOF tests check constrained transfer, coarse identity rows,
linearity, symmetry, positivity, and preservation of zero fine corrections,
including arbitrary interior and all-constrained lists.

The **preconditioner** is a fixed linear map; the tolerance-stopped **outer
PCG solve** is not. Gaussian sampling covariance arguments still need a direct
or fixed-polynomial inverse reference, or a separate solve-error analysis.
