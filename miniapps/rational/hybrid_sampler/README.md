# Reusable parallel MFEM hybrid sampler

`hybrid::ParHybridSampler` is a fixed, symmetric, linear load-to-field
`mfem::Operator`. It does not own the application's hierarchy, generate random
numbers, run a simulation, or write fields. There are no stage/archive or
verification-miniapp dependencies, and no MFEM core changes in this component.

For objectives averaged over random fields, use [pure MC](MC.md) (`hybrid::mc`)
or [frozen-sample MLMC](MLMC.md) (`hybrid::mlmc`). Both share the same sample
objective/adjoint interface and support high-order filtered diffusion examples.
The physics-independent [SiMPL optimizer](OPTIMIZATION.md) (`hybrid::optimization`)
supports deterministic and frozen MC/MLMC reduced objectives, volume constraints,
both line searches, and explicit stationarity/termination diagnostics.
The dedicated [Duswald deterministic heat sink](DUSWALD_HEAT_SINK.md) reproduces
the section 5.2.1 formulation with SiMPL and an all-Neumann density filter.
The [fixed-pattern stochastic heat-sink benchmark](STOCHASTIC_HEAT_SINK.md)
compares MC and two-fidelity MLMC with pure, truncated and hybrid MG samplers.

## Build and use

From the parent workspace:

```bash
cd /p/lustre3/lazarov2/mgrnd
set +u
source ./set_up_local.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cmake -S hybrid_sampler -B build/hybrid-sampler \
  -DMFEM_DIR="$PWD/build" -DCMAKE_BUILD_TYPE=Release \
  -DMPIEXEC_EXECUTABLE="$PETSC_DIR/bin/mpirun" \
  '-DMPIEXEC_PREFLAGS=-launcher;fork;-rmk;user'
cmake --build build/hybrid-sampler -j 4
ctest --test-dir build/hybrid-sampler --output-on-failure
mpirun -launcher fork -rmk user -n 4 build/hybrid-sampler/use_sampler \
  --beta 0.75 --fine-levels 3 --order 2 --scale 1.0 \
  --mode hybrid --transition-level 1 --coarse-solver mumps \
  --seed 2026 --output build/hybrid-sampler/my-sample
```

The fork launcher flags are for this workstation environment, not a multi-node
allocation. Use the site's appropriate `mpirun` arguments on allocated nodes.
The library requires double-precision MPI MFEM and C++17. Dense-reference tests
also require MFEM built with LAPACK; example/output tests use Python 3's standard
library. The MUMPS backend requires MFEM with MUMPS 5.3+ for distributed RHS and
solution support. Other builds can use Chebyshev without MUMPS. Production uses
small element-local dense factorizations and optional distributed sparse direct
factorizations, not replicated dense global matrices or LAPACK eigensolvers.
The implementation remains CPU/MPI code, not a GPU backend.

Install and consume from a separate application:

```bash
cmake --install build/hybrid-sampler --prefix "$PWD/build/hybrid-sampler/install"
```

```cmake
find_package(HybridSampler CONFIG REQUIRED)
target_link_libraries(my_simulation PRIVATE hybrid::sampler)
```

Set `CMAKE_PREFIX_PATH` to that installation and `MFEM_DIR` to the existing MFEM
package. Alternatively use `add_subdirectory(hybrid_sampler)`. The installed
package enables C if needed because the MFEM package may export an MPI C target.
`HYBRID_BUILD_TESTS` and `HYBRID_BUILD_EXAMPLE` independently control optional
executables. The exported library has no dependency on either executable.

## Standalone DT coefficients and scalar powers

See the [DT quadrature API reference](DT_QUADRATURE.md) for parameter and return
value documentation, error guarantees, exceptions, and examples for inverse
and positive powers. The public header also includes Doxygen documentation.

`dt_quadrature.hpp` exposes the same coefficient generator used by the sampler:

```cpp
hybrid::DTQuadrature hybrid::ComputeDTQuadrature(
   double beta, double lower_bound, double upper_bound,
   double tolerance = 1.e-6, int max_shifts = 512);
```

The result contains `terms`, each with a `shift` and `weight`, and a
`relative_error_bound`. For every positive `value` in `[lower_bound, upper_bound]`,
the rational approximation is

```text
value^(-beta) ~= sum of weight / (value + shift)
```

`relative_error_bound` bounds `abs(approximation / value^(-beta) - 1)` uniformly
on that interval, apart from floating-point roundoff and any shifted-solve error.
One coefficient set can be reused for every value in the interval. Inputs must
be finite with `0 < beta <= 1`, `0 < lower_bound <= upper_bound`,
`0 < tolerance < 1`, and `max_shifts > 0`. At `beta = 1` the result is exactly
one term with shift zero, weight one, and error bound zero. Invalid inputs throw
`std::invalid_argument`; exceeding the shift limit or floating-point range throws
`std::runtime_error`. The function never returns a silently truncated rule.

To compute a positive fractional power with `0 < exponent < 1`, use
`beta = 1 - exponent` and multiply the inverse approximation by the value:

```cpp
#include "dt_quadrature.hpp"

const double exponent = 0.75;
const auto quadrature = hybrid::ComputeDTQuadrature(1-exponent, 0.1, 100.0);
const double value = 2.0;
double result = 0.0;
for (const auto &term : quadrature.terms)
{
   result += term.weight*(value/(value+term.shift));
}
```

`examples/use_dt_quadrature.cpp` reuses one rule for five values and compares
against `std::pow`. The coefficient code and example require only the C++17
standard library, with no MFEM, MPI initialization, mesh, or linear solver:

```bash
c++ -std=c++17 -O2 -Ihybrid_sampler/include \
  hybrid_sampler/src/dt_quadrature.cpp \
  hybrid_sampler/examples/use_dt_quadrature.cpp -o /tmp/use_dt_quadrature
/tmp/use_dt_quadrature
```

Within the normal MFEM-enabled CMake build, link `hybrid::dt_quadrature` for just
the coefficient library, or `hybrid::sampler` as before. The new library and
header are installed with the existing package. Configuring the full project
or finding `HybridSampler` still requires MFEM/MPI; the direct compile above
avoids those configuration dependencies. Build and test the portable targets with:

```bash
cmake --build build/hybrid-sampler --target use_dt_quadrature test_dt_quadrature -j 4
ctest --test-dir build/hybrid-sampler -R '^dt_quadrature' --output-on-failure
```

For ordinary scalar calculations, prefer `std::pow`; DT is useful when the
same construction is applied to matrix/operator powers through shifted solves.

## Experimental standalone AAA coefficients

The [AAA coefficient prototype](AAA_RATIONAL.md) provides an independent
LAPACK/LAPACKE-based generator and a DT-versus-AAA comparison executable.
`ComputeAAAQuadrature(beta, lower, upper, tolerance, max_shifts)` returns the
same `DTQuadrature` type with DT's argument defaults; coefficient-handling code
can be reused unchanged. Include `aaa_quadrature.hpp` and link
`hybrid::aaa_quadrature`. The full project builds/installs this optional target
with `-DHYBRID_BUILD_AAA=ON` (OFF by default).
Build it with `cmake -S hybrid_sampler/standalone -B build/rational-coefficients`
from the workspace root, without MFEM or MPI. AAA reports sampled relative
errors rather than DT's certified bound; check `relative_error_bound_available`
before using that bound. It rejects non-SPD-compatible poles
or nonpositive residues. It is not wired into the sampler; DT remains unchanged.

For arbitrary real-valued callbacks, the separate [general AAA API](AAA_FUNCTION.md)
provides `ComputeAAAFunctionApproximation(function, lower, upper, options)` and
an owning barycentric result with `Evaluate(value)`. Include `aaa_function.hpp`
and link `hybrid::aaa_rational`. It supports signed intervals and mixed absolute/
relative tolerances without imposing positive shifts or residues; it does not
modify the inverse-power approximation or export DT quadrature terms.

The separate [AAA pole/residue exporter](AAA_PARTIAL_FRACTIONS.md) provides
`ExportAAAPartialFractions(approximation, options)`. It retains the polynomial
part and complex-conjugate pairs, uses `shift = -pole` and `weight = residue`,
and validates conversion against the original barycentric evaluation. Repeated
or numerically unresolved poles are rejected; neither AAA fitter is changed.

## Configurable 2D example

`use_sampler` starts with exactly **one coarse element per MPI rank**. The default
`--element quad` uses a near-square Cartesian process grid on the unit square.
Use **`--element triangle`** for one triangle per rank instead. On one rank the
domain is the right triangle with vertices `(0,0)`, `(1,0)`, `(0,1)`; on two or
more ranks it is the unit square. The latter uses a Cartesian grid of
`floor(ranks/2)` rectangles, split into two triangles each. For odd rank counts,
one boundary triangle is bisected through its exterior edge, adding exactly one
triangle without hanging nodes. The reported `coarse_grid` counts rectangles,
not ranks. Prime process counts are supported; coarse cells can be elongated.

Both meshes are explicitly partitioned without METIS balancing.
`--fine-levels L` adds L uniform refinements: levels are `0..L`, with `4^level`
elements per rank for either element type. The temporary serial coarse mesh is
released after parallel construction; no global fine mesh/field is gathered.

The example generates **one sample on the finest space** and writes a parallel
ParaView collection. Its reference field model is `A = 4 G + 0.05 K` with
homogeneous Neumann conditions. FE order changes the H1 basis, not the model.

| Option | Default | Meaning |
| --- | --- | --- |
| `--beta` | `0.75` | Exponent in `(0,1]`. |
| `--fine-levels` | `3` | Number of refinements; total number of spaces is L+1. |
| `--order` | `1` | Positive H1 FE order, subject to the element-work limit. |
| `--element` | `quad` | `quad` or `triangle`; exactly one coarse element per rank. |
| `--scale` | `1.0` | Positive amplitude multiplier; covariance scales by its square. |
| `--mode` | `hybrid` | `hybrid`, `truncated`, or `mg`. |
| `--coarse-solver` | `chebyshev` | `chebyshev` or `mumps`, only for an inverse branch. |
| `--transition-level` | `0` | Hybrid inverse level, from 0 through L. |
| `--first-retained-level` | `1` | Truncation cutoff, from 1 through L. |
| `--seed` | `2026` | Nonnegative seed; repeatable for the same mesh/ranks/build. |
| `--output` | `build/hybrid-sampler/output` | Parent of a new `sample` collection directory. |
| `--rational-tolerance` | `1e-6` | Fractional quadrature tolerance. |
| `--solve-tolerance` | `1e-9` | Fixed Chebyshev inverse tolerance. |

Use `--help` to see short aliases and the available inverse backends. Explicit
options that do not apply to a mode/backend are errors. For example, omit
`--coarse-solver` in truncated mode and `--solve-tolerance` with MUMPS. The
rational tolerance option applies only to hybrid with beta below one.

For example, after the build/environment setup above:

```bash
mpirun -launcher fork -rmk user -n 4 build/hybrid-sampler/use_sampler \
  --element triangle --fine-levels 3 --order 2 --beta 0.75 \
  --mode hybrid --transition-level 1 --coarse-solver mumps \
  --output build/hybrid-sampler/my-triangle-sample
```

Mode/backend choices, to append to the common mesh/field/output options:

```text
--mode hybrid --transition-level 1 --coarse-solver chebyshev
--mode hybrid --transition-level 1 --coarse-solver mumps
--mode truncated --first-retained-level 1
--mode mg --coarse-solver mumps
```

For a finest-level direct-shifted reference, set `--transition-level` equal to
`--fine-levels` and select MUMPS. With zero refinements only MG and hybrid at zero
are valid. Plain MG retains the specified beta-dependent weights; it does not
silently reset beta to one. Scale multiplies the field amplitude, **not** the
elliptic operator or correlation length. No spatial mean/variance correction is
applied to a realization. Changing MPI size changes the coarse mesh and random
streams; partition-independent reproducibility is not claimed.

For `--output results/run1`, open **`results/run1/sample/sample.pvd`** in ParaView.
It references `Cycle000000/data.pvtu`, which references one `procXXXXXX.vtu`
piece per rank. The scalar field is named `sample`. Binary double-precision VTK
Lagrange cells preserve the requested order; use ParaView 5.5 or newer. There is
no VTK/ParaView runtime dependency for writing these files.

An existing `sample` collection directory is rejected, even if empty, to avoid
overwriting or racing another run. Select a new output parent for each run.
A failure after output reservation can leave an empty/partial collection;
inspect it before removing it yourself. The program reports resolved options,
level sizes, inverse work, maximum-over-ranks timings, the field L2 norm, and the
ParaView entry-point path. The norm is not an ensemble covariance check.

## Diffusion physics module

The optional `hybrid::physics` target provides `ParDiffusionSolver` for
prescribed, sampled-field, and combined loads, Dirichlet/Neumann conditions,
and reusable state/adjoint solves. See [DIFFUSION.md](DIFFUSION.md) for the
input conventions, compliance/tracking examples, lifecycle, and tests.
It is independent of the sampler and currently uses CPU CG/BoomerAMG.
The same target exports compliance/tracking objectives and a Helmholtz filter.
See [OBJECTIVES.md](OBJECTIVES.md) for the high-order filtered-design example,
state/load derivatives, SiMPL density gradients, and Taylor remainder tests.
The `hybrid::mlmc` target adds pilot-calibrated MG/hybrid–Dunford–Taylor mean
objectives with standard least-squares scaling and frozen optimization samples.
See [MLMC.md](MLMC.md) for calibration, allocation, persistence, and examples.

## Application interface

```cpp
hybrid::HybridParameters parameters;
parameters.beta = 0.75;
parameters.output_level = 3;
parameters.scheme = hybrid::SamplingScheme::Hybrid(1);
parameters.inverse_solver = hybrid::InverseSolver::Chebyshev;

hybrid::ParHybridSampler sampler(space_hierarchy, parameters);
mfem::ConstantCoefficient reaction(4.0), diffusion(0.05);
hybrid::FieldModel model(reaction, diffusion, 4.0);
sampler.Setup(model);

mfem::Vector field;
sampler.Mult(white_noise_load, field);
mfem::ParGridFunction grid_field(&sampler.GetFESpace());
grid_field.SetFromTrueDofs(field);
```

`space_hierarchy` is the caller's `mfem::ParFiniteElementSpaceHierarchy&`.
The communicator, distribution, and dimensions come from its selected space,
not from a separately supplied finest space. `output_level` defaults to the
finest supplied level. `Mult` and `MultTranspose` take local **true-DOF loads**
and return local true-DOF coefficients; vector aliasing is supported.

Schemes on levels `0,...,output_level`:

| Selection | Initial action | Contributions above it |
| --- | --- | --- |
| `SamplingScheme::Multigrid()` | `mu[0]^(1-beta) A[0]^-1` | All finer weighted smoothers |
| `SamplingScheme::Hybrid(transition)` | Fractional action on `transition` | Finer weighted smoothers |
| `SamplingScheme::Truncated(first)` | Weighted smoother on `first` | Finer weighted smoothers |

Hybrid accepts every transition from zero through the output level, inclusive.
Truncation accepts `1 <= first <= output_level` and never evaluates an inverse.
A single-level hierarchy supports MG and hybrid, not nonempty truncation.
Hybrid at the output level is fractional-only; truncation there is
smoother-only. Changing the output space is different from truncating the
contributions to a field in the same output space. MG and hybrid at zero
coincide at `beta=1`, but generally not otherwise.

`SetParameters` copies the new configuration, updates the selected dimensions,
and invalidates setup. Call `Setup` before applying again. The public
`GetDiagnostics()` records the resolved output/start levels, level weights,
bounds, quadrature orders, inverse work, and local timings. No mandatory output
or residual-dependent stopping occurs.

`InverseSolver::Chebyshev` is the default; `InverseSolver::Mumps` selects sparse
direct inverses at the same chosen inverse level. The policy applies to both
the MG unshifted inverse and hybrid shifted systems. Truncation ignores the
inactive policy and constructs no solver. `diagnostics.inverse_solver` is empty
when there is no inverse branch. Policies must agree across ranks.

## Field discretization and hierarchy contract

The elliptic operator is `A = reaction * mass + diffusion * stiffness`, assembled
with scalar MFEM coefficients. `reaction_lower_bound` is a strictly positive
lower bound, checked at all assembly quadrature points. Diffusion must be
nonnegative there. Default field boundary conditions are homogeneous Neumann.
Set `model.essential_boundary` to MFEM's zero/one attribute marker for homogeneous
Dirichlet field conditions. These are independent of downstream physics BCs.
Essential load entries are ignored and essential field entries are zero. Every
level must retain at least one free global true DOF.

Supported spaces are conforming scalar H1 spaces, with uniform polynomial order
within each level, in dimensions 1–3. H-levels must retain MFEM geometric
refinement ancestry and share the FE collection; p-levels increase order on the
same mesh. Both MFEM hierarchy refinement helpers are supported. Nonconforming,
variable-order, vector-valued, nonnested/repartitioned transfers and nonzero
essential field data are rejected rather than silently reinterpreted.

Setup validates communicator congruence, level ordering, true-DOF sizes, h-parent
indices/geometries, and nested essential constraints. It constructs canonical
sparse MFEM true transfers from the actual adjacent spaces. Supplied assembled
`HypreParMatrix` transfers are compared entrywise through a distributed difference
norm. Native `TrueTransferOperator` objects are also accepted and compared on
four deterministic probe vectors; MFEM does not expose their source/destination
bindings, so this check is not a formal proof for arbitrary incorrectly bound
opaque operators. The caller must bind native transfers to the actual spaces.
Other custom operator types are rejected. No global matrix/vector gather occurs
in production code; communication uses MFEM/Hypre on the hierarchy communicator.

Mass and elliptic matrices are always assembled at the **finest supplied level**
and coarsened by `P^T G P` and `P^T A P`, including when output is lower. Thus mode,
cutoff, and output changes cannot silently change the underlying operators or
weights. Setup uses additional directly assembled level masses for lower-bound
certification; these temporary matrices are discarded afterward.

The quadrature order at each level is `2*p + max_element(OrderW)`, using MFEM
`IntRules` and requiring positive physical quadrature weights. Curved geometry
is allowed only when the mass-bound check succeeds. The difference between
Galerkin and directly assembled coarse masses is reported as
`mass_galerkin_defect`. For nonzero defects, directly generated coarse white
noise need not have exactly the Galerkin covariance: generate noise on the
finest supplied space and restrict with the **ordinary** `P^T` transfers to
obtain exact compatibility. The supplied example selects the finest output.

## Mathematical and numerical policy

For mass-consistent input `w ~ N(0,G)`, the fractional load action is

```text
A Q = G Q Lambda,       Q^T G Q = I
S_beta = Q Lambda^(-beta) Q^T
```

There is **no extra mass multiplication** on the RHS. The ideal covariance is
`S_beta G S_beta^T`. The actual fixed map `B` has covariance `B G B^T`; MG,
hybrid, truncated, and approximate fractional maps do not automatically have
the ideal covariance. `normalization` is an explicit positive multiplier of
the entire map, not a hidden variance correction. No cutoff renormalization
takes place. Continuum regularity (e.g. an appropriate `beta > dimension/4`
condition for L2 fields) remains the application's responsibility.

On each level the implementation uses

```text
D = damping * diag(A)^(-1)
R = 2 D - D A D
T = (I - D A) P
weight = mu^(1-beta)
```

Loads descend through `T^T`; fields ascend as
`field = T * coarse_field + weight * R * load`. Essential projections are
included on both sides of these actions. This produces a symmetric map;
`MultTranspose` therefore calls the same implementation.

`mu` is a conservative **upper bound**, not an asserted exact eigenvalue:
`mu = ||A||_infinity / mass_lower_bound`, with a rounding safety factor.
Damping is the reciprocal absolute row-sum bound for `diag(A)^(-1) A`.
Element-local normalized mass inverses, checked by their inverse residuals,
give `G_direct >= c * diag(G_direct)`. Subtracting the distributed infinity norm
of `G - G_direct` gives the reported Euclidean mass lower bound. Failure to
obtain a positive bound is an error. Bounds/weights are independent of scheme,
cutoff, and output selection; no unconstrained Ritz estimate is treated as a
certificate. These are floating-point, safety-inflated bounds, not interval
arithmetic proofs.

For `0 < beta < 1`, hybrid evaluates a positive Stieltjes/sinc sum of
`alpha * (A + shift*G)^(-1)`. The setup-time log-grid quadrature bounds its two
tails and infinite-trapezoid error uniformly on
`[reaction_lower_bound, mu]`. For `beta=1` there is one unshifted inverse.
Shifts are processed sequentially; only scalar shift metadata and a fixed
number of local work vectors are retained, not a matrix/vector per shift.

The default inverse uses zero-start, diagonally scaled **fixed Chebyshev iteration**.
Its spectral interval uses `A >= reaction_lower_bound * G`, the mass lower
bound, and shifted absolute row sums. Setup selects the iteration count from
`2*q^iterations <= solve_tolerance`. There is no CG/PCG, warm start, adaptive
stopping, or random-load-dependent normalization. The map remains linear and
Gaussian even when approximation error is appreciable.

The optional **MUMPS direct backend** assembles one `A + shift*G` at a time,
eliminates essential rows/columns symmetrically, and factors it in SPD mode.
MFEM's MUMPS wrapper disables iterative refinement; this backend disables lossy
BLR factorization. RHS and solutions are distributed with MUMPS 5.3+. Each shift
gets fresh symbolic/numerical factorization; there is no unsafe assumption that
all shift matrices have identical sparsity. Only one shifted matrix and its
factors are retained at a time. Subsequent samples refactor the shifts instead
of silently caching an unbounded set of factors. For repeated sampling with
unchanged operators, explicitly setting `HybridParameters::cache_direct_factors`
to true instead factors all shifts during `Setup` and retains their MUMPS
factors until the sampler is reset/destroyed. This opt-in can use substantial
memory (one factorization per shift); `cached_factorizations` reports the count,
while subsequent `last_factorizations` is zero. Each shifted matrix is still
analyzed independently. Reconfiguration and `Setup` invalidate old factors.
Avoid keeping many cached samplers alive simultaneously: MUMPS/MPI instance
resources can become limiting before physical RAM is exhausted.
The option has no effect with Chebyshev or a truncated scheme.
Global indices must fit MFEM's
MUMPS integer interface. Direct factorization can still require considerable
fill-in memory and time, particularly on a fine transition level.

Direct means a sparse direct solve up to floating-point error, not an exact
fractional integral. It preserves the fixed-linear map construction and does
not use Chebyshev iteration limits. `last_factorizations`, `last_direct_solves`,
`last_factorization_seconds`, and `last_direct_solve_seconds` describe the latest
application. These timings are local to the rank; the example prints their maxima.

`rational_error_bound` and `inverse_relative_error_bound` describe the fractional
branch, not the error of the complete hybrid/MG approximation. The inverse bound
is available only when `inverse_error_bound_available` is true (Chebyshev).
With MUMPS that flag is false and `inverse_relative_error_bound` is NaN rather
than an unsupported zero-error certificate. For a Chebyshev fractional branch
its relative operator bound is at most
`rational_error_bound + solve_tolerance*(1+rational_error_bound)` (apart from
floating-point roundoff). MG constructs no fractional coefficients; truncation
constructs no inverse solver at all.

Conservative bounds may require substantial work on large transition levels.
`max_shifts` caps rational quadrature for both backends. `max_iterations` per
shifted inverse and `max_total_iterations` cap Chebyshev application work only;
failure throws instead of falling back to
a nonlinear solver or silently accepting inaccurate work. Exponents very near
zero/one can hit the positive-sinc shift/range limits; exactly one takes the
explicit inverse path. `max_levels` and `max_element_dofs` bound hierarchy and
element-local dense work. Distributed sparse matrix/work-vector storage scales
with local levels and sparsity; no user-independent total memory cap is claimed.

## Lifetime and collective calls

The caller owns the hierarchy, its meshes/spaces/collections/transfers, and the
coefficients. Keep the hierarchy and its dependencies alive throughout sampler
use; coefficients are read during `Setup`. The sampler never refines, repartitions,
or deletes caller-owned spaces. Coefficient changes require explicit setup.

Constructor, `SetParameters`, `Setup`, `Mult`, and `MultTranspose` are collective
on the hierarchy communicator. All ranks, including empty partitions, must
participate with the same configuration. Validation failures throw C++
exceptions on all participating ranks; an empty hierarchy cannot provide a
communicator and must be avoided consistently on all ranks. MFEM itself may
abort for malformed objects before library validation can recover.

Level counts, space/transfer identities, and MFEM space/mesh/node sequence
numbers are checked before application. Geometry edits must use MFEM's change
notification mechanisms. Unannounced raw memory edits or mutations inside an
opaque transfer cannot be detected. `IsSetup()` is a local query; `Mult` checks
staleness collectively. A failed reconfiguration/setup leaves the sampler
unusable until a successful setup. There is one reusable workspace per instance:
sequential applications are supported, concurrent calls on one instance are not.

MFEM's quadrature white-noise integrator calls `Mesh::EnsureNodes()`, which may
change the mesh's node sequence even for initially linear geometry. Call
`EnsureNodes()` on the noise space's mesh **before** sampler setup, as the example
does, or construct the integrator before setup. Do not weaken stale-state checks
to accommodate mesh changes after setup.

## Validation

`test_sampler` uses independent small dense Galerkin/spectral references only
in test code. It enumerates output/transition/truncation choices, checks bounds,
mass-aware covariance, linearity, adjoints, aliasing, repeated setup, invariant weights, exact retained
truncation terms, beta-one endpoints, configuration errors, stale state,
essential conditions, supplied transfer mismatches, coefficient exceptions,
h/p hierarchies, 2D/3D, subcommunicators, and empty ranks.
CTest registers `mpirun` cases at 1, 2, and 4 ranks. The example is a separate
caller that assembles a quadrature white-noise load and writes one sample.
Direct-backend tests compare fractional actions against dense references, test
essential constraints, beta-one endpoints, aliasing, empty partitions, and
subcommunicators, and verify that Chebyshev work caps do not restrict MUMPS.

Five additional example tests run on 1, 2, 3, 4, and 5 ranks. For both quad and
triangle meshes they check element/DOF counts, scalar binary ParaView data and
high-order cell metadata, FE orders 1–3, mode/backend selection, seed
reproducibility, amplitude scaling, invalid options, and overwrite protection.
Triangle checks also verify positive cell areas, domain bounds, and total area.
The three- and five-rank cases are nonsquare-grid/odd-rank smoke tests. Python
parses and decodes the written VTK data without VTK bindings.

Validated on 2026-11-28 using the workspace's `set_up_local.sh` and MFEM build:

- All eight MPI CTest cases pass: three library tests and five example tests.
- An independent C++ application links the installed `hybrid::sampler` target
  and runs on two ranks; its source is in `tests/consumer`.

Logs and installation are under `build/hybrid-sampler/`. These are correctness
and integration checks, not a large-scale performance/scaling claim.
