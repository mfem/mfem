# Meshfree foundation: local RFC and proposed numerical baseline

## Status and scope

The first six steps of the [workspace implementation plan](../../../MFEM_Meshfree_Extension_Implementation_Plan.md)
are implemented locally, through a serial sparse Dirichlet Poisson pilot in
the unit disk and solid ball. The pilot measures solution convergence separately
from local cubic PHS-RBF-FD reproduction. It is not held-out acceptance or a
stability proof. A reusable basis now supplies matrix-free forward/transpose
actions and optional sparse assembly. Distributed point operations and hardware
GPU validation remain future work. No external issue has been opened.
The 5-point 2D cross and 7-point 3D axes are test inputs for geometry and indexing only:
they have fewer points than the cubic polynomial dimensions, and mixed polynomial
columns vanish on these configurations.

## Reuse and data contracts

- `PointSet` uses MFEM `Array`/`Vector` as canonical identity/coordinate storage.
  Persistent IDs are distinct from local point indices and coefficient ordering.
  `PointDofLayout` maps local DOFs to coefficient indices without changing their IDs.
- `PointSpace(points, family, vdim)` binds the geometry, approximation and DOF
  layout, like `FiniteElementSpace(mesh, fec, vdim)`. The family determines
  what a coefficient means and how to evaluate the field. A PDE does neither.
- `SupportGraph` is a directed geometric relation backed by MFEM `Table` CSR,
  with explicit query/source dimensions, independent query/source point sets, and
  deterministic selected source IDs. Rectangular dimensions are not inferred
  from the largest selected column or from an assumption of equal point sets.
- For each query, `PointBasisWeights` contains its result: query/source identity, source
  indices and weights, or a rejection reason. RBF-FD can separately report
  support choices, radii and conditioning; these are not required of other
  approximation families and are not graph fields or graph validity claims.
- `ParticleSet` is an optional later adapter, not a second canonical point store.
  Its fields/IDs may be reusable, but particle migration and meshfree DOF/support
  semantics differ. Its `Redistribute()` interface requires MPI and GSLIB
  (`mfem/fem/particleset.hpp:705`, relative to the workspace).
- `PointNeighborSearch` (`common/point_search.hpp`) binds an immutable source
  set. The default host scan, host KD-tree, host uniform grid, host Morton LBVH, and opt-in tiled nearest search
  return the same source indices. The search returns geometry; RBF-FD decides
  whether it makes an acceptable numerical stencil.

See the [reusable neighbor search plan](NEIGHBOR_SEARCH_PLAN.md) for the tiled
scan and the CPU comparison of the sorted uniform grid, KD-tree, and Morton LBVH.

### Implemented serial API

**Evaluate a field.** Include `common/local_rbf.hpp` in a double/LAPACK build
(names below are from `mfem` and `mfem::meshfree`). Supply the query points,
the quantities you want, and the field coefficients:

```cpp
auto sources = GenerateUnitBallCloud(1, 2, 4);  // unit disk, h = 1/4
PointSet queries(2, 2, Array<std::uint64_t>({17, 18}), Vector({0.125, -0.1875, 0., 0.}));
PointSpace field(sources, std::make_shared<LocalRBFApproximation>(0.25));
Vector coefficients(field.NumDofs()), values;
coefficients = 1.0;
using F = StencilFunctional;
if (!field.Evaluate(queries, {F::Value(), F::Laplacian()}, coefficients, values))
{ return 1; }
```

For this scalar field, `values` holds the value and Laplacian at the first
point, then the same pair at the second point (approximately `1, 0, 1, 0`).
`Evaluate` finds neighbors internally; it does not assemble a graph, compute
stencil weights, or require a list of query indices.

**Optional: reuse a search index.** Include `common/point_search.hpp`, create the
index once for fixed sources, and give it to the RBF family. The evaluation
call is the same, even when the queries or coefficients change:

```cpp
using Search = PointNeighborSearch;
auto search = Search::Create(sources, Search::Method::KDTree);
PointSpace indexed(sources, std::make_shared<LocalRBFApproximation>(search, 0.25));
if (!indexed.Evaluate(queries, {F::Value(), F::Laplacian()}, coefficients, values))
{ return 1; }
```

The search owns its sources via `std::shared_ptr<const PointSet>`. A `Find` result
owns its neighbors, not its sources; keep the source set to interpret its local
indices. A graph retains its query and source sets, not the search. An RBF
family constructed with a search retains it. Creating an evaluator requires
the **same source object**, not a copy or permutation; queries may change.
Sharing the handle guarantees lifetime and reuse, not concurrent host/device
access. Synchronize access to shared MFEM storage when using both.

**Opt in to a host uniform grid.** Use `Search::CreateGrid(sources, cell_width)`
with a finite positive physical cell width. Reuse that search for nearest, ball,
or box queries, bounded batches, graph construction, or RBF evaluation. The grid
stores only occupied cells; changing the width can change the work but not the
returned source indices, tie order, or boundary policy. `OccupiedCellCount()`
reports the size of the index. `workspace.LastGridCandidateVisits()` and
`workspace.LastGridScanFallbacks()` report the work done by the last batch,
including count-only passes for bounded requests. This is a host index, not a
CUDA/HIP implementation; the default factory still returns the host scan.

**Opt in to a host Morton tree.** Use `Search::Create(sources, Search::Method::MortonLBVH)`
with the same `Find`, batch, graph, and RBF calls. Morton keys group nearby points
for the build; original coordinates decide membership and exact distance/ID order.
Reuse the search for the same source snapshot. The tree is a useful alternative
for nearest queries in clustered or sparse clouds; it generally needs more index
memory than the grid or KD-tree. Read `HostIndexBytes()` for retained method-owned
buffer capacity and `workspace.LastMortonNodeVisits()`, `LastMortonCandidateVisits()`,
and `LastMortonScanFallbacks()` for work in the last batch.

**Share one sort between a host Morton tree and a prefix grid.** Use this when
both indices cover the same immutable source snapshot:

```cpp
auto order = MortonSourceOrder::Build(sources);
auto tree = Search::CreateMortonLBVH(order);
auto grid = Search::CreateMortonGrid(order, 6);
```

The grid depth is the number of leading bits per axis, from `0` (one cell for
a nonempty cloud) through `21` (full key). Cells are relative to the source
bounding box; flat axes do not subdivide. For a specified physical cell width,
use `CreateGrid(sources, cell_width)` instead. Both views return original
source-local indices and preserve persistent-ID ties. Either view can outlive
the other and the caller's `order` handle. To count retained index buffers, add
`order->HostIndexBytes()` **once** to `tree->HostIndexBytes() + grid->HostIndexBytes()`.
For larger grids, a coarser Morton prefix groups neighboring occupied cells.
If a group's physical bounding box is out of range, the query skips all its
cells. Small grids keep a flat scan. Grouping adds no source sort; the grid's
`HostIndexBytes()` includes the group boxes. See the [before/after host measurements](NEIGHBOR_SEARCH_PLAN.md#coarse-prefix-pruning).

The optional `meshfree-neighbor-bench` target in both build systems compares the
four standalone host methods on identical queries. For example, build with
`cmake --build <build> --target meshfree-neighbor-bench`, then run
`<build>/miniapps/meshfree/meshfree-neighbor-bench --repeats 7 --width 2`.
It checks each batch against brute force before timing and writes CSV with warm
query medians, build times, index memory, and traversal counts. Use `--size-level`
to change source count and `--leaf-size` to compare leaf capacities without
changing production settings.

To measure the cost of sharing the Morton order, run the same executable in
comparison mode from its build directory:

```sh
./meshfree-neighbor-bench --morton-depth 3 --width 2 --batches 8 --repeats 8 > reuse.csv
```

Compare `shared_pair` with `independent_pair`: both build the same two views and
alternate one grid batch, one tree batch, on moving queries. Compare `prefix_grid`
with `physical_grid` when only the grid is needed. Every view is checked against
brute force before timing. `one_batch_us` and `total_us` each include one build;
`index_bytes` counts each distinct order once. `break_even_batches` is the first
batch count at which the alternative stays faster than its baseline through the
measured horizon, or `not_observed`. See the [host measurements and tradeoffs](NEIGHBOR_SEARCH_PLAN.md#host-morton-sharing).

**Measure reuse in a full RBF evaluation.** With double precision and LAPACK,
build the optional `meshfree-evaluate-bench` target (CMake or GNU make). From
this miniapp directory, run:

```sh
python3 benchmarks/evaluate_reuse.py /path/to/meshfree-evaluate-bench \
  --size-levels -1 0 1 --queries 1 8 --calls 8 --repeats 8 --memory > reuse.csv
```

The driver compares every value, first derivative, mixed derivative and Laplacian
to host brute force on moving queries and changing coefficients. It checks
matching rejection diagnostics rather than timing a failed solve as a win.
`one_shot_us` includes the index build, space setup and first `Evaluate`;
`warm_evaluate_us` is the median later call. `prefix_medians_us` gives the median
cumulative time through each call, **including setup once**. `break_even_calls`
is the first prefix faster than brute force that stays faster through the measured
horizon; `not_observed` is not an extrapolation. Source/query generation, field
updates and verification are outside the timers. Pin the driver to one available
CPU for reproducible timings. `--memory` needs GNU libc `memusage` and profiles
each method in a separate, untimed run; omit it for a timing-only comparison.
See the [host results and measurement scope](NEIGHBOR_SEARCH_PLAN.md#host-rbf-reuse).

Add `--morton-depths 3 4` to include two grouped prefix grids in the same
rotation as brute force, KD-tree, the physical-width grid, and the Morton tree.
For a prefix grid, `index_bytes` includes `order_bytes` once; the build timer
includes both the source sort and the grid. `break_even_vs_grid` and
`break_even_vs_morton` compare cumulative `Evaluate` costs against the
physical-width grid and standalone tree, respectively. A trajectory with any
stencil rejection is marked `rejected`, never a timing win. See the
[end-to-end comparison](NEIGHBOR_SEARCH_PLAN.md#grouped-prefix-grid-in-rbf-evaluation).

**Decide whether to add a second index.** If a Morton tree already serves RBF
evaluation, use the same worker to time one moving support graph per evaluation:

```sh
python3 benchmarks/mixed_reuse.py /path/to/meshfree-evaluate-bench \
  --size-levels -1 0 1 --depths 3 4 --rows 128 --queries 8 --calls 8 --repeats 10 > mixed.csv
```

All layouts use an order-backed tree for RBF. `tree_only` also builds graphs on
that tree; `shared_grid` adds a grid over its order; `independent_grid` sorts the
same sources again for an otherwise identical grid. `view_us` and `view_bytes`
are the extra setup time and retained index bytes (zero for `tree_only`).
`graph_break_even` compares **extra setup + graph builds** against tree reuse,
excluding the common RBF work; `cold_break_even` compares the whole trajectory
from cold setup. Both require a sustained win through the last measured call.
See the [mixed-workload measurements](NEIGHBOR_SEARCH_PLAN.md#adding-a-grid-to-an-rbf-tree).

**Opt in to device nearest search.** After configuring MFEM for CUDA or HIP, use
`Search::Create(sources, Search::Method::BruteForce, Search::Backend::Device)`.
Pass the resulting search to `FindBatch` or to the RBF family as above; neither
call changes. For memory-checked CPU emulation, configure MFEM with `debug` and
request `Backend::Debug` explicitly. An unavailable backend or device KD-tree is
an error, as is requesting the Morton LBVH on a device. The two-argument factory always selects the host.

Unbounded nearest batches with `SelfPolicy::Allow` and `1 <= k <= 80` use the
tiled path, with no spatial sort or query-by-source distance matrix. A `PointSet`
shares independent device mirrors across calls without invalidating its host
coordinate/ID pointers. If distance ordering is ambiguous, the exact host scan
replays the **whole query**, not the whole batch. Only marked centers are packed
for the host, and their corrected neighbor indices are scattered back into the
device-current result. `workspace.LastReplayCount()` also counts nearest slots
handled by whole-host fallback (other self policies or larger `k`).
Scalar searches, ball/box batches, graph construction and `FindBatchBounded`
retain the host implementation; its byte limits do not describe GPU memory.

To check replay staging without a GPU, build the optional `meshfree-replay-bench`
target (CMake or GNU make) and run `./meshfree-replay-bench --device debug`
(`debug` is the default). On a matching GPU build and node, select `--device cuda`
or `--device hip`; the worker rejects a conflicting `MFEM_DEVICE` rather than
silently timing another backend. All three replay cases (zero, one and all slots)
are checked against host brute force outside the timer. The CSV identifies the
`device` and reports `median_batch_us`: wall time for a completed batch, including
any exact replay. Buffer capacities are logical sizes, not hardware transfer bytes. See the
[measured replay cases](NEIGHBOR_SEARCH_PLAN.md#exact-replay-on-the-debug-backend).
The [source reuse regression](NEIGHBOR_SEARCH_PLAN.md#source-mirror-reuse)
also checks that changing queries or field coefficients does not repack or
re-upload the source coordinates, even after one of two consumers is released.

Only call `SupportGraph::Build` when you want to retain the connectivity itself.
`SupportGraph::Build(queries, sources, options)` uses a temporary brute-force
search. `LocalRBFApproximation(spacing, report)`
creates a brute-force search per evaluator, so the family can serve different
source sets. The report is optional in either RBF constructor.

To share a **source sort** rather than a search instance, prepare an order once
and bind independent consumers to it. For example, to keep a graph between
source points and use the same source order for field evaluation:

```cpp
const int axis = 0;
auto order = PointSourceOrder::Build(sources, axis);
auto graph_search = Search::CreateOrdered(sources, order, axis);
auto field_search = Search::CreateOrdered(sources, order, axis);
SupportOptions options;
options.count = 20;
auto graph = SupportGraph::Build(sources, *graph_search, options);
PointSpace direct(sources, std::make_shared<LocalRBFApproximation>(field_search, 0.25));
```

Both searches retain the same permutation. Changing queries, `k`, or
field coefficients does not repeat the source sort. Binding a different source
object (even an identical copy) or axis is an error. The CPU prototype sorts
lexicographically starting at `axis`; it is **not** a Morton index. Building
costs `O(N log N)` and retains one `int` index per source. Only an explicit
call to `order->Keys()` builds and caches the sorted `real_t` coordinates.
The ordered traversal is still a full scan, not an acceleration claim.

Use `BruteForce` for small clouds or as a reference. It scans the sources for
each query. `KDTree` takes an additional `O(N)` source indices and expected
`O(N log N)` work to build for `N` sources. Reuse it for many queries against
fixed geometry: a localized support can skip most of the tree, though in the
worst case a query still visits every source. Neither method caches neighbor lists.

**Using the same search in FEM.** Include `common/fem_point_search.hpp`. Given
an up-to-date conforming nodal H1 `source_space`, a `GridFunction field` on it,
and a volume `QuadratureSpace quad` (possibly on a different curved mesh):

```cpp
H1PointSources nodes(source_space, 17);  // caller's numbering namespace
auto points = nodes.Snapshot();
auto order = PointSourceOrder::Build(points, 0);
auto search = PointNeighborSearch::CreateOrdered(points, order, 0);
VolumeQuadratureQueries queries(quad);  // project physical positions once

Array<int> ordinals(quad.GetSize());
for (int index = 0; index < ordinals.Size(); ++index) { ordinals[index] = index; }
SupportOptions nearest;
nearest.count = 1;
PointNeighborWorkspace workspace;
PointNeighborBatch batch;
queries.FindBatch(nodes, *search, ordinals, nearest, workspace, batch);

QuadratureFunction tags(quad);
real_t *values = tags.HostWrite();  // this batch covers every quadrature point
const real_t *coefficients = field.HostRead();
const int *requested = ordinals.HostRead();
const int *neighbors = batch.source_indices.HostRead();
for (int slot = 0; slot < batch.Size(); ++slot)
{
   MFEM_VERIFY(batch.NeighborCount(slot) == 1, "Missing nearest node");
   int dof = nodes.ScalarDof(neighbors[batch.NeighborOffset(slot)]);
   values[requested[slot]] = coefficients[source_space.DofToVDof(dof, 0)];
}
QuadratureFunctionCoefficient sampled(tags);
LinearForm load(&target_space);  // scalar H1 space on quad's mesh
load.AddDomainIntegrator(new QuadratureLFIntegrator(sampled));
load.Assemble();
```

`H1PointSources` indexes one Euclidean position per scalar DOF. With element-local
mesh coordinates, it keeps the first transformed position and compares all
incident element maps relative to that position. In each coordinate the
tolerance is 32 machine epsilons times the largest distance from that origin
to a geometry control point on either element. This allows interpolation
roundoff without imposing a unit-length tolerance or inflating it after a
translation. Distinct periodic images are still rejected.
This restriction is on the source snapshot, not on quadrature query positions.

`ordinals[slot]` is `quad.Offset(element) + iq`, not an FE DOF or a source
index. Subsets, permutations and repeated ordinals are allowed; use
`HostReadWrite()` for partial updates of an initialized output. Changing the
field or ordinals reuses the order. After moving only query nodes, reconstruct
`VolumeQuadratureQueries`; after changing query topology or rules, also recreate
`QuadratureSpace`. After a source change, update the FE space as needed and
rebuild its snapshot and search. The live overload checks both bindings before
searching. Removing nodal geometry with `Mesh::SetCurvature(0)` invalidates
both kinds of binding on that mesh. For raw geometry edits call
`Mesh::NodesUpdated()`. Before an untracked renumbering call `nodes.Invalidate()`;
bind the new numbering with a new
namespace and discard old DOF mappings. Do not mutate borrowed
rules in place. The overload without `nodes` searches immutable source snapshots
(including meshfree point sets); it does not validate a live source FE space.

For coordinate-only batches call `search->FindBatch(PointQueryView(coords,
sdim, ordering), ordinals, nearest, workspace, batch)`. `Ordering::byNODES`
is component-blocked, `Ordering::byVDIM` is point-interleaved, and
`PointQueryView(matrix)` takes one point per `DenseMatrix` column. No query
IDs or coordinate repacking are needed. This is nearest-sample lookup,
not element location or FE interpolation.

`PointSet`, `PointDofLayout` and `SupportGraph` can also be constructed on the
stack; copy construction makes independent array storage and retains any
shared point owners. Copying a `PointSet` or `PointDofLayout` leaves existing
host views of the original coordinates, attributes, IDs and DOF descriptors
readable, even when the constructor inputs used device memory.
Objects have no setters and cannot be assigned over or
moved from destructively, so a mutable shared alias cannot invalidate dependent
indices. Rebuilding means constructing a new object, not modifying an old one.

Contract violations use `MFEM_VERIFY`: invalid dimensions or lengths, duplicate
identities, nonfinite coordinates, malformed CSR, invalid coefficient numbering or
search policies,
inconsistent required-self coordinates, and unrepresentable storage sizes.
These checks stay active in Release builds and follow MFEM's configured error
action (abort in the current build). There is no generic validation/status
wrapper. Geometry is point-major in two or three dimensions. `PointKey` is the
canonical point identifier: `{point_namespace, id}`, both `std::uint64_t`.
Coincident coordinates, equal integer components in different namespaces, and
matching local indices do not imply the same point. `PointSet::FindLocal`
accepts a complete key and returns -1 for a different namespace or absent ID.

Storage remains compact: `PointSet` holds one `point_namespace` and an
`Array<std::uint64_t>` of integer components, exposed through `PointNamespace()`
and `Ids()`. `Key(local)` supplies the complete identifier. There is no separate
public integer-ID type. Reordered and filtered point sets retain the namespace
and keys of their shared points; it does not identify a particular container.

`PointSpace` requires a `PointApproximation` (the role of MFEM's finite element
collection). `CreateEvaluator(functionals)` binds that family's scalar basis to
the space's points; `ComputeWeights(queries, index)` returns its local support and
shape values or physical derivatives. Reuse the evaluator across queries.
`GetCoefficientIndex(point, component)` returns the index in the field's
coefficient vector. By default it is `point * vdim + component`; if the layout
has a permutation, the lookup returns the permuted index. Changing the family
can change interpolation without changing geometry or coefficient ordering.

`GetApproximation().IsInterpolatory()` distinguishes cardinal bases from
approximating bases. For the cubic RBF-FD family, evaluating a value at an
admissible source node recovers its coefficient up to roundoff. In general a
coefficient is **not** a point value: prescribing boundary samples by setting
coefficients directly (as in the Poisson pilot) requires this nodal property.
Request value and derivatives together to differentiate the same local RBF-FD
interpolant: all columns must pass on one support. Changing the **functionals**
can change the accepted support; changing the **query batch size** cannot.
Global smoothness across support changes is not implied.

### Direct field evaluation without stencil weights

Use `PointSpace::Evaluate` for a forward evaluation without a `PointBasis`,
weight rows, or a sparse matrix. Request several functionals in one call:

```cpp
using F = StencilFunctional;
Vector jet;
if (!trial.Evaluate(queries,
                    {F::Value(), F::FirstDerivative(0), F::SecondDerivative(0, 1), F::Laplacian()},
                    coefficients, jet, mfem::err)) { return 1; }
```

`jet[(point * 4 + functional_index) * trial.GetVDim() + component]` is the physical
result at query point `point`. The call sizes the output and honors the space's
coefficient permutation. To request a subset, reorder points, or repeat a query,
use `Evaluate(queries, query_indices, functionals, coefficients, jet)`. In that
overload, output position `i` corresponds to point `query_indices[i]`; an empty
list requests no points. Functionals may repeat in either overload.
Combine the returned entries to form operators such
as `a*Δu + b*∂u/∂x + c*u`; the cubic RBF supports derivatives through order two.
Input and output must not overlap. An optional final
batch size (default 32) bounds local workspace. On rejection the call reports
the query's position in the request, point identity and reason, clears `jet`,
and returns `false` (diagnostics go to `mfem::err` unless redirected).

With `LocalRBFApproximation`, each accepted local matrix is factored once. For
each field component the kernel takes the first neighbor's value as `u_ref` and
solves `K a = [u_neighbors - u_ref; 0]`. Value requests add `u_ref` back;
derivatives act only on the differences and divide by the support scale once
per derivative order. A constant field therefore has exactly zero derivatives.
On CUDA/HIP the gather, solve, and evaluation run on device, and results stay
there until requested on the host. With an explicit tiled search, ordinary
direct queries also keep neighbor indices and coordinate normalization on the
device. Retry scheduling and solver status still use the host. No stencil
weights are computed or transferred.

Support selection uses the same geometric rank, condition and LU checks as
tabulation. The dual solve's weight residual and moment tests and its optional
weight-row report do not apply here. A nonfinite field result fails instead
of changing the support. The two routes agree to roundoff on the same support;
they need not accept identical supports at numerical limits. Repeated `Evaluate`
calls reuse an explicitly supplied search index, not neighbor lists, weights or
factorizations. Prefer `Tabulate` for many applications on fixed queries
or when a transpose is needed. Other families must explicitly provide a direct
evaluation method; there is no fallback that silently constructs weights.

### A basis shared by strong and weak forms

`common/point_space.hpp` declares the DOF layout, approximation family interface,
point space, local basis evaluation table, and basis operator. `PointSpace::Tabulate` stores
source-point indices (`E`) and one column of physical weights (`B`) per
requested functional. It preserves
query order, including repeated or off-node queries. The table can be shared
by scalar or replicated-vector spaces with the same point set and family,
even if their coefficient orderings differ. A `PointBasis` can be copied but
not replaced by assignment or emptied by moving from it, so its operators
retain their original dimensions and stencils. The operator borrows the space.
Custom integrators can use `PointBasis::Read` to access the same offsets,
source indices and weights in a fused kernel without constructing an operator.

```cpp
using F = StencilFunctional;
std::shared_ptr<const PointBasis> basis = trial.Tabulate(
   queries, query_indices, {F::Laplacian(), F::FirstDerivative(0)}, mfem::err, 32);
if (!basis) { return 1; }
PointBasisOperator laplacian(trial, basis, 0), dx(trial, basis, 1);
Vector values(laplacian.Height()), gradient(dx.Height()), residual(dx.Width());
laplacian.Mult(coefficients, values);  // strong: evaluate +Δu
dx.Mult(coefficients, gradient);
const int vdim = trial.GetVDim();
const real_t *density = measure.Read();
real_t *flux = gradient.ReadWrite();
mfem::forall(gradient.Size(), [=] MFEM_HOST_DEVICE (int query_component)
{
   flux[query_component] *= density[query_component / vdim];
});
dx.MultTranspose(gradient, residual);  // weak: x contribution to diffusion
std::unique_ptr<SparseMatrix> full = laplacian.Assemble();  // only if requested
```

Here `measure[q]` is supplied by the form (quadrature weight times conductivity);
it is **not** an interpolation weight. For isotropic diffusion sum the directional
contributions; different trial and test spaces can use their own tables at the
same integration sites. This is the `B E` / `Eᵀ Bᵀ` building block of partial
assembly, not a quadrature rule, boundary policy, or form-level assembly selector.
Neither `Mult` nor `MultTranspose` creates a sparse matrix.

For RBF weight tabulation, support setup and numerical checks still use host
data. Equal-size stencils assemble `P`
on the configured device; only stencils passing its spectrum check assemble `K` and
their right-hand sides. CPU and debug use LAPACK SVD, CUDA uses cuSOLVER
`Dgesvd` per matrix with shared workspace, and HIP uses rocSOLVER strided-batched
`dgesvd`. SVD operates on scratch storage. Rank and condition decisions run on
the configured device, with the same thresholds and growth policy on all backends.
Accepted systems feed the device LU directly, with one factorization for all
functionals. The original systems, right-hand sides and solutions are read back
for host residual/moment checks; retry scheduling and final table packing are
also host operations. Cached operator applications do not repeat this setup.

On a GPU build/node, run `meshfree --smoke rbf-setup --device cuda` or `--device hip`.
The matching CTest is `meshfree_rbf_setup_cuda` or `meshfree_rbf_setup_hip`.
It checks small and 100-by-100 spectra, support growth/rejection, and 2D/3D
off-node weights against independent host LAPACK solves. Double precision and
LAPACK remain required. GPU builds additionally link cuSOLVER or rocSOLVER and
rocBLAS. The debug backend checks memory access, not vendor SVD or GPU performance.

Local validation (2026-12-17): the 116 meshfree CTests passed in the serial
double/LAPACK build, including CPU and debug setup and the Poisson pilot. All
miniapp sources compiled with CUDA 12.6 (`sm_80`) and ROCm 6.4 (`gfx90a`).
These were object builds on a node without a GPU, not hardware runs or timings.
Memcheck with the system BLAS reported no memory errors or leaks. Its setup
run did not pass the `1e-200` scale case: Valgrind's x87 emulation lacks the
extended range used in the host distance calculation. This case passed natively.

### Two scalar and two vector spaces

These four spaces use one family of interpolants on two discretizations of
the same disk (double precision with LAPACK). The cloud generator takes the
inverse spacing; the approximation takes the physical spacing `h`:

```cpp
std::shared_ptr<const PointSet> coarse = GenerateUnitBallCloud(118, 2, 4);
std::shared_ptr<const PointSet> fine = GenerateUnitBallCloud(120, 2, 8);
std::shared_ptr<const PointApproximation> coarse_cubic = std::make_shared<LocalRBFApproximation>(1.0/4);
std::shared_ptr<const PointApproximation> fine_cubic = std::make_shared<LocalRBFApproximation>(1.0/8);

PointSpace pressure(coarse, coarse_cubic, 1, 2);
PointSpace temperature(fine, fine_cubic, 1, 3);
PointSpace velocity(coarse, coarse_cubic, 2, 4);
PointSpace displacement(fine, fine_cubic, 3, 5);
```

Pressure and temperature have different scalar bases because their source
sites differ, not because of the variable names or space IDs. For velocity
and displacement, a scalar shape `φ_j` gives one vector shape `φ_j e_c`
per component `c`. A 2D domain can carry three displacement components.
This is the component construction used with scalar elements in MFEM; it is
not an H¹-conformity claim. Intrinsic vector bases such as ND (tangential
DOFs) or RT (normal DOFs) would require vector-valued shapes and different
DOF functionals; increasing `vdim` does not supply them.

The `PointSpace` is not the field: the coefficients are a separate vector.
For example, sample the planar velocity `(x² + y, 3 − 2x + y²)` on the coarse
nodes, then interpolate both components at one off-node query:

```cpp
Vector coefficients(velocity.NumDofs());
for (int point = 0; point < coarse->Size(); ++point)
{
   const real_t *xy = coarse->Coordinates() + 2*point;
   coefficients[velocity.GetCoefficientIndex(point, 0)] = xy[0]*xy[0] + xy[1];
   coefficients[velocity.GetCoefficientIndex(point, 1)] = 3 - 2*xy[0] + xy[1]*xy[1];
}
PointSet query(121, 2, Array<std::uint64_t>({0}), Vector({0.125, -0.1875}));
auto ops = AssembleCollocationMatrices(velocity, query, Array<int>({0}),
                                       {StencilFunctional::Value()}, mfem::out);
Vector value(velocity.GetVDim());
if (!ops.empty()) { ops[0]->Mult(coefficients, value); }
```

The runnable example in `tests/point_space_tests.cpp` checks all four fields'
values and x-derivatives at three off-node queries with permuted coefficient and
query order. Run `meshfree --smoke point-space --device cpu`.

The optional arguments after the family are `vdim` (default 1), `space_id`
(default 0), and a coefficient permutation. The space's `PointDofLayout` uses
descriptors `{field=0, component, basis=0}` with `vdim > 0`. Each scalar space stores
one descriptor total, regardless of point count; `velocity` stores two.
Locally the components are contiguous at each point (`Ordering::byVDIM`),
unlike MFEM's default `byNODES`. An optional coefficient permutation changes
storage order, not the basis. Supply distinct space IDs when otherwise
identical DOFs must have distinct persistent identities.

### Standalone DOF layouts

For bookkeeping alone, use `PointDofLayout`, not a space without a family.
Its custom uniform constructor takes `points`, one shared field/component/basis
layout, optional `space_id`, and an optional coefficient permutation:

```cpp
Array<DofDescriptor> layout({DofDescriptor{7, 0, 11},
                             DofDescriptor{7, 1, 11}});
PointDofLayout dofs(points, layout, space_id);
```

It applies the layout to every point. Vector or enriched spaces supply one
descriptor per slot in the common layout, not per point.
Counts are inferred; a layout with `k` entries gives `k` DOFs per point in
point-major order. The layout is copied once and is also validated for empty
point sets. An empty layout gives zero DOFs at every point.

For nonuniform DOF layouts, define each kind of DOF once in the catalog. Each
point selects a layout: an ordered list of catalog indices. Points can share
that list without sharing coefficients. For example, these four points have
DOF counts `{1,2,1,0}`:

```cpp
Array<DofDescriptor> catalog({DofDescriptor{0, 0, 0},
                              DofDescriptor{0, 0, 1}});
Table layouts(3, 2);
layouts.Push(0, 0);
layouts.Push(1, 0);
layouts.Push(1, 1);
layouts.Finalize();
Array<int> point_layouts({0, 1, 0, 2});
PointDofLayout dofs(points, catalog, layouts, point_layouts, space_id);
```

Only **two descriptors** are stored, even when these layouts are reused by many
points. The expanded counts/descriptor constructor is removed: callers no longer
provide descriptors per DOF. Catalog entries must be unique; a layout cannot
repeat a descriptor index. Empty layouts and unused catalog/layout entries are
allowed, but all definitions are validated even when no points use them. Each
layout's slot order defines local DOF order; it need not follow catalog order.
Layouts use MFEM's `Table`, not nested STL vectors. Rows are copied without
sorting, and the table must have valid, initialized CSR storage. Use
`Table(0, 0)` for no layouts or `Table(1, 0)` for one empty layout; a
default-constructed, uninitialized `Table` is rejected.

All constructors accept an optional coefficient permutation after `space_id`,
e.g. `PointSpace(points, family, 3, 71, &coefficient_indices)`.
`dofs.CoefficientIndices()[local_dof]` is the corresponding coefficient-vector
index. Points sharing layouts still own independent DOFs. Catalog and layout
indices are storage references, not persistent identities: reordering their
definitions while updating the references preserves keys. Point and coefficient
reordering also preserve keys.

These bookkeeping operations live on `PointDofLayout` (`space.GetDofLayout()`
for a numerical space). A custom or enriched descriptor catalog alone does not
define basis functions; numerical spaces currently replicate a scalar basis
once per component. `Descriptor(local)` returns a read-only catalog entry. Every use
of that entry, even in different layouts, refers to the **same stored descriptor**.
`Key(local)` constructs the complete `DofKey` on demand from the space ID, owning
`PointKey`, and descriptor. It replaces the former `Keys()` array accessor:
there are no stored per-DOF key arrays or duplicate full-key lookup tables.
`FindLocal(key)` resolves the point, then searches its descriptor layout using
sorted integer indices shared per layout. With `D` catalog descriptors, `L`
layouts and `S` total slots across those layout definitions, descriptor storage
is `O(D)` and layout/lookup metadata is `O(L+S)`, independent of how many points
reuse the layouts. Point assignments and offsets scale with points; coefficient
indices scale with DOFs. The uniform constructor is the single-layout special
case and does not allocate per-point layout assignments. `NumDescriptors()` and
`NumLayouts()` report stored definition counts, including unused entries.

### Geometric supports

`search->Find(queries, query_index, options)` returns source-local indices in
exact Euclidean distance order (even for a box), breaking ties by persistent
source ID. `neighbor.distance_squared` is a floating-point approximation to
the physical squared distance and may be infinite. Do not use it to re-sort
the neighbors or decide boundary membership. On failure `neighbors` is empty;
inspect `failure` and `candidate_count`. For indices only, use a reusable batch:

```cpp
PointNeighborWorkspace scratch;
PointNeighborBatch batch;
search->FindBatch(*queries, Array<int>({0, 0}), options, scratch, batch);
const int slot = 1;
if (batch.NeighborCount(slot) > 0)
{
   const int nearest_source = batch.source_indices.HostRead()[batch.NeighborOffset(slot)];
}
```

Neighbor lists follow **input slot order**, including repeated query indices.
`NeighborCount(slot)` is zero on failure, even when `batch.candidate_counts[slot]`
is nonzero. Check `batch.failures` for the reason. Nearest uses fixed stride;
ball and box use offsets. Outputs belong to `batch`, not `scratch` or the search.
The original `FindBatch` is unbounded. To limit host memory, call
`FindBatchBounded` on the same search and query geometry. The default mode,
`PointBatchMode::All`, either returns the entire requested suffix or leaves the
previous result intact. For example, to consume **complete neighbor lists** incrementally:

```cpp
PointNeighborLimits limits;
limits.scratch_bytes = 64 * 1024;
limits.output_bytes = 256 * 1024;
PointQueryView view(*queries);
PointNeighborWorkspace workspace;
PointNeighborBatch page;
for (int first = 0; first < slots.Size(); )
{
   const auto status = search->FindBatchBounded(view, slots, options, limits,
                                                workspace, page, first, PointBatchMode::Prefix);
   if (!status.Ok())
   {
      mfem::out << "Cannot fit slot " << status.next_slot << ": scratch="
                << status.scratch_bytes << ", output=" << status.output_bytes << " bytes\n";
      break;
   }
   // Consume page before reusing it. Page slot local is for query slots[first + local].
   first = status.next_slot;
}
```

`slots` is the caller's original `Array<int>`; advancing a cursor does not copy
it or rebuild the source order. The FEM quadrature adapter offers the same
bounded call. Capacity rejection is distinct from a query that ran but failed
the geometric search criteria. On rejection the byte counts cover the attempted
prefix through the offending slot, not all the remaining queries.

Ball/box preflight counts exact hits without storing them. Nearest preflight
checks `k` and self eligibility without searching for or reserving `k` hits.
Only after the prefix fits does the search size the result and rank each query's
neighbors. This trades a second radius traversal for a predictable memory peak.
If a failed radius query has more hits than the prepared scratch can hold, the
fill pass rechecks query status instead of growing scratch just for diagnostics.

The two limits measure **host buffer capacity in bytes**. `scratch_bytes` covers
the workspace candidate buffer; `output_bytes` covers `source_indices`,
`offsets`, `candidate_counts`, and `failures` together. Capacity retained from
earlier calls counts, even if unused on this call. If lowering a
limit below retained capacity, start with a fresh workspace or result. The limits
are not a process RSS cap: inputs, shared source geometry/order, allocator and
stack overhead, custom traversal allocations, and device mirrors are excluded.
The bounded path does not store stencil weights or change the RBF default.

`SupportGraph::Build(queries, *search, options)` uses the
same selection but stores CSR columns in **persistent source-ID order**, not
distance order. It checks row counts before allocating the final columns, then
fills and sorts the rows in place. Nearest needs one search traversal per nonempty
row; ball and box traverse twice but do not stage full neighbor lists. A failed
build returns no graph. Caller-supplied CSR is still validated and copied. This
is not a hard memory limit: the entire requested graph must fit.

To measure the trade-off, build the optional `meshfree-graph-bench` target with
CMake or GNU make. From the miniapp directory run
`python3 benchmarks/support_graph.py /path/to/meshfree-graph-bench --memory`.
The driver checks each CSR row against scalar brute force. `--baseline` accepts
the same worker built against the previous implementation; `--memory` requires
glibc `memusage`. See the [host graph measurements](NEIGHBOR_SEARCH_PLAN.md#host-graph-materialization).

The supported shapes are:

| Kind | Selection about query `q` |
|---|---|
| `SupportKind::Nearest` | `count` nearest sources in Euclidean distance |
| `SupportKind::Ball` | Euclidean distance from `q` at most `radius` |
| `SupportKind::Box` | Maximum absolute coordinate difference from `q` at most `radius` |

Ball support is a disk in 2D and a ball in 3D. Box support is **axis-aligned**
in both dimensions: `radius` is the **half-width** on every axis, so each side
has length `2*radius`. Both select all sources inside the shape, ignoring `count`.

```cpp
SupportOptions options;
options.kind = SupportKind::Ball;
options.radius = real_t(0.5);
options.boundary = RadiusBoundary::Closed;
auto ball = SupportGraph::Build(queries, sources, options);
options.kind = SupportKind::Box;
auto box = SupportGraph::Build(queries, sources, options);
```

`RadiusBoundary::Closed` includes the boundary; `Open` uses a strict inequality
in the appropriate norm, excluding box faces, edges and corners. Radius must
be finite and nonnegative. A closed zero-radius shape includes all coincident
points; an open zero-radius shape is empty. All kinds use the same identity-based
allow/exclude/require-self policies. Nearest selection breaks distance ties by
ID; required self counts within `count` and takes precedence over coincident
nonself ties for membership, not for output order. For box membership and
KD-tree split pruning, if the computed axis distance rounds to the half-width,
an exact comparison decides whether the distance is below, at, or above it.
Nearest and ball searches compare squared Euclidean distances, not rounded
square roots. They use a common power-of-two scale so every coordinate and
radius has magnitude at most one. The fast comparison allows for rounding
in two sums of up to three squared differences: the error bound is 128 times
machine epsilon times the larger estimate, plus 128 times the smallest normal
`double` to cover underflow. Overlapping bounds trigger an exact comparison,
not an approximate tie.

The exact predicate expands `(from - to)²` using the original binary coordinates
as signed base-2²⁴ digits on a common exponent grid. At most four digits per
coordinate and three axes are needed for `float` or `double`; the products of
two digits and their signed sums fit in 64-bit bins. Propagating carries from
low to high yields the sign, including exact zero. This fallback is host-only
and needs no multiprecision library. Rotated boxes, unequal per-axis widths,
and per-query radii are not implemented.

`SupportGraph::Build` returns a `SupportSearchResult`: either a complete
graph, or a null graph with a search-specific reason (`InsufficientCandidates`,
`MissingSelf`, or `NonFiniteDistance`), failed-query index and persistent key,
and the eligible candidate count. That count is partial if distance evaluation
fails. These are recoverable outcomes for contract-valid inputs, allowing the
caller to report the failure or retry with a different search policy. A search
never silently shrinks the requested count or returns a partial graph. This
result contains no polynomial-rank or numerical-stencil acceptance diagnostics.

The data tests cover shared scalar/multifield layouts, reusable nonuniform layout
catalogs, descriptor-storage reuse across different layouts,
on-demand keys, stack/shared construction, copying/lifetimes, IDs above `2^53`,
storage permutations, variable DOF counts with empty points, geometric ties/self
policies, empty and rectangular graphs, recoverable search failures/retries,
and synthetic DOF/count overflow boundaries without oversized arrays. Invalid
contracts are tested in separate processes, not as recoverable data-test cases.
No graph construction performs polynomial rank tests or numerical support growth.

## Build, driver, and validation contract

The current configured checkout reports MFEM **4.10.1 development**, not a
validated selected stable release. It uses C++17, Release, double precision, and
MPI/PETSc/MUMPS/SLEPc/LAPACK ON; GSLIB/CUDA/HIP are OFF. LAPACK is already enabled;
no LAPACK reconfiguration is needed as a prerequisite. Source the workspace
`set_up_local.sh` when configuring/building. Library configuration alone is not
miniapp test evidence.

The driver interface is:

```text
meshfree --smoke identity|lapack|mpi|data|fem-search|point-space|cloud|rbf-fd|rbf-setup -d|--device cpu|debug|cuda|hip
meshfree --smoke mpi --device cpu --expected-ranks 2
meshfree --problem poisson --device cpu
```

`--problem poisson` runs the refinement study instead of a smoke or contract
test; it requires double precision and LAPACK. The pilot uses the sparse
(`FULL`) representation. There is no form-level assembly-mode selector yet;
the basis itself can be applied directly or explicitly assembled.

The CMake integration provides an explicit `meshfree` target even with
`MFEM_ENABLE_MINIAPPS=OFF`. With testing enabled, the current MPI/LAPACK-enabled
double-precision configuration registers smoke/CLI tests, one Poisson pilot,
and isolated contract tests:

| CTest | Purpose |
|---|---|
| `meshfree_smoke_cpu` | CPU identity and transpose actions |
| `meshfree_smoke_debug` | Identity/transpose using the debug device; not GPU evidence |
| `meshfree_smoke_data`, `meshfree_smoke_data_debug` | Point sets, DOF layouts, and directed geometric graphs, including construction from device-read CSR inputs |
| `meshfree_fem_search_cpu`, `meshfree_fem_search_debug` | Reuse an H1 nodal source order on curved volume quadrature points; compare the full load vector to analytic tags before and after moving nodes |
| `meshfree_smoke_point_space`, `meshfree_smoke_point_space_debug` | Two scalar and two componentwise vector spaces: off-node values and derivatives, permuted coefficient and query order; nodal cardinality versus a non-interpolatory test family |
| `meshfree_smoke_cloud` | Geometry, identities, exact replay, and coordinate checksums for 24 regular/perturbed disk and ball clouds |
| `meshfree_smoke_lapack` | Tiny SVD/rank plumbing with a known spectrum; not production support acceptance |
| `meshfree_smoke_rbf_fd` | Value, gradient, Hessian and Laplacian reproduction; kernel, scaling and rejection checks; variable-coefficient advection–diffusion–reaction solve (double + LAPACK) |
| `meshfree_smoke_rbf_fd_debug` | Same stencil and sparse collocation tests with debug host/device memory tracking |
| `meshfree_poisson_pilot` | Reduced Dirichlet solves, independent true residuals, dense cross-check, and measured refinement rates |
| `meshfree_smoke_mpi_np2` | Two-rank initialization and expected-size check; no distributed support operations |
| `meshfree_reject_unknown_mode` | Expected failure for an unknown smoke selector |
| `meshfree_contract_*` | Invalid-input MFEM_VERIFY checks, including expected diagnostic context |

The contract tests use `--contract-case <name>` in dedicated processes without
MPI initialization. This test-only path selects MFEM's abort action and maps
`SIGABRT` to exit code 86 to avoid core files. The CMake harness requires both
that exit code and the expected MFEM verification message; an ordinary return,
unknown case, unrelated crash, or timeout does not pass.

LAPACK and MPI tests are conditional on those capabilities. Their absence must
not be reported as validation of the missing capability. Reproduction
commands, from the workspace root after build-system integration, are:

```sh
set +u
source ./set_up_local.sh
cmake -S mfem -B build
cmake --build build --target meshfree
HYDRA_LAUNCHER=fork HYDRA_RMK=user ctest --test-dir build --output-on-failure \
  -R '^meshfree_'
```

GNU make validation uses a separate output directory and absolute source/build
paths. The default executable is `meshfree`; `test-ser`/`test-par` use MFEM's test
helper. They exercise the smoke suite; isolated contract checks are registered
with CTest rather than adding a CMake dependency to GNU make testing:

```sh
workspace="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export HYDRA_LAUNCHER=fork HYDRA_RMK=user
mkdir -p "$workspace/build/meshfree-make-validation"
(
  cd "$workspace/build/meshfree-make-validation"
  make -f "$workspace/mfem/miniapps/meshfree/makefile" \
    MFEM_DIR="$workspace/mfem" MFEM_BUILD_DIR="$workspace/build" \
    MESHFREE_MPI_NP=2 meshfree test-ser test-par
)
```

Local-stencil validation (2026-12-16): all 104 serial meshfree CTests passed
in both the MPI-OFF and MPI-enabled builds (two-rank initialization excluded
in the latter). GNU make passed its six serial smokes. The debug-device run
also passed; those logs predate the batched weight solver. See `build/meshfree-rbf-fd-*.log`.

Cloud-generator validation (2026-12-16): all 99 serial CTests passed in the
MPI-OFF build; the same 99 passed in the MPI-enabled build with the two-rank
initialization test excluded. GNU make passed all five `test-ser` smokes.
All 24 cloud cases also passed on the debug device; serial CPU Valgrind
reported zero errors and no leaks. Logs are in `build/meshfree-point-cloud-*.log`.

Foundation results recorded on 2026-12-15 (before cloud generation was added):

| Configuration/gate | Current evidence/status |
|---|---|
| Current 4.10.1 development, MPI/LAPACK ON, CMake | Build passed; all 94 focused CTests passed: 6 smoke/CLI tests and 88 contract tests |
| Current MPI-enabled build, two-rank initialization | Passed with exactly 2 ranks; wrong expected size also rejected; no distributed numerical claim |
| GNU make against the current MPI-enabled build | Separate executable built; `test-ser` passed 4 smokes, `test-par` passed those 4 plus MPI |
| MPI-OFF, LAPACK ON, CMake | Separate library/miniapp build passed; all 93 applicable CTests passed: 5 smoke/CLI tests and 88 contract tests; MPI mode rejected |
| Serial data validation | 211/211 positive/recoverable checks passed on CPU and debug; CPU Valgrind reported zero errors and no leaks |
| Selected stable MFEM release | No stable version selected/validated by this work |
| CUDA and HIP | Disabled/unvalidated; each requires its own build and actual hardware run |
| MFEM core `KDTree` radius overloads | The 2026-12-15 compile probe failed; it did not test the miniapp's `PointNeighborSearch::Method::KDTree` |

GNU make and CMake results must be reported separately. A no-LAPACK production
numerical builder remains unavailable until an explicitly selected rank-revealing
alternative is tested. Debug-device execution is not CUDA/HIP validation.

The genuine MPI-OFF configuration was built with:

```sh
cmake -S mfem -B build/meshfree-serial-validation \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ -DCMAKE_CXX_STANDARD=17 \
  -DMFEM_USE_MPI=OFF -DMFEM_USE_METIS=OFF -DMFEM_USE_PETSC=OFF \
  -DMFEM_USE_MUMPS=OFF -DMFEM_USE_SLEPC=OFF -DMFEM_USE_LAPACK=ON \
  -DLAPACK_LIBRARIES="$PETSC_DIR/lib/libopenblas.so" \
  -DBLAS_LIBRARIES="$PETSC_DIR/lib/libopenblas.so" \
  -DMFEM_ENABLE_MINIAPPS=OFF -DMFEM_ENABLE_EXAMPLES=OFF \
  -DMFEM_ENABLE_TESTING=ON
cmake --build build/meshfree-serial-validation --target meshfree --parallel 32
ctest --test-dir build/meshfree-serial-validation \
  -R '^meshfree_' --output-on-failure
```

Current constructor and support-shape API evidence is retained in
`build/meshfree-support-shapes-ctest.log`,
`build/meshfree-support-shapes-serial-ctest.log`,
`build/meshfree-support-shapes-make-test-ser.log`,
`build/meshfree-support-shapes-make-test-par.log`,
`build/meshfree-support-shapes-data-debug.log`, and
`build/meshfree-support-shapes-valgrind.log`. That suite contained 211
positive/recoverable checks and 88 subprocess contract tests. Catalog checks
verify descriptor-address reuse across points and different layouts, including
1,024 nonuniform points storing only two descriptors. Tests cover uniform/catalog
key equivalence, key/lookup round trips, independent point/catalog/layout/slot
permutations, copied inputs, empty layouts, and zero-DOF points. Contract tests
reject duplicate catalog entries, repeated or invalid descriptor references
within layouts, invalid point assignments, and invalid unused definitions
(also with empty point sets).
They also check coefficient permutations, invalid local DOF indices, uniform
count/product/offset overflow, and actual catalog-constructor prefix overflow
using compact metadata rather than allocating oversized DOF arrays.
MFEM-style constructor tests cover scalar/vector defaults, point-major component
ordering, shared descriptor storage, equivalence with explicit layouts,
full-width space IDs, copied coefficient permutations, and empty point sets.
Table tests preserve row-slot order and independently copied offsets/indices;
negative cases reject uninitialized or malformed CSR. Nonpositive vector
dimensions and overflowing vector sizes are rejected before layout allocation.
Support-shape tests distinguish balls from axis-aligned boxes in 2D and
3D, using translated queries and interior, face, edge, corner, and exterior
points. They exercise open/closed and zero-radius supports, self identity and
coincidence, independent query/source permutations, empty sets, extreme finite
coordinates, and Euclidean nearest-neighbor selection.
Invalid box radii, boundary policies, and inconsistent required-self
coordinates are rejected, including invalid radii with empty point sets.
Ownership checks cover stack construction, independent copies of
point/layout/CSR storage, survival beyond original objects' scope, and release
when the last shared owner is destroyed. Compile-time checks reject assignment
that could invalidate dependent indices. Identity checks also cover equal
integer IDs in different namespaces and reordered/filtered point sets.
During the earlier point-key refactor, one initial run timed out in
`meshfree_contract_space_snapshot` (now named `meshfree_contract_space_points`);
the isolated
recheck (`build/meshfree-pointkey-contract-recheck.log`) and complete rerun
passed without code or timeout changes. The initial output is retained in
`build/meshfree-pointkey-ctest.log`.
The sandbox blocked MPI launcher sockets; the passing MPI runs used an
unrestricted local launcher with `HYDRA_LAUNCHER=fork HYDRA_RMK=user`.
These settings are specific to
the local MPICH/Hydra installation, not a portable replacement for site launch
policies. The recorded results cover the meshfree checks, not the full MFEM
regression suite.

## RBF-FD baseline

### Building stencils at a query point

`common/local_rbf.hpp` provides the local cubic RBF family in **double precision
with LAPACK**. Select `LocalRBFApproximation` when constructing the space. The
search caches its coincident-source check; RBF-FD rejects duplicate source
coordinates. Pass **spacing `h`**, not the inverse spacing
accepted by the generator. Request the functionals you need together so that
they share a support search, conditioning checks and one local LU solve with
multiple right-hand sides:

```cpp
std::shared_ptr<const PointSet> points = GenerateUnitBallCloud(1, 2, 4, 17);
using F = StencilFunctional;
PointSpace space(points, std::make_shared<const LocalRBFApproximation>(0.25));
std::unique_ptr<PointBasisEvaluator> basis = space.CreateEvaluator(
   {F::Value(), F::FirstDerivative(0), F::Laplacian()});
PointBasisWeights at_query = basis->ComputeWeights(*points, query_index);
if (at_query.Accepted())
{
   Vector samples(at_query.source_indices.Size()), jet(at_query.weights.Width());
   for (int support_slot = 0; support_slot < samples.Size(); ++support_slot)
   {
      samples[support_slot] = coefficients[space.GetCoefficientIndex(at_query.source_indices[support_slot])];
   }
   at_query.weights.MultTranspose(samples, jet); // u, ∂u/∂x, +Δu, in that order
}
```

`weights(support_slot, functional_index)` is the physical weight for source
`source_indices[support_slot]` and the requested functional at `functional_index`.
`Value()` interpolates at the query, which need not be a source node.
`FirstDerivative(i)` and `SecondDerivative(i,j)` select Cartesian gradient
and Hessian components (zero-based axes); `Laplacian()` is **`+Δ`**.
`source_indices` address points in this exact source layout, not local DOFs,
coefficient indices or persistent IDs. Keep each index paired with its weights.
Do not substitute `SupportGraph::Columns()`: even when membership is identical,
graph rows are sorted by ID, not in the order of the RBF weights.
A different `PointSet` may provide the query coordinates. A
matching namespaced identity must have identical coordinates. Off-node queries
need no source identity. All source attributes are eligible.

`at_query.failure` is empty on success. On rejection it explains the failure,
including the zero-based functional index when a specific column failed; no
partial indices or weights are returned. To inspect how RBF-FD chose its
support, pass an optional report callback when constructing the family:

```cpp
auto report = [](const PointBasisWeights &at_query, const std::vector<LocalRBFAttempt> &attempts)
{
   const auto &last = attempts.back();
   mfem::out << at_query.query.point_namespace << ':' << at_query.query.id << " attempts="
             << attempts.size() << " final=" << LocalRBFFailureName(last.failure) << '\n';
};
auto family = std::make_shared<LocalRBFApproximation>(0.25, report);
```

The callback runs once per evaluated query, after success or final rejection.
Each attempt includes the support size, search and scaling radii, selected IDs
in `at_query.source_namespace`, both ranks/condition estimates, moment and backward
errors, and a typed failure reason. Duplicate-input diagnostics identify the
offending pair. Without a callback the same numerical checks run, but no
per-query history or selected-ID list is collected. The Poisson pilot uses this
callback for its summary; generic collocation does not inspect RBF-FD reports.

RBF-FD makes one `FindBatch` request per non-rejected point-space batch
for up to `4M` nearest sources per query. It tests
successively larger prefixes of that neighbor list; it does not search or rank
the sources itself. Exact ordering can distinguish neighbors with identical
`distance_squared` approximations. Each attempt computes its physical scale
from the farthest source in that prefix, not from unused candidates. Only
when reporting, RBF-FD starts
`search_radius` at `2h` and doubles it until an exact closed-ball test includes
the farthest selected source. The ball encloses the stencil; it can also
contain sources not selected for it.

`meshfree --smoke rbf-fd` tests every row of regular and seed-17 disk/ball
clouds at all four reference spacings for Laplacian reproduction. Separate on-
and off-node 2D/3D tests check value and Cartesian derivatives through order
two against ordinary cubics. A fourth difference of five translated cubic
kernels cancels the polynomial multipliers and checks each RBF right-hand
side independently. Other cases check permutations, translation/dilation,
numerical growth and diagnostic failures, including rejection of an entire
batch when only its second column is unrepresentable.
The numerical test does not use held-out seed 41.

On the local double-precision CPU run, all **23,458** pilot rows passed. The
maximum absolute errors over physical cubic monomials were `7.25e-13` in 2D
and `7.82e-10` in 3D. The largest scaled moment error was `4.00e-11` (limit
`1e-10`); the largest relative backward error was `1.45e-17`. No cloud row
needed growth. A deliberately collinear initial support did: 20 nodes failed
polynomial rank and 30 succeeded. Per-cloud results are in the workspace log
`build/meshfree-rbf-fd-pilot.log`; no thresholds were adjusted for these runs.

### Kernel, supports, and boundary candidates

Use \(\phi(r)=r^3\) and all total-degree-three polynomials. For dimension \(d\),
\(M=\binom{d+3}{3}\): 10 terms in 2D and 20 in 3D. Start with \(n=2M\) selected
sources (20/40), then try \(3M\) and \(4M\) on numerical-quality failure. These
counts are heuristic capacities, not proofs of unisolvency.

For each query, apply the following policy:

1. Eligible candidates are **all interior and boundary source nodes**.
   There is no boundary-only filter or fixed boundary/interior quota.
   No exterior/ghost nodes are introduced in this serial baseline.
2. Use the ordered nearest candidates returned by `PointNeighborSearch`.
   For a query that references an actual source identity, include self exactly
   once; never infer identity from local index or coordinate equality. An
   off-node query has no invented self node. Coincident
   distinct source nodes are invalid for this numerical baseline.
3. Test the selected stencil numerically. On failure, try the next count. If a
   requested count exceeds the total source count, report insufficient candidates rather
   than silently reduce the count. Failed checks at the \(4M\) cap produce an
   explicit diagnostic failure, not a usable stencil.

In particular, a boundary-adjacent or boundary-centered stencil that lacks
ambient polynomial rank must grow or fail explicitly. Merely including some
interior points does not certify rank. Do not silently lower degree, drop
constraints, truncate singular values to manufacture weights, or relabel a
failed polynomial stencil as accepted. Use the RBF-FD report to inspect
query/source IDs and the reason each attempted support was rejected.

### Coordinate scaling, rank, and factorization

For each selected stencil center \(x_c\), set
\(\rho=\max_j\|x_j-x_c\|\), \(\xi_j=(x_j-x_c)/\rho\), and
\(p_\alpha(\xi)=\xi^\alpha/\alpha!\). Reject nonfinite data or zero radius. Use
isotropic scaling and this fixed polynomial normalization; do not independently
rescale thin coordinate directions or normalize small polynomial columns in a
way that hides geometric degeneracy.

With \(P_{j\alpha}=p_\alpha(\xi_j)\) and
\(\Phi_{ij}=\|\xi_i-\xi_j\|^3\), use the augmented system

\[
K=\begin{bmatrix}\Phi&P\\P^T&0\end{bmatrix}.
\]

Solve for value/derivative-functional weights in scaled coordinates and multiply
weights for a derivative of order \(s\) by \(\rho^{-s}\). In particular, gradients
and normal derivatives scale by \(\rho^{-1}\), Laplacians by \(\rho^{-2}\).
Boundary normals on the unit circle/sphere are the outward unit position vectors.
`ComputeWeights` reuses the local factorization across the requested right-hand sides.

The production rank rule is distinct from a tiny LAPACK smoke cutoff. Require
\(n\ge M\), finite singular values, and \(\sigma_{\max}(P)>0\). With
\(\epsilon\) the machine epsilon of `mfem::real_t`, define

\[
\tau_P=100\epsilon\max(n,M)\sigma_{\max}(P),\qquad
\sigma_k(P)>\tau_P\quad\text{for all }k=1,\ldots,M.
\]

Use explicit singular-value comparisons. MFEM `DenseMatrix::Rank(tol)` counts
singular values **greater than or equal to an absolute tolerance**
(`mfem/linalg/densemat.cpp:1250`); `Rank(0)` is not this production test. The factor
100 is a proposed conservative roundoff margin, not a mathematical rank theorem.
Numerical rank and conditioning rejection must be reported separately. Apply the
analogous relative test to the \((n+M)\)-square matrix \(K\) when weights exist.

Use SVD diagnostics, then pivoted LU for an accepted augmented system: no normal
equations, Cholesky assumption, or explicit inverse. Distinct nodes and full
polynomial rank give exact-arithmetic local invertibility for this cubic PHS;
they do not ensure good floating-point conditioning or global PDE stability.
A successful pivoted LU cannot replace the conditioning or post-solve residual checks.

For a site `xi` relative to the query, set `r = |xi|`. The RHS applies the
functional to `|x - xi|³` at `x = 0` and to each normalized monomial there:

| Functional | Kernel RHS | Monomials with RHS one (all others zero) |
|---|---|---|
| Value | `r³` | constant |
| `∂i` | `-3 r xi[i]` | linear in axis `i` |
| `∂ij` | `3 (δij r + xi[i] xi[j]/r)` | `x_i²/2` for `i=j`, otherwise `x_i x_j` |
| `+Δ` | `3 (d+1) r` | each pure normalized quadratic |

All four kernel actions are zero at a coincident site, including the Hessian
by continuity. The builder uses values-only SVD (host LAPACK, cuSOLVER or rocSOLVER)
with per-stencil nonconvergence reporting, then MFEM's device-callable
`kernels::LUFactor` and `kernels::LUSolve` for the batched weights. It
also rechecks the moments after converting the scaled solution to physical
weights; unrepresentable weights are not returned.

### Implemented reference clouds

`common/point_set.hpp` provides `GenerateUnitBallCloud(point_namespace, dimension,
inverse_spacing, optional_seed)`. It returns a `std::shared_ptr<const PointSet>`
ready for `PointSpace` or `SupportGraph`. For example:

```cpp
auto disk = GenerateUnitBallCloud(1, 2, 4);      // regular disk, h = 1/4
auto ball = GenerateUnitBallCloud(2, 3, 12, 17); // perturbed ball, h = 1/12
```

`inverse_spacing` is the positive integer number of **interior lattice intervals
per unit length** along each axis, not the number of points to generate. Write
\(m=\texttt{inverse\_spacing}\); the nominal spacing is \(h=1/m\). In the disk
example, `4` gives `h = 0.25` and produces 29 interior points and 26 boundary
points. Using `8` halves the spacing to `0.125`. The spacing describes the
regular interior lattice: after perturbation, or along the boundary, neighboring
points need not be exactly \(h\) apart.

The generator visits integer lattice sites in
lexicographic axis order and accepts exactly those with squared norm at most
\((m-1)^2\). It appends equally spaced circle nodes starting at `(1,0)` in 2D,
\(N_B=\lceil2\pi m\rceil\); in 3D it appends golden-angle sphere nodes with
\(N_B=\lceil4\pi m^2\rceil\),
\(z_j=1-2(j+1/2)/N_B\), \(\theta_j=\pi(3-\sqrt5)j\), and
\((x_j,y_j)=\sqrt{1-z_j^2}(\cos\theta_j,\sin\theta_j)\).
IDs start at zero and follow this construction order. Interior and boundary
attributes are `CloudInterior` (1) and `CloudBoundary` (2). Changing the seed
does not change IDs, tags, or boundary positions. Use distinct point namespaces
for unrelated resolutions/geometries. Invalid dimensions, nonpositive `m`, or
a bounding lattice plus boundary that exceeds MFEM's coordinate capacity are
rejected before allocation.

Without a seed the interior coordinates are `index/m`. With a seed (including
zero), SplitMix64 starts at that seed and advances once per accepted interior
coordinate, in x/y[/z] order. Let `tick` be the high 32 bits of the output minus
`2^31`, and `scale = 10 * 2^31`. The stored coordinate is
`(index*scale + tick) / (m*scale)`, divided in binary64 then cast to `real_t`.
This fixes the random-bit mapping and bounds each axis perturbation by `0.1h`.

Run `meshfree --smoke cloud` to print counts and coordinate checksums at
`m = 4, 6, 8, 12` for both dimensions, unperturbed and with seeds 17 (pilot)
and 41 (held out). `tests/cloud_tests.cpp` records all 24 reference checksums.
They use FNV-1a 64 over each coordinate in point-major order: cast to binary32,
multiply by `2^20`, round to nearest integer (ties away from zero), then encode
as four little-endian bytes. Quantization avoids making a cross-platform
claim about the last bits of `sin` and `cos`; a separate check compares all
coordinate bytes on repeated generation in the same build. These are geometry
checks only, not pilot or acceptance PDE runs.

### Reusing the sparse operators

`AssembleCollocationMatrices` in `common/collocation.hpp` returns an owning
`mfem::SparseMatrix` per requested scalar functional, **in request order**.
With `m = trial.GetVDim()`, row `r*m + c` evaluates component `c` at query
`row_points[r]`; columns use `trial.GetCoefficientIndex(source, c)` even for a
permuted trial space. Thus each matrix has `row_points.Size()*m` rows and
`trial.NumDofs()` columns. The evaluator builds one scalar stencil per
query, and all components share it. Vector divergence or curl would still
require combining component derivatives. The assembler does not choose the
family, boundary conditions, coefficients, or PDE signs.

For example, the regression test solves `2u + b(x,y) ∂ₓu − Δu = f`, with
`b = 1 + y/4` and nonzero Dirichlet data. Given `velocity` sampled in **query
row order**, these are the only problem-specific matrix operations:

```cpp
using F = StencilFunctional;
auto ops = AssembleCollocationMatrices(trial, queries, row_points,
           {F::Value(), F::FirstDerivative(0), F::Laplacian()}, out);
if (ops.empty()) { return false; } // a rejected row; no partial matrices
ops[1]->ScaleRows(velocity);
std::unique_ptr<SparseMatrix> transport(Add(2, *ops[0], 1, *ops[1]));
std::unique_ptr<SparseMatrix> rows(Add(1, *transport, -1, *ops[2]));
auto system = ReduceDirichletSystem(*rows, free_dofs, prescribed, rhs);
```

Likewise, a normal derivative is the sum of first-derivative matrices weighted
row by row by the supplied normal components. Row scaling gives a coefficient
**times** a derivative; it does not differentiate the coefficient. The same
matrices can be kept unscaled and applied separately in a nonlinear residual.
For example, with value matrix `V` and Laplacian `L`, `−Δu + u³ − f` becomes
`−L u + (V u)³ − f` at the queries (pointwise cube). No weak form or nonlinear
solver is implied by assembly.

### Manufactured Dirichlet Poisson pilot

Solve \(-\Delta u=f\) using nodal trial unknowns and interior collocation rows,
with exact Dirichlet data at boundary nodes. Eliminate prescribed values and use
\(A_{II}u_I=f_I-A_{IB}g_B\). Choose
\(u=\exp(a\cdot x)\), \(a=(1,1/2)\) or \((1,1/2,1/3)\),
\(f=-\|a\|^2u\), and \(g=u|_{\partial\Omega}\). Nonzero boundary data exercise
the lifting. There are no PDE rows at boundary points. In particular the 3D
problem is **in the ball**, not a surface PDE on the sphere.
Neumann PDE solves and rectangular residual-minimization solves are deferred.

The pilot uses GMRES with restart 50, one-step row-\(\ell_1\) scaling, relative
tolerance \(10^{-12}\), and a cap of 2,000 iterations. MFEM provides restart
control and `DSmoother::L1_JACOBI` (`mfem/linalg/solvers.hpp:660`,
`mfem/linalg/sparsesmoothers.hpp:101`). Independently recompute the true residual:
preconditioned GMRES monitors a preconditioned residual
(`mfem/linalg/solvers.cpp:1172`). Each coarsest solve is also checked against
pivoted dense LU (maximum difference below \(10^{-9}\)). Each level is solved
again at \(10^{-14}\) to check that algebraic error is small compared with
discretization error. Neither the matrix nor its sparsity is assumed symmetric.

The Poisson driver requests only `StencilFunctional::Laplacian()` on its
interior points and multiplies that matrix by `-1`. `ReduceDirichletSystem`
takes the coefficient indices of the free trial DOFs, keeps their columns in
the supplied order, and subtracts prescribed-column contributions from the RHS. It does not use
`SparseMatrix::EliminateRowCol`, which requires reciprocal sparsity. Source
attributes have no role in either function; the pilot interprets its own cloud
tags. The independent cubic patch checks `Δ(x³+xy²+y³+1) = 8x+6y` off node
under point/row/coefficient reordering and checks an on-node nonzero Dirichlet lift.

Report interior nodal RMS and maximum solution errors, boundary enforcement
error, and the exact-solution stencil defect, including boundary-adjacent rows.
Nodal RMS is not continuous \(L^2(\Omega)\). Report rates against nominal \(h\),
plus point counts, minimum separation, sampled fill distance, support radii,
growth counts, scaled weight norms, and conditioning. Polynomial reproduction
through degree three gives local Laplacian consistency \(O(\rho^2)\) for smooth
functions **if scaled weight norms remain uniformly bounded**. A global solution
rate additionally requires discrete stability; this baseline does not prove it.

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 build/miniapps/meshfree/meshfree --problem poisson`
from the workspace root. Each line reports the two solves, nodal errors, the
defect on exact values (including the maximum over interior rows with boundary
neighbors), and support/geometry diagnostics. Minimum separation is the minimum
pair distance; sampled fill is the largest nearest-node distance among the first
4,096 Halton box samples (bases 2, 3[, 5]) that lie in the domain, not an exact
fill distance. The following are measured **pilot** results, not seed-41 results:

| Cloud | Interior RMS at `h=1/12` | Interior max at `h=1/12` | Fitted RMS rate | Fitted max rate |
|---|---:|---:|---:|---:|
| Disk, regular | 2.29e-4 | 3.86e-4 | 1.666 | 1.638 |
| Disk, seed 17 | 2.41e-4 | 3.99e-4 | 1.730 | 1.683 |
| Ball, regular | 1.99e-4 | 3.86e-4 | 1.878 | 1.695 |
| Ball, seed 17 | 2.13e-4 | 4.18e-4 | 1.856 | 1.695 |

Both errors decreased across `h=1/4, 1/6, 1/8, 1/12`; rates fit the final
three levels in log-log space. On this CPU build the worst true relative
residual was `1.96e-12`, boundary error was zero, and no row needed growth.
Per-level output is in the workspace log `build/meshfree-poisson-pilot.log`.
With space-selected approximations, all 114 serial meshfree CTests passed in both
the MPI-off and MPI-enabled builds (two-rank initialization excluded). GNU
make `test-ser` passed all eight runs. The debug device checked the derivative
matrices and the advection–diffusion–reaction solve; the Poisson refinement
pilot itself is CPU-only.

### Pilot calibration versus acceptance

The local builder enforces the first three double-precision limits below. The
Poisson pilot checks the residual, algebraic error and convergence targets.
The point-space smoke compares sparse and cached-basis actions and transposes,
and checks weak diffusion against an analytic bilinear pairing. Diagonal
equivalence and held-out numerical acceptance are pending:

| Diagnostic | Proposed pilot threshold |
|---|---|
| Polynomial and augmented conditioning | \(\kappa_2(P)\le10^8\), \(\kappa_2(K)\le10^{10}\); otherwise grow or fail |
| Scaled polynomial moments | \(\|P^T\widehat w-\ell_P\|_\infty/\max(1,\|\ell_P\|_\infty)\le10^{-10}\) |
| Local solve backward error | \(\|Kz-b\|_\infty/(\|K\|_\infty\|z\|_\infty+\|b\|_\infty)\le100(n+M)\epsilon\) |
| Sparse/stencil actions, transposes, diagonals | Norm-scaled disagreement \(\le10^{-12}\) |
| True PDE residual | \(\|b-Au\|_2/\|b\|_2\le10^{-10}\) for the nonzero manufactured RHS |
| Algebraic error isolation | Tightening the solve changes the solution by less than 1% of discretization error in each reported norm |
| Solution convergence | Decreasing RMS/maximum errors and fitted log-error/log-\(h\) slopes at least 1.5 over the final three levels |

Here \(\ell_P\) is the scaled polynomial functional RHS and \(z\) contains weights
and multipliers. A zero backward-error denominator passes only for an exact zero
residual. For action agreement use \(\|A\|_\infty\|x\|_\infty\) as scale;
for transpose actions use \(\|A^T\|_\infty\|y\|_\infty\), for the transpose
identity use \(\|y\|_1\|A\|_\infty\|x\|_\infty\), and for diagonals use
\(\|A\|_\infty\). Use nonzero test vectors and an exact-zero check if the scale
vanishes. Test translation/dilation scaling and local-renumbering invariance,
including radius ties and support growth. Reject duplicate, collinear/coplanar,
surface-only, and sufficiently ill-conditioned numerical cases explicitly.

Calibrate on pilot data before freezing acceptance tolerances; record all changes
and reasons and rerun affected pilots. If levels are not asymptotic, extend the
pilot rather than claim a rate from inadequate evidence. Freeze method settings,
precision, generator, tolerances, and levels before held-out acceptance runs; do
not tune to seed 41 or redefine a failed acceptance run as a pass. The slope floor
is an empirical candidate, not a promised global second-order rate. Foundation
smokes cannot satisfy these later numerical gates.
