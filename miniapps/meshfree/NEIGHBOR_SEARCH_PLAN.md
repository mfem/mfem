# Reusable neighbor searches on CPU and GPU

**Status:** The miniapp implements the host batch API, the [reusable axis
order](#first-implementation-pr), [FEM queries and sources](#fem-and-meshfree-adapters),
and [opt-in host batch memory limits](#residency-lifetimes-and-byte-limits).
The first [tiled brute-force increment](#2-implement-tiled-brute-force-and-connect-the-gpu-path)
covers unbounded nearest batches and direct RBF evaluation. Its CUDA/HIP hardware
correctness and transfer-profiling gate is **deferred, not passed**. The
[sorted uniform grid](#3-add-the-sorted-uniform-grid--first-spatial-index) and
[Morton LBVH](#4-add-the-morton-lbvh--second-spatial-index) are available on the
host; the [host RBF reuse comparison](#host-rbf-reuse) measures when their standalone
builds pay off. The LBVH and an [aligned prefix grid](#shared-host-morton-order)
can also share a single source sort; the [host comparison](#host-morton-sharing)
separates the saved build work from grid query time. The
[mixed RBF/graph benchmark](#adding-a-grid-to-an-rbf-tree) measures whether a
second view pays for itself when a tree already serves RBF evaluation.
Device spatial indices, GPU radius/box search, and strict device byte budgets
remain future work.
Build once for immutable source geometry and reuse
the search for different query sets, fields, and calls to `Evaluate`, `Tabulate`,
or `SupportGraph::Build`. Reuse the index, **not** neighbor lists or stencil weights.
Keep the current host brute force as the correctness oracle and the host KD-tree
as a performance reference. Do not change the default based on an assumed winner.

## What is built once?

Make the **sorted source order** an immutable, explicitly shareable object, not
an implementation detail that disappears at the end of a grid or tree build.
The following lifetimes guide the miniapp design; they are not MFEM core APIs:

| Lifetime | Retain | Do not retain |
|---|---|---|
| Source geometry snapshot | Physical coordinates, identity/namespace and a stable source-local numbering; an owner or immutable snapshot contract | Field coefficients, DOF maps, queries |
| Source order (optional) | Spatial key specification, `sorted_slot -> source_local` permutation and snapshot handle; sorted Morton keys, or axis keys on demand | Unsorted keys, sort temporaries, reordered copies of every field |
| Search method | A handle to the snapshot/order and only its own metadata: occupied-cell ranges or flat BVH nodes | Per-query top-k, stencil weights, a private copy of the shared order |
| Consumer/workspace | Bounded scratch and requested outputs for the current call; capacity may be reused | Mutable scratch inside the shared index or a global cache of all past searches |

Build the order explicitly for a source snapshot, then pass its handle to future
index constructors or retain the completed search. Changing query positions,
batch size, `k`, radius, self policy, field, coefficient ordering, or functional
does **not** regenerate keys or sort sources. Output indices always refer to the
original source numbering. Per-query distance ranking and graph row ordering are
still required; neither is the spatial source sort. Tiled brute force needs no sort.
Keep RBF's [coincident-source check](common/point_search.cpp) lazy and reusable
per snapshot, not per field or sort configuration. Equal Morton keys do not
prove coincident coordinates; coincident samples remain valid for geometric search.

A host prefix grid and LBVH share one fine `MortonSourceOrder`: the handle fixes
the snapshot, axis interleaving, quantization and ID tie convention. A coarser
grid forms occupied ranges from leading key bits without re-sorting. An arbitrary
physical cell width does not have that guarantee; `CreateGrid` builds a separate
order. Residency is separate: if another device needs the same
order, explicitly transfer the keys/permutation once rather than sorting again.
A change to geometry, identity, or local numbering produces a new snapshot and invalidates reuse for
that input; old handles still refer to the old snapshot. Do not reorder a mesh,
its DOFs or a `PointSet` in place to create a search order.

## 1. Establish the batch contract on the host

- Keep [`PointNeighborSearch`](common/point_search.hpp) as the meshfree adapter over
  a geometry-only implementation. Extend it with a build configuration
  that separates *method* from *execution backend*. Keep `SupportOptions` per
  query batch: changing `k`, radius, boundary, or self policy must not rebuild the
  index. Preserve existing factory overloads, scalar `Find`, and custom `Visit`
  implementations. An explicitly requested, unavailable GPU backend is an error.
- Host call: `search->FindBatch(queries, query_indices, options, workspace, result)`.
  Dispatch once on the host, not via a virtual call per GPU thread. Supply a
  default host implementation using the existing traversal so custom searches
  continue to work. The meshfree adapter retains the same source `PointSet`; the caller
  owns reusable scratch and output buffers. Do not share mutable scratch between
  consumers. Replacing or permuting the source set requires a new index.
- Preserve query-slot order, including repeated indices. Return source-local
  indices, failure reasons and diagnostic counts. Nearest uses fixed-stride
  storage; ball/box use offsets plus indices. Returned neighbor lists use exact
  Euclidean distance then persistent ID; graph rows use persistent ID. Preserve
  namespaced self policies, open/closed boundaries, and the first failing graph
  row with no partial graph. Check output sizes before narrowing to MFEM `int`.

### First implementation PR

Implemented on the host with `PointSourceOrder::Build` and
`PointNeighborSearch::CreateOrdered`: **two separately constructed searches use
the same prepared order**. The first key specification is an axis-first
lexicographic coordinate order, not a uniform grid or Morton code. The
acceptance checks are:

1. `CheckNeighborBatches` in [the data tests](tests/data_tests.cpp) compares
   default host `FindBatch` results with scalar brute-force `Find` for brute force,
   KD-tree and a custom `Visit`. It compares source-local indices, failure
   reasons and counts, including an exact tie and a missing self in slots
   `{2, 0, 2}`. It also reuses device-current output buffers across empty,
   failed, fixed-stride and ragged batches under the debug backend.
2. The [host axis order](common/point_search.hpp) retains `sorted_slot -> source_local`.
   Both searches traverse the same nonidentity permutation without storing a copy
   of the primary coordinates. `Keys()` caches that sorted copy on first access.
   Binding a copied snapshot or different axis
   fails. Default brute force needs no order; there is no implicit order cache.
3. `OrderedSearchEvaluation` in [the RBF tests](tests/rbf_fd_tests.cpp) compares
   the graph with brute-force CSR and weight-free value, derivative and Laplacian
   with brute-force weights. It changes `k`, query positions and coefficients,
   releases the graph-side search, then checks the surviving evaluator against
   an analytic quadratic. `SharedSearchEvaluation` also checks that `Tabulate`
   and `Evaluate` each dispatch one batch, not one call per query or retry.

**Merge gate:** Verify that consumers retain the same order object and reuse
its source-index array across batches and retries. Run `meshfree_smoke_data`
and `meshfree_smoke_data_debug`, plus
`meshfree_rbf_setup_cpu` and `meshfree_rbf_setup_debug` in a double/LAPACK build.
This tests ownership and numbering, not GPU performance or strict memory limits.
The bounded batch interface still uses the host even for a device search.

### FEM and meshfree adapters

Implemented on the host in [the FEM adapter](common/fem_point_search.hpp), with
`PointQueryView` feeding the same search traversal as keyed meshfree queries.
The common input is a
read-only view of physical points: count, space dimension, coordinate layout
and storage, and identity. Accept MFEM `Vector` with explicit `Ordering::Type`
(`byNODES` is component-blocked; `byVDIM` is point-interleaved), or a
`DenseMatrix(sdim, n)` with one point per column. A meshfree adapter uses the
original `PointSet` owner. An FEM caller need not construct a `PointSpace`.
Source IDs must be unique in their namespace; a mesh-local ordinal is an ID
only within its numbering epoch. Coordinate-only queries can use `Allow`;
`Exclude` and `Require` need keys. Query slot, source-local index and entity/DOF
number are distinct. There is no `Mesh`, weight, element map, or DOF map inside
the index. This is point search, not element containment or FE interpolation.

- **First FEM queries:** project `PositionVectorCoefficient(mesh.SpaceDimension())`
  into a vector `QuadratureFunction` on a volume `QuadratureSpace`. Keep
  `(element, iq)` and `Offset(element) + iq` in the adapter. A later device
  adapter can consume `GeometricFactors::X` using its `(nq, sdim, ne)` strides;
  do not reinterpret it as point-interleaved or retain pointers after mesh updates.
- **First FEM sources:** transform nodes of a conforming nodal H1 element; map
  with `GetElementDofs` and emit each shared scalar DOF once. Reject a shared DOF
  with multiple physical positions, such as a periodic seam. Gather vector
  components with `DofToVDof` **outside** search. See the [nodal extraction
  example](../../fem/kdtree.hpp). Do not treat RT/ND moments as point samples
  or merge DG traces by coordinate equality.
- **Invalidation:** live FEM adapters bind mesh identity, geometry/topology
  sequences and the relevant FE-space numbering or quadrature rule. A changed
  source rebuilds its snapshot and maps; a query-only change refreshes only
  queries. Require explicit dirty/rebuild notification for raw writes or
  renumberings not reflected by a sequence counter. Changing field values
  rebuilds neither. Never apply old local indices to a new numbering.

**Host acceptance test** ([CPU/debug smoke](tests/fem_search_tests.cpp)):
With two tagged source nodes at `(0,0)` and `(1,0)`,
use nearest queries on a separate curved mesh's volume quadrature points. Scatter
the tags into a scalar `QuadratureFunction` and assemble an H1 load vector with
`QuadratureLFIntegrator`. Compare the full vector to `DomainLFIntegrator` with
the same rule and analytic tags on either side of `x = 0.5` (sample both sides,
avoid ties). Repeat with permuted storage/query slots, both coordinate layouts,
and changed tags without rebuilding. Move a source: reject the stale live
binding, then rebuild and verify the new interface. No RBF oracle needed.

### Residency, lifetimes and byte limits

**Implemented host subset:** `FindBatchBounded` counts radius hits without
collecting them, checks wide sizes and separate workspace/output limits before
fill, and can return a prefix of complete neighbor lists for a caller-managed
cursor. A rejection leaves the prior result intact; repeat calls reuse the source index.
See the [usage example](README.md) and [batch tests](tests/data_tests.cpp).
Build-time, device-mirror, exact-replay and graph-construction budgets are
separate work; the original `FindBatch` and `SupportGraph::Build` remain unbounded.

**Why this API:** One-pass growth avoids counting twice, but detects an oversized
neighbor list only after storing its hits. Reserving for every possible hit
instead rejects sparse searches unnecessarily. Counting before filling uses the
actual neighbor counts. Returning an owned page and absolute next slot, rather than
invoking a callback with borrowed storage, lets FEM and meshfree callers consume
or retry a page using their existing `PointNeighborBatch` code.

- Preserve the lifetime of `PointSet::Coordinates()` and `Ids()`. For a device
  mirror, copy from those host views into independent MFEM-owned storage; a
  `MakeRef` or a `Memory` wrapping the same pointer is **not** a mirror. This
  applies to queries too; reuse the same snapshot when queries are the sources.
  Acquire kernel inputs with `Read`, full outputs with `Write`, partial updates
  with `ReadWrite`; use host accessors only at documented host boundaries.
  Scatter exact-replay corrections from compact staging on device; don't
  `HostWrite` a result containing neighbor lists already computed on the GPU.
- Start with serialized calls that complete before borrowed views or workspaces
  can be destroyed/reused. A prepared query snapshot must own its storage or
  retain a valid owner, never cache a borrowed address. Materialized results
  own their storage; a streaming neighbor list is borrowed only during the callback.
  Sharing an immutable index is not a promise of concurrent MFEM memory access.
- Set separate limits for build temporaries, query scratch and materialized
  output; account for all live allocations against host and device budgets.
  Include retained workspace capacity, old/new buffers during growth, and
  vendor scratch. Charge `N*(key_bytes + index_bytes)` **once** for one resident
  shared order, plus each live view's storage (occupied keys/ranges for a grid;
  links/bounds for up to `2*N-1` BVH nodes). Include simultaneous sort inputs,
  outputs and scratch in the build peak. Check `Q+1`, `Q*k`, `sum(counts)`, node counts, grid spans
  and byte products in wide arithmetic **before** scans, allocations, launches,
  or narrowing to MFEM `int`. Reject an impossible nearest request before
  reserving `k`; handle `k` beyond the fast kernel without truncation.
- For radius queries, provide a **count-only traversal** (including exact host
  replay) that does not collect hits. Preflight counts and peak bytes before
  filling. For scale: 16,384 all-hit queries by 16,384 sources need **1 GiB**
  for 32-bit indices alone. Stream bounded batches of complete neighbor lists
  for non-graph clients. If a single list doesn't fit, report its slot and required
  capacity; do not drop neighbors. A full graph needs its entire output budget:
  fill all offsets and columns of one fresh, privately owned `mfem::Table`, and publish only on success,
  without staging full-size columns and a canonical copy. Distinguish capacity
  errors from geometric search failures. The existing scalar `Find` is an
  oracle, not a bounded count or replay implementation.

**Gate:** Under `--device debug`, keep source and query pointers obtained before
upload, then read those same pointers after ordinary and replayed searches.
Test identical sets, device-current indices, batches mixing replayed and ordinary queries, and that a
second consumer growing its workspace leaves the first result intact. Inject
small byte limits and synthetic counts near `INT_MAX`: single oversized neighbor list,
oversized total, all-hit/all-replay, and successful reuse after rejection.

## 2. Implement tiled brute force and connect the GPU path

**First increment:** select `Method::BruteForce` with `Backend::Device` (active
CUDA/HIP) or explicitly `Backend::Debug` for MFEM memory-checked emulation.
`FindBatch` accelerates nearest with `SelfPolicy::Allow` up to `k=80`. Ambiguous
rankings replay complete query slots on the host. Direct RBF evaluation uses
the same source mirrors and selected neighbor lists. Scalar, bounded, radius,
and graph operations still run on the host. The hardware gate below is distinct
from debug execution and CUDA/HIP compilation.

The kernel ranks squared distances in double precision and retains the smallest
omitted distance as well as the best `k`. To accept a slot it must separate
every adjacent returned pair and the cutoff from the best omitted candidate.
For a 2D/3D squared distance there are at most three subtractions, three
products and two additions. The separation margin is `128*(epsilon*d + floor)`
for the larger estimate `d`; the absolute floor also covers underflow (including
float subnormal inputs flushed before conversion to double). Overflow or a gap
within the margin triggers exact replay, including persistent-ID tie breaking.
Ties strictly outside the cutoff do not, by themselves, require replay.

Use one snapshot-owned device representation of coordinates and IDs across
methods, not an upload per evaluator or index. Borrow already-resident MFEM
storage only with an immutable owner, compatible layout and no conflict with
promised host views; otherwise pack once. Prepare a reusable query geometry
view when queries repeat. Tiled brute force needs no spatial index: load blocks
of sources cooperatively, collect the best `k` per query, and avoid a dense
query-by-source distance matrix. Build the GPU path from these MFEM primitives:

| Operation | Reuse in this checkout | Missing piece or constraint |
|---|---|---|
| Storage and kernel launch | `Array`, `Vector`, `Memory`, [`forall_switch` / `forall_2D_switch`](../../general/forall.hpp) | Match `Read/Write(use_dev)` to dispatch. Only call vendor code for a compiled and active CUDA/HIP backend; debug is not GPU hardware. |
| Prefix sums and compaction | [`ExclusiveScan`, `CopyFlagged`](../../general/scan.hpp) | Existing GPU overloads use function-static scratch. For hard budgets add workspace/size-query overloads to the same algorithms; retain old signatures. Do not count hidden scratch as zero or promise independent streams. |
| Spatial key/index sort | Host stable sort; one backend wrapper following MFEM's CUDA/HIP dispatch conventions | No general stable device pair sort here. Use CUB/hipCUB radix **pairs** with checked temporary size. MFEM's host `SortPairs` is not stable, and `Array::Permute` consumes its working permutation. Keep vendor headers in a device-compiled translation unit. |
| Ragged output / graph | [`Table::SetDims`, `WriteI`, `WriteJ`](../../general/table.hpp) for final CSR | Count, scan wide counts with a terminal zero, fill disjoint lists, **then order** them. `Table::SortRows` sorts local numbers, not IDs. Use exact distance/ID for neighbor lists, ID alone for CSR rows; avoid a GPU sort on approximate distances. |

Stable radix sorting preserves input order, not persistent-ID order. Specify
the input tie convention and use sorted rank to distinguish identical Morton
codes inside the BVH. The backend's order is never a substitute for `Find`'s
exact result order. Use MFEM kernels for per-query ordering or bounded exact
replay; no generic segmented geometric sort is assumed.

For the strict-budget path, query temporary bytes first; reject insufficient
scratch before launch and **never grow it during execution**. Extend MFEM's
scan/flagged-compaction routines rather than duplicating them in meshfree. Keep
compaction input, flags, output and selected count disjoint. Account for host
sort temporaries too; a library stable sort is not automatically bounded by
the caller's buffer. Leave the legacy MFEM overloads available to other callers.

Use conservative distance bounds in every backend. If a comparison could change
membership, order, or pruning and cannot be certified on device, mark the **whole
query** and replay it with the exact host search. Do not just re-rank the GPU
shortlist: it may already have lost the winner. Resolve ambiguous radius counts
before finalizing offsets. Count and report these fallbacks, including any for
`k` beyond the initial optimized sizes; never silently truncate a neighbor list.

[`LocalRBFEvaluator::VisitSystems`](common/local_rbf.cpp) submits one
batch request for `min(N, 4M)` neighbors (`M` is the number of polynomial
terms; `4M` is 40 in 2D and 80 in 3D today). On GPU, keep indices, coordinate normalization,
and coefficient gathers on device for ordinary queries. Reuse prefixes for the
`2M`, `3M`, and `4M` attempts and all requested functionals. Keep numerical rank
and acceptance decisions in RBF, not the search. Adapt `SupportGraph::Build`
separately; only callers asking for a graph should materialize its CSR.

Choose the RBF batch size against **combined** peak memory: at `B=32`, `k=80`,
`M=20`, 32-bit source indices take 10 KiB, but just one double-precision batch
of augmented local matrices costs `B*(k+M)^2*8` = 2.44 MiB before solver scratch.
Use the existing `PointSpace` batch boundary and retain the current direct
coefficient gather from the fixed-stride neighbor indices in `ApplyInterpolants`.
Request indices only when RBF or CSR does not need distances.

**Gate:** On actual GPU hardware, compare neighbor lists and diagnostics with host brute
force and compare weight-free values and derivatives to the existing RBF tests.
Instrument one index build across calls and one neighbor selection per query
slot before retries, excluding recorded exact replays. Verify by profiling that
the ordinary direct path neither transfers neighbor lists to the host nor stores
weights. Measure remaining solver/status synchronizations separately.

## 3. Add the sorted uniform grid — first spatial index

**Implemented on the host:** `PointNeighborSearch::CreateGrid(sources, cell_width)`
builds the [index](common/grid_point_search.cpp) once and returns the existing
search interface. Cells use `floor(x / cell_width)` per axis, with origin zero.
The host sort groups source-local indices by cell, then persistent ID. Only occupied
keys and their ranges are stored, with `N` as the terminal offset. The grid is not
a Morton order and does not reuse the incompatible `PointSourceOrder` axis order.

Nearest seeds the query cell and expands until there are `k` eligible sources.
It then searches the remaining reachable cells, jumping over empty space in sorted
key order. Ball and box start directly with the reachable range. Per-axis minima
and maxima of **actual source coordinates** bound each occupied slab: tests use
the common exact split-plane predicate, not a rounded `cell_key * cell_width`
face. Equal nearest cutoffs are kept for persistent-ID ties. Source-key overflow
preserves exact results by disabling the index; a nearest query with an
unrepresentable key or an exhausted probing budget scans the remaining sources
without revisiting points. The host grid adds no per-query heap allocation to
the existing collector.

**CPU selection experiment:** Two traversals used the same index and collector:
shell expansion with individual cell lookups, and binary jumps over occupied
ranges. A third, independent driver checked every ranked batch against the host
brute-force oracle before timing it. Each width had 40 workloads on 4,096-point
regular, clustered, and sparse 2D/3D clouds: nearest (`k=1,8,40`), ball, and box,
with local queries and queries in sparse holes. Times below are sums of the 40
warm median batch times (five repetitions, one pinned Xeon Platinum 8480+ core,
GCC 13.3.1, double precision); index construction is excluded.

| Cell width in local spacings | Occupied ranges | Shells | Host KD-tree | Host brute force |
|---|---:|---:|---:|---:|
| 1 | 10.7 ms | 35.8 ms | 12.7 ms | 194.9 ms |
| 2 | 9.7 ms | 22.9 ms | 12.6 ms | 195.1 ms |
| 4 | 10.9 ms | 25.8 ms | 12.6 ms | 194.7 ms |

Occupied ranges won 113 of the 120 grid comparisons and are the only traversal
retained. At width 2, the 64 local 2D `k=8` queries visited 2,204 candidates in
the regular cloud (1,024 occupied cells) and 1,849 in the clustered cloud (1,163
occupied cells), with no scan fallbacks, versus 262,144 visits for a full scan.
The KD-tree was faster for some nearest queries in holes. These workloads do not
justify a universal cell width, a default-method change, or a GPU speed claim.

**Still open on device:** Build compatible sorted keys and compact occupied-cell
run starts with `CopyFlagged` on sorted positions. Validate device results and
fallbacks against the oracle before timing; the deferred Step 2 hardware and
transfer checks still apply.

## 4. Add the Morton LBVH — second spatial index

**Implemented on the host:** `Search::Create(sources, Search::Method::MortonLBVH)`.
The [builder](common/morton_point_search.cpp) quantizes each nonflat axis to 21 bits,
sorts by Morton key then persistent ID, and partitions by the highest differing
bit. A range of equal keys splits at its midpoint. The search retains the flat
nodes and permutation; temporary keys are released. Reuse the *search* to reuse
the tree, or use the explicit shared-order factories described below. Neither
the lexicographic axis order nor the arbitrary-width grid is a Morton order.

Node boxes use the **original coordinates**. The [traversal](common/morton_point_search.cpp)
visits the estimated nearer child first for nearest queries; that estimate never
prunes. When a node is popped, clamp the query to the box and compare its lower
bound to the current cutoff with the collector's exact comparison, retaining
nearest ties. Box searches test the axis gaps instead of the Euclidean norm.
If the 64-entry local stack fills, scan the current subtree's disjoint source
range; the caller still gets a complete, exactly ordered list. The host/debug
regressions compare repeated and bounded queries, open/closed faces, flat and
extreme coordinates, colliding keys, coincident points with distinct IDs,
and cross-branch ties; a deep prefix chain checks no site is lost or repeated.

**CPU comparison (standalone indices).** The opt-in [benchmark](benchmarks/neighbor_search.cpp)
compares complete results to brute force before timing. On one pinned Xeon
Platinum 8480+ core (GCC 13.3.1, double precision), 72 workloads cover 4,096
points on regular, jittered, clustered, thin anisotropic, and sparse 2D/3D
clouds. Local batches have 64 slots; sparse-hole batches have 16. Nearest uses
`k=1,8,40,80`; ball and box use radius 2.125 local spacings. Grid width is two
spacings. Times are sums of warm per-batch medians (seven repetitions); build
times are separate medians over five builds for each of the ten clouds.

| Host method | Nearest (48 batches) | Ball (12) | Box (12) | Total | Median build | Retained index buffers |
|---|---:|---:|---:|---:|---:|---:|
| Brute force | 318.3 ms | 91.1 ms | 57.3 ms | 466.6 ms | <1 µs | 0 |
| KD-tree | 40.8 ms | 34.2 ms | 35.0 ms | 110.1 ms | 717 µs | 16 KiB |
| Occupied grid | 38.0 ms | 29.5 ms | 32.8 ms | 100.3 ms | 418 µs | 17–74 KiB |
| Morton LBVH | 33.3 ms | 31.3 ms | 33.9 ms | 98.5 ms | 237 µs | 80–144 KiB |

The eight-point leaf had the lowest summed query time in a separate sweep of
capacities 1, 2, 4, 8, 16 and 32. Near-first traversal cut the 48 nearest batches
from 132.6 ms with fixed child order to 33.3 ms (1,610,912 vs 236,436 source
visits). No stack fallback was needed in the timed workloads. For nearest in
sparse holes Morton took 0.84 ms vs 1.56 ms for the grid; for ball and box the
grid won in aggregate. These are workload-specific results, not grounds to
change the default or infer a GPU result.

### Shared host Morton order

`MortonSourceOrder::Build(sources)` retains the snapshot, sorted 64-bit keys and
sorted-slot → original source-local permutation. `CreateMortonLBVH(order)` builds
only tree nodes. `CreateMortonGrid(order, bits_per_axis)` groups contiguous key
prefixes into occupied ranges with bounds from the original coordinates. Depth
is inclusive from 0 to 21; each nonflat axis spans its own source extent. The grid
uses the same exact box predicate as the tree to skip [groups of occupied cells](#coarse-prefix-pruning).
This traversal optimization is independent of sharing the source order.

The CPU and MFEM `debug` [data regression](tests/data_tests.cpp) records **one
source key-generation pass and one spatial sort for both views combined**. It
compares bounded and unbounded nearest, ball and box results with brute force,
including local indices, ID ties, exact boundaries and failure counts. Equal keys
need not be coincident. After releasing the caller's handles and either view,
the surviving view still matches the oracle without another build. Count the
order's retained keys and permutation once, plus each view's `HostIndexBytes()`;
these capacities exclude the source snapshot and query scratch. No GPU result
is implied.

## 5. Compare and choose

- Reuse the adversarial cases in [`data_tests.cpp`](tests/data_tests.cpp) and
  [`rbf_fd_tests.cpp`](tests/rbf_fd_tests.cpp): source permutations, exact ties,
  extreme scales, self policies, unused outliers, and support growth. Require
  identical IDs/order and failures; use the existing numerical tolerances for
  field values and derivatives. Run CPU/debug and separate CUDA and HIP builds.
  A compile-only GPU result is not a hardware pass.
- Benchmark identical regular, jittered, clustered, and sparse-with-holes clouds
  in 2D/3D. Vary source count, query batch size, `k` (including 40/80), radius
  occupancy, and number of calls reusing the index. Include one-shot queries
  and repeated weight-free evaluation with changing coefficients.
- Measure allocation high-water marks (live **and** retained capacity) for host,
  pinned, and device memory, not just before/after free memory. Separate initial
  upload/build, warm queries, exact replay of one or all queries, graph materialization,
  and end-to-end `Evaluate`. Record transfer bytes/direction, synchronizations
  and fallback rate. One replay must not copy all neighbor lists across the bus.
  Publish the reuse count at which each index beats tiled brute force, or state
  that it does not for that workload. Keep selection explicit until these data
  justify a default. MPI/distributed search and automatic tuning are out of scope.
- Test reuse directly with build counters: warm searches on new queries and
  fields must perform **zero** source packs/uploads, key generations and source
  sorts. See the [host/debug reuse checks](#source-mirror-reuse).
  The [shared host Morton regression](#shared-host-morton-order) verifies one
  source ordering for two views, original numbering and independent lifetimes.
  A future device implementation must verify these separately from per-query
  neighbor ranking and measure its own sort passes and transfers.

### Host Morton sharing

The [benchmark](benchmarks/neighbor_search.cpp) measures two separate choices:

- **When both views are needed**, `shared_pair` and `independent_pair` build the
  same prefix grid and LBVH over the same snapshot. The only difference is one
  retained Morton order versus two independently built orders. Both start with
  one grid batch and alternate grid/tree after that. The one-batch result pays
  for both views even though the tree has not been queried yet.
- **When only a grid is needed**, `prefix_grid` and `physical_grid` do not build
  a tree and run every batch on their grid. A prefix depth relative to the
  bounding box and a width in physical units need not give the same occupancy.

The [original per-workload results](benchmarks/host_morton_reuse.csv) below
used the flat prefix grid, **before** [coarse-prefix pruning](#coarse-prefix-pruning).
To run the same workload with either implementation, pin the release/double
`meshfree-neighbor-bench` to an available core and run
`--morton-depth 3 --width 2 --batches 8 --repeats 8`, then repeat at depth 4.
Each depth covers 72 workloads on one Xeon Platinum 8480+ core, GCC 13.3.1:
4,096 sites in regular, jittered, clustered, anisotropic and sparse 2D/3D
clouds; 64 moving queries per local batch or 16 in a sparse hole. Nearest
uses `k=1,8,40,80`; ball and box use radius 2.125 local spacings.

Before timing, every view at every query position must match brute force in
source-local indices, offsets, stride, counts and failures. Each timed trial
builds fresh indices, starts with empty query buffers and reuses them; layout
timing order rotates between trials. Each prefix time includes the build once
plus the actual `FindBatch` times, excluding input generation, verification and
destruction. `warm_batch_us` is the median across trials of the average query
time after the first batch. `index_bytes` counts retained index buffer capacity,
including each distinct order once; it is not peak heap or query workspace.

| Prefix depth | Layout | Median build (µs) | Build + 1 batch (ms) | Build + 8 batches (ms) | Retained index (KiB) |
|---|---|---:|---:|---:|---:|
| 3 | Shared pair | 285.1 | 169.3 | 1,011.4 | 116–180 |
| 3 | Independent pair | 509.8 | 185.5 | 1,027.4 | 164–228 |
| 3 | Prefix grid only | 245.8 | 166.3 | 1,197.5 | 49–80 |
| 3 | Physical grid only | 466.3 | 135.0 | 848.3 | 17.3–73.7 |
| 4 | Shared pair | 289.0 | 291.6 | 1,494.2 | 128–368 |
| 4 | Independent pair | 515.1 | 307.9 | 1,510.2 | 176–416 |
| 4 | Prefix grid only | 244.0 | 288.9 | 2,159.2 | 49–304 |
| 4 | Physical grid only | 460.9 | 134.9 | 848.1 | 17.3–73.7 |

Build is the median of the 72 workload medians. The two build-plus-query columns
are **sums** of workload medians, not timings for a single cloud. Physical width
is unchanged between runs. Compare pair rows to each other and grid-only rows
to each other; they exercise different sequences of views.

**Share the order if both Morton views are needed.** Sharing reduced median
build time by about 44% and saved exactly 48 KiB (one key and index per source).
The shared pair's median total was lower at every measured batch count, 1–8,
in all 72 workloads at both depths. This isolates reuse: the independent pair
retains two orders by design, unlike a standalone tree that drops its keys.

**Do not switch grids just to share a sort.** The original flat prefix grid alone beat the
physical grid for one batch in 32/72 cases at depth 3 and 22/72 at depth 4,
but only 8/72 after eight batches at either depth. On the regular 3D cloud
with `k=8`, both grids had 512 occupied cells at depth 3, yet a warm batch
took 1.25 ms on the prefix grid and 0.41 ms on the physical grid. At depth 4
the prefix grid scanned 4,096 occupied cells and took 8.91 ms. Keep the choice
explicit: these are host measurements, not a new default or a GPU result.

### Coarse-prefix pruning

The prefix grid builds one coarse level in a linear pass over its sorted occupied
cells. For `C` cells in dimension `d`, it takes the deepest prefix with at most
`sqrt(C)` possible groups (`2^(d × group_depth) <= sqrt(C)`). If that depth is
zero, it keeps the flat traversal: fewer than 16 cells in 2D or 64 in 3D need no
group buffers. Only occupied groups are stored, each with a cell range and the
union of its fine cells' physical boxes. No source coordinates, keys or
permutations are copied or re-sorted.

Nearest seeds one fine cell. If that is not enough to fill `k`, it visits the
rest of the seed group first to tighten the cutoff. Nearest, ball and box then
use the exact `MayVisitBox` predicate to reject whole groups. A wide query can
still visit all cells. CPU/debug regressions compare bounded and unbounded rows
against brute force, including ties on group faces, open/closed radius and self
policies. They also check that a local query scans at most half the cell entries,
a radius query outside all groups scans none, and a nearest query requesting
every source visits each exactly once. The internal diagnostic counts fine
cell entries in range scans, not the binary search for the seed or group tests.

**Keep the grouped traversal for the opt-in prefix grid.** We reran the flat and
grouped builds on the same pinned Xeon Platinum 8480+ core using the [host
sharing workload](#host-morton-sharing), eight moving batches and eight timing
trials. The [paired measurements](benchmarks/host_morton_pruning.csv) report
grid-only results; `grid_bytes` excludes the unchanged 48 KiB order. Build
times below are medians of the 72 workload medians; build-plus-query times are
sums of workload medians, in flat → grouped order.

| Depth | Build (µs) | Build + 1 batch (ms) | Build + 8 batches (ms) | Added retained bytes | Faster after 8 batches |
|---|---:|---:|---:|---:|---:|
| 3 | 244.5 → 242.0 | 166.3 → 133.4 | 1,197.4 → 934.6 | 224–448 | 71/72 |
| 4 | 243.9 → 241.5 | 288.9 → 144.7 | 2,160.0 → 1,012.7 | 224–3,584 | 72/72 |

On regular 3D data at depth 4 with `k=8`, warm 64-query batches fell from
8.95 ms to 0.65 ms. Building that grid took 347 → 362 µs and added 3.5 KiB;
the physical-width grid still ran the batch in 0.41 ms. The change helped
nearest more than box: aggregate warm box times at depth 3 were nearly
unchanged (35.4 → 35.3 ms). The grouped grid beat the physical-width grid's
eight-batch total in only 20/72 cases at depth 3 and 21/72 at depth 4. The
measurements support pruning when a prefix grid is wanted, not changing the
default search or inferring a device result.

### Host RBF reuse

The [driver](benchmarks/evaluate_reuse.py) invokes the [weight-free evaluation
benchmark](benchmarks/evaluate_reuse.cpp) in a fresh process per method and trial.
Every method gets the same source coordinates and persistent IDs, but none inherits
another method's lazy duplicate check or LAPACK initialization. Each trial builds one
search and `PointSpace`, then reuses them for eight calls. Every call changes both
query positions and scalar coefficients. The four functionals are value, first and
mixed second derivatives, and Laplacian. Support selection is the production 40/80
nearest candidates in 2D/3D. Sparse-cloud queries are near occupied sites, not in
the middle of a hole. A rejected call must agree with brute force on the first
failed slot, point and reason; no crossover is reported for a trajectory with a rejection.

The [per-workload CSV](benchmarks/host_evaluate_reuse.csv) is from one pinned Xeon
Platinum 8480+ core, GCC 13.3.1 release, double precision, single-threaded OpenBLAS.
It covers 48 workloads: four cloud shapes, two dimensions, three source counts and
batches of one or eight queries. Each cumulative time is the median of eight fresh
trials, rotating method order. Input generation and output checking are not timed.
`index_bytes` is the retained capacity of method-owned buffers. `peak_heap_bytes`
is the whole worker's high-water mark for live malloc/calloc/realloc bytes, including
retained buffers, inputs and RBF scratch. It is measured by glibc `memusage` in a
separate run, not an RSS delta; it excludes stacks, direct mappings and allocator overhead.

**Measured break-even against host brute force.** A crossover must stay faster
at every later measured prefix; nothing is extrapolated past eight calls. Of the
48 workloads, 45 succeeded throughout. All methods agreed on the rejections in
the two 512-site sparse 3D batches and on a polynomial rank failure on call seven
of the 32,768-site regular 3D batch of eight. Warm calls performed **zero** search
builds, spatial order builds and duplicate-detection sorts in all 48 workloads.

| Method | One query/call (23 successful workloads) | Eight queries/call (22 successful workloads) | Retained index at 4,096 sites |
|---|---|---|---:|
| KD-tree | 5–8 calls in 15; no crossover by 8 in the other 8 | 1 call in 17; 2 calls in 5 | 16 KiB |
| Uniform grid | 5–8 calls | 1 call in all 22 | 33–74 KiB |
| Morton LBVH | 3–4 calls | 1 call in all 22 | 80–144 KiB |

For example, on the regular 2D cloud with 4,096 sites and eight queries/call,
eight calls including setup took **10.17 ms** for brute force, **5.17 ms** for
KD-tree, **4.73 ms** for grid and **4.55 ms** for Morton. Peak host heap was
418, 434, 467 and 498 KiB respectively. Morton had the lowest eight-call total
in 44 of the 45 fully successful workloads, but brute force is still a good
one-shot choice for a single query and the grid used less retained memory. Keep
method selection explicit. [Exact replay staging](#exact-replay-on-the-debug-backend)
is measured separately. GPU transfers, synchronization costs and tiled-device
break-even remain unmeasured.

#### Grouped prefix grid in RBF evaluation

The [prefix-grid comparison](benchmarks/host_rbf_prefix_grid.csv) measures
`PointSpace::Evaluate`, not just neighbor selection. It repeats the 48 host RBF
workloads above with **six** configurations per workload: the four existing
methods plus prefix grids at depths 3 and 4. There is no prebuilt order: each
prefix-grid trial pays for one Morton key pass, one sort, the grouped grid and
space setup. `index_bytes` includes the grid buffers and the order's retained
keys/permutation exactly once; `order_bytes` is a component, not an additional
allocation to add. The physical grid uses two local spacings and the standalone
Morton tree uses its usual leaf capacity.

To reproduce, pin the driver to an available core and use the release/double
worker (one Xeon Platinum 8480+ core, GCC 13.3.1, single-threaded OpenBLAS):

```sh
taskset -c 12 python3 benchmarks/evaluate_reuse.py /path/to/meshfree-evaluate-bench \
  --morton-depths 3 4 --size-levels -1 0 1 --queries 1 8 --calls 8 --repeats 12 --memory
```

Twelve fresh trials rotate each configuration through every timing position
twice. For every call the driver checks value, first derivative, mixed derivative
and Laplacian within `1e-9` absolute of brute force, or requires the same
rejection diagnostic.
`break_even_vs_grid` and `break_even_vs_morton` use cumulative time including
setup and require the grid to stay faster through call eight; `not_observed`
is not an extrapolation. Rejected trajectories are excluded from win counts.

All six configurations matched brute force, including the same three rejected
trajectories as in the standalone comparison. All warm calls recorded zero source
key builds, spatial sorts, search builds and duplicate-detection sorts. Times
below are **sums of per-workload medians across the 45 fully successful
trajectories**, not times for a single cloud. Both columns include one cold
index build and `PointSpace` setup. Wins compare medians, not significance tests.

| Method | Build + first call (ms) | Build + eight calls (ms) | Eight-call wins vs. physical grid | Eight-call wins vs. LBVH | Retained index at 4,096 sources (KiB) |
|---|---:|---:|---:|---:|---:|
| Physical-width grid | 151.27 | 365.53 | — | — | 32.6–73.7 |
| Standalone Morton LBVH | 128.49 | 338.01 | — | — | 80–144 |
| Prefix grid, depth 3 | 126.83 | 350.36 | 33/45 | 11/45 | 49.2–80.4 |
| Prefix grid, depth 4 | 127.80 | 353.48 | 29/45 | 12/45 | 49.2–307.5 |

**For one query and just one call, brute force beat both prefix depths in all
23 successful cases.** With repeated calls, each fixed prefix depth beat
*both* the physical grid and the tree in only 11/45 cases, mostly with one
query per call. For example, eight single-query calls on 32,768 clustered 3D
sources took 8.65 ms at depth 4, 9.02 ms with the tree and 10.85 ms with the
physical grid. The tree had the lowest eight-call median of all six choices
in 31/45 cases. A prefix grid can be useful on a measured workload, but faster
neighbor searches alone do not justify changing the RBF default.

#### Adding a grid to an RBF tree

The [driver](benchmarks/mixed_reuse.py) compares three ways to build a support
graph when an RBF `PointSpace` already uses `CreateMortonLBVH(order)`. Reuse that
tree for the graph (`tree_only`), build a grouped prefix grid over the retained
order (`shared_grid`), or build the same grid with a fresh order over the same
sources (`independent_grid`). The last layout isolates the extra key pass, sort
and retained permutation; the first does not build a grid at all. All three pay
for the same order-backed tree, **not** the standalone tree that drops the keys.

Each cycle evaluates eight moving RBF queries with a changed scalar field, then
materializes one 128-row graph with moving centers on the same immutable cloud.
Ball radius and box half-width are both 2.125 local spacings, closed boundary.
Separate validation processes compare every CSR offset and ID-ordered column
against scalar brute force. Timed processes check the CSR fingerprints and all
four RBF outputs (absolute tolerance `1e-9`) or the exact rejection diagnostic
on every cycle. No verification or input generation is timed.

The [CSV](benchmarks/host_mixed_reuse.csv) distinguishes two decisions:

- `graph_prefix_us` starts with the **extra** grid setup (zero for reuse) and
  accumulates graph builds. Its sustained crossover, `graph_break_even`, answers
  the marginal question without charging for the existing tree or RBF work.
- `cold_prefix_us` also includes tree construction, `PointSpace` setup and every
  `Evaluate`. Both crossovers compare per-prefix medians against `tree_only`,
  require a win at every subsequent measured prefix, and exclude trajectories
  with any rejection. Neither extrapolates beyond eight graph builds.
- `view_bytes` is the extra retained buffer capacity, included in `index_bytes`;
  a shared order counts once. Neither includes the source cloud, CSR, RBF
  workspace, allocator overhead or peak heap.

To reproduce on one available core (GCC 13.3.1 release/double, single-threaded
OpenBLAS, Xeon Platinum 8480+), run from the miniapp directory:

```sh
taskset -c 12 python3 benchmarks/mixed_reuse.py /path/to/meshfree-evaluate-bench \
  --size-levels -1 0 1 --depths 3 4 --rows 128 --queries 8 --calls 8 --repeats 10
```

**Result: reuse the tree unless the graph workload demonstrates a win.** Ten
fresh processes per configuration rotated the five timed layouts through each
timing position twice. All 48 workloads matched brute force. Four trajectories
had at least one rejected RBF call (the 512-site sparse and 32,768-site regular
3D clouds, each with both graph shapes). All warm cycles had zero source key
builds, spatial sorts, search builds and duplicate-detection sorts.

| Layout | Marginal crossover vs. tree (44 successful workloads) | Median extra setup at 4,096 sites | Extra retained KiB at 4,096 sites |
|---|---|---:|---:|
| Reuse tree | Baseline | 0 µs | 0 |
| Shared grid, depth 3 | 1 graph in 1 case; 2 in 1; none by 8 in 42 | 15.0 µs | 1.2–32.4 |
| Shared grid, depth 4 | 1 graph in 1 case; 2 in 1; none by 8 in 42 | 15.9 µs | 1.2–259.5 |
| Independent grid, depth 3 | 4 graphs in 1 case; none by 8 in 43 | 259.0 µs | 49.2–80.4 |
| Independent grid, depth 4 | 4 graphs in 1 case; none by 8 in 43 | 258.9 µs | 49.2–307.5 |

The two shared-grid wins at **both** depths were 4,096-site **3D box** graphs:
clustered (first graph) and sparse (second graph). No ball graph repaid the
extra index within eight builds. For the clustered box, eight graphs including
extra setup took **6.01 ms** on the tree, **5.46 ms** on the shared depth-3 grid
and **5.71 ms** with an independent sort. Cold totals including all eight RBF
calls were **19.90, 19.37 and 19.63 ms**, respectively. In contrast, eight
jittered 2D ball graphs at the same size took **3.58 ms** on the tree versus
**4.64 ms** even at shared depth 4. Sharing saved a key pass, sort and 48 KiB
at this size; it did not make most graph traversals faster. These are measured
medians, not significance tests or device results. No default changes.

### Host graph materialization

`SupportGraph::Build` now writes one final `mfem::Table`. A preflight stores
the row sizes in the table's offset buffer and checks the cumulative count in
wide arithmetic before allocating columns. Nearest can count eligible sources
without a spatial traversal; the fill uses its usual per-row top-k heap. Ball
and box count hits without keeping candidates, then traverse again to write
source-local indices directly into the checked row spans. Rows are sorted by
persistent source ID in place. Only a complete graph is returned. No public
API, search default or byte-budget contract changed.

The [per-workload CSV](benchmarks/host_support_graph.csv) compares the old
staged builder with direct fill using the [same worker](benchmarks/support_graph.cpp).
Each workload uses a prebuilt brute-force, KD-tree, grid or Morton index, 4,096
jittered sites in 2D or 3D, and 128 queries. The nearest counts are 40/80;
local radii are 2.125 spacings; dense radii include every site. The worker
checks offsets and every ID-ordered column against scalar brute force in a
separate validation run. CPU/debug regressions also check the first failed
slot, point identity and candidate count, and reject a traversal that grows
or shrinks a row between passes.

Times are medians of eight fresh processes per builder, alternating order on
one pinned Xeon Platinum 8480+ core (GCC 13.3.1 release, double precision).
Only `Build` is timed. Peak heap is the whole worker's glibc `memusage`
high-water mark in a separate run, including inputs and index setup but not
oracle verification, allocator overhead, stacks, or direct mappings. Small
graphs sometimes never exceed the peak already reached during setup.

| Support | Entries per graph | Median direct/staged time ratio across 8 workloads | Peak heap reduction (range) |
|---|---:|---:|---:|
| Nearest | 5,120–10,240 | 1.01× | 0–16% |
| Local ball | 1,752–4,400 | 1.85× | 0–1% |
| Local box | 2,369–8,937 | 1.70× | 0–14% |
| All-hit ball | 524,288 | 1.37× | 63–65% |
| All-hit box | 524,288 | 1.33× | 63–65% |

For all-hit graphs, direct fill reduced peak heap from **6.39–6.50 MiB to
2.27–2.38 MiB**, close to the 2.00 MiB final CSR plus the inputs and index.
It is a memory improvement, **not** a radius-search speedup: the second pass
costs time even on local graphs where setup can hide the memory savings. Use
`FindBatchBounded` rather than materializing the graph when only a page of
neighbors is needed. CUDA/HIP replay, transfers and device graph memory are
not measured here.

### Exact replay on the debug backend

The optional [`meshfree-replay-bench`](benchmarks/tiled_replay.cpp) compares
the same 128 sources, 1,061 slots and `k=40` on MFEM `debug`. Sources are one
unit apart with descending persistent IDs. Quarter-point queries have distinct
distances; switching a slot to its midpoint forces an exact tie. The worker
checks device residency before reading the result and compares every ordered
source index, candidate count, failure and the batch layout to host brute force.

| Replayed slots | Pages | Coordinate scalars packed | Corrected indices scattered | Peak page bytes | Peak scratch bytes | Median debug batch (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 | 4,252 | 1.68 |
| 1 | 1 | 3 | 40 | 196 | 5,728 | 1.66 |
| 1,061 | 2 | 3,183 | 42,440 | 200,704 | 206,236 | 20.65 |

**One replay staged one 3D center and 40 indices, not the batch's 42,440
indices.** All-replay used pages of 1,024 and 37: the short page reused the
first page's capacity, but only its active entries were packed and scattered.
The smoke test also mixes 1,025 tied slots with 36 ordinary slots, so a final
one-row correction must land at the right slot without changing ordinary rows.

Scratch counts each buffer's capacity once, not its host/device mirrors. All
three cases reserve 4,252 bytes for two status integers and a slot-ID array
sized for the whole batch, even when only one ID is used. Page capacity adds
centers, identity indices and the host correction batch (including counts and
failures); the host candidate workspace retains another 1,280 bytes after a
replay. The 178,248-byte final output is separate. These are logical buffer
measurements, not allocator high-water marks; they exclude inputs, stack,
allocator overhead and any hardware traffic.

To reproduce, build `meshfree-replay-bench` and run it from its build directory
on an available core, for example:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 12 ./meshfree-replay-bench --device debug
```

The table uses one Xeon Platinum 8480+ core, GCC 13.3.1, release/double.
Each case starts with its own workspace and result. After one untimed warm-up,
`median_batch_us` is the median wall time of seven `FindBatch` calls. The host
reference is computed before warm-up; residency checks and result readback are
after the timed calls. `--device cuda` and `--device hip` select the same cases
on a matching build and node. On a GPU, the worker synchronizes before starting
each timer and waits for device completion before stopping it, so the sample
includes replay and the final wait, not just kernel submission.

Both host builds (CMake and GNU make) matched the oracle for all three cases on
`debug`. The benchmark source also compiled with CUDA 12.6 (`sm_80`) and ROCm
6.4 (`gfx90a`); **neither GPU backend was run**. Hardware correctness and transfer
profiling remain open at the [Step 2 gate](#2-implement-tiled-brute-force-and-connect-the-gpu-path).

### Source mirror reuse

The [RBF setup regression](tests/rbf_fd_tests.cpp) gives two independent tiled
searches the same source snapshot: one returns nearest neighbors and the other
serves a `PointSpace`. It drops the caller's source handle, changes both query
positions and field coefficients, then destroys each consumer first in turn.
The surviving consumer still matches a separate host brute-force reference:
source-local indices, counts and failures for nearest; value, first derivative
and Laplacian for the field. One of the three nearest slots requires exact replay.

On MFEM `debug`, the first source use packs its coordinates once and makes
the mirror device-valid once. A new query snapshot incurs its own coordinate
pack and device-valid transition. With that accounted for, warm calls from
either consumer perform **zero** source packs, mirror uploads, key-generation
passes, spatial orderings, duplicate sorts or search builds. The [data smoke
test](tests/data_tests.cpp) also checks that ID mirrors are prepared only on
first request and remain reusable through replay and host fallback.

These calling-thread counters measure `PointSet` mirror copies and MFEM
validity transitions, **not** bus bytes, solver traffic or GPU performance.
Key generation counts one pass per nonempty axis-order, grid or Morton-order
build, not per-query ranking. Mirror reuse and [sharing a host Morton
order](#shared-host-morton-order) are separate checks.
