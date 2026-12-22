# General real-function AAA approximation

`aaa_function.hpp` provides a separate, callback-based AAA fitter. It does **not**
change the inverse-power algorithm, its options, its coefficients, or the
`ComputeAAAQuadrature` / `ComputeAAARationalApproximation` interfaces documented
in [AAA_RATIONAL.md](AAA_RATIONAL.md).

## Interface

```cpp
#include "aaa_function.hpp"
#include <cmath>

hybrid::AAAFunctionOptions options;
options.absolute_tolerance = 1.e-12;
options.relative_tolerance = 1.e-8;

const auto approximation = hybrid::ComputeAAAFunctionApproximation(
    [](double value) { return std::sin(value); }, -3.0, 3.0, options);
const double value = approximation.Evaluate(0.5);
```

Link `hybrid::aaa_rational`. The function accepts any callable convertible to
`std::function<double(double)>`, including a function pointer or a capturing
lambda. The result owns its coefficients and does not retain the callback or
its captures. Copies and moves can be evaluated without calling the function
again. An empty default-constructed result cannot be evaluated.

The interval is finite and closed, with `lower_bound <= upper_bound`. Negative
intervals, intervals crossing zero, and singletons are supported. Callbacks must
return deterministic finite real values at all sampled abscissae. Exceptions
from the callback propagate unchanged; NaN/infinity produces `std::runtime_error`.
The callback is evaluated once per distinct sample point, in increasing order.
Both fitting and validation values are cached before fitting begins.

## Options and error criterion

| Option | Default | Meaning |
| --- | --- | --- |
| `absolute_tolerance` | `1e-12` | Finite, nonnegative absolute error allowance. |
| `relative_tolerance` | `1e-8` | Finite, nonnegative pointwise relative allowance. |
| `max_support_points` | `64` | Positive limit on barycentric support nodes. |
| `sample_count` | `513` | Chebyshev-Lobatto training grid, at least `2*max_support_points+1`. |
| `validation_samples` | `1024` | At least two uniform midpoint samples on the first validation grid. |
| `validation_refinements` | `2` | Additional grid doublings, between zero and eight. |

At least one tolerance must be positive. Acceptance at each checked point is

```text
abs(approximation.Evaluate(x) - function(x))
    <= absolute_tolerance + relative_tolerance * abs(function(x)).
```

Positive absolute tolerance is recommended for functions with zeros or sign
changes. With zero absolute tolerance, a sampled function zero requires an
exactly zero returned value; such requests may fail due to rounding. Absolute-
only fitting is obtained by setting `relative_tolerance = 0`.

All options are checked even for constants and singleton intervals. The total
point budget `sample_count + validation_samples*(2^(validation_refinements+1)-1)`
must fit in an `int`, and the maximum matrix size must fit a double vector.
Large otherwise-valid requests can still fail with `std::bad_alloc`. Repeated
floating-point abscissae are removed, so extremely narrow intervals may have
far fewer usable points than the nominal grid size.

## Representation and evaluation

`AAAFunctionApproximation::support` contains `(node, value, weight)` entries in
greedy selection order. Nodes and function values are in physical units. The
returned approximation is

```text
r(x) = sum_j weight_j * value_j / (x - node_j)
       ------------------------------------------------
       sum_j weight_j / (x - node_j).
```

At a support node, `Evaluate` returns its stored callback value exactly. Away
from support nodes, it scales argument differences, function values, and
weights, and uses compensated long-double accumulation. Platforms where
`long double` equals `double` do not gain extra intermediate precision/range.
Evaluation throws on a nonfinite argument, an unresolved zero denominator,
or an output outside finite double range. Underflow can still round to zero.
Extrapolation is permitted, but no accuracy claim applies outside the fitted
interval. Editing public coefficients invalidates the diagnostics; callers
must preserve finite coefficients, distinct nodes, and nonzero weights.

With `m` support points the rational type is at most `(m-1, m-1)`. Constants,
polynomials, signed functions, and rational functions with complex-conjugate
or repeated poles need no special partial-fraction representation. Weights
may have either sign. There is no positivity or SPD-shift admissibility test.
`max_support_points` is **not** a bound on a number of shifted linear solves.

This result intentionally is not `DTQuadrature`. A general rational function
can require a polynomial part, signed residues, complex poles, or repeated-pole
terms. The separate [pole/residue exporter](AAA_PARTIAL_FRACTIONS.md) converts
this result to a polynomial plus simple fractions, validates the conversion,
and rejects repeated/unresolved poles. It does not modify the fitting API or
apply matrix operators, and does not silently discard the polynomial part.

## Algorithm and diagnostics

1. Sample the initial Chebyshev-Lobatto grid and independent uniform midpoint
   grids. The default midpoint grids have 1,024, 2,048, and 4,096 points. They
   are merged/deduplicated with the training points; endpoints are included.
2. Seed the greedy iteration using the largest mixed-scaled residual against
   the training mean. Subsequent nodes maximize the sampled mixed-scaled error.
3. Fit barycentric weights from the smallest right singular vector of the
   Loewner matrix, row-weighted by the inverse mixed tolerance. Function-value
   and argument-difference scaling control intermediate ranges without changing
   the rational variable. Pure-relative zero rows use a machine-epsilon floor
   for fitting weights only; acceptance still demands exact zero error there.
4. Once training error is at most half the requested allowance, check every
   cached validation point. A failing worst point joins the training set and
   becomes the next support node. At the final permitted support count,
   validation also allows a candidate that meets the full requested tolerance.
5. Return only an accepted barycentric approximation, or throw
   `std::runtime_error` when the support limit/numerical solver prevents success.
   There is no DT fallback, pole clipping, or Froissart cleanup.

The result reports:

- `sampled_absolute_error`: maximum checked absolute error (possibly infinity
  if the difference exceeds double range under a very loose tolerance).
- `sampled_scaled_error`: maximum error divided by its mixed tolerance; at most
  one on success, with zero error over zero allowance interpreted as zero.
- `validation_points`: the number of distinct checked abscissae, including the
  training set. This also equals the number of callback evaluations on success.
- `lower_bound`, `upper_bound`, and the owned `support` vector.

These are **sampled diagnostics, not certified uniform bounds**. Arbitrary
functions may have narrow features, discontinuities, or singularities missed
by every grid. Unconstrained AAA may also have unsampled real poles. More
samples and tighter tolerances do not prove pole absence or uniform accuracy.
The underlying method supports general finite sample data, but does not promise
uniform convergence for arbitrary user callbacks. This implementation uses a
mixed-error-weighted variant of the AAA construction of Nakatsukasa, Sète, and
Trefethen (2018), DOI: `10.1137/16M1106122`.

## Build and example

From the workspace root, with C++17 and LP64 LAPACK/LAPACKE installed:

```sh
cmake -S hybrid_sampler/standalone -B build/rational-coefficients
cmake --build build/rational-coefficients -j 4
ctest --test-dir build/rational-coefficients --output-on-failure
build/rational-coefficients/approximate_function
```

This standalone build needs neither MFEM nor MPI. The full HybridSampler build
also builds/installs the API with `-DHYBRID_BUILD_AAA=ON` (OFF by default), in the
same optional `hybrid::aaa_rational` library. Tests cover general rational forms,
constants, function zeros, signed intervals, scaling, callback errors,
validation failures, ownership, and work limits, alongside the unchanged
inverse-power AAA and DT regression tests.
