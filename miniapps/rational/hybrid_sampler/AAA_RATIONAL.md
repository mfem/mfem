# Standalone AAA rational coefficients

This experimental backend generates coefficients for `value^(-beta)` on a
finite positive interval. `ComputeAAAQuadrature` has the same function signature,
defaults, coefficient type, and result type as `ComputeDTQuadrature`. It does
not change the sampler's defaults or provide a new operator solver. Source-level
coefficient interchangeability does not make AAA's sampled errors certified.

The public headers provide Doxygen documentation for `AAAQuadrature` (an alias
of the shared `DTQuadrature` result), `AAAOptions`, and
`AAARationalApproximation`, including every data member, both generation
functions, parameter constraints, ownership/reuse rules, exceptions, and an
evaluation example.

## Build and compare without MFEM or MPI

The independent CMake project requires C++17, LAPACK/BLAS, and the LAPACKE C
interface (headers and library), with matching LP64 (32-bit integer) ABIs.
These are coefficient-setup dependencies;
evaluating the returned shifted fractions needs only scalar arithmetic.

From the workspace root:

```bash
cmake -S hybrid_sampler/standalone -B build/rational-coefficients \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/rational-coefficients -j 4
ctest --test-dir build/rational-coefficients --output-on-failure
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  build/rational-coefficients/compare_dt_aaa
```

If dependency detection needs help, set `LAPACKE_INCLUDE_DIR`,
`LAPACKE_LIBRARY`, or the usual CMake LAPACK/BLAS hints. The targets are
`hybrid::aaa_quadrature` (also named `hybrid::aaa_rational`) and
`hybrid::dt_quadrature`.

The full MFEM-enabled project also builds and installs AAA when configured with
`-DHYBRID_BUILD_AAA=ON`; the default is OFF, so DT-only builds gain no LAPACK or
LAPACKE dependency. After installing that configuration, consumers can use:

```cmake
find_package(HybridSampler CONFIG REQUIRED)
target_link_libraries(my_program PRIVATE hybrid::aaa_quadrature)
```

The installed package discovers LAPACK/LAPACKE for the optional target. Full
project/package configuration still requires MFEM/MPI; the independent project
above does not.

`compare_dt_aaa` emits CSV for five exponents and two intervals, including
shift counts, DT's analytic bound, AAA's sampled estimate, independently
measured errors on 10,001 points, and coefficient-setup times. Setup timings
are not shifted-solve timings. The test checks accuracy, not a guaranteed
speedup or a universal reduction in term count.

### Three-way tolerance comparison

`examples/compare_dt_aaa_adaptive.cpp` compares DT, fixed-grid AAA, and AAA with
adaptive peak refinement. Build it with the standalone project and run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  build/rational-coefficients/compare_dt_aaa_adaptive > comparison.csv
```

It emits one CSV row per method and case, using two profiles:

| Profile | Exponents and interval | Relative tolerances | AAA sampling/work limits |
| --- | --- | --- | --- |
| `standard` | `beta = 0.1, 0.5, 0.9`, `[0.1, 1e4]` | `1e-6, 1e-8, 1e-10` | 64 shifts, 513 training points, 1024/2048/4096 validation midpoints |
| `wide` | `beta = 0.1`, `[1, 1e8]` | `1e-6, 1e-8, 1e-10` | 64 shifts, 129 training points, 128/256/512 validation midpoints |

The two AAA methods have identical initial sampling, tolerances, and shift
limits; only `adaptive_refinement` differs. Adaptive searches retain the
defaults of eight peaks and 24 golden-section iterations. DT has a separate
2048-term cap to avoid confusing its larger quadrature requirements with
approximation accuracy; each method's cap is recorded in the CSV. The wide
profile uses more work than the earlier 16-term sparse demonstration so that
the comparison can reach the requested tight tolerances.

Columns include term count, analytic bound and availability, sampled error,
independently measured relative error on **20,001 logarithmically spaced
points**, coefficient-setup time in milliseconds, validation checks, adaptive
checks, added training points, and a `residues_refitted` flag identifying stable
residue reconstruction. Evaluation uses long-double intermediates.
Setup timing excludes the dense comparison and is a single-run measurement,
not a shifted-solver benchmark. Validation counts describe the accepted
candidate, whereas setup time also includes rejected candidates.

Failed setups have `status=setup_failed`, zero terms, and NaN error fields;
the reason is written to stderr. They are not silently omitted or counted as
accurate approximations. Every case is required to succeed: the executable
exits unsuccessfully if any setup fails or any returned rule fails its dense
accuracy or provenance checks. Reaching `1e-10` in these cases is not a promise
that arbitrary intervals/exponents or still tighter tolerances will succeed.

On well-resolved standard grids, both AAA methods can return identical
coefficients and term counts: adaptivity then improves peak estimates while
adding validation work. It does not necessarily improve the approximation or
reduce the number of solves. Neither its estimates nor the dense comparison
are certified uniform error bounds.

## DT-compatible coefficient API

```cpp
#include "aaa_quadrature.hpp"

const hybrid::DTQuadrature rule = hybrid::ComputeAAAQuadrature(
   0.75, 0.1, 100.0, 1.e-6, 512);

const double value = 2.0;
double approximation = 0.0;
for (const auto &term : rule.terms)
{
   approximation += term.weight/(value+term.shift);
}
```

Replace the DT header, generator name, and link target; the existing coefficient
storage and evaluation loop do not change. The complete signature is:

```cpp
DTQuadrature ComputeAAAQuadrature(
   double beta, double lower_bound, double upper_bound,
   double tolerance = 1.e-6, int max_shifts = 512);
```

`AAAQuadrature` and `AAAQuadratureTerm` are aliases for `DTQuadrature` and
`DTQuadratureTerm`, not merely similar structs. Both functions fit the same
function-pointer type. The wrapper automatically chooses at least
`max(513, 2*max_shifts+1)` fitting samples; callers do not need `AAAOptions` or a
separate sampling budget. Exact inverse and singleton cases avoid unnecessary
grid allocation even with a very large shift cap. An unrepresentable automatic
sampling budget throws `std::runtime_error`, rather than overflowing integer
arithmetic or treating a positive shift limit as an invalid argument.

The shared result now includes `relative_error_bound_available` and
`sampled_relative_error`. DT sets the availability flag to true and leaves the
sampled error NaN. AAA sets the flag to false and the bound to NaN, except for
the exact `beta == 1` case. **A caller using the analytic bound must check the
availability flag; AAA is not a drop-in replacement for DT's certification
contract.** Do not interpret `sampled_relative_error` as a bound. Existing code
must be rebuilt because the result struct gained fields.

## Advanced AAA API

`aaa_rational.hpp` retains `ComputeAAARationalApproximation(beta, lower, upper,
options)` for callers who need fitting-grid controls and detailed conversion
diagnostics. Its `AAAOptions` defaults are independent of the DT-compatible
wrapper's defaults:

```cpp
hybrid::AAAOptions options;
options.tolerance = 1.e-6;
options.max_shifts = 64;
const auto detailed = hybrid::ComputeAAARationalApproximation(0.75, 0.1, 100.0, options);
const hybrid::DTQuadrature &quadrature = detailed.quadrature;
```

The coefficients, sampled relative error, and analytic bound fields are in
`detailed.quadrature`. Fit and conversion diagnostics remain on `detailed`.

`beta` must be finite and in `(0, 1]`. Both interval endpoints must be finite,
with `0 < lower_bound <= upper_bound`. All options are validated even for
`beta == 1` or a singleton interval.

| Option | Default | Meaning and valid values |
| --- | --- | --- |
| `tolerance` | `1e-6` | Finite requested pointwise-relative sampled accuracy, in `(0, 1)`. |
| `max_shifts` | `64` | Positive cap on the final number of shifted fractions, including the zero shift. |
| `sample_count` | `513` | Initial logarithmic fitting-grid size; at least `2*max_shifts+1`. |
| `validation_samples` | `1024` | At least two logarithmic midpoint checks on the first independent validation grid. |
| `validation_refinements` | `2` | Between zero and eight grid doublings after the first validation grid. |
| `adaptive_refinement` | `false` | Enable local error-peak searches and multi-point training enrichment. |
| `adaptive_max_peaks` | `8` | Positive cap on peak searches and new training points per candidate. |
| `adaptive_search_iterations` | `24` | Golden-section steps per peak, between one and 64; two initial evaluations are additional. |

The total validation-point budget, including training points and possible
adaptive additions and peak-search evaluations, must fit in an `int`. The
budget conservatively allows up to `max_shifts * adaptive_max_peaks` training
additions when adaptive refinement is enabled. All controls are validated even
on exact/singleton paths and when local searches are disabled. Allocation
failures can still occur for impractically large user-supplied budgets.

Both result types own their `terms`, sorted by increasing shift. Every weight is finite
and strictly positive. Shifts are finite and nonnegative; the first shift is
zero. In the detailed result, the term count equals `support_points` for general intervals.
No constant term is omitted: the zero-shift contribution is explicitly retained.

For `beta == 1`, the result is exactly `{shift=0, weight=1}` with an available
zero relative error bound. A singleton interval uses one zero-shift term and
checks its rounded coefficient at that point; it does not claim a bound.

## Algorithm and acceptance

1. Scale the argument by a geometric-center scale computed in logarithms.
   This avoids explicitly forming `upper_bound/lower_bound` and separates
   absolute physical scale from interval width. Extreme ranges can still fail.
2. Approximate the positive power of the scaled argument, `argument^(1-beta)`,
   using an AAA variant with relative-error greedy support selection and a
   row-weighted Loewner SVD. Logarithms distribute the sampling nodes; the fit
   is rational in the argument, **not** rational in its logarithm.
3. Divide that barycentric approximation by the argument. The result is
   strictly proper and requires no constant/mass-inverse term. Obtain the
   finite poles with a generalized eigenproblem, refine them against the
   barycentric denominator in long-double arithmetic, and compute residues
   directly from the numerator and denominator derivative. Retain the
   additional pole at zero and rescale coefficients to the physical interval.
   A validated fixed-pole residue reconstruction can recover accuracy lost in
   this conversion, as described below.
4. Require real strictly negative finite poles of the positive-power fit,
   distinct representable shifts, and strictly positive residues. This initial
   implementation does not clip poles, change residue signs, silently remove
   small terms, or perform Froissart pole-zero cleanup.
5. Check the final coefficients, the barycentric fit, and their difference on
   the training points, both endpoints, and independent logarithmic midpoint
   grids. Optionally refine detected error peaks as described below. If
   validation fails, add failing locations to the fitting set when possible
   and continue within the shift limit. Inadmissible candidates are rejected;
   fitting may continue to a higher order.

The default validation grids have 1,024, 2,048, and 4,096 points. Each checked
grid contributes to the reported maxima. The internal training target is
half the requested tolerance to leave some margin for conversion and validation.
The conversion discrepancy must also be at most half the tolerance.

## Stable residue reconstruction

For broad intervals and tight tolerances, an accurate barycentric fit can lose
accuracy when residues are evaluated at its poles. If the barycentric error
passes the requested tolerance but conversion disagreement exceeds
`tolerance/2`, the generator tries a fixed-pole reconstruction before increasing
the support count. This fallback is shared by fixed-grid and adaptive AAA;
an already accurate direct conversion is left unchanged.

With normalized argument `z`, normalized returned shifts `sigma_j`, and
positive-power barycentric fit `R`, solve the overdetermined system

```text
sum_j v_j * z_i^beta / (z_i + sigma_j) = R(z_i) / z_i^(1-beta)
```

on the training points. Columns are scaled by their maximum magnitude and an
LP64 LAPACK SVD solves the relative-error least-squares problem. Weights are
then rescaled to physical units. The poles, zero-shift term, and term count do
not change. Rank deficiency, failed SVD, and nonpositive/unrepresentable
weights are rejected; no residue is clipped or forced positive.

The complete reconstructed rule is revalidated against the inverse power and
the barycentric fit on all ordinary and enabled adaptive checks, with the
original tolerances unchanged. `residues_refitted` records whether the accepted
rule used this fallback. Sampled diagnostics and validation counts describe
the final rule, not the rejected direct conversion. This improves conversion
stability but does not certify the result or remove AAA's conditioning limits.

## Adaptive peak refinement

Enable the adaptive version through the advanced API:

```cpp
hybrid::AAAOptions options;
options.tolerance = 1.e-6;
options.adaptive_refinement = true;
options.adaptive_max_peaks = 8;
options.adaptive_search_iterations = 24;
const auto rule = hybrid::ComputeAAARationalApproximation(0.75, 0.1, 100.0, options);
```

The initial logarithmic fitting grid, greedy support selection, positivity
requirements, and SVD fitting are unchanged. Before accepting a converted
candidate, adaptive validation:

1. Evaluates the ordinary validation grids, training points, and endpoints.
2. Detects local maxima on the finest logarithmic midpoint grid, including
   endpoints as neighbours. Ranks peaks by the maximum of the partial-fraction
   relative error, the divided-barycentric relative error, and **twice** the
   representation discrepancy. The factor of two reflects its tighter
   `tolerance/2` acceptance limit.
3. Searches up to `adaptive_max_peaks` of those brackets using bounded
   golden-section maximization in **log(argument)**. Each bracket spans the
   two neighbouring grid points. Every trial contributes to all error
   diagnostics; the best observed point is retained even if search later moves
   elsewhere. Each search uses at most `adaptive_search_iterations + 2` checks
   and may stop early at floating-point resolution.
4. Applies the original acceptance tolerances to every grid and search check.
   After failure, adds up to `adaptive_max_peaks` distinct failing locations,
   including the worst checked location when it is new, to the training set.
   The next greedy iteration selects another support and refits using the
   enriched training data. `max_shifts` remains a hard limit.

This is opt-in: `ComputeAAAQuadrature` and default-constructed `AAAOptions`
retain their fixed-grid behaviour. Exact inverse and singleton rules do not
run peak searches. The added option/result fields require recompiling callers.

Keep a sufficiently dense validation grid. A search can only refine a detected
peak, and a bracket may contain more than one peak. Local searches improve
the sampled estimate but do not guarantee finding the global maximum or all
singularities. They neither certify a uniform error bound nor guarantee fewer
terms; stronger validation can reject a previously accepted candidate.

## Diagnostics are not certificates

The DT-compatible wrapper returns the sampled relative error and bound
availability. The detailed API additionally exposes barycentric/conversion
errors, support count, and validation count. For nontrivial AAA fits:

- `sampled_relative_error` is the largest checked value of
  `abs(value^beta * sum(weight/(value+shift)) - 1)`.
- `sampled_barycentric_relative_error` measures the divided barycentric fit
  against the same target on the same points.
- `sampled_representation_error` measures the difference between the two
  representations, divided by the exact inverse power.
- `validation_points` counts checks for the accepted candidate, including
  training points, endpoints, grids, and local searches; it is not a count of
  unique points and excludes checks of rejected candidates.
- `adaptive_validation_points` counts the subset performed by local searches;
  it is zero when those searches are disabled.
- `added_training_points` counts distinct locations added after rejected
  candidates, excluding the initial deduplicated grid. This applies to both
  fixed-grid and adaptive modes.
- `residues_refitted` is true when direct conversion required the validated
  fixed-pole least-squares reconstruction; false for exact/singleton rules.
- `relative_error_bound_available` is false and `relative_error_bound` is NaN.

These are finite-sample estimates evaluated with long-double intermediates using
the returned double coefficients. They do not prove a uniform bound between
points and do not include the errors of downstream shifted solves. On systems
where `long double` equals `double`, that evaluation has no extra precision.
Do not substitute an AAA estimate for DT's analytic `relative_error_bound`.
Interval certification and sampler integration remain separate future work.

## Failures and limitations

Invalid domains or options throw `std::invalid_argument`. Insufficient work
limits, floating-point range/conditioning problems, LAPACK failures, or failure
to find an admissible validated fit throw `std::runtime_error`. No partial rule
is returned and no fallback to DT occurs. Raising `max_shifts` also requires an
adequate `sample_count`; more terms do not necessarily cure conditioning.

AAA is not a positivity-preserving algorithm, so a fit may approximate the
scalar function well but still be unsuitable for the existing SPD shifted
solvers. Very broad spectral intervals, tight tolerances, or exponents near
zero can expose these limitations. Reproducibility is tested within one build;
bitwise equality across LAPACK implementations is not promised.

The tests exercise direct function-pointer substitution, shared result and
coefficient types, DT-compatible defaults and positional arguments, automatic
sampling budgets, scalar accuracy, positive-power evaluation,
admissibility, conversion consistency, repeated generation, work-limit edges,
invalid inputs, exact and singleton cases, and DT comparison. It deliberately
does not change `FractionalAction`, sampler parameters, or sampler diagnostics.
