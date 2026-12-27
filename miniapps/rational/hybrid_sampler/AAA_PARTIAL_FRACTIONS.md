# Export general AAA as poles and residues

`aaa_partial_fractions.hpp` provides a separate exporter for
`AAAFunctionApproximation`. It does not change either AAA fitting algorithm,
their existing interfaces, or their coefficients.

## Usage

```cpp
#include "aaa_partial_fractions.hpp"
#include <cmath>

const auto approximation = hybrid::ComputeAAAFunctionApproximation(
    [](double value) { return std::pow(value, -0.5); }, 0.1, 100.0);

hybrid::AAAPartialFractionOptions options;
options.absolute_tolerance = 1.e-11;
options.relative_tolerance = 1.e-8;
const auto fractions = hybrid::ExportAAAPartialFractions(approximation, options);

for (const auto &term : fractions.terms)
{
    const auto shift = -term.pole;
    const auto weight = term.residue;
}
const double value = fractions.Evaluate(1.0);
```

Link `hybrid::aaa_rational`. Poles and residues have type
`std::complex<double>` and are expressed in the **original physical variable**.
Real poles/residues have exactly zero imaginary components. Nonreal terms occur
in exact conjugate pairs; no imaginary part is silently discarded. Terms are
sorted by pole, first real component then imaginary component.

The result owns its coefficients. It does not retain the input approximation or
the original callback, and the exporter never invokes that callback.

## Keep the polynomial contribution

The complete exported representation is

```text
normalized = (value - fractions.origin) / fractions.scale

r(value) = sum_k fractions.polynomial[k] * normalized^k
           + sum_j fractions.terms[j].residue / (value - fractions.terms[j].pole).
```

The polynomial vector is in ascending powers of the **normalized** argument.
Its coefficients have function-value units. The midpoint origin and positive
scale keep its argument approximately in `[-1, 1]` on the original interval.
Poles and residues, in contrast, are already rescaled to physical units.
`Evaluate` includes both contributions and uses long-double intermediate
arithmetic; extra precision/range depends on the platform.

- `polynomial.size() == 1` means a constant contribution, including zero.
- A nonzero constant must be applied separately from shifted inverse solves.
- Higher-degree polynomial parts are retained, including for purely polynomial
  functions. They require polynomial operator actions if used with matrices.
- Do not discard a small polynomial coefficient merely because it looks small;
  the reported conversion diagnostics apply to the full representation only.

For example, `3 + 2/(value+3) - 4/(value+5)` exports a constant near `3`, poles
near `-3` and `-5`, and residues near `2` and `-4`. The negative residue is valid
and is not clipped. The real function `1/(1+value*value)` instead has poles
`+i`, `-i` and residues `-i/2`, `+i/2`.

### Relation to DT quadrature

The sign convention is exactly `shift = -pole`, `weight = residue`. However,
arbitrary functions do not guarantee DT's positive-weight, nonnegative-real-
shift structure. Positive real poles require negative shifts; complex pairs
require complex solves or an appropriate real block formulation. A real
callback alone does not imply SPD shifted systems.

The exporter therefore does **not** automatically return `DTQuadrature` or drop
the polynomial part to fit that container. A strict DT-style conversion must
first check that the polynomial part is zero, poles/residues are real, shifts
are nonnegative, and weights are positive. The original inverse-power
`ComputeAAAQuadrature` remains the specialized path with those restrictions.

## Conversion controls

| Option | Default | Meaning |
| --- | --- | --- |
| `absolute_tolerance` | `1e-11` | Finite nonnegative absolute conversion allowance. |
| `relative_tolerance` | `1e-8` | Finite nonnegative relative conversion allowance. |
| `degree_tolerance` | `1e-12` | Relative threshold in `[0,1)` for vanishing denominator moments. |
| `pole_tolerance` | `1e-7` | Normalized pole-separation threshold in `(0,1)`. |
| `validation_samples` | `1024` | At least two samples per initial validation grid. |
| `validation_refinements` | `2` | Additional grid doublings, in `[0,8]`. |

At least one conversion allowance must be positive. These options apply to
**conversion error against `approximation.Evaluate`**, not fitting error
against the original user function. Export tolerance cannot improve the
original fit's accuracy.

## Algorithm and numerical limits

1. Affinely normalize the argument and scale values/weights internally. Form
   denominator and numerator moments directly from the barycentric data.
2. Identify the effective denominator degree from its first numerically nonzero
   moment. Recover the polynomial part by series division at infinity.
3. Extract the remaining finite poles from an arrowhead generalized eigenproblem,
   without expanding the rational function into monomial numerator/denominator
   coefficients. When moments identify additional infinite poles, retain the
   required number of smallest-magnitude finite eigenvalue candidates.
4. Refine finite poles against the barycentric denominator using long-double
   Newton steps. For a simple pole `pole`, compute its residue from
   `numerator(pole) / denominator_derivative(pole)`, then rescale to physical
   units. Preserve conjugate symmetry in the rounded output.
5. Reject poles closer than the configured separation limit, overlapping
   derivative-based coefficient-perturbation neighbourhoods, unresolved
   derivatives, and poles that become coincident on rounding. No repeated-pole
   powers or Froissart pole-zero cleanup are implemented.
6. Compare the complete returned double-coefficient representation against the
   source on all support points, endpoints, and independent uniform-midpoint
   and Chebyshev grids. Default grids use 1,024, 2,048, and 4,096 subdivisions.

Rounded polynomial fits often have tiny leading denominator moments rather
than exact zeros. Treating these as nonzero can create enormous artificial
poles/residues and catastrophic cancellation. `degree_tolerance` permits a
**numerical degree reduction**, not a promise of algebraic identity everywhere.
The result reports its count as `denominator_degree_reduction`; all reductions
must still pass the requested conversion checks. Setting `degree_tolerance=0`
recognizes only exact moment cancellation and can cause otherwise useful
polynomial exports to fail. Excessive thresholds may misidentify the degree;
validation rejects conversions that then disagree at checked points.

Repeated poles require terms such as `coefficient/(value-pole)^2`, which cannot
be represented by this simple-pole result. They and numerically unresolved
clusters are rejected with `std::runtime_error` rather than forcibly split into
large cancelling simple fractions. Close but distinct poles may also be
rejected conservatively. Floating-point tests cannot guarantee detection of
every multiplicity or ill-conditioned case.

Nonfinite, overflowed, or underflowed nonzero exported coefficients cause an
error. In particular, a finite barycentric approximation need not have poles
and residues representable as doubles. Even representable coefficients may
lose too much accuracy through cancellation; failed validation throws rather
than returning an unchecked result. Retain the source barycentric form when
conversion is ill-conditioned.

## Diagnostics and errors

On success, `AAAPartialFractionApproximation` reports:

- `sampled_absolute_error`: maximum checked `abs(exported.Evaluate-source.Evaluate)`.
- `sampled_scaled_error`: maximum error divided by
  `absolute_tolerance + relative_tolerance*abs(source.Evaluate)`; at most one.
  A zero allowance requires exactly zero error.
- `validation_points`: distinct comparison-point count, including support nodes.
- Original interval endpoints and `denominator_degree_reduction`.

These diagnostics are **sampled conversion estimates, not certified uniform
bounds**, original-function error estimates, or shifted-solver error estimates.
Unsampled poles and errors can remain, and extrapolation is not validated.
The source fit's original accuracy diagnostics remain separate and unchanged.

Invalid coefficients, duplicate/out-of-interval support nodes, unordered or
nonfinite bounds, invalid options, and unsupported integer/storage budgets
throw `std::invalid_argument`. Numerical/eigenvalue failures, unresolved poles,
coefficient range failures, and excessive sampled conversion errors throw
`std::runtime_error`. Otherwise-valid allocations can throw `std::bad_alloc`.
The validation budget and LAPACK dimensions must fit supported integer sizes.

## Build and test

The existing standalone build includes the exporter and an example:

```sh
cmake -S hybrid_sampler/standalone -B build/rational-coefficients
cmake --build build/rational-coefficients -j 4
ctest --test-dir build/rational-coefficients --output-on-failure
build/rational-coefficients/export_aaa
```

C++17 and LP64 LAPACK/LAPACKE are required; MFEM/MPI are not needed by this
standalone build. The full project builds and installs the exporter under the
existing `HYBRID_BUILD_AAA=ON` option, with the same `hybrid::aaa_rational` target.
