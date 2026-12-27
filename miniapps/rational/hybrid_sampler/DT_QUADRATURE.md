# DT quadrature API

`dt_quadrature.hpp` provides the Dunford-Taylor (DT) coefficient generator used
by the hybrid sampler. It builds a rational approximation to a negative power
of a positive scalar, or a positive-definite operator via shifted solves.
The function returns coefficients, not a computed power or a solver.

## Interface

Include `dt_quadrature.hpp` and link `hybrid::dt_quadrature` (C++17). The symbols
are in namespace `hybrid`:

```cpp
struct DTQuadratureTerm
{
   double shift = 0.0;
   double weight = 1.0;
};

struct DTQuadrature
{
   std::vector<DTQuadratureTerm> terms;
   double relative_error_bound = 0.0;
   bool relative_error_bound_available = false;
   double sampled_relative_error = std::numeric_limits<double>::quiet_NaN();
};

DTQuadrature ComputeDTQuadrature(
   double beta, double lower_bound, double upper_bound,
   double tolerance = 1.e-6, int max_shifts = 512);
```

### Parameters

| Parameter | Meaning | Valid values / default |
| --- | --- | --- |
| `beta` | Exponent in the inverse power `value^(-beta)`, not in `value^beta`. | Finite, `0 < beta <= 1`; required. |
| `lower_bound` | Inclusive lower endpoint of the values to approximate. | Finite, strictly positive; required. |
| `upper_bound` | Inclusive upper endpoint of the values to approximate. | Finite, at least `lower_bound`; required. |
| `tolerance` | Requested uniform relative quadrature error. | Finite, `0 < tolerance < 1`; default `1.e-6`. |
| `max_shifts` | Maximum permitted number of terms, including an unshifted term if present. | Strictly positive integer; default `512`. |

The interval may consist of a single positive value. Zero and negative values,
complex arguments, and `beta = 0` are not supported by this API.

### Return value

| Member | Meaning |
| --- | --- |
| `terms` | Owning `std::vector` of coefficients. Its size is the number of shifted inverses to evaluate. |
| `terms[index].shift` | Denominator offset: the denominator is `value + shift`, not `value - shift`. |
| `terms[index].weight` | Coefficient multiplying that shifted inverse. |
| `relative_error_bound` | Analytic uniform relative quadrature error bound on the supplied interval. |
| `relative_error_bound_available` | Always true for a successfully generated DT rule; false for an empty default result. |
| `sampled_relative_error` | NaN for DT: the generator supplies an analytic bound, not a sampled estimate. |

For `0 < beta < 1`, the returned shifts are positive and ordered increasingly,
and all weights are positive. For `beta = 1`, the function returns the exact
inverse: one term with `shift = 0`, `weight = 1`, and bound zero. All inputs,
including `tolerance` and `max_shifts`, are still validated in this case.

The result owns its data; no caller-owned input objects must remain alive.
Default-constructing `DTQuadrature` gives an empty vector, not a usable rule.
Changing the returned coefficients invalidates the reported error guarantee.

The optional [AAA generator](AAA_RATIONAL.md) uses this same coefficient/result
type and the same five-argument signature. Its bound availability is false
(and bound NaN) except for the exact inverse case; its sampled estimate is not
a substitute for DT's certified bound. The additional diagnostic fields require
recompilation of existing callers, but DT's coefficients and bounds are unchanged.

## Approximation and accuracy

For a scalar `value` in `[lower_bound, upper_bound]`, define:

```text
exact         = value^(-beta)
approximation = sum over all terms of weight / (value + shift)
relative_error = abs(approximation - exact) / abs(exact)
```

The construction chooses the quadrature spacing and truncation limits so that,
in exact arithmetic:

```text
relative_error <= relative_error_bound <= tolerance
```

`relative_error_bound` combines the quadrature-spacing and both truncated-tail
bounds. It is not an error measured at one test point. No reference evaluation
with `std::pow` is needed to construct it. For example, a tolerance of `1.e-6`
requests a relative quadrature error of at most one part in a million, not an
absolute error of `1.e-6`.

This bound excludes floating-point roundoff and errors from any approximate
shifted solves. It does not bound spatial discretization error, random-sampling
error, or error in a downstream objective. The API checks the input interval
but cannot check values or spectra supplied later by the caller. There is no
guarantee outside the interval.

## Scalar examples

### Inverse power

This complete example approximates `2^(-0.75)`:

```cpp
#include "dt_quadrature.hpp"
#include <iomanip>
#include <iostream>

int main()
{
   const double beta = 0.75;
   const auto quadrature = hybrid::ComputeDTQuadrature(beta, 0.1, 100.0);
   const double value = 2.0;
   double approximation = 0.0;
   for (const auto &term : quadrature.terms)
   {
      approximation += term.weight/(value+term.shift);
   }
   std::cout << std::setprecision(12) << approximation << '\n';
}
```

### Positive fractional power

To compute `value^exponent` for `0 < exponent < 1`, use the identity:

```text
beta = 1 - exponent
value^exponent = value * value^(-beta)
              ~= sum over all terms of weight * value / (value + shift)
```

Multiplication by the positive `value` preserves the relative error bound.
Generate the rule once and reuse it for every value in the interval:

```cpp
#include "dt_quadrature.hpp"
#include <iomanip>
#include <iostream>

int main()
{
   const double exponent = 0.75;
   const auto quadrature = hybrid::ComputeDTQuadrature(
      1-exponent, 0.1, 100.0, 1.e-6, 512);
   std::cout << std::setprecision(12);
   for (double value : {0.1, 1.0, 2.0, 10.0, 100.0})
   {
      double approximation = 0.0;
      for (const auto &term : quadrature.terms)
      {
         approximation += term.weight*(value/(value+term.shift));
      }
      std::cout << value << ' ' << approximation << '\n';
   }
}
```

Here `beta` is `0.25`, not `0.75`. For exponents zero and one, use the exact
values `1` and `value` directly. The positive-power example is not a general
implementation for exponents outside `[0, 1]`.

The runnable [example](examples/use_dt_quadrature.cpp) also compares against
`std::pow` and checks the relative error. Prefer `std::pow` for ordinary scalar
calculations; the DT representation is primarily useful for operator powers.

## Choosing and reusing a rule

- Enclose every value of interest in the supplied interval. For an operator,
  supply bounds enclosing its spectrum; the API does not estimate eigenvalues.
- Reuse a rule with the same exponent for any subset of its original interval.
  Generate a new rule for a different exponent, a wider interval, or a stricter
  accuracy requirement than its reported bound satisfies.
- Wider spectral ratios, smaller tolerances, and fractional exponents near zero
  or one can require many terms. The exact `beta = 1` case is handled separately.
- `max_shifts` is a work limit, not a request for a fixed number of terms. A
  returned rule always fits the limit; the function never silently truncates it.

For a symmetric positive-definite matrix `matrix`, the scalar rational function
corresponds to the action:

```text
matrix^(-beta) * rhs ~= sum of weight * solution
where (matrix + shift * identity) * solution = rhs for each term
```

The caller must assemble and solve those shifted systems. In the finite-element
sampler, the shifts instead form `A + shift * G`, with mass matrix `G`; the
interval bounds the generalized eigenvalues in `A * mode = eigenvalue * G * mode`,
not the ordinary eigenvalues of `A`. The mass-aware load-to-field action is not
simply the Euclidean matrix power `A^(-beta)`.

## Failure handling

- `std::invalid_argument`: a nonfinite input or a domain violation listed in the
  parameter table. Correct the arguments before retrying.
- `std::runtime_error`: the required term count exceeds `max_shifts`, or
  quadrature parameters or coefficients exceed floating-point range. For a work
  limit failure, increase `max_shifts` or relax `tolerance`. A tighter interval
  can also help, but only if it still encloses all values or eigenvalues.
- Allocation exceptions may propagate from the owning vector.

Extreme intervals or exponents may encounter floating-point overflow or
underflow even when inputs satisfy the domain constraints. Increasing the work
limit does not fix a floating-point range failure. A failed call throws rather
than returning a partial rule.

## Build and link

The coefficient implementation has no MFEM or MPI dependencies and needs no MPI
initialization, mesh, solver, or random state. From the parent workspace, build
and run the existing standalone example with:

```bash
c++ -std=c++17 -O2 -Ihybrid_sampler/include \
  hybrid_sampler/src/dt_quadrature.cpp \
  hybrid_sampler/examples/use_dt_quadrature.cpp -o /tmp/use_dt_quadrature
/tmp/use_dt_quadrature
```

To compile either complete example above, replace the example source path with
your own source file. This is a compiled library, not a header-only API.

For an application using the installed package:

```cmake
find_package(HybridSampler CONFIG REQUIRED)
target_link_libraries(my_program PRIVATE hybrid::dt_quadrature)
```

See the [project build instructions](README.md#build-and-use) for installation
and package paths. `hybrid::sampler` already links the coefficient library
publicly. Configuring the full project or calling `find_package(HybridSampler)`
still requires MFEM/MPI; the standalone compile avoids those configuration
dependencies.
