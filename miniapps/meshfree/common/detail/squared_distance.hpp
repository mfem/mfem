#ifndef MFEM_MESHFREE_SQUARED_DISTANCE_HPP
#define MFEM_MESHFREE_SQUARED_DISTANCE_HPP

#include "config/config.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace mfem
{
namespace meshfree
{
namespace detail
{

class ExactSquaredDifference
{
   using Limits = std::numeric_limits<real_t>;
   static_assert(Limits::radix == 2 && Limits::digits <= 53);
   static constexpr int digit_bits = 24;
   static constexpr std::int64_t radix = std::int64_t{1} << digit_bits;
   static constexpr int lowest_bit = Limits::min_exponent - Limits::digits;
   static constexpr int words = (Limits::max_exponent + 2 - lowest_bit + digit_bits - 1) / digit_bits;
   std::array<std::int64_t, 2 * words> bins{};

   struct Coordinate
   {
      int highest = 0, count = 0;
      std::array<int, (Limits::digits + 2 * digit_bits - 2) / digit_bits> digits;

      explicit Coordinate(real_t value, int shift = 0)
      {
         if (value == 0) { return; }
         int exponent;
         const real_t fraction = std::frexp(value, &exponent);
         exponent += shift;
         highest = (exponent - 1 - lowest_bit) / digit_bits;
         real_t part = std::ldexp(fraction, exponent - lowest_bit - highest * digit_bits);
         while (part != 0)
         {
            const int digit = static_cast<int>(part);
            digits[count++] = digit;
            part = std::ldexp(part - digit, digit_bits);
         }
      }
   };

   void AddProduct(const Coordinate &left, const Coordinate &right, int factor)
   {
      for (int first = 0; first < left.count; ++first)
      {
         for (int second = 0; second < right.count; ++second)
         {
            bins[left.highest - first + right.highest - second] +=
               std::int64_t(factor) * left.digits[first] * right.digits[second];
         }
      }
   }

public:
   /// Compare a squared distance with (radius * 2^shift)^2; shift is nonnegative.
   static int CompareRadius(const real_t *from, const real_t *to, int dimension,
                            real_t radius, int shift = 0)
   {
      int exponent;
      std::frexp(radius, &exponent);
      if (radius != 0 && shift > Limits::max_exponent + 2 - exponent) { return -1; }
      ExactSquaredDifference difference;
      difference.AddSquaredDistance(from, to, dimension, 1);
      const Coordinate boundary(radius, shift);
      difference.AddProduct(boundary, boundary, -1);
      return difference.Sign();
   }

   void AddSquaredDistance(const real_t *from, const real_t *to, int dimension, int sign)
   {
      for (int axis = 0; axis < dimension; ++axis)
      {
         const Coordinate first(from[axis]), second(to[axis]);
         AddProduct(first, first, sign);
         AddProduct(first, second, -2 * sign);
         AddProduct(second, second, sign);
      }
   }

   int Sign() const
   {
      std::int64_t carry = 0;
      bool nonzero = false;
      for (const auto bin : bins)
      {
         const auto value = bin + carry, remainder = value % radix;
         nonzero |= remainder != 0;
         carry = value / radix - (remainder < 0);
      }
      return carry < 0 ? -1 : int(carry > 0 || nonzero);
   }
};

struct SquaredDistance
{
   const real_t *from, *to;
   double estimate;

   static SquaredDistance Measure(const real_t *from, const real_t *to,
                                  int dimension, int scale)
   {
      double squared = 0;
      for (int axis = 0; axis < dimension; ++axis)
      {
         const double delta = std::ldexp(double(from[axis]), scale) -
                              std::ldexp(double(to[axis]), scale);
         squared += delta * delta;
      }
      return {from, to, squared};
   }

   int Compare(const SquaredDistance &other, int dimension) const
   {
      using Limits = std::numeric_limits<double>;
      const double gap = estimate - other.estimate;
      const double bound = 128 * (Limits::epsilon() * std::max(estimate, other.estimate) +
                                  Limits::min());
      if (std::abs(gap) > bound) { return gap < 0 ? -1 : 1; }
      ExactSquaredDifference exact;
      exact.AddSquaredDistance(from, to, dimension, 1);
      exact.AddSquaredDistance(other.from, other.to, dimension, -1);
      return exact.Sign();
   }
};

}
}
}
#endif
