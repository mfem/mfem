#include "mfem.hpp"
#include "unit_tests.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

using namespace mfem;

namespace
{

using Smoother = Chebyshev4Smoother;
static_assert(!std::is_constructible<Smoother, const Operator &, const Vector &,
              const Array<int> &, int, Smoother::Kind>::value,
              "a polynomial kind must not be interpreted as a spectral bound");

double FourthKindErrorFactor(int degree, double scaled_eigenvalue,
                             Chebyshev4Smoother::Kind kind)
{
   const int harmonic = 2*degree + 1;
   if (kind == Chebyshev4Smoother::FOURTH)
   {
      const double root = std::sqrt(scaled_eigenvalue);
      return std::sin(harmonic*std::asin(root))/(harmonic*root);
   }
   const double first_extremum = std::sin(std::acos(-1.0)/(2*harmonic));
   const double shift = (1-scaled_eigenvalue)*first_extremum*first_extremum;
   const double argument = std::sqrt(scaled_eigenvalue + shift);
   return first_extremum*std::sin(harmonic*std::asin(argument))/argument;
}

void CheckFourthKindValue(double actual, double expected)
{
   const double epsilon = std::numeric_limits<real_t>::epsilon();
   const double tolerance = std::max(5e-14, 64.0*epsilon);
   const double error = std::abs(actual - expected);
   CAPTURE(actual, expected);
   REQUIRE(std::isfinite(error));
   REQUIRE(error <= tolerance*(1.0 + std::abs(expected)));
}

}

TEST_CASE("Fourth-kind smoother owns the effective diagonal", "[Chebyshev4Smoother]")
{
   Vector actual{4.0, 1.0, 1.0};
   SparseMatrix matrix(actual);
   const real_t nan = std::numeric_limits<real_t>::quiet_NaN();
   Vector diagonal{4.0_r, 0.0_r, nan};
   Array<int> essential({2, 1, 2});
   Smoother smoother(matrix, diagonal, essential, 1, 4.0_r/3, Smoother::FOURTH);
   diagonal = nan;
   essential = -1;
   smoother.SetOperator(matrix);
   Vector rhs{4.0, 3.0, -6.0};
   smoother.Mult(rhs, rhs);
   const real_t *solution = rhs.HostRead();
   CHECK(solution[0] == MFEM_Approx(1));
   CHECK(solution[1] == MFEM_Approx(3));
   CHECK(solution[2] == MFEM_Approx(-6));
}

#ifdef MFEM_USE_EXCEPTIONS
TEST_CASE("Fourth-kind smoother rejects invalid setup", "[Chebyshev4Smoother]")
{
   IdentityOperator identity(2), other(2);
   DenseMatrix rectangular(2, 3);
   Vector diagonal{1.0, 1.0}, short_vector(1);
   Array<int> essential;
   Smoother valid(identity, diagonal, essential, 1, 2.0);
   REQUIRE_THROWS_AS(Smoother(rectangular, diagonal, essential, 1, 2.0), ErrorException);
   REQUIRE_THROWS_AS(Smoother(identity, short_vector, essential, 1, 2.0), ErrorException);
   REQUIRE_THROWS_AS(Smoother(identity, diagonal, essential, 0, 2.0), ErrorException);
   REQUIRE_THROWS_AS(Smoother(identity, diagonal, essential, 1, 2.0,
                              static_cast<Smoother::Kind>(2)), ErrorException);
   REQUIRE_THROWS_AS(Smoother(identity, diagonal, essential, Smoother::MAX_OPT_ORDER+1,
                              2.0), ErrorException);
   REQUIRE_NOTHROW(Smoother(identity, diagonal, essential, Smoother::MAX_OPT_ORDER+1,
                            2.0, Smoother::FOURTH));
   REQUIRE_THROWS_AS(valid.SetOperator(other), ErrorException);
   REQUIRE_THROWS_AS(valid.SetOperator(valid), ErrorException);

   const real_t nan = std::numeric_limits<real_t>::quiet_NaN();
   const real_t inf = std::numeric_limits<real_t>::infinity();
   for (real_t value : {0.0_r, -1.0_r, nan, inf, -inf})
   {
      REQUIRE_THROWS_AS(Smoother(identity, diagonal, essential, 1, value), ErrorException);
      diagonal.HostReadWrite()[0] = value;
      REQUIRE_THROWS_AS(Smoother(identity, diagonal, essential, 1, 2.0), ErrorException);
      diagonal.HostReadWrite()[0] = 1;
   }
   diagonal.HostReadWrite()[0] = std::numeric_limits<real_t>::denorm_min();
   REQUIRE_THROWS_AS(Smoother(identity, diagonal, essential, 1, 2.0), ErrorException);
   diagonal.HostReadWrite()[0] = 1;
   for (int index : {-1, 2})
   {
      Array<int> bad({index});
      REQUIRE_THROWS_AS(Smoother(identity, diagonal, bad, 1, 2.0), ErrorException);
   }
   for (bool use_guess : {false, true})
   {
      valid.iterative_mode = use_guess;
      REQUIRE_THROWS_AS(valid.Mult(diagonal, short_vector), ErrorException);
      REQUIRE_THROWS_AS(valid.Mult(short_vector, diagonal), ErrorException);
   }
}
#endif

#ifndef MFEM_USE_MPI
TEST_CASE("Fourth-kind absolute row bound", "[Chebyshev4Smoother]")
{
   const real_t nan = std::numeric_limits<real_t>::quiet_NaN();
   Vector diagonal{2.0_r, nan}, sums{5.0_r, nan};
   Array<int> essential({1});
   const real_t bound = Smoother::MaxScaledAbsRowSum(sums, diagonal, essential);
   CHECK(bound >= 2.5);
   CHECK(bound == MFEM_Approx(2.5));
#ifdef MFEM_USE_EXCEPTIONS
   sums(0) = 1;
   REQUIRE_THROWS_AS(Smoother::MaxScaledAbsRowSum(sums, diagonal, essential),
                     ErrorException);
#endif
}
#endif

TEST_CASE("Fourth-kind Chebyshev smoother on a diagonally scaled SPD operator",
          "[Chebyshev4Smoother]")
{
   const auto kind = GENERATE(Chebyshev4Smoother::FOURTH,
                              Chebyshev4Smoother::OPT_FOURTH);
   const int degree = GENERATE(range(1, 17));
   CAPTURE(kind, degree);

   SparseMatrix matrix(2);
   matrix.Add(0, 0, 1.0);
   matrix.Add(0, 1, 2.0);
   matrix.Add(1, 0, 2.0);
   matrix.Add(1, 1, 16.0);
   matrix.Finalize();
   Vector diagonal(2);
   matrix.GetDiag(diagonal);
   Array<int> essential;

   SECTION("Polynomial action with zero and nonzero initial guesses")
   {
      const Vector rhs{2.5, 8.0};
      const double pi = std::acos(-1.0);
      for (int sample = 1; sample <= 17; ++sample)
      {
         const double root = std::sin(sample*pi/34);
         const real_t bound = real_t(1.5/(root*root));
         Chebyshev4Smoother smoother(matrix, diagonal, essential, degree,
                                     bound, kind);
         const double high = FourthKindErrorFactor(degree, 1.5/bound, kind);
         const double low = FourthKindErrorFactor(degree, 0.5/bound, kind);
         for (bool use_guess : {false, true})
         {
            Vector solution{0.0, 0.5};
            smoother.iterative_mode = use_guess;
            smoother.Mult(rhs, solution);

            const double high_error = (use_guess ? 0.5 : 1.5)*high;
            const double low_error = (use_guess ? 1.5 : 0.5)*low;
            const real_t *result = solution.HostRead();
            CAPTURE(sample, bound, use_guess);
            CheckFourthKindValue(result[0], 2.0 - (high_error + low_error));
            CheckFourthKindValue(result[1],
                                 0.25 - 0.25*(high_error - low_error));
         }
      }
   }

   SECTION("Zero-guess action is symmetric in the Euclidean inner product")
   {
      Chebyshev4Smoother smoother(matrix, diagonal, essential, degree,
                                  2.0, kind);
      const Vector left{1.0, 0.0}, right{0.0, 1.0};
      Vector smooth_left(2), smooth_right(2);
      Vector transpose_left(2), transpose_right(2);
      smoother.iterative_mode = false;
      smoother.Mult(left, smooth_left);
      smoother.Mult(right, smooth_right);
      smoother.MultTranspose(left, transpose_left);
      smoother.MultTranspose(right, transpose_right);
      const real_t *left_column = smooth_left.HostRead();
      const real_t *right_column = smooth_right.HostRead();
      CheckFourthKindValue(left_column[1], right_column[0]);
      for (int row = 0; row < 2; ++row)
      {
         CheckFourthKindValue(transpose_left.HostRead()[row], left_column[row]);
         CheckFourthKindValue(transpose_right.HostRead()[row],
                              right_column[row]);
      }
   }
}

#ifdef MFEM_USE_MPI
namespace
{

class TwoRankTridiagonal : public Operator
{
private:
   const int counts[2], offsets[2];
   const real_t diagonal, off_diagonal;
   mutable Vector global;

public:
   TwoRankTridiagonal(int size, int first_count, real_t diagonal,
                      real_t off_diagonal)
      : Operator(Mpi::Root() ? first_count : size - first_count),
        counts{first_count, size - first_count}, offsets{0, first_count},
        diagonal(diagonal), off_diagonal(off_diagonal), global(size) { }

   int FirstRow() const { return offsets[Mpi::WorldRank()]; }

   void Mult(const Vector &input, Vector &output) const override
   {
      real_t *values = global.HostWrite();
      const auto type = MPITypeMap<real_t>::mpi_type;
      MPI_Allgatherv(input.HostRead(), height, type, values, counts, offsets,
                     type, MPI_COMM_WORLD);
      auto result = output.HostWrite();
      for (int row = 0; row < height; ++row)
      {
         const int index = FirstRow() + row;
         result[row] = diagonal * values[index];
         if (index > 0) { result[row] += off_diagonal * values[index-1]; }
         if (index+1 < global.Size()) { result[row] += off_diagonal * values[index+1]; }
      }
   }
};

}

TEST_CASE("Fourth-kind smoother preserves the distributed high-mode damping",
          "[Chebyshev4Smoother][Parallel]")
{
   if (Mpi::WorldSize() != 2) { return; }
   Array<int> essential;
   SECTION("Opposite signs on the two ranks, rho = 1.9, not 0.1")
   {
      TwoRankTridiagonal matrix(2, 1, 1, -0.9_r);
      Vector diagonal{1.0}, sums{std::nextafter(1.9_r, 2.0_r)};
      const real_t bound = Smoother::MaxScaledAbsRowSum(sums, diagonal,
                                                        essential, MPI_COMM_WORLD);
      CHECK(bound >= 1.9_r);
      CHECK(bound == MFEM_Approx(1.9));
      Vector exact(1), rhs(1), result(1);
      exact = Mpi::Root() ? 1.0 : -1.0;
      matrix.Mult(exact, rhs);
      for (int degree : {1, 3})
      {
         Smoother smoother(matrix, diagonal, essential, degree, bound);
         smoother.Mult(rhs, result);
         const double factor = FourthKindErrorFactor(degree, 1.9_r/bound,
                                                     Smoother::OPT_FOURTH);
         const double error = 1 - result.HostRead()[0] / exact.HostRead()[0];
         CHECK(error == MFEM_Approx(factor));
         CHECK(std::abs(error) <= 0.5 + 1e-12);
      }
   }
   SECTION("Asymmetric row maxima and an empty owner")
   {
      for (int first_count : {1, 0})
      {
         TwoRankTridiagonal matrix(3, first_count, 2, -1);
         const int size = matrix.Height();
         Vector diagonal(size), sums(size), exact(size), rhs(size), result(size);
         diagonal = 2.0;
         for (int row = 0; row < size; ++row)
         {
            const bool middle = matrix.FirstRow()+row == 1;
            sums(row) = middle ? 4 : 3;
            exact(row) = middle ? -std::sqrt(2.0_r) : 1;
         }
         const real_t bound = Smoother::MaxScaledAbsRowSum(sums, diagonal,
                                                           essential, MPI_COMM_WORLD);
         CHECK(bound >= 2);
         CHECK(bound == MFEM_Approx(2));
         matrix.Mult(exact, rhs);
         Smoother smoother(matrix, diagonal, essential, 3, bound, Smoother::FOURTH);
         smoother.Mult(rhs, result);
         const double high = (1 + std::sqrt(0.5))/bound;
         const double factor = FourthKindErrorFactor(3, high, Smoother::FOURTH);
         for (int row = 0; row < size; ++row)
         {
            CHECK(result.HostRead()[row] == MFEM_Approx((1-factor)*exact.HostRead()[row]));
         }
      }
   }
}

TEST_CASE("Fourth-kind row bound uses only the level communicator",
          "[Chebyshev4Smoother][Parallel]")
{
   Vector diagonal{1.0}, sums{1.0_r + Mpi::WorldRank()};
   Array<int> essential;
   real_t bound = Smoother::MaxScaledAbsRowSum(sums, diagonal, essential,
                                               MPI_COMM_SELF);
   CHECK(bound == MFEM_Approx(sums(0)));
   essential.Append(0);
   sums(0) = diagonal(0) = std::numeric_limits<real_t>::quiet_NaN();
   bound = Smoother::MaxScaledAbsRowSum(sums, diagonal, essential, MPI_COMM_WORLD);
   CHECK(bound == 1);
}

#ifdef MFEM_USE_EXCEPTIONS
TEST_CASE("Fourth-kind row bound rejects invalid data collectively",
          "[Chebyshev4Smoother][Parallel]")
{
   Vector diagonal{1.0}, sums{1.0};
   Array<int> essential;
   SECTION("Globally empty") { sums.SetSize(0); diagonal.SetSize(0); }
   SECTION("Mismatched local sizes") { if (Mpi::Root()) { sums.SetSize(0); } }
   SECTION("Bad local essential index") { if (Mpi::Root()) { essential.Append(1); } }
   SECTION("Nonpositive diagonal") { if (Mpi::Root()) { diagonal(0) = 0; } }
   SECTION("Understated local sum") { if (Mpi::Root()) { sums(0) = 0.5; } }
   SECTION("Nonfinite local sum")
   {
      if (Mpi::Root()) { sums(0) = std::numeric_limits<real_t>::quiet_NaN(); }
   }
   REQUIRE_THROWS_AS(Smoother::MaxScaledAbsRowSum(sums, diagonal, essential,
                                                  MPI_COMM_WORLD), ErrorException);
}
#endif
#endif
