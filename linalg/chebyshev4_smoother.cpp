#include "chebyshev4_smoother.hpp"
#include "../general/communication.hpp"
#include "../general/forall.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace mfem
{

namespace
{

const real_t *OptimizedWeights(int order)
{
   static constexpr real_t table[] =
   {
      1.125000000000000_r,
      1.02387287570313_r, 1.26408905371085_r,
      1.00842544782028_r, 1.08867839208730_r, 1.33753125909618_r,
      1.00391310427285_r, 1.04035811188593_r, 1.14863498546254_r,
      1.38268869241000_r,
      1.00212930146164_r, 1.02173711549260_r, 1.07872433192603_r,
      1.19810065292663_r, 1.41322542791682_r,
      1.00128517255940_r, 1.01304293035233_r, 1.04678215124113_r,
      1.11616489419675_r, 1.23829020218444_r, 1.43524297106744_r,
      1.00083464397912_r, 1.00843949430122_r, 1.03008707768713_r,
      1.07408384092003_r, 1.15036186707366_r, 1.27116474046139_r,
      1.45186658649364_r,
      1.00057246631197_r, 1.00577427662415_r, 1.02050187922941_r,
      1.05019803444565_r, 1.10115572984941_r, 1.18086042806856_r,
      1.29838585382576_r, 1.46486073151099_r,
      1.00040960072832_r, 1.00412439506106_r, 1.01460212148266_r,
      1.03561113626671_r, 1.07139972529194_r, 1.12688273710962_r,
      1.20785219140729_r, 1.32121930716746_r, 1.47529642820699_r,
      1.00030312229652_r, 1.00304840660796_r, 1.01077022715387_r,
      1.02619011597640_r, 1.05231724933755_r, 1.09255743207549_r,
      1.15083376663972_r, 1.23172250870894_r, 1.34060802024460_r,
      1.48386124407011_r,
      1.00023058595209_r, 1.00231675024028_r, 1.00817245396304_r,
      1.01982986566342_r, 1.03950210235324_r, 1.06965042700541_r,
      1.11305754295742_r, 1.17290876275564_r, 1.25288300576792_r,
      1.35725579919519_r, 1.49101672564139_r,
      1.00017947200828_r, 1.00180189139619_r, 1.00634861907307_r,
      1.01537864566306_r, 1.03056942830760_r, 1.05376019693943_r,
      1.08699862592072_r, 1.13259183097913_r, 1.19316273358172_r,
      1.27171293675110_r, 1.37169337969799_r, 1.49708418575562_r,
      1.00014241921559_r, 1.00142906932629_r, 1.00503028986298_r,
      1.01216910518495_r, 1.02414874342792_r, 1.04238158880820_r,
      1.06842008128700_r, 1.10399010936759_r, 1.15102748242645_r,
      1.21171811910125_r, 1.28854264865128_r, 1.38432619380991_r,
      1.50229418757368_r,
      1.00011490538261_r, 1.00115246376914_r, 1.00405357333264_r,
      1.00979590573153_r, 1.01941300472994_r, 1.03401425035436_r,
      1.05480599606629_r, 1.08311420301813_r, 1.12040891660892_r,
      1.16833095655446_r, 1.22872122288238_r, 1.30365305707817_r,
      1.39546814053678_r, 1.50681646209583_r,
      1.00009404750752_r, 1.00094291696343_r, 1.00331449056444_r,
      1.00800294833816_r, 1.01584236259140_r, 1.02772083317705_r,
      1.04459535422831_r, 1.06750761206125_r, 1.09760092545889_r,
      1.13613855366157_r, 1.18452361426236_r, 1.24432087304475_r,
      1.31728069083392_r, 1.40536543893560_r, 1.51077872501845_r,
      1.00007794828179_r, 1.00078126847253_r, 1.00274487974401_r,
      1.00662291017015_r, 1.01309858836971_r, 1.02289448329337_r,
      1.03678321409983_r, 1.05559875719896_r, 1.08024848405560_r,
      1.11172607131497_r, 1.15112543431072_r, 1.19965584614973_r,
      1.25865841744946_r, 1.32962412656664_r, 1.41421360695576_r,
      1.51427891730346_r,
   };
   constexpr int orders = Chebyshev4Smoother::MAX_OPT_ORDER;
   static_assert(sizeof(table)/sizeof(table[0]) == orders*(orders+1)/2,
                 "incomplete optimized fourth-kind weight table");
   return table + (order * (order - 1)) / 2;
}

real_t LocalScaling(const Vector &diagonal, const Array<int> &ess_tdofs,
                    const Vector *abs_row_sums, real_t lambda_max,
                    Vector *scaled_inverse)
{
   const int size = diagonal.Size();
   const real_t invalid = std::numeric_limits<real_t>::infinity();
   const real_t largest = std::numeric_limits<real_t>::max();
   if (size < 0 || (abs_row_sums && abs_row_sums->Size() != size))
   {
      return invalid;
   }
   std::vector<char> essential(size, 0);
   const auto indices = ess_tdofs.HostRead();
   for (int entry = 0; entry < ess_tdofs.Size(); ++entry)
   {
      const int row = indices[entry];
      if (row < 0 || row >= size) { return invalid; }
      essential[row] = 1;
   }

   const auto diag = diagonal.HostRead();
   const auto sums = abs_row_sums ? abs_row_sums->HostRead() : nullptr;
   auto scale = scaled_inverse ? scaled_inverse->HostWrite() : nullptr;
   real_t upper = 0;
   for (int row = 0; row < size; ++row)
   {
      const real_t value = essential[row] ? 1 : diag[row];
      if (!IsFinite(value) || value <= 0 || (value < 1 && value*largest < 1))
      {
         return invalid;
      }
      const real_t inverse = 1 / value;
      if (!(inverse > 0 && IsFinite(inverse))) { return invalid; }
      if (scale)
      {
         if (lambda_max < 1 && inverse > lambda_max*largest) { return invalid; }
         scale[row] = inverse / lambda_max;
         if (!(scale[row] > 0 && IsFinite(scale[row]))) { return invalid; }
      }
      if (sums)
      {
         real_t bound = 1;
         if (!essential[row])
         {
            const real_t sum = sums[row];
            if (!IsFinite(sum) || sum < value ||
                (value < 1 && sum >= value*largest) ||
                (inverse > 1 && sum >= largest/inverse)) { return invalid; }
            bound = std::max(sum / value, sum * inverse);
            if (bound == largest) { return invalid; }
            bound = std::nextafter(bound, invalid);
         }
         upper = std::max(upper, bound);
      }
   }
   return upper;
}

}

real_t Chebyshev4Smoother::MaxScaledAbsRowSum(const Vector &abs_row_sums,
                                              const Vector &diagonal,
                                              const Array<int> &ess_tdofs
#ifdef MFEM_USE_MPI
                                              , MPI_Comm comm
#endif
                                             )
{
   real_t bound = LocalScaling(diagonal, ess_tdofs, &abs_row_sums, 1, nullptr);
#ifdef MFEM_USE_MPI
   MFEM_VERIFY(comm != MPI_COMM_NULL, "pass the level communicator");
   MPI_Allreduce(MPI_IN_PLACE, &bound, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX,
                 comm);
#endif
   MFEM_VERIFY(IsFinite(bound),
               "invalid row majorant, diagonal or essential true dof");
   MFEM_VERIFY(bound > 0, "cannot bound an empty level");
   return bound;
}

Chebyshev4Smoother::Chebyshev4Smoother(const Operator &oper,
                                       const Vector &diagonal,
                                       const Array<int> &ess_tdofs, int order,
                                       real_t lambda_max, Kind kind)
   : Solver(oper.Height()), oper(oper), order(order), lambda_max(lambda_max),
     weights(nullptr)
{
   MFEM_VERIFY(height >= 0 && oper.Width() == height,
               "expected a square operator");
   MFEM_VERIFY(diagonal.Size() == height, "incompatible diagonal size");
   MFEM_VERIFY(order > 0, "order must be positive");
   MFEM_VERIFY(kind == FOURTH || kind == OPT_FOURTH, "unknown polynomial kind");
   MFEM_VERIFY(IsFinite(lambda_max) && lambda_max > 0,
               "lambda_max must be finite and positive");
   if (kind == OPT_FOURTH)
   {
      MFEM_VERIFY(order <= MAX_OPT_ORDER,
                  "no optimized weights for order " << order);
      weights = OptimizedWeights(order);
   }

   scaled_inverse.SetSize(height);
   const real_t status = LocalScaling(diagonal, ess_tdofs, nullptr, lambda_max,
                                      &scaled_inverse);
   MFEM_VERIFY(IsFinite(status),
               "invalid essential true dof or nonpositive/nonfinite scaling");
   scaled_inverse.UseDevice(true);
   for (Vector *work : {&residual, &direction, &action})
   {
      work->SetSize(height);
      work->UseDevice(true);
   }
}

void Chebyshev4Smoother::SetOperator(const Operator &op)
{
   MFEM_VERIFY(&op == &oper && op.Height() == height && op.Width() == width,
               "construct a new smoother for a new operator");
}

void Chebyshev4Smoother::Mult(const Vector &b, Vector &x) const
{
   MFEM_VERIFY(b.Size() == width && x.Size() == height,
               "incompatible vector size");
   x.UseDevice(true);
   if (iterative_mode)
   {
      oper.Mult(x, residual);
      subtract(b, residual, residual);
   }
   else
   {
      residual = b;
      x = 0.0;
   }

   const auto scale = scaled_inverse.Read();
   const auto rhs = residual.Read();
   auto initial = direction.Write();
   mfem::forall(height, [=] MFEM_HOST_DEVICE (int row)
   {
      initial[row] = (4.0_r / 3) * (scale[row] * rhs[row]);
   });

   for (int step = 1; step < order; ++step)
   {
      x.Add(weights ? weights[step-1] : 1, direction);
      oper.Mult(direction, action);
      const real_t denominator = 2.0_r * step + 3;
      const real_t carry = (2.0_r * step - 1) / denominator;
      const real_t update = (8.0_r * step + 4) / denominator;
      const auto applied = action.Read();
      auto resid = residual.ReadWrite();
      auto delta = direction.ReadWrite();
      mfem::forall(height, [=] MFEM_HOST_DEVICE (int row)
      {
         resid[row] -= applied[row];
         delta[row] = carry * delta[row] + update * (scale[row] * resid[row]);
      });
   }
   x.Add(weights ? weights[order-1] : 1, direction);
}

}
