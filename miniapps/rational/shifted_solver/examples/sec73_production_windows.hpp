#ifndef SEC73_PRODUCTION_WINDOWS_HPP
#define SEC73_PRODUCTION_WINDOWS_HPP

#include "sec73_pcg.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

namespace sec73
{

inline constexpr int production_blocks = 12;
inline constexpr std::uint64_t production_seed = 202612220074ULL;

inline std::uint64_t ProductionDraw(int cells, int order, bool dense, int block, int slot)
{
   return (std::uint64_t{3} << 56) | (std::uint64_t(order) << 48) | (std::uint64_t(dense) << 40) |
          (std::uint64_t(cells) << 32) | (std::uint64_t(block) << 2) | std::uint64_t(slot);
}

struct TimedField
{
   std::uint64_t draw = 0, rhs_hash = 0, solution_hash = 0;
   hybrid::Sec73PCGResult result;
   double load_s = 0, solve_s = 0, elapsed_s = 0;
};

struct CellRecord
{
   double mesh_s = 0, setup_s = 0, pc_setup_s = 0, teardown_s = 0, steady_s = 0;
   double coarse_preassembly_s = 0;
   long peak_kib = 0;
   std::array<TimedField, 4> fields;
};

struct ProductionWindows
{
   int cold_rank, steady_rank, four_rank;
   double cold_ms, setup_ms, pc_setup_ms, steady_ms, load_ms, solve_ms, other_ms, four_ms;
};

inline std::optional<ProductionWindows> SummarizeProduction(const std::array<CellRecord, 2> &ranks)
{
   constexpr long max_kib = 48L*1024*1024;
   auto nonnegative = [](double value) { return std::isfinite(value) && value >= 0; };
   auto steady_load = [](const CellRecord &row) { return row.fields[2].load_s + row.fields[3].load_s; };
   auto steady_solve = [](const CellRecord &row) { return row.fields[2].solve_s + row.fields[3].solve_s; };
   for (const auto &row : ranks)
   {
      if (row.peak_kib <= 0 || row.peak_kib > max_kib || !nonnegative(row.mesh_s) ||
          !nonnegative(row.teardown_s) || !nonnegative(row.setup_s) ||
          !nonnegative(row.pc_setup_s) || row.pc_setup_s > row.setup_s) { return std::nullopt; }
      double previous = row.setup_s;
      for (std::size_t slot = 0; slot < row.fields.size(); ++slot)
      {
         const auto &field = row.fields[slot];
         const auto &result = field.result;
         const auto &reference = ranks[0].fields[slot];
         if (result.status != hybrid::Sec73PCGStatus::Converged || !nonnegative(result.relative_residual) ||
             result.relative_residual > hybrid::Sec73PCG::relative_tolerance || result.restarts < 0 ||
             result.iterations < result.restarts || result.iterations > hybrid::Sec73PCG::max_iterations ||
             field.draw != reference.draw || result.iterations != reference.result.iterations ||
             result.restarts != reference.result.restarts || result.relative_residual != reference.result.relative_residual ||
             !nonnegative(field.load_s) || !nonnegative(field.solve_s) || !nonnegative(field.elapsed_s) ||
             field.elapsed_s-previous < field.load_s+field.solve_s) { return std::nullopt; }
         previous = field.elapsed_s;
      }
      if (!nonnegative(row.steady_s) || row.steady_s <= 0 || row.fields[0].elapsed_s <= 0 ||
          row.steady_s > row.fields[3].elapsed_s-row.fields[1].elapsed_s ||
          row.steady_s < steady_load(row)+steady_solve(row)) { return std::nullopt; }
   }
   if (ranks[0].peak_kib + ranks[1].peak_kib > max_kib) { return std::nullopt; }
   const int cold_rank = ranks[1].fields[0].elapsed_s > ranks[0].fields[0].elapsed_s;
   const int steady_rank = ranks[1].steady_s > ranks[0].steady_s;
   const int four_rank = ranks[1].fields[3].elapsed_s > ranks[0].fields[3].elapsed_s;
   const auto &cold = ranks[cold_rank];
   const auto &steady = ranks[steady_rank];
   const double load = steady_load(steady), solve = steady_solve(steady);
   return ProductionWindows{cold_rank, steady_rank, four_rank, 1000*cold.fields[0].elapsed_s,
                            1000*cold.setup_s, 1000*cold.pc_setup_s, 500*steady.steady_s,
                            500*load, 500*solve, 500*(steady.steady_s-(load+solve)),
                            250*ranks[four_rank].fields[3].elapsed_s};
}

}
#endif
