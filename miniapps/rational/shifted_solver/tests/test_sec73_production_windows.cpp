#include "../examples/sec73_production_windows.hpp"
#include "../examples/sec73_pilot_system.hpp"
#include "../examples/sec73_saved_rhs.hpp"

#include <iostream>
#include <set>

namespace
{
void Check(bool condition, const char *message)
{
   if (!condition) { throw std::runtime_error(message); }
}

void CheckDraws()
{
   static_assert(sec73::production_seed != sec73::seed);
   std::set<std::uint64_t> ids;
   for (const int order : {1, 2, 4, 6, 8})
   {
      for (int slot = 0; slot < 4; ++slot)
      {
         for (int block = 0; block < sec73::production_blocks; ++block) { ids.insert(sec73::DrawId(order, block, slot)); }
         for (const bool dense : {false, true}) { ids.insert(sec73::PilotDraw(order, dense, slot)); }
      }
   }
   for (int cells = 2; cells <= 48; cells += 2)
   {
      for (const int order : {1, 2, 4, 6, 8})
      {
         for (const bool dense : {false, true})
         {
            for (int block = 0; block < sec73::production_blocks; ++block)
            {
               for (int slot = 0; slot < 4; ++slot)
               {
                  const auto draw = sec73::ProductionDraw(cells, order, dense, block, slot);
                  Check(ids.insert(draw).second, "Draw ID collision across phases, meshes, roots, orders, blocks or fields.");
               }
            }
         }
      }
   }
}

void CheckWindows()
{
   std::array<sec73::CellRecord, 2> ranks{};
   for (auto &row : ranks)
   {
      row.peak_kib = 128;
      for (std::size_t slot = 0; slot < row.fields.size(); ++slot)
      {
         row.fields[slot].draw = sec73::ProductionDraw(16, 4, false, 3, slot);
         row.fields[slot].result = {hybrid::Sec73PCGStatus::Converged, 3, 0, 1e-9};
         row.fields[slot].load_s = 1;
         row.fields[slot].solve_s = 2;
      }
   }
   auto &first = ranks[0];
   auto &second = ranks[1];
   first.setup_s = 6; first.pc_setup_s = 1; first.steady_s = 9;
   second.setup_s = 4; second.pc_setup_s = 3; second.steady_s = 12;
   const std::array<double, 4> first_ends{10, 18, 25, 29}, second_ends{9, 15, 21, 28};
   for (int slot = 0; slot < 4; ++slot)
   {
      first.fields[slot].elapsed_s = first_ends[slot];
      second.fields[slot].elapsed_s = second_ends[slot];
   }
   first.fields[2].load_s = 3;
   second.fields[2].load_s = second.fields[3].load_s = 0.5;
   second.fields[2].solve_s = 3; second.fields[3].solve_s = 4;
   auto summary = sec73::SummarizeProduction(ranks);
   Check(summary && summary->cold_rank == 0 && summary->steady_rank == 1 && summary->four_rank == 0,
         "Did not choose a separate critical rank per window.");
   Check(summary->cold_ms == 10000 && summary->setup_ms == 6000 && summary->pc_setup_ms == 1000 &&
         summary->steady_ms == 6000 && summary->load_ms == 500 && summary->solve_ms == 3500 &&
         summary->other_ms == 2000 && summary->four_ms == 7250, "Wrong denominator or mixed-rank components.");
   std::swap(first, second);
   summary = sec73::SummarizeProduction(ranks);
   Check(summary && summary->cold_rank == 1 && summary->steady_rank == 0 && summary->four_rank == 1,
         "Rank selection depends on rank ordering.");
   second = first;
   summary = sec73::SummarizeProduction(ranks);
   Check(summary && !summary->cold_rank && !summary->steady_rank && !summary->four_rank, "Ties must select rank zero.");

   auto &warmup = second.fields[1];
   warmup.result.status = hybrid::Sec73PCGStatus::IterationLimit;
   Check(!sec73::SummarizeProduction(ranks), "A failed warm-up on the noncritical rank must invalidate the cell.");
   warmup = first.fields[1];
   warmup.result.relative_residual = 2e-8;
   Check(!sec73::SummarizeProduction(ranks), "Unaccepted residual was reported.");
   warmup = first.fields[1];
   ++warmup.draw;
   Check(!sec73::SummarizeProduction(ranks), "Mismatched rank draw IDs were accepted.");
   warmup = first.fields[1];
   second.steady_s = 1;
   Check(!sec73::SummarizeProduction(ranks), "Negative steady overhead was accepted.");
   second.steady_s = first.steady_s;
   second.peak_kib = 48L*1024*1024;
   Check(!sec73::SummarizeProduction(ranks), "The combined memory cap was ignored.");
}
}

int main()
{
   try { CheckDraws(); CheckWindows(); }
   catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
   return 0;
}
