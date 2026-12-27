#include "sec73_mpi_trace.hpp"
#include "sec73_pilot_system.hpp"
#include "sec73_saved_rhs.hpp"

#include <iomanip>
#include <iostream>
#include <optional>
#include <sys/resource.h>

namespace sec73::trace
{
namespace
{

class TracedOperator final : public mfem::Operator
{
   const mfem::Operator &op;
public:
   Counters *owner = nullptr;
   explicit TracedOperator(const mfem::Operator &op_) : mfem::Operator(op_.Height(), op_.Width()), op(op_) { }
   void Mult(const mfem::Vector &rhs, mfem::Vector &result) const override
   {
      Scope scope(owner);
      op.Mult(rhs, result);
   }
};

struct Field
{
   Word draw;
   hybrid::Sec73PCGResult result;
   Counters load, fine, pc, krylov;
   bool workspace_before, workspace_after;
};

struct Record
{
   Counters setup;
   std::array<Field, 4> fields;
   double cold_s, steady_s, four_s;
   long rss_kib;
};

bool Valid(const Counters &counts)
{
   return counts.calls > 0 && counts.waits >= 0 && counts.waits <= counts.calls &&
          std::isfinite(counts.mpi_s) && counts.mpi_s >= counts.wait_s && counts.wait_s >= 0;
}

}

int Replay(mfem::ParFiniteElementSpace &space, int cells, int order, RootKind kind,
           const hybrid::Sec73CycleOptions &options, const char *smoother, int poly, int passes, bool lump_q1_mass)
{
   const bool dense = IsDenseRoot(kind);
   Record record{};
   hybrid::Sec73CoarseComponents components(*space.GetParMesh(), options.amg_order, lump_q1_mass);
   MPI_Barrier(space.GetComm());
   const double start = MPI_Wtime();
   {
      std::optional<Scope> setup(std::in_place, &record.setup);
      PilotSystem system(space, order, kind, seed, options, components);
      TracedOperator fine(*system.fine), pc(*system.cycle);
      hybrid::Sec73PCG solver(space.GetComm(), fine, pc);
      mfem::Vector rhs(space.GetTrueVSize()), solution(rhs.Size());
      setup.reset();
      double steady_start = 0;
      for (int slot = 0; slot < 4; ++slot)
      {
         if (slot == 2)
         {
            MPI_Barrier(space.GetComm());
            steady_start = MPI_Wtime();
         }
         auto &field = record.fields[slot];
         field.draw = PilotDraw(order, dense, slot);
         field.workspace_before = system.cycle->HasCycleWorkspace();
         {
            Scope load(&field.load);
            system.root->Draw(field.draw, rhs);
         }
         fine.owner = &field.fine;
         pc.owner = &field.pc;
         {
            Scope reductions(&field.krylov);
            field.result = solver.Solve(rhs, solution);
         }
         const double end = MPI_Wtime();
         field.workspace_after = system.cycle->HasCycleWorkspace();
         if (!slot) { record.cold_s = end-start; }
         if (slot == 3) { record.four_s = end-start; record.steady_s = end-steady_start; }
      }
   }
   struct rusage usage{};
   Require(getrusage(RUSAGE_SELF, &usage) == 0, "Cannot read replay peak RSS.");
   record.rss_kib = usage.ru_maxrss;
   std::array<Record, 2> ranks;
   MPI_Allgather(&record, sizeof(record), MPI_BYTE, ranks.data(), sizeof(record), MPI_BYTE, space.GetComm());
   const int cold_rank = ranks[1].cold_s > ranks[0].cold_s;
   const int steady_rank = ranks[1].steady_s > ranks[0].steady_s;
   const int four_rank = ranks[1].four_s > ranks[0].four_s;
   const auto rss = ranks[0].rss_kib + ranks[1].rss_kib;
   bool valid = rss > 0 && rss <= 48L*1024*1024;
   if (space.GetMyRank() == 0)
   {
      std::cout << "mode,root,cells,order,smoother,poly,middle,passes,amg_sweeps,rank,slot,draw,status,iterations,"
                << "restarts,true_residual,owner,calls,mpi_ms,wait_calls,wait_ms,weight_requests,factors,"
                << "form_assemblies,amg_setups,workspace_before,workspace_after,cold_s,steady_s,four_s,"
                << "cold_rank,steady_rank,four_rank,sum_peak_rss_kib,hierarchy,"
                << (options.amg_order == 1 ? "q1_mass" : "coarse_mass") << ",sampler_impl,pa_impl\n" << std::setprecision(17);
   }
   for (int rank = 0; rank < 2; ++rank)
   {
      const auto &row = ranks[rank];
      auto emit = [&](int slot, const char *owner, const Counters &counts)
      {
         if (space.GetMyRank() != 0) { return; }
         std::cout << "mpi-replay," << RootArm(kind) << ',' << cells << ',' << order << ',' << smoother
                   << ',' << poly << ',' << options.HasIntermediateLevel(order) << ',' << passes << ',' << options.amg_sweeps
                   << ',' << rank << ',' << slot << ',';
         if (slot >= 0)
         {
            const auto &field = row.fields[slot];
            std::cout << field.draw << ',' << Status(field.result.status) << ',' << field.result.iterations << ','
                      << field.result.restarts << ',' << field.result.relative_residual;
         }
         else { std::cout << ",,,,"; }
         std::cout << ',' << owner << ',' << counts.calls << ',' << 1000*counts.mpi_s << ',' << counts.waits
                   << ',' << 1000*counts.wait_s << ',' << counts.weight_requests << ',' << counts.factors
                   << ',' << counts.assemblies << ',' << counts.amg_setups << ',';
         if (slot >= 0) { std::cout << row.fields[slot].workspace_before << ',' << row.fields[slot].workspace_after; }
         else { std::cout << ','; }
         std::cout << ',' << row.cold_s << ',' << row.steady_s << ',' << row.four_s << ',' << cold_rank << ','
                   << steady_rank << ',' << four_rank << ',' << rss << ',' << options.HierarchyName(order) << ',' << components.MassName()
                   << ',' << RootName(kind) << ',' << options.PAName() << '\n';
      };
      emit(-1, "setup", row.setup);
      const int expected_factors = kind == RootKind::ElementCholesky ? space.GetNE() : int(dense);
      valid &= Valid(row.setup) && row.setup.amg_setups == 1 && row.setup.factors == expected_factors &&
               row.setup.assemblies == std::max(1, static_cast<int>(options.LevelOrders(order).size()) - 1);
      valid &= row.cold_s > 0 && row.steady_s > 0 && row.four_s >= row.cold_s + row.steady_s;
      for (int slot = 0; slot < 4; ++slot)
      {
         const auto &field = row.fields[slot];
         valid &= field.result.status == hybrid::Sec73PCGStatus::Converged &&
                  field.result.relative_residual <= hybrid::Sec73PCG::relative_tolerance &&
                  field.workspace_before == (slot > 0) && field.workspace_after;
         for (const auto *counts : {&field.load, &field.fine, &field.pc, &field.krylov})
         {
            valid &= Valid(*counts) && counts->weight_requests == int(!dense && !slot && counts == &field.load) &&
                     !counts->factors && !counts->assemblies && !counts->amg_setups;
         }
         emit(slot, "load", field.load);
         emit(slot, "fine", field.fine);
         emit(slot, "pc", field.pc);
         emit(slot, "krylov", field.krylov);
      }
   }
   if (!valid && space.GetMyRank() == 0) { std::cerr << "MPI replay validation failed; inspect all rank/owner rows.\n"; }
   return valid ? 0 : 1;
}

}
