#ifndef SEC73_MPI_TRACE_HPP
#define SEC73_MPI_TRACE_HPP

#include "sec73_pmultigrid.hpp"

namespace sec73 { enum class RootKind; }

namespace sec73::trace
{

struct Counters
{
   int calls = 0, waits = 0;
   double mpi_s = 0, wait_s = 0;
   int weight_requests = 0, factors = 0, assemblies = 0, amg_setups = 0;
};

extern thread_local Counters *active;

class Scope
{
   Counters *previous;
public:
   explicit Scope(Counters *next) : previous(active) { active = next; }
   ~Scope() { active = previous; }
   Scope(const Scope &) = delete;
   Scope &operator=(const Scope &) = delete;
};

int Replay(mfem::ParFiniteElementSpace &space, int cells, int order, RootKind kind,
           const hybrid::Sec73CycleOptions &options, const char *smoother, int poly, int passes, bool lump_q1_mass);

}
#endif
