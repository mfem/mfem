#include "sec73_mpi_trace.hpp"

namespace sec73::trace
{
thread_local Counters *active = nullptr;

template <bool wait, typename Function, typename... Args>
int Measure(Function function, Args... args)
{
   auto *owner = active;
   if (!owner) { return function(args...); }
   Scope outside(nullptr);
   const double start = PMPI_Wtime();
   const int result = function(args...);
   const double elapsed = PMPI_Wtime()-start;
   ++owner->calls;
   owner->mpi_s += elapsed;
   if (wait) { ++owner->waits; owner->wait_s += elapsed; }
   return result;
}
}

#define SEC73_MPI(name, wait, signature, ...) \
   extern "C" int MPI_##name signature \
   { return sec73::trace::Measure<wait>(PMPI_##name, __VA_ARGS__); }

SEC73_MPI(Barrier, true, (MPI_Comm comm), comm)
SEC73_MPI(Ibarrier, false, (MPI_Comm comm, MPI_Request *request), comm, request)
SEC73_MPI(Bcast, true, (void *buf, int count, MPI_Datatype type, int root, MPI_Comm comm), buf, count, type, root, comm)
SEC73_MPI(Allreduce, true, (const void *send, void *recv, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm),
          send, recv, count, type, op, comm)
SEC73_MPI(Scan, true, (const void *send, void *recv, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm),
          send, recv, count, type, op, comm)
SEC73_MPI(Reduce, true, (const void *send, void *recv, int count, MPI_Datatype type, MPI_Op op, int root, MPI_Comm comm),
          send, recv, count, type, op, root, comm)
#define SEC73_EXCHANGE(name) \
   SEC73_MPI(name, true, (const void *send, int sc, MPI_Datatype st, void *recv, int rc, MPI_Datatype rt, MPI_Comm comm), \
             send, sc, st, recv, rc, rt, comm)
SEC73_EXCHANGE(Allgather)
SEC73_EXCHANGE(Alltoall)
SEC73_MPI(Allgatherv, true, (const void *send, int sc, MPI_Datatype st, void *recv, const int *rc, const int *displs,
                             MPI_Datatype rt, MPI_Comm comm), send, sc, st, recv, rc, displs, rt, comm)
#define SEC73_ROOT_EXCHANGE(name) \
   SEC73_MPI(name, true, (const void *send, int sc, MPI_Datatype st, void *recv, int rc, MPI_Datatype rt, int root, MPI_Comm comm), \
             send, sc, st, recv, rc, rt, root, comm)
SEC73_ROOT_EXCHANGE(Gather)
SEC73_ROOT_EXCHANGE(Scatter)
SEC73_MPI(Gatherv, true, (const void *send, int sc, MPI_Datatype st, void *recv, const int *rc, const int *displs,
                          MPI_Datatype rt, int root, MPI_Comm comm), send, sc, st, recv, rc, displs, rt, root, comm)
SEC73_MPI(Scatterv, true, (const void *send, const int *sc, const int *displs, MPI_Datatype st, void *recv, int rc,
                           MPI_Datatype rt, int root, MPI_Comm comm), send, sc, displs, st, recv, rc, rt, root, comm)
SEC73_MPI(Comm_create, true, (MPI_Comm comm, MPI_Group group, MPI_Comm *result), comm, group, result)
SEC73_MPI(Comm_dup, true, (MPI_Comm comm, MPI_Comm *result), comm, result)
SEC73_MPI(Comm_split, true, (MPI_Comm comm, int color, int key, MPI_Comm *result), comm, color, key, result)
SEC73_MPI(Comm_split_type, true, (MPI_Comm comm, int type, int key, MPI_Info info, MPI_Comm *result), comm, type, key, info, result)
SEC73_MPI(Comm_free, true, (MPI_Comm *comm), comm)
SEC73_MPI(Send, true, (const void *buf, int count, MPI_Datatype type, int peer, int tag, MPI_Comm comm),
          buf, count, type, peer, tag, comm)
SEC73_MPI(Recv, true, (void *buf, int count, MPI_Datatype type, int peer, int tag, MPI_Comm comm, MPI_Status *status),
          buf, count, type, peer, tag, comm, status)
#define SEC73_REQUEST(name, buffer) \
   SEC73_MPI(name, false, (buffer *buf, int count, MPI_Datatype type, int peer, int tag, MPI_Comm comm, MPI_Request *req), \
             buf, count, type, peer, tag, comm, req)
SEC73_REQUEST(Isend, const void)
SEC73_REQUEST(Issend, const void)
SEC73_REQUEST(Irsend, const void)
SEC73_REQUEST(Irecv, void)
SEC73_REQUEST(Send_init, const void)
SEC73_REQUEST(Recv_init, void)
SEC73_MPI(Startall, false, (int count, MPI_Request *requests), count, requests)
SEC73_MPI(Probe, true, (int peer, int tag, MPI_Comm comm, MPI_Status *status), peer, tag, comm, status)
SEC73_MPI(Iprobe, true, (int peer, int tag, MPI_Comm comm, int *flag, MPI_Status *status), peer, tag, comm, flag, status)
SEC73_MPI(Test, true, (MPI_Request *req, int *flag, MPI_Status *status), req, flag, status)
SEC73_MPI(Testall, true, (int count, MPI_Request *req, int *flag, MPI_Status *status), count, req, flag, status)
SEC73_MPI(Wait, true, (MPI_Request *req, MPI_Status *status), req, status)
SEC73_MPI(Waitall, true, (int count, MPI_Request *req, MPI_Status *status), count, req, status)
SEC73_MPI(Waitany, true, (int count, MPI_Request *req, int *index, MPI_Status *status), count, req, index, status)

#define SEC73_BUILD(symbol, result, signature, counter, args) \
   extern "C" result __real_##symbol signature; \
   extern "C" result __wrap_##symbol signature \
   { \
      if (sec73::trace::active) { ++sec73::trace::active->counter; } \
      return __real_##symbol args; \
   }

SEC73_BUILD(HYPRE_BoomerAMGSetup, HYPRE_Int,
            (HYPRE_Solver solver, HYPRE_ParCSRMatrix matrix, HYPRE_ParVector rhs, HYPRE_ParVector solution),
            amg_setups, (solver, matrix, rhs, solution))
SEC73_BUILD(_ZNK4mfem19QuadratureSpaceBase10GetWeightsEv, const mfem::Vector &,
            (const mfem::QuadratureSpaceBase *space), weight_requests, (space))
SEC73_BUILD(_ZN4mfem15CholeskyFactors6FactorEid, bool,
            (mfem::CholeskyFactors *factor, int size, double tol), factors, (factor, size, tol))
SEC73_BUILD(_ZN4mfem15ParBilinearForm8AssembleEi, void,
            (mfem::ParBilinearForm *form, int skip_zeros), assemblies, (form, skip_zeros))
