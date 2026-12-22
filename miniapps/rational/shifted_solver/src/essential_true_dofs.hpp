#ifndef HYBRID_ESSENTIAL_TRUE_DOFS_HPP
#define HYBRID_ESSENTIAL_TRUE_DOFS_HPP

#include "mfem.hpp"

#include <stdexcept>

namespace hybrid
{
namespace detail
{

inline bool CopyEssentialTrueDofs(const mfem::ParFiniteElementSpace &space,
                                  const mfem::Array<int> &source,
                                  mfem::Array<int> &destination)
{
   int local_valid = 1;
   const int *indices = source.HostRead();
   for (int index = 0; index < source.Size(); ++index)
   {
      if (indices[index] < 0 || indices[index] >= space.GetTrueVSize())
      {
         local_valid = 0;
      }
   }
   int global_valid = 0;
   MPI_Allreduce(&local_valid, &global_valid, 1, MPI_INT, MPI_MIN, space.GetComm());
   if (!global_valid)
   {
      throw std::invalid_argument(
         "Essential DOFs must be valid zero-based, rank-local true-DOF indices.");
   }
   source.Copy(destination);
   destination.HostReadWrite();
   if (destination.Size() > 1)
   {
      destination.Sort();
      destination.Unique();
   }
   const int local_constraints = destination.Size() > 0 ? 1 : 0;
   int global_constraints = 0;
   MPI_Allreduce(&local_constraints, &global_constraints, 1, MPI_INT, MPI_MAX,
                 space.GetComm());
   return global_constraints != 0;
}

}
}

#endif
