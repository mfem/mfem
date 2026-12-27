#ifndef MFEM_EX1_HPP
#define MFEM_EX1_HPP

#include "mfem.hpp"
#include <algorithm>

namespace mfem::ex1
{

inline const IntegrationRule &WhiteNoiseRule(const FiniteElementSpace &space)
{
   const FiniteElement &element = *space.GetTypicalFE();
   const auto geometry = element.GetGeomType();
   const bool simplex = geometry == Geometry::TRIANGLE ||
                        geometry == Geometry::TETRAHEDRON;
   const auto *nodes = space.GetMesh()->GetNodalFESpace();
   const int count = nodes && nodes->IsVariableOrder() ? space.GetNE() :
                     std::min(1, space.GetNE());
   int order = 0;
   for (int index = 0; index < count; ++index)
   {
      const auto &transformation = *space.GetElementTransformation(index);
      const auto &rule = MassIntegrator::GetRule(element, element, transformation,
                                                 simplex);
      order = std::max(order, rule.GetOrder());
   }
#ifdef MFEM_USE_MPI
   if (const auto *parallel = dynamic_cast<const ParFiniteElementSpace *>(&space))
   {
      MPI_Allreduce(MPI_IN_PLACE, &order, 1, MPI_INT, MPI_MAX,
                    parallel->GetComm());
   }
#endif
   return simplex ? StroudIntRules.Get(geometry, order) :
          IntRules.Get(geometry, order);
}

}

#endif
