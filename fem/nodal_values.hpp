// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

#ifndef MFEM_NODAL_VALUES
#define MFEM_NODAL_VALUES

#include "gridfunc.hpp"
#include <map>
#include <utility>

namespace mfem
{

// Values of a field with a scalar, VALUE-mapped basis (H1, L2 with VALUE map)
// at reference points of its elements: the basis is evaluated once per element
// type, so each element costs only the gather of its dofs and a small product.
// Other fields are left to GridFunction::GetValues and GetVectorValues.
class NodalValues
{
   using Key = std::pair<const FiniteElement *, const IntegrationRule *>;
   const GridFunction &gf;
   const bool enabled;
   std::map<Key, DenseMatrix> shapes;
   Key last_key{nullptr, nullptr};
   const DenseMatrix *last_shape = nullptr; // elements mostly share one type
   Array<int> vdofs;
   Vector dofs;

   const DenseMatrix &Shape(const FiniteElement &fe, const IntegrationRule &ir)
   {
      const Key key{&fe, &ir};
      if (key == last_key) { return *last_shape; }
      DenseMatrix &shape = shapes[key];
      if (shape.Width() != ir.GetNPoints())
      {
         Vector column;
         shape.SetSize(fe.GetDof(), ir.GetNPoints());
         for (int j = 0; j < ir.GetNPoints(); j++)
         {
            shape.GetColumnReference(j, column);
            fe.CalcShape(ir.IntPoint(j), column);
         }
      }
      last_key = key;
      last_shape = &shape;
      return shape;
   }

public:
   explicit NodalValues(const GridFunction &gf_)
      : gf(gf_),
        enabled(gf.FESpace()->GetTypicalFE()->GetMapType() ==
                FiniteElement::VALUE &&
                gf.FESpace()->GetTypicalFE()->GetRangeType() ==
                FiniteElement::SCALAR &&
                gf.FESpace()->GetNURBSext() == nullptr)
   { if (enabled) { gf.HostRead(); } }

   explicit operator bool() const { return enabled; }

   /// Values (vdim x points) of element @a e at the points @a ir.
   void Values(int e, const IntegrationRule &ir, DenseMatrix &values)
   {
      const FiniteElementSpace &fes = *gf.FESpace();
      const FiniteElement &fe = *fes.GetFE(e);
      const DenseMatrix &shape = Shape(fe, ir);
      fes.GetElementVDofs(e, vdofs);
      gf.GetSubVector(vdofs, dofs);
      const DenseMatrix dofs_by_vdim(dofs.GetData(), fe.GetDof(), fes.GetVDim());
      values.SetSize(fes.GetVDim(), ir.GetNPoints());
      MultAtB(dofs_by_vdim, shape, values);
   }
};

} // namespace mfem

#endif
