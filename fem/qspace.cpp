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

#include "qspace.hpp"
#include "qfunction.hpp"
#include "../general/forall.hpp"
#include <algorithm>
#include <typeinfo>

namespace mfem
{

QuadratureSpaceBase::QuadratureSpaceBase(Mesh &mesh_, Geometry::Type geom,
                                         const IntegrationRule &ir)
   : mesh(mesh_), order(ir.GetOrder())
{
   int_rule[geom] = &ir;
}

bool QuadratureSpaceBase::HasSameSampling(const QuadratureSpaceBase &other) const
{
   if (this == &other) { return true; }
   if (&mesh != &other.mesh || size != other.size || ne != other.ne)
   { return false; }
   const auto *faces = dynamic_cast<const FaceQuadratureSpace*>(this);
   const auto *other_faces = dynamic_cast<const FaceQuadratureSpace*>(&other);
   if ((faces == nullptr) != (other_faces == nullptr) ||
       (faces && faces->GetFaceType() != other_faces->GetFaceType()))
   { return false; }
   if (ne == 0) { return true; }

   const int *layout = offsets.HostRead(), *other_layout = other.offsets.HostRead();
   if (offsets.Size() == other.offsets.Size())
   {
      if (!std::equal(layout, layout + offsets.Size(), other_layout))
      { return false; }
   }
   else
   {
      for (int entity = 0; entity <= ne; ++entity)
      {
         if (Offset(entity) != other.Offset(entity)) { return false; }
      }
   }

   for (int geom = 0; geom < Geometry::NumGeom; ++geom)
   {
      const auto *left = int_rule[geom], *right = other.int_rule[geom];
      if (left == right) { continue; }
      if (!left || !right || left->GetNPoints() != right->GetNPoints())
      { return false; }
      const int dim = Geometry::Dimension[geom];
      const auto *from = left->HostRead(), *to = right->HostRead();
      for (int point = 0; point < left->GetNPoints(); ++point)
      {
         if ((dim >= 1 && from[point].x != to[point].x) ||
             (dim >= 2 && from[point].y != to[point].y) ||
             (dim >= 3 && from[point].z != to[point].z)) { return false; }
      }
   }
   if (typeid(*this) == typeid(other) &&
       (typeid(*this) == typeid(QuadratureSpace) ||
        typeid(*this) == typeid(FaceQuadratureSpace))) { return true; }

   auto &left_space = const_cast<QuadratureSpaceBase&>(*this);
   auto &right_space = const_cast<QuadratureSpaceBase&>(other);
   for (int entity = 0; entity < ne; ++entity)
   {
      if (GetGeometry(entity) != other.GetGeometry(entity)) { return false; }
      const auto *first = left_space.GetTransformation(entity);
      if (!first || first->mesh != &mesh || GetEntityIndex(*first) != entity)
      { return false; }
      const int type = first->ElementType, number = first->ElementNo;
      const auto *second = right_space.GetTransformation(entity);
      if (!second || second->mesh != &mesh || second->ElementType != type ||
          second->ElementNo != number || other.GetEntityIndex(*second) != entity)
      { return false; }
      const int count = GetIntRule(entity).GetNPoints();
      for (int point = 0; point < count; ++point)
      {
         if (GetPermutedIndex(entity, point) !=
             other.GetPermutedIndex(entity, point))
         { return false; }
      }
   }
   return true;
}

void QuadratureSpaceBase::ConstructIntRules(int dim)
{
   Array<Geometry::Type> geoms;
   mesh.GetGeometries(dim, geoms);
   for (Geometry::Type geom : geoms)
   {
      int_rule[geom] = &IntRules.Get(geom, order);
   }
}

const Array<int> &QuadratureSpaceBase::Offsets(
   QSpaceOffsetStorage storage) const
{
   if (storage == QSpaceOffsetStorage::COMPRESSED || offsets.Size() > 1)
   {
      return offsets;
   }
   else
   {
      if (full_offset_cache.Size() == 0)
      {
         const int nq = size / ne;
         full_offset_cache.SetSize(ne + 1);
         int *d_full_offset_cache = full_offset_cache.Write();
         mfem::forall(ne + 1, [=] MFEM_HOST_DEVICE (int e)
         {
            d_full_offset_cache[e] = nq * e;
         });
      }
      return full_offset_cache;
   }
}

namespace
{

void ScaleByQuadratureWeights(Vector &weights, const IntegrationRule &ir)
{
   const int N = weights.Size();
   const int n = ir.Size();
   real_t *d_weights = weights.ReadWrite();
   const real_t *d_w = ir.GetWeights().Read();

   mfem::forall(N, [=] MFEM_HOST_DEVICE (int i)
   {
      d_weights[i] *= d_w[i%n];
   });
}

} // anonymous namespace

void QuadratureSpaceBase::ConstructWeights() const
{
   // First get the Jacobian determinants (without the quadrature weight
   // contributions). We also store the nodes_sequence, so that we know when the
   // cached weights are invalidated.
   nodes_sequence = mesh.GetNodesSequence();
   GetGeometricFactorWeights(weights);

   // Then scale by the quadrature weights.
   if (offsets.Size() == 1)
   {
      // All entities have the same geometry type (and same integration rule).
      ScaleByQuadratureWeights(weights, GetIntRule(0));
   }
   else
   {
      // Host fallback for mixed meshes.
      offsets.HostRead();
      weights.HostReadWrite();
      for (int e = 0; e < ne; ++e)
      {
         const IntegrationRule &ir = GetIntRule(e);
         const int offset = offsets[e];
         for (int q = 0; q < ir.Size(); ++q)
         {
            weights[offset + q] *= ir.IntPoint(q).weight;
         }
      }
   }
}

const Vector &QuadratureSpaceBase::GetWeights() const
{
   if (GetNE() == 0) { return weights; }
   if (weights.Size() == 0 || nodes_sequence != mesh.GetNodesSequence())
   {
      ConstructWeights();
   }
   return weights;
}

real_t QuadratureSpaceBase::Integrate(Coefficient &coeff) const
{
   QuadratureFunction qf(const_cast<QuadratureSpaceBase*>(this));
   coeff.Project(qf);
   return qf.Integrate();
}

void QuadratureSpaceBase::Integrate(VectorCoefficient &coeff,
                                    Vector &integrals) const
{
   const int vdim = coeff.GetVDim();
   QuadratureFunction qf(const_cast<QuadratureSpaceBase*>(this), vdim);
   coeff.Project(qf);
   qf.Integrate(integrals);
}

void QuadratureSpace::ConstructOffsets()
{
   const int num_elem = mesh.GetNE();
   ne = num_elem;

   if (mesh.GetNumGeometries(mesh.Dimension()) == 1)
   {
      Array<Geometry::Type> geoms;
      mesh.GetGeometries(mesh.Dimension(), geoms);
      offsets.SetSize(1);
      offsets.HostWrite();
      offsets[0] = int_rule[geoms[0]]->GetNPoints();
      size = num_elem * offsets[0];
   }
   else
   {
      offsets.SetSize(num_elem + 1);
      int offset = 0;
      for (int i = 0; i < num_elem; i++)
      {
         offsets[i] = offset;
         const Geometry::Type geom = mesh.GetElementBaseGeometry(i);
         MFEM_ASSERT(int_rule[geom] != nullptr, "Missing integration rule.");
         offset += int_rule[geom]->GetNPoints();
      }
      offsets[num_elem] = offset;
      size = offsets.Last();
   }
}

void QuadratureSpace::Construct()
{
   ConstructIntRules(mesh.Dimension());
   ConstructOffsets();
}

QuadratureSpace::QuadratureSpace(Mesh *mesh_, std::istream &in)
   : QuadratureSpaceBase(*mesh_)
{
   const char *msg = "invalid input stream";
   std::string ident;

   in >> ident; MFEM_VERIFY(ident == "QuadratureSpace", msg);
   in >> ident; MFEM_VERIFY(ident == "Type:", msg);
   in >> ident;
   if (ident == "default_quadrature")
   {
      in >> ident; MFEM_VERIFY(ident == "Order:", msg);
      in >> order;
   }
   else
   {
      MFEM_ABORT("unknown QuadratureSpace type: " << ident);
      return;
   }

   Construct();
}

QuadratureSpace::QuadratureSpace(Mesh &mesh_, const IntegrationRule &ir)
   : QuadratureSpaceBase(mesh_, mesh_.GetTypicalElementGeometry(), ir)
{
   MFEM_VERIFY(mesh.GetNumGeometries(mesh.Dimension()) <= 1,
               "Constructor not valid for mixed meshes");
   ConstructOffsets();
}

void QuadratureSpace::Save(std::ostream &os) const
{
   os << "QuadratureSpace\n"
      << "Type: default_quadrature\n"
      << "Order: " << order << '\n';
}

void QuadratureSpace::GetGeometricFactorWeights(Vector &geom_weights) const
{
   // TODO: assumes only one integration rule per geometry type. This should be
   // fixed once Mesh::GetGeometricFactors accepts a QuadratureSpace instead of
   // IntegrationRule.

   if (offsets.Size() == 1) // only one element geometry
   {
      auto flags = GeometricFactors::DETERMINANTS;
      const IntegrationRule &ir = GetIntRule(0);
      auto *geom = mesh.GetGeometricFactors(ir, flags);
      geom_weights = geom->detJ;
   }
   else // mixed mesh
   {
      geom_weights.SetSize(size);
      geom_weights.HostWrite();
      for (int e = 0; e < GetNE(); ++e)
      {
         const Geometry::Type geom = mesh.GetElementGeometry(e);
         ElementTransformation &T = *mesh.GetElementTransformation(e);
         const IntegrationRule &ir = *int_rule[geom];
         const int offset = Offset(e);
         for (int q = 0; q < ir.Size(); ++q)
         {
            const IntegrationPoint &ip = ir.IntPoint(q);
            T.SetIntPoint(&ip);
            geom_weights[offset + q] = T.Weight();
         }
      }
   }
}

FaceQuadratureSpace::FaceQuadratureSpace(Mesh &mesh_, int order_,
                                         FaceType face_type_)
   : QuadratureSpaceBase(mesh_, order_), face_type(face_type_),
     face_indices(mesh.GetFaceIndices(face_type_)),
     face_indices_inv(mesh.GetInvFaceIndices(face_type_))
{
   Construct();
}

FaceQuadratureSpace::FaceQuadratureSpace(Mesh &mesh_, const IntegrationRule &ir,
                                         FaceType face_type_)
   : QuadratureSpaceBase(mesh_, mesh_.GetTypicalFaceGeometry(), ir),
     face_type(face_type_),
     face_indices(mesh.GetFaceIndices(face_type_)),
     face_indices_inv(mesh.GetInvFaceIndices(face_type_))
{
   MFEM_VERIFY(mesh.GetNumGeometries(mesh.Dimension() - 1) <= 1,
               "Constructor not valid for mixed meshes");
   ConstructOffsets();
}

void FaceQuadratureSpace::ConstructOffsets()
{
   ne = face_indices.Size();

   if (mesh.GetNumGeometries(mesh.Dimension() - 1) == 1)
   {
      Array<Geometry::Type> geoms;
      mesh.GetGeometries(mesh.Dimension() - 1, geoms);
      offsets.SetSize(1);
      offsets.HostWrite();
      offsets[0] = int_rule[geoms[0]]->GetNPoints();
      size = ne * offsets[0];
   }
   else
   {
      offsets.SetSize(face_indices.Size() + 1);
      int offset = 0;
      for (int i = 0; i < mesh.GetNFbyType(face_type); ++i)
      {
         offsets[i] = offset;
         Geometry::Type geom = mesh.GetFaceGeometry(face_indices[i]);
         MFEM_ASSERT(int_rule[geom] != nullptr, "Missing integration rule");
         offset += int_rule[geom]->GetNPoints();
      }
      offsets[face_indices.Size()] = size = offset;
   }
}

void FaceQuadratureSpace::Construct()
{
   ConstructIntRules(mesh.Dimension() - 1);
   ConstructOffsets();
}

int FaceQuadratureSpace::GetPermutedIndex(int idx, int iq) const
{
   const int f_idx = face_indices[idx];
   if (Geometry::IsTensorProduct(GetGeometry(idx)))
   {
      const int dim = mesh.Dimension();
      const IntegrationRule &ir = GetIntRule(idx);
      const int q1d = (int)floor(pow(ir.GetNPoints(), 1.0/(dim-1)) + 0.5);
      const Mesh::FaceInformation face = mesh.GetFaceInformation(f_idx);
      return ToLexOrdering(dim, face.element[0].local_face_id, q1d, iq);
   }
   else
   {
      return iq;
   }
}

ElementTransformation *FaceQuadratureSpace::GetTransformation(int idx)
{
   ElementTransformation *T = mesh.GetFaceTransformation(face_indices[idx]);
   if (face_type == FaceType::Boundary)
   {
      T->Attribute = mesh.GetBdrFaceAttributes()[idx];
   }
   return T;
}

int FaceQuadratureSpace::GetEntityIndex(const ElementTransformation &T) const
{
   auto get_face_index = [this](const int idx)
   {
      const auto it = face_indices_inv.find(idx);
      if (it == face_indices_inv.end()) { return -1; }
      else { return it->second; }
   };

   switch (T.ElementType)
   {
      case ElementTransformation::FACE:
         return get_face_index(T.ElementNo);
      case ElementTransformation::BDR_ELEMENT:
      case ElementTransformation::BDR_FACE:
         return get_face_index(mesh.GetBdrElementFaceIndex(T.ElementNo));
      default:
         MFEM_ABORT("Invalid element type.");
         return -1;
   }
}

void FaceQuadratureSpace::Save(std::ostream &os) const
{
   os << "FaceQuadratureSpace\n"
      << "Type: default_quadrature\n"
      << "Order: " << order << '\n';
}

void FaceQuadratureSpace::GetGeometricFactorWeights(Vector &geom_weights) const
{
   if (mesh.MeshGenerator() == (1 << 1)) // only tensor product elements
   {
      auto flags = FaceGeometricFactors::DETERMINANTS;
      const IntegrationRule &ir = GetIntRule(0);
      auto *geom = mesh.GetFaceGeometricFactors(ir, flags, face_type);
      geom_weights = geom->detJ;
   }
   else
   {
      geom_weights.SetSize(size);
      geom_weights.HostWrite();
      for (int f = 0; f < face_indices.Size(); ++f)
      {
         const int f_idx = face_indices[f];
         const Geometry::Type geom = mesh.GetFaceGeometry(f_idx);
         ElementTransformation &T = *mesh.GetFaceTransformation(f_idx);
         const IntegrationRule &ir = *int_rule[geom];
         const int offset = Offset(f);
         for (int q = 0; q < ir.Size(); ++q)
         {
            const IntegrationPoint &ip = ir.IntPoint(q);
            T.SetIntPoint(&ip);
            geom_weights[offset + GetPermutedIndex(f, q)] = T.Weight();
         }
      }
   }
}

} // namespace mfem
