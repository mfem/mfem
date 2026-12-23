#ifndef MFEM_WHITE_NOISE_CHOLESKY_KERNELS_HPP
#define MFEM_WHITE_NOISE_CHOLESKY_KERNELS_HPP

#include "fem/gridfunc.hpp"
#include "general/forall.hpp"
#include "linalg/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace mfem::internal
{

inline void AssembleCholeskyMassBatch(const FiniteElementSpace &space,
                                     const IntegrationRule &rule, int first,
                                     int elements, Vector &factors)
{
   Mesh &mesh = *space.GetMesh();
   mesh.EnsureNodes();
   const auto memory = Device::GetMemoryType();
   MFEM_VERIFY(first >= 0 && elements >= 0 && first <= space.GetNE() - elements,
               "Invalid Cholesky element batch.");
   if (elements == 0) { factors.SetSize(0); return; }

   const GridFunction &nodes = *mesh.GetNodes();
   const FiniteElementSpace &node_space = *nodes.FESpace();
   const FiniteElement &geometry = *node_space.GetTypicalFE();
   const FiniteElement &field = *space.GetTypicalFE();
   const int dim = mesh.Dimension(), points = rule.GetNPoints();
   const int node_dofs = geometry.GetDof(), dofs = field.GetDof();
   MFEM_VERIFY((dim == 2 || dim == 3) && mesh.SpaceDimension() == dim &&
               field.GetRangeType() == FiniteElement::SCALAR &&
               field.GetMapType() == FiniteElement::VALUE,
               "Expected a value-mapped field on a 2D or 3D volume mesh.");
   const int limit = std::numeric_limits<int>::max();
   MFEM_VERIFY(dofs > 0 && dofs <= limit / dofs / elements,
               "Local Cholesky storage exceeds MFEM vector indexing; "
               "reduce the mesh size per rank.");
   factors.SetSize(dofs * dofs * elements, memory);
   MFEM_VERIFY(points > 0 && elements <= limit / points &&
               std::max(dofs, node_dofs) <= limit / dim / points &&
               node_dofs <= limit / dim / space.GetNE(),
               "Local Cholesky quadrature data exceeds MFEM array indexing.");

   const auto *restriction = node_space.GetElementRestriction(
                                ElementDofOrdering::NATIVE);
   Vector element_nodes(restriction->Height(), memory);
   restriction->Mult(nodes, element_nodes);
   const auto coordinates = Reshape(element_nodes.Read(), node_dofs, dim,
                                    space.GetNE());
   const auto &node_map = geometry.GetDofToQuad(rule, DofToQuad::FULL);
   const auto gradients = Reshape(node_map.G.Read(), points, dim, node_dofs);
   const real_t *weights = rule.GetWeights().Read();
   Vector measures(points * elements, memory);
   const auto measure = Reshape(measures.Write(), points, elements);
   mfem::forall(points, elements, [=] MFEM_HOST_DEVICE(int point, int element)
   {
      real_t jacobian[9] = {};
      for (int axis = 0; axis < dim; ++axis)
      {
         for (int node = 0; node < node_dofs; ++node)
         {
            const real_t grad = gradients(point, axis, node);
            for (int coord = 0; coord < dim; ++coord)
            {
               jacobian[coord + dim * axis] +=
                  coordinates(node, coord, first + element) * grad;
            }
         }
      }
      const real_t det = dim == 2 ? kernels::Det<2>(jacobian) :
                         kernels::Det<3>(jacobian);
      measure(point, element) = weights[point] * det;
   });

   const auto &field_map = field.GetDofToQuad(rule, DofToQuad::FULL);
   const bool dofs_contiguous = Device::Allows(Backend::DEVICE_MASK);
   const real_t *basis = (dofs_contiguous ? field_map.Bt : field_map.B).Read();
   const int dof_stride = dofs_contiguous ? 1 : points;
   const int point_stride = dofs_contiguous ? dofs : 1;
   const auto lower = Reshape(factors.Write(), dofs, dofs, elements);
   mfem::forall(dofs, dofs, elements, [=] MFEM_HOST_DEVICE
                (int row, int col, int element)
   {
      if (row < col) { return; }
      const real_t *row_basis = basis + row * dof_stride;
      const real_t *col_basis = basis + col * dof_stride;
      real_t sum = 0.0;
      for (int point = 0; point < points; ++point)
      {
         const int offset = point * point_stride;
         sum += row_basis[offset] * measure(point, element) * col_basis[offset];
      }
      lower(row, col, element) = sum;
   });
}

inline void AssembleCholeskyMass(const FiniteElementSpace &space,
                                 const IntegrationRule &rule, Vector &factors)
{
   AssembleCholeskyMassBatch(space, rule, 0, space.GetNE(), factors);
}

inline void PackCholeskyLower(const Vector &factors, int size, int count, Vector &packed)
{
   const int stride = size * (size + 1) / 2;
   packed.SetSize(stride * count, Device::GetMemoryType());
   const auto full = Reshape(factors.Read(), size, size, count);
   auto *lower = packed.Write();
   mfem::forall(size, size, count, [=] MFEM_HOST_DEVICE(int row, int col, int element)
   {
      if (row >= col)
      {
         lower[element*stride + col*size - col*(col+1)/2 + row] = full(row, col, element);
      }
   });
}

inline void FactorCholeskyHost(Vector &factors, int dofs, int elements)
{
   if (!elements) { return; }
   real_t *base = factors.HostReadWrite();
   const int stride = factors.Size() / elements;
   for (int element = 0; element < elements; ++element)
   {
      CholeskyFactors matrix(base + element * stride);
      MFEM_VERIFY(matrix.Factor(dofs), "Cholesky failed for element " << element);
   }
}

inline void FactorCholeskyMFEM(Vector &factors, int dofs, int elements)
{
   if (elements == 0 || dofs == 0) { return; }
   const auto lower = Reshape(factors.ReadWrite(), dofs, dofs, elements);
   Array<int> failed_pivot(elements);
   int *failure = failed_pivot.Write();

   mfem::forall(elements, [=] MFEM_HOST_DEVICE(int element)
   {
      for (int col = 0; col < dofs; ++col)
      {
         for (int previous = 0; previous < col; ++previous)
         {
            const real_t scale = lower(col, previous, element);
            for (int row = col; row < dofs; ++row)
            {
               lower(row, col, element) -= scale * lower(row, previous, element);
            }
         }
         const real_t pivot = lower(col, col, element);
         if (pivot <= 0 || !std::isfinite(pivot))
         {
            failure[element] = col;
            return;
         }
         const real_t diagonal = std::sqrt(pivot);
         lower(col, col, element) = diagonal;
         for (int row = col + 1; row < dofs; ++row)
         {
            lower(row, col, element) /= diagonal;
         }
      }
      failure[element] = -1;
   });

   const int *failed = failed_pivot.HostRead();
   for (int element = 0; element < elements; ++element)
   {
      MFEM_VERIFY(failed[element] < 0,
                  "Cholesky factorization failed for local element " << element
                  << " at pivot " << failed[element] << ": matrix is not SPD.");
   }
}

inline void ApplyCholesky(const Vector &factors, const Vector &normals,
                          Vector &element_rhs, int dofs, int components)
{
   if (element_rhs.Size() == 0) { return; }
   const int elements = element_rhs.Size() / dofs / components;
   const auto lower = Reshape(factors.Read(), dofs, dofs, elements);
   const auto input = Reshape(normals.Read(), dofs, components, elements);
   const auto output = Reshape(element_rhs.Write(), dofs, components, elements);

   mfem::forall(dofs, components, elements, [=] MFEM_HOST_DEVICE
                (int row, int component, int element)
   {
      real_t sum = 0;
      for (int col = 0; col <= row; ++col)
      {
         sum += lower(row, col, element) * input(col, component, element);
      }
      output(row, component, element) = sum;
   });
}

}

#endif
