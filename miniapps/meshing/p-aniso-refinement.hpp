// Diagnostic helpers for the parallel anisotropic refinement miniapp.
//
// The independent continuity checker assumes Cartesian hexahedral geometry
// and gathers global mesh data to find and cache geometric face overlaps.
// These assumptions belong to the diagnostics, not to the refinement API.
// The optional tests support positive finite element orders. Checking every
// prolongation column (-t2) and all Qp monomials (-t5) can be expensive as the
// mesh size or order increases. Helpers are private to the including miniapp.

#ifndef MFEM_P_ANISO_REFINEMENT_HPP
#define MFEM_P_ANISO_REFINEMENT_HPP

#include "mfem.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace
{
using namespace std;
using namespace mfem;

/// Evaluate a scalar finite element field at ip using element-local dofs.
/// The caller sizes the reusable shape workspace to fe->GetDof().
real_t EvalElementValue(const FiniteElement *fe, const IntegrationPoint &ip,
                        const Vector &dofs, Vector &shape)
{
   fe->CalcShape(ip, shape);
   return shape * dofs;
}

/// Gather element-local coefficients from field using MFEM's signed DOF
/// encoding; resize dofs and apply each encoded orientation sign.
void GetElementDofs(const Vector &field, const Array<int> &vdofs, Vector &dofs)
{
   dofs.SetSize(vdofs.Size());
   const real_t *values = field.HostRead();
   real_t *element_values = dofs.HostWrite();
   for (int i = 0; i < vdofs.Size(); i++)
   {
      const int index = vdofs[i] >= 0 ? vdofs[i] : -1-vdofs[i];
      MFEM_VERIFY(index >= 0 && index < field.Size(), "Invalid element DOF.");
      element_values[i] = vdofs[i] >= 0 ? values[index] : -values[index];
   }
}

/** Independent continuity diagnostic for this miniapp's Cartesian hex mesh.
    Gather owned element geometry once, find geometric face overlaps without
    using MFEM's NC face lists, and cache sampled trace differences. Each rank
    evaluates a subset of the overlaps. Subsequent checks gather coefficients
    only. These optional diagnostics intentionally use global mesh data. */
class H1ContinuityChecker
{
   struct ElementBox
   {
      std::array<real_t, 3> lo, hi, origin, inverse_span;
      std::array<int, 3> physical_axis;
   };
   struct Face
   {
      int element, axis, side;
      real_t coordinate;
   };
   struct Weight
   {
      int index;
      real_t value;
   };

   ParFiniteElementSpace &space;
   MPI_Comm comm;
   int element_ndof;
   std::vector<int> counts, offsets;
   std::vector<Array<int>> element_dofs;
   std::vector<std::vector<Weight>> trace_differences;

   /// Invert the stored Cartesian affine element map at a physical point.
   /// Account for local-axis permutations/reversals, reject points outside the
   /// reference cube beyond roundoff tolerance, and clamp small excursions.
   static IntegrationPoint ReferencePoint(const ElementBox &element,
                                          const std::array<real_t, 3> &point)
   {
      real_t reference[3];
      const real_t tol = 64*std::numeric_limits<real_t>::epsilon();
      for (int d = 0; d < 3; d++)
      {
         const int axis = element.physical_axis[d];
         reference[d] = (point[axis] - element.origin[axis]) *
                        element.inverse_span[d];
         MFEM_VERIFY(reference[d] >= -tol && reference[d] <= 1 + tol,
                     "Continuity sample is outside its element.");
         reference[d] = std::max(real_t(0), std::min(real_t(1), reference[d]));
      }
      IntegrationPoint ip;
      ip.Set3(reference[0], reference[1], reference[2]);
      return ip;
   }

public:
   /** Collectively cache trace-difference weights on geometric face overlaps.
       Requires a scalar, uniform-order H1 space on affine Cartesian hexes.
       Gather owned element geometry on every rank and distribute overlap
       sampling among ranks. The mesh, partition, and space must remain fixed
       while this checker is used; reconstruct it after any such change. */
   explicit H1ContinuityChecker(ParFiniteElementSpace &fespace)
      : space(fespace), comm(fespace.GetComm())
   {
      int rank, nranks;
      MPI_Comm_rank(comm, &rank);
      MPI_Comm_size(comm, &nranks);
      ParMesh &mesh = *space.GetParMesh();
      MFEM_VERIFY(mesh.Dimension() == 3 && space.GetVDim() == 1,
                  "Diagnostics require a scalar H1 space on 3D hexes.");
      const FiniteElement *fe =
         space.FEColl()->FiniteElementForGeometry(Geometry::CUBE);
      MFEM_VERIFY(fe, "Missing hexahedral finite element.");
      element_ndof = fe->GetDof();
      const int ne = mesh.GetNE();
      MFEM_VERIFY(ne <= std::numeric_limits<int>::max()/24 &&
                  ne <= std::numeric_limits<int>::max()/element_ndof,
                  "Diagnostic MPI buffer is too large.");
      element_dofs.resize(ne);
      std::vector<real_t> local_geometry(24*ne);
      const IntegrationRule &vertices = *Geometries.GetVertices(Geometry::CUBE);
      for (int e = 0; e < ne; e++)
      {
         MFEM_VERIFY(space.GetFE(e)->GetGeomType() == Geometry::CUBE &&
                     space.GetFE(e)->GetDof() == element_ndof,
                     "Diagnostics require a uniform-order hex space.");
         space.GetElementVDofs(e, element_dofs[e]);
         MFEM_VERIFY(element_dofs[e].Size() == element_ndof,
                     "Unexpected element DOF count.");
         ElementTransformation *transformation =
            mesh.GetElementTransformation(e);
         for (int v = 0; v < 8; v++)
         {
            Vector point(3);
            transformation->Transform(vertices.IntPoint(v), point);
            for (int d = 0; d < 3; d++)
            { local_geometry[24*e + 3*v + d] = point(d); }
         }
      }

      auto GatherOffsets = [&](int local_size, std::vector<int> &sizes,
                               std::vector<int> &starts)
      {
         sizes.resize(nranks);
         starts.assign(nranks + 1, 0);
         MPI_Allgather(&local_size, 1, MPI_INT, sizes.data(), 1, MPI_INT, comm);
         for (int r = 0; r < nranks; r++)
         {
            MFEM_VERIFY(sizes[r] >= 0 &&
                        starts[r] <= std::numeric_limits<int>::max() - sizes[r],
                        "Diagnostic MPI buffer is too large.");
            starts[r+1] = starts[r] + sizes[r];
         }
      };
      std::vector<int> geometry_counts, geometry_offsets;
      GatherOffsets(24*ne, geometry_counts, geometry_offsets);
      GatherOffsets(element_ndof*ne, counts, offsets);
      std::vector<real_t> geometry(geometry_offsets.back());
      MPI_Allgatherv(local_geometry.data(), int(local_geometry.size()),
                     MFEM_MPI_REAL_T, geometry.data(), geometry_counts.data(),
                     geometry_offsets.data(), MFEM_MPI_REAL_T, comm);
      const int global_ne = int(geometry.size()/24);
      MFEM_VERIFY(offsets.back()/element_ndof == global_ne,
                  "Geometry and coefficient buffers have different sizes.");

      // Invert each Cartesian affine map analytically. This avoids an absolute
      // Newton tolerance that can be inappropriate for very small elements.
      const real_t geom_tol = 32*std::numeric_limits<real_t>::epsilon();
      const int edge_vertex[3] = {1, 3, 4};
      std::vector<ElementBox> elements(global_ne);
      std::vector<Face> faces;
      for (int e = 0; e < global_ne; e++)
      {
         ElementBox &element = elements[e];
         const real_t *points = geometry.data() + 24*e;
         for (int d = 0; d < 3; d++)
         {
            element.origin[d] = points[d];
            element.lo[d] = element.hi[d] = points[d];
            for (int v = 0; v < 8; v++)
            {
               MFEM_VERIFY(std::isfinite(points[3*v+d]),
                           "Non-finite element coordinate.");
               element.lo[d] = std::min(element.lo[d], points[3*v+d]);
               element.hi[d] = std::max(element.hi[d], points[3*v+d]);
            }
         }
         bool used_axis[3] = {false, false, false};
         for (int d = 0; d < 3; d++)
         {
            int axis = 0;
            for (int k = 1; k < 3; k++)
            {
               if (std::abs(points[3*edge_vertex[d]+k] - points[k]) >
                   std::abs(points[3*edge_vertex[d]+axis] - points[axis]))
               { axis = k; }
            }
            const real_t span = points[3*edge_vertex[d]+axis] - points[axis];
            MFEM_VERIFY(span != 0 && !used_axis[axis],
                        "Degenerate Cartesian element.");
            used_axis[axis] = true;
            element.physical_axis[d] = axis;
            element.inverse_span[d] = 1/span;
            MFEM_VERIFY(std::isfinite(element.inverse_span[d]),
                        "Element is too small for the continuity diagnostic.");
            for (int k = 0; k < 3; k++)
            {
               MFEM_VERIFY(k == axis ||
                           std::abs(points[3*edge_vertex[d]+k] - points[k])
                           <= geom_tol,
                           "Continuity diagnostics require Cartesian-aligned hexes.");
            }
         }
         for (int v = 0; v < 8; v++)
         {
            const IntegrationPoint &ip = vertices.IntPoint(v);
            const real_t reference[3] = {ip.x, ip.y, ip.z};
            for (int d = 0; d < 3; d++)
            {
               const int axis = element.physical_axis[d];
               const real_t expected = element.origin[axis] +
                                       reference[d]/element.inverse_span[d];
               MFEM_VERIFY(std::abs(points[3*v+axis] - expected) <= geom_tol,
                           "Continuity diagnostics require affine Cartesian hexes.");
            }
         }
         for (int axis = 0; axis < 3; axis++)
         {
            faces.push_back({e, axis, -1, element.lo[axis]});
            faces.push_back({e, axis, 1, element.hi[axis]});
         }
      }
      std::sort(faces.begin(), faces.end(), [](const Face &a, const Face &b)
      {
         return std::tie(a.axis, a.coordinate, a.element, a.side) <
                std::tie(b.axis, b.coordinate, b.element, b.side);
      });
      const int samples = std::max(3, fe->GetOrder() + 1);
      size_t pair = 0;
      for (size_t i = 0; i < faces.size(); i++)
      {
         const Face &a = faces[i];
         for (size_t j = i+1; j < faces.size(); j++)
         {
            const Face &b = faces[j];
            if (a.axis != b.axis || b.coordinate - a.coordinate > geom_tol) { break; }
            if (a.element == b.element || a.side == b.side) { continue; }
            const ElementBox &ea = elements[a.element];
            const ElementBox &eb = elements[b.element];
            int tangent[2], count = 0;
            real_t lo[2], hi[2];
            bool overlap = true;
            for (int d = 0; d < 3; d++)
            {
               if (d == a.axis) { continue; }
               tangent[count] = d;
               lo[count] = std::max(ea.lo[d], eb.lo[d]);
               hi[count] = std::min(ea.hi[d], eb.hi[d]);
               overlap &= hi[count] > lo[count];
               count++;
            }
            if (!overlap) { continue; }
            if (pair++ % size_t(nranks) != size_t(rank)) { continue; }
            for (int s = 0; s < samples; s++)
            {
               for (int t = 0; t < samples; t++)
               {
                  std::array<real_t, 3> pa, pb;
                  pa[a.axis] = a.coordinate;
                  pb[a.axis] = b.coordinate;
                  pa[tangent[0]] = pb[tangent[0]] =
                                      lo[0] + real_t(s+1)/(samples+1)*(hi[0]-lo[0]);
                  pa[tangent[1]] = pb[tangent[1]] =
                                      lo[1] + real_t(t+1)/(samples+1)*(hi[1]-lo[1]);
                  Vector sa(element_ndof), sb(element_ndof);
                  fe->CalcShape(ReferencePoint(ea, pa), sa);
                  fe->CalcShape(ReferencePoint(eb, pb), sb);
                  std::vector<Weight> row;
                  for (int d = 0; d < element_ndof; d++)
                  {
                     if (sa(d) != 0)
                     { row.push_back({a.element*element_ndof+d, sa(d)}); }
                     if (sb(d) != 0)
                     { row.push_back({b.element*element_ndof+d, -sb(d)}); }
                  }
                  trace_differences.push_back(std::move(row));
               }
            }
         }
      }
   }

   /** Collectively return the maximum absolute sampled jump across interfaces.
       The field must belong to the cached space. Gather signed element-local
       coefficients, apply the cached trace differences, and reduce the maximum
       over all ranks. This is an unnormalized sampled continuity diagnostic. */
   real_t Check(ParGridFunction &field) const
   {
      MFEM_VERIFY(field.ParFESpace() == &space,
                  "Continuity diagnostic received a field from another space.");
      const real_t *values = field.HostRead();
      std::vector<real_t> local(counts[space.GetMyRank()]);
      for (size_t e = 0; e < element_dofs.size(); e++)
      {
         for (int d = 0; d < element_ndof; d++)
         {
            const int dof = element_dofs[e][d];
            const int index = dof >= 0 ? dof : -1-dof;
            MFEM_VERIFY(index >= 0 && index < field.Size() &&
                        std::isfinite(values[index]),
                        "Invalid or non-finite field DOF.");
            local[e*element_ndof+d] = dof >= 0 ? values[index] : -values[index];
         }
      }
      std::vector<real_t> global(offsets.back());
      MPI_Allgatherv(local.data(), int(local.size()), MFEM_MPI_REAL_T,
                     global.data(), counts.data(), offsets.data(),
                     MFEM_MPI_REAL_T, comm);
      real_t local_jump = 0;
      for (const auto &row : trace_differences)
      {
         real_t jump = 0;
         for (const Weight &weight : row)
         { jump += weight.value*global[weight.index]; }
         MFEM_VERIFY(std::isfinite(jump), "Non-finite continuity error.");
         local_jump = std::max(local_jump, std::abs(jump));
      }
      real_t global_jump;
      MPI_Allreduce(&local_jump, &global_jump, 1, MFEM_MPI_REAL_T, MPI_MAX, comm);
      return global_jump;
   }
};

/// Mix a 64-bit input deterministically to generate diagnostic pseudo-random
/// bits without mutable generator state.
uint64_t Mix64(uint64_t x)
{
   x += 0x9e3779b97f4a7c15ULL;
   x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
   x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
   return x ^ (x >> 31);
}

/// Return a reproducible pseudo-random value in [-1, 1] keyed by a DOF ID,
/// seed, and stream. Streams distinguish diagnostic vector families.
real_t DeterministicUniform(HYPRE_BigInt id, uint64_t seed, int stream)
{
   const uint64_t bits = Mix64(uint64_t(id) ^
                               (uint64_t(seed) << 32) ^ uint64_t(stream));
   const real_t unit = real_t(bits >> 11) *
                       real_t(1.0/9007199254740992.0);
   return 2.0*unit - 1.0;
}

/// Return a reproducible -1 or +1 keyed by a DOF ID, seed, and stream.
real_t DeterministicSign(HYPRE_BigInt id, uint64_t seed, int stream)
{
   const uint64_t bits = Mix64(uint64_t(id) ^
                               (uint64_t(seed) << 32) ^ uint64_t(stream));
   return (bits & 1ULL) ? 1.0 : -1.0;
}

/// Collectively return the maximum of one scalar contribution per rank.
real_t GlobalMax(MPI_Comm comm, real_t local_value)
{
   real_t global_value = 0.0;
   MPI_Allreduce(&local_value, &global_value, 1, MFEM_MPI_REAL_T, MPI_MAX,
                 comm);
   return global_value;
}

/// Collectively return the sum of one scalar contribution per rank.
real_t GlobalSum(MPI_Comm comm, real_t local_value)
{
   real_t global_value = 0.0;
   MPI_Allreduce(&local_value, &global_value, 1, MFEM_MPI_REAL_T, MPI_SUM,
                 comm);
   return global_value;
}

/// Collectively return the largest absolute vector entry across all ranks.
/// Reject non-finite entries; each rank may supply an empty local vector.
real_t GlobalMaxAbs(MPI_Comm comm, const Vector &v)
{
   MFEM_VERIFY(v.CheckFinite() == 0, "Non-finite diagnostic vector.");
   return GlobalMax(comm, v.Normlinf());
}

/// Collectively return the largest absolute entrywise difference between a
/// and b. Require matching local sizes and finite inputs; use a temporary
/// difference vector for the local infinity norm.
real_t GlobalMaxAbsDiff(MPI_Comm comm, const Vector &a, const Vector &b)
{
   MFEM_VERIFY(a.Size() == b.Size(), "Vector size mismatch.");
   MFEM_VERIFY(a.CheckFinite() == 0 && b.CheckFinite() == 0,
               "Non-finite diagnostic vector.");
   Vector difference(a.Size());
   subtract(a, b, difference);
   return GlobalMax(comm, difference.Normlinf());
}

/// Collectively build rank-ordered prefix sums of owned true-DOF counts.
/// offsets has nranks+1 entries: rank r owns [offsets[r], offsets[r+1]),
/// and offsets.back() is the total count, including ranks with no true DOFs.
void GetTrueDofOffsetsByRank(ParFiniteElementSpace &fespace,
                             std::vector<HYPRE_BigInt> &offsets)
{
   MPI_Comm comm = fespace.GetComm();
   int nranks = 1;
   MPI_Comm_size(comm, &nranks);
   std::vector<HYPRE_BigInt> sizes(nranks);
   const HYPRE_BigInt local_size = fespace.GetTrueVSize();
   MPI_Allgather(&local_size, 1, HYPRE_MPI_BIG_INT, sizes.data(), 1,
                 HYPRE_MPI_BIG_INT, comm);
   offsets.assign(nranks + 1, 0);
   for (int r = 0; r < nranks; r++)
   {
      offsets[r + 1] = offsets[r] + sizes[r];
   }
}

/// Return the rank owning tdof in the prefix sums from GetTrueDofOffsetsByRank.
/// Require 0 <= tdof < offsets.back(); skip empty ownership intervals.
int FindTrueDofOwner(const std::vector<HYPRE_BigInt> &offsets,
                     HYPRE_BigInt tdof)
{
   const auto it = std::upper_bound(offsets.begin(), offsets.end(), tdof);
   return int(it - offsets.begin()) - 1;
}

/// Resize and fill this rank's true-DOF vector with deterministic uniform
/// values or signs keyed by global true-DOF IDs. A negative support_rank fills
/// all ranks; otherwise, only that rank is nonzero. seed and stream select
/// the diagnostic vector, without advancing mutable random-generator state.
void FillTrueVector(ParFiniteElementSpace &fespace, uint64_t seed, int stream,
                    bool signs, int support_rank, Vector &true_vec)
{
   MPI_Comm comm = fespace.GetComm();
   int rank = 0;
   MPI_Comm_rank(comm, &rank);
   true_vec.SetSize(fespace.GetTrueVSize());
   true_vec = 0.0;
   if (support_rank >= 0 && support_rank != rank) { return; }

   const HYPRE_BigInt tdof_offset = fespace.GetMyTDofOffset();
   real_t *values = true_vec.HostReadWrite();
   for (int i = 0; i < true_vec.Size(); i++)
   {
      const HYPRE_BigInt gid = tdof_offset + i;
      values[i] = signs ? DeterministicSign(gid, seed, stream) :
                  DeterministicUniform(gid, seed, stream);
   }
}

/// Fill a grid function on fespace with deterministic pseudo-random local
/// coefficients. Use rank-specific streams so shared copies can disagree,
/// providing an unconstrained input for projection and transpose diagnostics.
void FillLocalVector(ParFiniteElementSpace &fespace, uint64_t seed, int stream,
                     ParGridFunction &local_vec)
{
   int rank = 0;
   MPI_Comm_rank(fespace.GetComm(), &rank);
   const HYPRE_BigInt dof_offset = fespace.GetMyDofOffset();
   real_t *values = local_vec.HostWrite();
   for (int i = 0; i < local_vec.Size(); i++)
   {
      values[i] = DeterministicUniform(dof_offset + i, seed,
                                       stream + 104729*rank);
   }
}

/// Collectively prolong true_vec and return its normalized sampled trace jump.
/// Set raw_jump to the global absolute jump and scale to the larger of one
/// and the prolonged field's global infinity norm; return raw_jump/scale.
real_t ProlongAndCheck(ParFiniteElementSpace &fespace, const Vector &true_vec,
                       H1ContinuityChecker &checker,
                       real_t &raw_jump, real_t &scale)
{
   ParGridFunction y(&fespace);
   y.Distribute(true_vec);
   scale = max(real_t(1.0), GlobalMaxAbs(fespace.GetComm(), y));
   raw_jump = checker.Check(y);
   return raw_jump/scale;
}

/// Compute value raised to a nonnegative integer exponent by multiplication;
/// return one for exponent zero, including when value is zero.
real_t IntegerPower(real_t value, int exponent)
{
   real_t result = 1;
   for (int i = 0; i < exponent; i++) { result *= value; }
   return result;
}

/// Evaluate x^ex y^ey z^ez at a 3D physical point, with nonnegative exponents.
real_t EvalTensorMonomial(const Vector &point, int ex, int ey, int ez)
{
   return IntegerPower(point(0), ex) * IntegerPower(point(1), ey) *
          IntegerPower(point(2), ez);
}

// This full tensor-product Qp field exercises the selected order, including
// mixed terms. At p=1 it is the original harmonic Q1 patch polynomial.
real_t EvalPatchExact(const Vector &point, int order)
{
   const real_t x = IntegerPower(point(0), order);
   const real_t y = IntegerPower(point(1), order);
   const real_t z = IntegerPower(point(2), order);
   return 1 + x + 2*y + 3*z + 5*x*y + 7*x*z + 11*y*z + 13*x*y*z;
}

/// Evaluate the analytic physical gradient of EvalPatchExact for order >= 1,
/// resizing gradient to three components.
void EvalPatchExactGradient(const Vector &point, Vector &gradient, int order)
{
   const real_t x = IntegerPower(point(0), order);
   const real_t y = IntegerPower(point(1), order);
   const real_t z = IntegerPower(point(2), order);
   gradient.SetSize(3);
   gradient(0) = order*IntegerPower(point(0), order-1)*(1 + 5*y + 7*z + 13*y*z);
   gradient(1) = order*IntegerPower(point(1), order-1)*(2 + 5*x + 11*z + 13*x*z);
   gradient(2) = order*IntegerPower(point(2), order-1)*(3 + 7*x + 11*y + 13*x*y);
}

/// Evaluate -Delta(EvalPatchExact) for the manufactured diffusion problem.
/// Require order >= 1; the Q1 patch is harmonic and has zero source.
real_t EvalPatchSource(const Vector &point, int order)
{
   if (order == 1) { return 0; }
   const real_t x = IntegerPower(point(0), order);
   const real_t y = IntegerPower(point(1), order);
   const real_t z = IntegerPower(point(2), order);
   return -real_t(order)*(order-1)*
          (IntegerPower(point(0), order-2)*(1 + 5*y + 7*z + 13*y*z) +
           IntegerPower(point(1), order-2)*(2 + 5*x + 11*z + 13*x*z) +
           IntegerPower(point(2), order-2)*(3 + 7*x + 11*y + 13*x*y));
}

/// Collectively compare finite coefficients of two vectors on space, returning
/// the maximum absolute difference over DOFs referenced by owned elements.
/// Both vectors must have space.GetVSize() entries; unused local entries are
/// excluded, and orientation signs do not affect the absolute difference.
real_t GlobalElementDofMaxAbsDiff(ParFiniteElementSpace &space,
                                  const Vector &a, const Vector &b)
{
   MFEM_VERIFY(a.Size() == space.GetVSize() && b.Size() == a.Size(),
               "Vector size mismatch.");
   const real_t *av = a.HostRead(), *bv = b.HostRead();
   real_t error = 0;
   for (int e = 0; e < space.GetParMesh()->GetNE(); e++)
   {
      Array<int> dofs;
      space.GetElementVDofs(e, dofs);
      for (int dof : dofs)
      {
         const int index = dof >= 0 ? dof : -1-dof;
         MFEM_VERIFY(index >= 0 && index < a.Size() &&
                     std::isfinite(av[index]) && std::isfinite(bv[index]),
                     "Invalid or non-finite element DOF.");
         error = std::max(error, std::abs(av[index] - bv[index]));
      }
   }
   return GlobalMax(space.GetComm(), error);
}

/// Collectively return the maximum absolute error against physical function f
/// at three fixed reference points per owned element. Evaluate gf from signed
/// element-local coefficients; this samples interior accuracy, not a norm.
real_t CheckElementInteriorFunction(ParFiniteElementSpace &fespace,
                                    ParGridFunction &gf,
                                    const std::function<real_t(const Vector &)> &f)
{
   ParMesh *pmesh = fespace.GetParMesh();
   const real_t ref_pts[3][3] =
   {
      {0.5, 0.5, 0.5}, {0.25, 0.5, 0.75}, {0.8, 0.2, 0.35}
   };

   real_t local_error = 0.0;
   for (int e = 0; e < pmesh->GetNE(); e++)
   {
      const FiniteElement *fe = fespace.GetFE(e);
      ElementTransformation *el_tr = pmesh->GetElementTransformation(e);
      MFEM_VERIFY(fe && el_tr, "Missing element transformation or finite element.");

      Array<int> vdofs;
      Vector dofs, shape;
      fespace.GetElementVDofs(e, vdofs);
      GetElementDofs(gf, vdofs, dofs);
      MFEM_VERIFY(dofs.Size() == fe->GetDof(), "Unexpected element DOF count.");
      shape.SetSize(fe->GetDof());

      for (int i = 0; i < 3; i++)
      {
         IntegrationPoint ip;
         ip.Set3(ref_pts[i][0], ref_pts[i][1], ref_pts[i][2]);
         Vector phys(3);
         el_tr->Transform(ip, phys);
         const real_t value = EvalElementValue(fe, ip, dofs, shape);
         const real_t exact = f(phys);
         MFEM_VERIFY(std::isfinite(value) && std::isfinite(exact),
                     "Non-finite interior diagnostic value.");
         local_error = max(local_error, std::abs(value - exact));
      }
   }
   return GlobalMax(fespace.GetComm(), local_error);
}

/** Run optional test -t1 collectively: check continuity after prolonging
    deterministic uniform and sign vectors, with global and single-rank support.
    rp selects the seeds. Return the largest normalized sampled jump, print a
    summary on rank zero, and require the result to be below 1e-8. */
real_t RunArbitraryTrueVectorContinuityTest(ParFiniteElementSpace &fespace,
                                            H1ContinuityChecker &checker, int rp)
{
   MPI_Comm comm = fespace.GetComm();
   int rank = 0, nranks = 1;
   MPI_Comm_rank(comm, &rank);
   MPI_Comm_size(comm, &nranks);

   const real_t tol = 1.0e-8;
   const int num_seeds = 20;
   Vector true_vec;
   real_t max_error = 0.0, max_raw_jump = 0.0;
   std::string worst_case;
   int trials = 0;

   auto CheckCase = [&](uint64_t seed, bool signs, int support_rank,
                        const std::string &label)
   {
      FillTrueVector(fespace, seed, support_rank + 13, signs, support_rank,
                     true_vec);
      real_t raw_jump = 0.0, scale = 1.0;
      const real_t error = ProlongAndCheck(fespace, true_vec, checker,
                                           raw_jump, scale);
      trials++;
      if (error > max_error)
      {
         max_error = error;
         max_raw_jump = raw_jump;
         worst_case = label;
      }
   };

   for (int s = 0; s < num_seeds; s++)
   {
      const uint64_t seed = uint64_t(uint32_t(rp))*4099 + s;
      CheckCase(seed, false, -1, "uniform seed " + std::to_string(seed));
      CheckCase(seed, true, -1, "sign seed " + std::to_string(seed));
   }
   for (int r = 0; r < nranks; r++)
   {
      const uint64_t seed = uint64_t(uint32_t(rp))*4099 + 1000003 + r;
      CheckCase(seed, false, r, "uniform support rank " + std::to_string(r));
      CheckCase(seed, true, r, "sign support rank " + std::to_string(r));
   }

   if (rank == 0)
   {
      cout << "Test 1 arbitrary true-vector continuity: trials " << trials
           << ", max normalized jump " << max_error
           << ", raw jump " << max_raw_jump
           << ", worst " << worst_case << endl;
   }
   MFEM_VERIFY(max_error < tol,
               "Test 1 arbitrary true-vector continuity failed: max normalized "
               "jump " << max_error << " exceeds " << tol
               << " in " << worst_case << ".");
   return max_error;
}

/** Run optional test -t2 collectively: prolong every global true-DOF basis
    vector and check sampled continuity of each column of P. Verify the gathered
    ownership count, report failing column/owner information, and return the
    largest normalized jump, required to be below 1e-10. This exhaustive check
    can be expensive because each column entails collective operations. */
real_t RunProlongationBasisContinuityTest(ParFiniteElementSpace &fespace,
                                          H1ContinuityChecker &checker)
{
   MPI_Comm comm = fespace.GetComm();
   int rank = 0;
   MPI_Comm_rank(comm, &rank);

   std::vector<HYPRE_BigInt> offsets;
   GetTrueDofOffsetsByRank(fespace, offsets);
   const HYPRE_BigInt global_true_size = offsets.back();
   MFEM_VERIFY(global_true_size == fespace.GlobalTrueVSize(),
               "Gathered true-DOF count " << global_true_size
               << " does not match GlobalTrueVSize "
               << fespace.GlobalTrueVSize() << ".");

   const real_t tol = 1.0e-10;
   const HYPRE_BigInt local_offset = fespace.GetMyTDofOffset();
   const int local_true_size = fespace.GetTrueVSize();
   Vector basis(local_true_size);
   real_t max_error = 0.0, max_raw_jump = 0.0;
   HYPRE_BigInt worst_column = -1, first_bad_column = -1;
   int worst_owner = -1, first_bad_owner = -1;

   for (HYPRE_BigInt c = 0; c < global_true_size; c++)
   {
      basis = 0.0;
      if (c >= local_offset && c < local_offset + local_true_size)
      {
         basis.HostReadWrite()[int(c - local_offset)] = 1.0;
      }

      real_t raw_jump = 0.0, scale = 1.0;
      const real_t error = ProlongAndCheck(fespace, basis, checker,
                                           raw_jump, scale);
      if (error > max_error)
      {
         max_error = error;
         max_raw_jump = raw_jump;
         worst_column = c;
         worst_owner = FindTrueDofOwner(offsets, c);
      }
      if (error >= tol && first_bad_column < 0)
      {
         first_bad_column = c;
         first_bad_owner = FindTrueDofOwner(offsets, c);
      }
   }

   if (rank == 0)
   {
      cout << "Test 2 prolongation basis continuity: columns "
           << global_true_size << ", max normalized jump " << max_error
           << ", raw jump " << max_raw_jump
           << ", worst column " << worst_column
           << ", owner " << worst_owner << endl;
   }
   MFEM_VERIFY(max_error < tol,
               "Test 2 prolongation basis continuity failed: max normalized "
               "jump " << max_error << " exceeds " << tol
               << ", first failing column " << first_bad_column
               << ", owner " << first_bad_owner << ".");
   return max_error;
}

/** Run optional test -t5 collectively on a 3D Qp hex space with order >= 1.
    Construct element nodal values for every x^ex y^ey z^ez with each exponent
    from zero through order, project to true DOFs, and prolong back. Check shared
    nodal-coordinate consistency, reproduction at nodes and interior samples,
    and sampled continuity. Return the largest normalized error, required below
    1e-10, and print a rank-zero summary. There are (order+1)^3 monomials. */
real_t RunTensorProductReproductionTest(ParFiniteElementSpace &fespace,
                                        H1ContinuityChecker &checker,
                                        int order, int dim)
{
   MPI_Comm comm = fespace.GetComm();
   int rank = 0;
   MPI_Comm_rank(comm, &rank);
   MFEM_VERIFY(order >= 1 && dim == 3,
               "Test 5 requires a 3D Qp hex space with p >= 1.");

   const real_t tol = 1.0e-10;
   real_t max_error = 0.0;
   std::string worst_name;
   real_t worst_nodal = 0.0, worst_interior = 0.0, worst_jump = 0.0;

   std::vector<char> active_dof(fespace.GetVSize(), 0);
   auto BuildElementNodalValues = [&](ParGridFunction &field,
                                      const std::function<real_t(const Vector &)> &f)
   {
      field = 0.0;
      real_t *values = field.HostReadWrite();
      std::fill(active_dof.begin(), active_dof.end(), 0);
      real_t local_alias_error = 0.0;
      ParMesh *mesh = fespace.GetParMesh();
      for (int e = 0; e < mesh->GetNE(); e++)
      {
         const FiniteElement *fe = fespace.GetFE(e);
         ElementTransformation *tr = mesh->GetElementTransformation(e);
         MFEM_VERIFY(fe && tr, "Missing element transformation or finite element.");
         Array<int> vdofs;
         fespace.GetElementVDofs(e, vdofs);
         MFEM_VERIFY(vdofs.Size() == fe->GetDof(),
                     "Unexpected H1 element DOF count in test 5.");
         for (int i = 0; i < vdofs.Size(); i++)
         {
            const int signed_dof = vdofs[i];
            const int dof = signed_dof >= 0 ? signed_dof : -1-signed_dof;
            MFEM_VERIFY(dof >= 0 && dof < field.Size(),
                        "Invalid element DOF in test 5.");
            Vector pt(mesh->SpaceDimension());
            tr->Transform(fe->GetNodes().IntPoint(i), pt);
            const real_t value = (signed_dof >= 0 ? 1.0 : -1.0)*f(pt);
            MFEM_VERIFY(std::isfinite(value), "Non-finite test 5 nodal value.");
            if (active_dof[dof])
            {
               local_alias_error = max(local_alias_error,
                                       std::abs(values[dof] - value));
            }
            else
            {
               values[dof] = value;
               active_dof[dof] = 1;
            }
         }
      }
      real_t global_alias_error = 0.0;
      MPI_Allreduce(&local_alias_error, &global_alias_error, 1,
                    MFEM_MPI_REAL_T, MPI_MAX, comm);
      MFEM_VERIFY(global_alias_error < tol,
                  "Element DOF has inconsistent nodal coordinates in test 5: "
                  << global_alias_error);
   };
   auto ActiveMaxAbsDiff = [&](const Vector &a, const Vector &b)
   {
      real_t local_error = 0.0, global_error = 0.0;
      const real_t *av = a.HostRead(), *bv = b.HostRead();
      for (int i = 0; i < a.Size(); i++)
      {
         if (active_dof[i])
         {
            MFEM_VERIFY(std::isfinite(av[i]) && std::isfinite(bv[i]),
                        "Non-finite test 5 field value.");
            local_error = max(local_error, std::abs(av[i] - bv[i]));
         }
      }
      MPI_Allreduce(&local_error, &global_error, 1, MFEM_MPI_REAL_T,
                    MPI_MAX, comm);
      return global_error;
   };

   for (int ex = 0; ex <= order; ex++)
      for (int ey = 0; ey <= order; ey++)
         for (int ez = 0; ez <= order; ez++)
         {
            ParGridFunction exact(&fespace);
            BuildElementNodalValues(exact, [ex, ey, ez](const Vector &pt)
            { return EvalTensorMonomial(pt, ex, ey, ez); });
            Vector true_vec;
            true_vec.SetSize(fespace.GetTrueVSize());
            exact.ParallelProject(true_vec);
            ParGridFunction y(&fespace);
            y.Distribute(true_vec);

            const real_t scale = max(real_t(1.0), GlobalMaxAbs(comm, exact));
            const real_t nodal_error = ActiveMaxAbsDiff(y, exact)/scale;
            const real_t interior_error = CheckElementInteriorFunction(
                                             fespace, y,
                                             [ex, ey, ez](const Vector &pt)
            {
               return EvalTensorMonomial(pt, ex, ey, ez);
            })/scale;
            const real_t jump_error = checker.Check(y)/scale;
            const real_t error = max(nodal_error, max(interior_error, jump_error));
            if (error > max_error)
            {
               max_error = error;
               worst_name = "x^" + std::to_string(ex) + " y^" +
                            std::to_string(ey) + " z^" + std::to_string(ez);
               worst_nodal = nodal_error;
               worst_interior = interior_error;
               worst_jump = jump_error;
            }
         }

   if (rank == 0)
   {
      cout << "Test 5 Q" << order
           << " reproduction: max normalized error " << max_error
           << ", worst " << worst_name
           << ", nodal " << worst_nodal
           << ", interior " << worst_interior
           << ", jump " << worst_jump << endl;
   }
   MFEM_VERIFY(max_error < tol,
               "Test 5 Qp reproduction failed: max normalized error "
               << max_error << " exceeds " << tol << ", worst "
               << worst_name << ".");
   return max_error;
}

/** Run optional test -t6 collectively: check true-DOF ownership counts,
    R(Pt)=t, (PR)^2=PR, sampled continuity of PR, and the distributed adjoint
    identity (Pt,v)=(t,P^T v), with R obtained through GetTrueDofs. rp selects
    deterministic seeds. For positive order in 3D, also check reproduction of
    the known Qp patch. Return the largest normalized error, required below
    1e-10, and print a summary on rank zero. */
real_t RunRestrictionTransposeConsistencyTest(ParFiniteElementSpace &fespace,
                                              H1ContinuityChecker &checker,
                                              int order, int dim, int rp)
{
   MPI_Comm comm = fespace.GetComm();
   int rank = 0;
   MPI_Comm_rank(comm, &rank);

   const real_t tol = 1.0e-10;
   const Operator *P = fespace.GetProlongationMatrix();
   Vector true_vec, restricted, restricted2, pt_v;
   ParGridFunction y(&fespace), local_vec(&fespace), pr(&fespace), pr2(&fespace);
   real_t max_error = 0.0;
   std::string worst_case;

   auto UpdateWorst = [&](real_t error, const std::string &label)
   {
      if (error > max_error)
      {
         max_error = error;
         worst_case = label;
      }
   };

   std::vector<HYPRE_BigInt> offsets;
   GetTrueDofOffsetsByRank(fespace, offsets);
   const real_t ownership_error =
      (offsets.back() == fespace.GlobalTrueVSize()) ? 0.0 : 1.0;
   UpdateWorst(ownership_error, "owned true-DOF count");

   for (int s = 0; s < 5; s++)
   {
      const uint64_t seed = uint64_t(uint32_t(rp))*6151 + s;
      FillTrueVector(fespace, seed, 17, false, -1, true_vec);
      y.Distribute(true_vec);
      y.GetTrueDofs(restricted);
      const real_t rt_scale = max(real_t(1.0), GlobalMaxAbs(comm, true_vec));
      UpdateWorst(GlobalMaxAbsDiff(comm, restricted, true_vec)/rt_scale,
                  "R(Pt)=t seed " + std::to_string(seed));

      FillLocalVector(fespace, seed, 29, local_vec);
      local_vec.GetTrueDofs(restricted);
      pr.Distribute(restricted);
      pr.GetTrueDofs(restricted2);
      pr2.Distribute(restricted2);
      const real_t pr_scale = max(real_t(1.0), GlobalMaxAbs(comm, pr));
      UpdateWorst(GlobalMaxAbsDiff(comm, pr2, pr)/pr_scale,
                  "(PR)^2=PR seed " + std::to_string(seed));
      UpdateWorst(checker.Check(pr)/pr_scale,
                  "PR continuity seed " + std::to_string(seed));

      pt_v.SetSize(fespace.GetTrueVSize());
      P->MultTranspose(local_vec, pt_v);
      const real_t local_left = y * local_vec;
      const real_t local_right = true_vec * pt_v;
      const real_t left = GlobalSum(comm, local_left);
      const real_t right = GlobalSum(comm, local_right);
      const real_t adjoint_scale = max(real_t(1.0), max(std::abs(left),
                                                        std::abs(right)));
      UpdateWorst(std::abs(left - right)/adjoint_scale,
                  "distributed adjoint seed " + std::to_string(seed));
   }

   if (order >= 1 && dim == 3)
   {
      FunctionCoefficient coeff([order](const Vector &pt)
      {
         return EvalPatchExact(pt, order);
      });
      ParGridFunction exact(&fespace), recovered(&fespace);
      exact.ProjectCoefficient(coeff);
      restricted.SetSize(fespace.GetTrueVSize());
      exact.ParallelProject(restricted);
      recovered.Distribute(restricted);
      const real_t exact_scale = max(real_t(1.0), GlobalMaxAbs(comm, exact));
      UpdateWorst(GlobalElementDofMaxAbsDiff(fespace, recovered, exact)/exact_scale,
                  "PR known Qp field");
   }

   if (rank == 0)
   {
      cout << "Test 6 restriction/transpose consistency: max normalized error "
           << max_error << ", worst " << worst_case << endl;
   }
   MFEM_VERIFY(max_error < tol,
               "Test 6 restriction/transpose consistency failed: max normalized "
               "error " << max_error << " exceeds " << tol
               << ", worst " << worst_case << ".");
   return max_error;
}

/** Run optional test -t9 collectively on a 3D Qp hex space with order >= 1.
    Solve -Delta u = EvalPatchSource with EvalPatchExact imposed on the essential
    boundary DOFs in ess_tdof_list. Use quadrature order 2*order+2 and optional
    static condensation; require the iterative solve to converge. Return the
    largest normalized nodal, interior-sample, trace-jump, L2, or H1 error,
    required below 1e-8, and print a summary on rank zero. */
real_t RunExactDiffusionPatchTest(ParFiniteElementSpace &fespace,
                                  const Array<int> &ess_tdof_list,
                                  H1ContinuityChecker &checker,
                                  bool static_cond, int order, int dim)
{
   MPI_Comm comm = fespace.GetComm();
   int rank = 0;
   MPI_Comm_rank(comm, &rank);
   MFEM_VERIFY(order >= 1 && dim == 3,
               "Test 9 requires a 3D Qp hex space with p >= 1.");

   FunctionCoefficient exact_coeff([order](const Vector &pt)
   {
      return EvalPatchExact(pt, order);
   });
   VectorFunctionCoefficient grad_coeff(dim,
                                        [order](const Vector &pt, Vector &grad)
   {
      EvalPatchExactGradient(pt, grad, order);
   });
   FunctionCoefficient source([order](const Vector &pt)
   { return EvalPatchSource(pt, order); });
   ConstantCoefficient one(1.0);
   const IntegrationRule &rule = IntRules.Get(Geometry::CUBE, 2*order + 2);

   ParGridFunction patch(&fespace), exact_gf(&fespace);
   patch.ProjectCoefficient(exact_coeff);
   exact_gf.ProjectCoefficient(exact_coeff);

   ParLinearForm rhs(&fespace);
   rhs.AddDomainIntegrator(new DomainLFIntegrator(source, &rule));
   rhs.Assemble();

   ParBilinearForm a(&fespace);
   a.AddDomainIntegrator(new DiffusionIntegrator(one, &rule));
   if (static_cond) { a.EnableStaticCondensation(); }
   a.Assemble();

   OperatorPtr A;
   Vector B, X;
   // Retain exact boundary values, but start the free unknowns at zero.
   a.FormLinearSystem(ess_tdof_list, patch, rhs, A, X, B, 0);

   HypreBoomerAMG prec;
   prec.SetPrintLevel(0);
   CGSolver cg(comm);
   cg.SetRelTol(1e-13);
   cg.SetAbsTol(1e-14);
   cg.SetMaxIter(5000);
   cg.SetPrintLevel(0);
   cg.SetPreconditioner(prec);
   cg.SetOperator(*A);
   cg.Mult(B, X);
   MFEM_VERIFY(cg.GetConverged(), "Test 9 diffusion solver did not converge.");
   a.RecoverFEMSolution(X, rhs, patch);

   const real_t scale = max(real_t(1.0), GlobalMaxAbs(comm, exact_gf));
   const real_t nodal_error =
      GlobalElementDofMaxAbsDiff(fespace, patch, exact_gf)/scale;
   const real_t interior_error = CheckElementInteriorFunction(
                                    fespace, patch,
                                    [order](const Vector &pt)
   {
      return EvalPatchExact(pt, order);
   })/scale;
   const real_t jump_error = checker.Check(patch)/scale;
   const real_t l2_error = patch.ComputeL2Error(exact_coeff)/scale;
   const real_t h1_error = patch.ComputeH1Error(&exact_coeff, &grad_coeff)/scale;
   const real_t max_error = max(max(nodal_error, interior_error),
                                max(jump_error, max(l2_error, h1_error)));

   if (rank == 0)
   {
      cout << "Test 9 exact Q" << order << " diffusion patch: max normalized error "
           << max_error << ", nodal " << nodal_error
           << ", interior " << interior_error
           << ", jump " << jump_error
           << ", L2 " << l2_error
           << ", H1 " << h1_error << endl;
   }
   MFEM_VERIFY(max_error < 1.0e-8,
               "Test 9 exact diffusion patch failed: max normalized error "
               << max_error << " exceeds 1e-8.");
   return max_error;
}

} // namespace

#endif // MFEM_P_ANISO_REFINEMENT_HPP
