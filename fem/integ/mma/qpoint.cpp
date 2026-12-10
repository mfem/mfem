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

#include "qpoint.hpp"
#include "vector.hpp"
#include "../../../linalg/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace mfem
{

/** InvJ = J^{-1} and WDetJ = w det(J) at the points, layouts (NQ, DIM, DIM,
    NE) and (NQ, NE). A file-static kernel function, as in the rest of the
    library: nvcc does not accept an extended __host__ __device__ lambda in
    a constructor, whose address cannot be taken. */
static void InverseJacobians(const int dim, const int nq, const int ne,
                             const Array<real_t> &w, const Vector &J,
                             const Vector &DetJ, Vector &InvJ, Vector &WDetJ)
{
   InvJ.SetSize(J.Size());
   WDetJ.SetSize(DetJ.Size());
   const int D = dim, NQ = nq;
   const auto W = w.Read();
   const auto Jq = Reshape(J.Read(), nq, dim, dim, ne);
   const auto dJ = Reshape(DetJ.Read(), nq, ne);
   auto Ji = Reshape(InvJ.Write(), nq, dim, dim, ne);
   auto WD = Reshape(WDetJ.Write(), nq, ne);
   mfem::forall(nq * ne, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int q = idx % NQ, e = idx / NQ;
      real_t A[9], Ai[9];
      for (int j = 0; j < D; ++j)
      {
         for (int i = 0; i < D; ++i) { A[i + D * j] = Jq(q, i, j, e); }
      }
      if (D == 2) { kernels::CalcInverse<2>(A, Ai); }
      else { kernels::CalcInverse<3>(A, Ai); }
      for (int j = 0; j < D; ++j)
      {
         for (int i = 0; i < D; ++i) { Ji(q, i, j, e) = Ai[i + D * j]; }
      }
      WD(q, e) = W[q] * dJ(q, e);
   });
}

void SimplexQPoint::SetupBasis(const FiniteElementSpace &fes,
                               const IntegrationRule &ir)
{
   mesh = fes.GetMesh();
   dim = mesh->Dimension();
   vdim = fes.GetVDim();
   ne = fes.GetNE();
   nq = ir.GetNPoints();
   nh = dim * (dim + 1) / 2;
   MFEM_VERIFY(!fes.IsVariableOrder() && MmaVolumetricMeshOk(*mesh, dim) &&
               TypicalFeAvailable(*mesh), "SimplexQPoint: needs a fixed-order"
               " space on a 2D or 3D mesh with a single element type");
   const FiniteElement &el = *fes.GetTypicalFE();
   MFEM_VERIFY(dynamic_cast<const H1_TriangleElement *>(&el) ||
               dynamic_cast<const H1_TetrahedronElement *>(&el),
               "SimplexQPoint: needs a nodal H1 triangle or tetrahedron space");
   nd = el.GetDof();

   // Affine elements only, otherwise dxi/dx varies in the element and the
   // Laplacian would need its derivatives.
   MFEM_VERIFY(IsAffine(*mesh), "SimplexQPoint: affine simplices only, the "
               "order " << mesh->GetNodes()->FESpace()->GetMaxElementOrder()
               << " mesh nodes describe curved elements");
   mesh->EnsureNodes(); // for GetGeometricFactors

   // Reference tables: B and G from DofToQuad::FULL, H from CalcHessian,
   // stacked as P(q, p, i), planes p = [value, DIM gradients, NH Hessians].
   maps = &el.GetDofToQuad(ir, DofToQuad::FULL);
   MFEM_VERIFY(maps->ndof == nd && maps->nqpt == nq, "invalid DofToQuad");
   const int np = 1 + dim + nh;
   H.SetSize(nq * nh * nd);
   P.SetSize(nq * np * nd);
   const auto B = Reshape(maps->B.HostRead(), nq, nd);
   const auto G = Reshape(maps->G.HostRead(), nq, dim, nd);
   auto Hh = Reshape(H.HostWrite(), nq, nh, nd);
   auto Ph = Reshape(P.HostWrite(), nq, np, nd);
   DenseMatrix hess(nd, nh);
   for (int q = 0; q < nq; ++q)
   {
      el.CalcHessian(ir.IntPoint(q), hess);
      for (int i = 0; i < nd; ++i)
      {
         Ph(q, 0, i) = B(q, i);
         for (int j = 0; j < dim; ++j) { Ph(q, 1 + j, i) = G(q, j, i); }
         for (int s = 0; s < nh; ++s)
         {
            Hh(q, s, i) = Ph(q, 1 + dim + s, i) = hess(i, s);
         }
      }
   }

}

static constexpr int JacobianFlags = GeometricFactors::JACOBIANS |
                                     GeometricFactors::DETERMINANTS;

SimplexQPoint::SimplexQPoint(const FiniteElementSpace &fes,
                             const IntegrationRule &ir)
{
   SetupBasis(fes, ir);
   // InvJ and w det(J) from geometric factors of our own: the mesh may
   // delete its factors (Mesh::NodesUpdated), and its cache would keep J and
   // det(J) alive next to InvJ and w det(J) for the whole run.
   const GeometricFactors gf(mesh, ir, JacobianFlags);
   auto factors = std::make_shared<GeomFactors>();
   factors->InvJ.UseDevice(true);
   factors->WDetJ.UseDevice(true);
   InverseJacobians(dim, nq, ne, ir.GetWeights(), gf.J, gf.detJ,
                    factors->InvJ, factors->WDetJ);
   geom = std::move(factors);
}

SimplexQPoint::SimplexQPoint(const FiniteElementSpace &fes,
                             const SimplexQPoint &other)
{
   MFEM_VERIFY(fes.GetMesh() == other.mesh, "SimplexQPoint: shared geometric"
               " factors need the same mesh");
   SetupBasis(fes, *other.maps->IntRule);
   geom = other.geom;
   scratch = other.scratch;
}

void SimplexQPoint::CopyJacobians() const
{
   const GeometricFactors *gf =
      mesh->GetGeometricFactors(*maps->IntRule, JacobianFlags);
   J.UseDevice(true);
   DetJ.UseDevice(true);
   J = gf->J;
   DetJ = gf->detJ;
}

const Vector &SimplexQPoint::GetJ() const
{
   if (J.Size() != nq * dim * dim * ne) { CopyJacobians(); }
   return J;
}

const Vector &SimplexQPoint::GetDetJ() const
{
   if (DetJ.Size() != nq * ne) { CopyJacobians(); }
   return DetJ;
}

/** True if the mesh nodes, the E-vector @a x (ND, DIM, NE) of the typical
    element @a el, describe an affine map in every element. The map x(xi)
    = sum_j phi_j(xi) X_j is affine iff it equals its P1 interpolant
    sum_v lambda_v(xi) x(xi_v) (xi_v the reference vertices, lambda_v the
    barycentric coordinates) at the ND nodes xi_i of @a el, a unisolvent set
    for its polynomial space, i.e. iff r = A X vanishes with

      A(i,j) = phi_j(xi_i) - sum_v lambda_v(xi_i) phi_j(xi_v).

    Element e is affine when max_i |r_i| <= rtol s_e. The scale s_e is the
    largest of the distances between two vertices of e (its size) and of the
    vertex norms: nodes are only known to roundoff relative to their
    magnitude, which may exceed the element size far from the origin. */
static bool NodesAreAffine(const FiniteElement &el, const Vector &x,
                           const int ne, const real_t rtol)
{
   const int dim = el.GetDim(), nd = el.GetDof(), nv = dim + 1;
   const IntegrationRule &nodes = el.GetNodes();
   const IntegrationRule &verts = *Geometries.GetVertices(el.GetGeomType());
   // Rows 0 to nd-1: A; rows nd to nd+nv-1: phi_j(xi_v), the vertices.
   Vector Ah((nd + nv) * nd), phi(nd);
   auto A = Reshape(Ah.HostWrite(), nd + nv, nd);
   for (int v = 0; v < nv; ++v)
   {
      el.CalcShape(verts.IntPoint(v), phi);
      for (int j = 0; j < nd; ++j) { A(nd + v, j) = phi(j); }
   }
   for (int i = 0; i < nd; ++i)
   {
      const IntegrationPoint &ip = nodes.IntPoint(i);
      // vertex 0 at the origin, vertex v at the v-th unit vector
      const real_t z = (dim == 3) ? ip.z : real_t(0);
      const real_t lambda[4] = {1 - ip.x - ip.y - z, ip.x, ip.y, z};
      el.CalcShape(ip, phi);
      for (int j = 0; j < nd; ++j)
      {
         real_t s = phi(j);
         for (int v = 0; v < nv; ++v) { s -= lambda[v] * A(nd + v, j); }
         A(i, j) = s;
      }
   }

   Vector bad(ne);
   bad.UseDevice(true);
   const int D = dim, ND = nd, NV = nv;
   const real_t tol2 = rtol * rtol;
   const auto Ad = Reshape(Ah.Read(), nd + nv, nd);
   const auto X = Reshape(x.Read(), nd, dim, ne);
   auto B = bad.Write();
   mfem::forall(ne, [=] MFEM_HOST_DEVICE (int e)
   {
      real_t xv[4][3]; // vertex coordinates
      for (int v = 0; v < NV; ++v)
      {
         for (int c = 0; c < D; ++c)
         {
            real_t s = 0.0;
            for (int j = 0; j < ND; ++j) { s += Ad(ND + v, j) * X(j, c, e); }
            xv[v][c] = s;
         }
      }
      real_t s2 = 0.0; // s_e^2
      for (int v = 0; v < NV; ++v)
      {
         real_t n2 = 0.0;
         for (int c = 0; c < D; ++c) { n2 += xv[v][c] * xv[v][c]; }
         s2 = fmax(s2, n2);
         for (int w = v + 1; w < NV; ++w)
         {
            real_t d2 = 0.0;
            for (int c = 0; c < D; ++c)
            {
               d2 += (xv[v][c] - xv[w][c]) * (xv[v][c] - xv[w][c]);
            }
            s2 = fmax(s2, d2);
         }
      }
      real_t r2 = 0.0;
      for (int i = 0; i < ND; ++i)
      {
         real_t ri2 = 0.0;
         for (int c = 0; c < D; ++c)
         {
            real_t s = 0.0;
            for (int j = 0; j < ND; ++j) { s += Ad(i, j) * X(j, c, e); }
            ri2 += s * s;
         }
         r2 = fmax(r2, ri2);
      }
      // written so that a NaN counts as non-affine
      B[e] = (r2 <= tol2 * s2) ? 0.0 : 1.0;
   });
   return bad.Max() == 0.0;
}

bool SimplexQPoint::IsAffine(const Mesh &mesh)
{
   const GridFunction *nodes = mesh.GetNodes();
   if (!nodes || nodes->FESpace()->GetMaxElementOrder() == 1) { return true; }

   // High-order nodes, e.g. SetCurvature(2) or SetNodalFESpace() on a P2
   // space: affine if every element is straight, i.e. its nodes are the P1
   // interpolant of its vertices.
   const FiniteElementSpace &nfes = *nodes->FESpace();
   const int dim = mesh.Dimension(), ne = mesh.GetNE();
   if (ne == 0) { return true; }
   if (nfes.GetNURBSext() || nfes.IsVariableOrder() ||
       mesh.GetNumGeometries(dim) != 1 || nfes.GetVDim() != dim ||
       mesh.SpaceDimension() != dim) { return false; }
   const FiniteElement &el = *nfes.GetTypicalFE();
   const Geometry::Type geom = el.GetGeomType();
   if (geom != Geometry::TRIANGLE && geom != Geometry::TETRAHEDRON)
   {
      return false;
   }
   const Operator *R =
      nfes.GetElementRestriction(ElementDofOrdering::NATIVE);
   Vector x(R->Height());
   x.UseDevice(true);
   R->Mult(*nodes, x);
   const real_t rtol = 1e3 * std::numeric_limits<real_t>::epsilon();
   return NodesAreAffine(el, x, ne, rtol);
}

void SimplexQPoint::Metric(Vector &G) const
{
   G.SetSize(nq * nh * ne);
   G.UseDevice(true);
   // K = c (I + 1 1^T), see the declaration for the vertex-ordering argument
   const real_t c = (dim == 2) ? 1.0 / std::sqrt(3.0) : std::cbrt(2.0) / 2.0;
   const int D = dim, NQ = nq;
   const auto Ji = Reshape(geom->InvJ.Read(), nq, dim, dim, ne);
   auto Gq = Reshape(G.Write(), nq, nh, ne);
   mfem::forall(nq * ne, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int q = idx % NQ, e = idx / NQ;
      // s_k = sum_a dxi_a/dx_k = -d lambda_0/dx_k (the 1 1^T part of K)
      real_t s[3];
      for (int k = 0; k < D; ++k)
      {
         s[k] = 0.0;
         for (int a = 0; a < D; ++a) { s[k] += Ji(q, a, k, e); }
      }
      for (int k = 0, sym = 0; k < D; ++k)
      {
         for (int l = k; l < D; ++l, ++sym)
         {
            real_t m = 0.0; // ((dxi/dx)^T (dxi/dx))(k,l), the I part of K
            for (int a = 0; a < D; ++a)
            {
               m += Ji(q, a, k, e) * Ji(q, a, l, e);
            }
            Gq(q, sym, e) = c * (m + s[k] * s[l]);
         }
      }
   });
}

using ConstTensor4 = DeviceTensor<4, const real_t>;

/** Value, physical gradients and Laplacian of component c at point q of
    element e from the reference planes Uq of that element, stored at index
    eu, see SimplexQPoint::Mult(). The dimension is T_D, or d when T_D = 0. */
template <int T_D = 0>
MFEM_HOST_DEVICE inline void QPointEval(const int q, const int c,
                                        const int e, const int eu,
                                        const int d, const int NQ,
                                        const int VD, const ConstTensor4 &Uq,
                                        const ConstTensor4 &Ji, real_t *pu,
                                        real_t *pdu, real_t *plap)
{
   const int D = T_D ? T_D : d;
   const int idx = q + NQ * (c + VD * e); // (NQ, VDIM, NE) output index
   if (pu) { pu[idx] = Uq(q, 0, c, eu); }
   if (pdu) // du_c/dx_k = sum_j du_c/dxi_j dxi_j/dx_k
   {
      for (int k = 0; k < D; ++k)
      {
         real_t s = 0.0;
         for (int j = 0; j < D; ++j)
         {
            s += Uq(q, 1 + j, c, eu) * Ji(q, j, k, e);
         }
         pdu[q + NQ * (c + VD * (k + D * e))] = s;
      }
   }
   if (plap) // sum_{a,b} H_ref(a,b) (InvJ InvJ^T)(a,b), a <= b stored
   {
      real_t s = 0.0;
      for (int a = 0, h = 0; a < D; ++a)
      {
         for (int b = a; b < D; ++b, ++h)
         {
            real_t m = 0.0;
            for (int k = 0; k < D; ++k)
            {
               m += Ji(q, a, k, e) * Ji(q, b, k, e);
            }
            s += real_t(a == b ? 1 : 2) * m * Uq(q, 1 + D + h, c, eu);
         }
      }
      plap[idx] = s;
   }
}

/** Reference-gradient pull-back of component c at point q of element e,
    V(q,1+j) = sum_k dxi_j/dx_k dg(q,k), stored at element index ev of Vq,
    see SimplexQPoint::AddMultTranspose(). The dimension is T_D, or d when
    T_D = 0. */
template <int T_D = 0>
MFEM_HOST_DEVICE inline void QPointPullBack(const int q, const int c,
                                            const int e, const int ev,
                                            const int d, const int NQ,
                                            const int VD, const real_t *pv,
                                            const real_t *pg,
                                            const ConstTensor4 &Ji,
                                            const DeviceTensor<4> &Vq)
{
   const int D = T_D ? T_D : d;
   const int idx = q + NQ * (c + VD * e);
   Vq(q, 0, c, ev) = pv ? pv[idx] : 0.0;
   if (!pg) { return; }
   for (int j = 0; j < D; ++j)
   {
      real_t s = 0.0;
      for (int k = 0; k < D; ++k)
      {
         s += Ji(q, j, k, e) * pg[q + NQ * (c + VD * (k + D * e))];
      }
      Vq(q, 1 + j, c, ev) = s;
   }
}

/* Host versions of the two pointwise maps, on the elements e0 to e0 + ne - 1
   whose reference planes are a batch indexed from 0: plain loops with the
   dimension known at compile time. On the host the index divisions of a
   flat forall cost more than the pointwise work. */
template <int D>
static void HostQPointEval(const int nq, const int vdim, const int e0,
                           const int ne, const ConstTensor4 &Uq,
                           const ConstTensor4 &Ji, real_t *pu, real_t *pdu,
                           real_t *plap)
{
   for (int b = 0; b < ne; ++b)
   {
      for (int c = 0; c < vdim; ++c)
      {
         for (int q = 0; q < nq; ++q)
         {
            QPointEval<D>(q, c, e0 + b, b, D, nq, vdim, Uq, Ji, pu, pdu, plap);
         }
      }
   }
}

template <int D>
static void HostQPointPullBack(const int nq, const int vdim, const int e0,
                               const int ne, const real_t *pv,
                               const real_t *pg, const ConstTensor4 &Ji,
                               const DeviceTensor<4> &Vq)
{
   for (int b = 0; b < ne; ++b)
   {
      for (int c = 0; c < vdim; ++c)
      {
         for (int q = 0; q < nq; ++q)
         {
            QPointPullBack<D>(q, c, e0 + b, b, D, nq, vdim, pv, pg, Ji, Vq);
         }
      }
   }
}

void SimplexQPoint::Mult(const Vector &x, unsigned flags, Vector &u,
                         Vector &du, Vector &lap) const
{
   MFEM_VERIFY(x.Size() == nd * vdim * ne, "invalid E-vector size");
   const bool want_lap = flags & LAPLACIANS;
   const bool want_du = flags & GRADIENTS;
   // Interpolate only the planes needed: value, then gradients, then
   // Hessians, so a prefix of the rows of P is enough.
   const int np = want_lap ? 1 + dim + nh : want_du ? 1 + dim : 1;
   const int ldp = nq * (1 + dim + nh);

   auto Output = [](bool on, int size, Vector &v) -> real_t *
   {
      if (!on) { return nullptr; }
      v.SetSize(size);
      v.UseDevice(true);
      return v.Write();
   };
   real_t *pu = Output(flags & VALUES, nq * vdim * ne, u);
   real_t *pdu = Output(want_du, nq * vdim * dim * ne, du);
   real_t *plap = Output(want_lap, nq * vdim * ne, lap);
   const auto Ji = Reshape(geom->InvJ.Read(), nq, dim, dim, ne);
   Vector &U = *scratch;

   if (!Device::Allows(Backend::DEVICE_MASK))
   {
      // Batches of elements: U holds the reference planes of one batch.
      const int nb = ne < internal::mma::SimplexHostBatch ?
                     ne : internal::mma::SimplexHostBatch;
      U.SetSize(nq * np * vdim * nb);
      U.UseDevice(true);
      const real_t *X = x.HostRead(), *Pm = P.HostRead();
      real_t *Ub = U.HostWrite();
      for (int e0 = 0; e0 < ne; e0 += nb)
      {
         const int n = ne - e0 < nb ? ne - e0 : nb;
         internal::mma::SimplexInterpHost(nq * np, ldp, nd, vdim * n, Pm,
                                          X + nd * vdim * e0, Ub);
         const auto Uq = Reshape(static_cast<const real_t *>(Ub), nq, np,
                                 vdim, n);
         if (dim == 3)
         {
            HostQPointEval<3>(nq, vdim, e0, n, Uq, Ji, pu, pdu, plap);
         }
         else
         {
            HostQPointEval<2>(nq, vdim, e0, n, Uq, Ji, pu, pdu, plap);
         }
      }
      return;
   }

   // Slices of elements, so that U holds no more than the 1 + DIM planes of
   // all the elements that AddMultTranspose pulls back: with the Hessian
   // planes, U would be the largest array of the point evaluation. Each
   // element is interpolated on its own, whatever the slice.
   const internal::mma::SimplexVecGemm in{&P, nq * np, ldp, nd, vdim};
   const int nb = int(std::max<int64_t>(1, int64_t(ne) * (1 + dim) / np));
   const int D = dim, NQ = nq, VD = vdim;
   Vector xs;
   for (int e0 = 0; e0 < ne; e0 += nb)
   {
      const int n = std::min(nb, ne - e0);
      xs.MakeRef(const_cast<Vector &>(x), nd * vdim * e0, nd * vdim * n);
      internal::mma::SimplexVecInterp(n, in, xs, U);
      const auto Uq = Reshape(U.Read(), nq, np, vdim, n);
      mfem::forall(nq * vdim * n, [=] MFEM_HOST_DEVICE (int idx)
      {
         const int q = idx % NQ, c = (idx / NQ) % VD, b = idx / (NQ * VD);
         QPointEval(q, c, e0 + b, b, D, NQ, VD, Uq, Ji, pu, pdu, plap);
      });
   }
}

void SimplexQPoint::AddMultTranspose(const Vector &dv, const Vector &dg,
                                     Vector &y) const
{
   const bool has_v = dv.Size() > 0, has_g = dg.Size() > 0;
   if (!has_v && !has_g) { return; }
   MFEM_VERIFY(!has_v || dv.Size() == nq * vdim * ne, "invalid dv size");
   MFEM_VERIFY(!has_g || dg.Size() == nq * vdim * dim * ne, "invalid dg size");
   MFEM_VERIFY(y.Size() == nd * vdim * ne, "invalid E-vector size");

   // Pull the physical-gradient data back to the reference gradients,
   // V(q,1+j) = sum_k dxi_j/dx_k dg(q,k), then y += P^T V in one product.
   const int np = has_g ? 1 + dim : 1;
   const int ldp = nq * (1 + dim + nh);
   const int D = dim, NQ = nq, VD = vdim;
   const real_t *pv = has_v ? dv.Read() : nullptr;
   const real_t *pg = has_g ? dg.Read() : nullptr;
   const auto Ji = Reshape(geom->InvJ.Read(), nq, dim, dim, ne);
   Vector &V = *scratch;

   if (!Device::Allows(Backend::DEVICE_MASK))
   {
      // Batches of elements: V holds the reference data of one batch.
      const int nb = ne < internal::mma::SimplexHostBatch ?
                     ne : internal::mma::SimplexHostBatch;
      V.SetSize(nq * np * vdim * nb);
      V.UseDevice(true);
      const real_t *Pm = P.HostRead();
      real_t *Vb = V.HostWrite(), *Y = y.HostReadWrite();
      for (int e0 = 0; e0 < ne; e0 += nb)
      {
         const int n = ne - e0 < nb ? ne - e0 : nb;
         const auto Vq = Reshape(Vb, nq, np, vdim, n);
         if (dim == 3)
         {
            HostQPointPullBack<3>(nq, vdim, e0, n, pv, pg, Ji, Vq);
         }
         else
         {
            HostQPointPullBack<2>(nq, vdim, e0, n, pv, pg, Ji, Vq);
         }
         internal::mma::SimplexScatterAddHost(nq * np, ldp, nd, vdim * n, Pm,
                                              Vb, Y + nd * vdim * e0);
      }
      return;
   }

   V.SetSize(nq * np * vdim * ne);
   V.UseDevice(true);
   auto Vq = Reshape(V.Write(), nq, np, vdim, ne);
   mfem::forall(nq * vdim * ne, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int q = idx % NQ, c = (idx / NQ) % VD, e = idx / (NQ * VD);
      QPointPullBack(q, c, e, e, D, NQ, VD, pv, pg, Ji, Vq);
   });
   internal::mma::SimplexScatterAdd(nq * np, ldp, nd, vdim * ne, P, V, y);
}

void SimplexQPoint::AddDiagonal(const Vector &dvv, const Vector &dvg,
                                const Vector &dgg, Vector &diag) const
{
   const int n = nq * vdim * ne;
   MFEM_VERIFY(dvv.Size() == 0 || dvv.Size() == n, "invalid dvv size");
   MFEM_VERIFY(dvg.Size() == 0 || dvg.Size() == n * dim, "invalid dvg size");
   MFEM_VERIFY(dgg.Size() == 0 || dgg.Size() == n * dim * dim,
               "invalid dgg size");
   MFEM_VERIFY(diag.Size() == nd * vdim * ne, "invalid E-vector size");

   const int D = dim, ND = nd, NQ = nq, VD = vdim, NP = 1 + dim + nh;
   const real_t *pvv = dvv.Size() ? dvv.Read() : nullptr;
   const real_t *pvg = dvg.Size() ? dvg.Read() : nullptr;
   const real_t *pgg = dgg.Size() ? dgg.Read() : nullptr;
   const auto Pq = Reshape(P.Read(), nq, NP, nd);
   const auto Ji = Reshape(geom->InvJ.Read(), nq, dim, dim, ne);
   real_t *Y = diag.ReadWrite();
   // One thread per diagonal entry (i,c,e), a loop over the points.
   mfem::forall(nd * vdim * ne, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int i = idx % ND, c = (idx / ND) % VD, e = idx / (ND * VD);
      real_t s = 0.0;
      for (int q = 0; q < NQ; ++q)
      {
         const int qc = q + NQ * c, nqv = NQ * VD; // (q, c) and its stride
         const real_t b = Pq(q, 0, i);
         real_t g[3]; // physical gradient of phi_i
         for (int k = 0; k < D; ++k)
         {
            g[k] = 0.0;
            for (int j = 0; j < D; ++j)
            {
               g[k] += Pq(q, 1 + j, i) * Ji(q, j, k, e);
            }
         }
         if (pvv) { s += b * b * pvv[qc + nqv * e]; }
         for (int k = 0; k < D; ++k)
         {
            if (pvg) { s += b * g[k] * pvg[qc + nqv * (k + D * e)]; }
            if (!pgg) { continue; }
            for (int l = 0; l < D; ++l)
            {
               s += g[k] * g[l] * pgg[qc + nqv * (k + D * (l + D * e))];
            }
         }
      }
      Y[idx] += s;
   });
}

} // namespace mfem
