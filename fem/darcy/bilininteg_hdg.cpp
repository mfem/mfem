// Copyright (c) 2010-2025, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

#include "bilininteg_hdg.hpp"
#include "../linearform.hpp"
#include "../hyperbolic.hpp"
#include "../nonlininteg_mixed.hpp"
#include "../../general/forall.hpp"
#include "../../linalg/dtensor.hpp"
#include "../../linalg/kernels.hpp"
#ifdef MFEM_USE_MPI
#include "../../mesh/pmesh.hpp"
#endif

#include <map>
#include <typeinfo>

using std::min;
using std::max;

/** @file
    Quadrature for the HDG face terms, and why the trace element's order is in
    every rule below.

    Each routine here that takes a @a trace_el assembles three kinds of block on
    one face: element-element, element-trace, and trace-trace. The last is a
    mass-like matrix in the trace basis alone -- it is where the stabilization
    `<tau*uhat, mu>` lands -- so it is of degree `2*p_trace`, and a rule chosen
    from the element orders alone under-integrates it whenever the trace outruns
    its elements.

    That is not a lost digit, it is a rank failure. A Gauss rule of degree
    `2*p_el` on a face carries `p_el + 1` points, and a Gram matrix built from
    `n` points has rank at most `n`; the trace-trace block is
    `(p_trace + 1) x (p_trace + 1)`. At `p_trace = p_el + 1` it is therefore
    rank-deficient by exactly one per face and the reduced trace system is
    singular. Measured before the fix: `convdiff -p 1 -dg -hb -o 2` with an
    order-3 trace diverges (GMRES residual 1e21, relative errors of 1e4);
    raising the rule to degree `2*p_trace` -- and nothing else -- converges it.
    The threshold is exactly `2*p_trace`, degree `2*p_el` still fails.

    So the max below spans the trace element too, which is what
    `fem/hyperbolic.cpp`'s HDG routines and `NormalTraceJumpIntegrator` in
    `fem/bilininteg.cpp` already do. Where `p_trace <= p_el` the expression is
    arithmetically the old one, so no existing configuration moves; the one
    committed case that does is `--order 0 --trace-H1`, whose trace collection is
    `max(order, 1)` and so outruns its elements (errors move by 4-5% and no
    regression reference covers it).

    This matters beyond tidiness: a trace order that may exceed an element order
    is exactly what `p`-adaptivity's max rule needs on a face between elements of
    different degree, and this was what blocked it.

    `AssembleFaceMatrix` below takes no trace element and is left alone. */

namespace mfem
{


const IntegrationRule &HDGConvectionCenteredIntegrator::GetHDGFaceIntRule(
   const FiniteElement &trace_el, const FiniteElement &el1,
   const FiniteElement &el2, FaceElementTransformations &Trans) const
{
   int order;
   // Assuming order(u)==order(mesh)
   if (Trans.Elem2No >= 0)
      order = (min(Trans.Elem1->OrderW(), Trans.Elem2->OrderW()) +
               2*max(max(el1.GetOrder(), el2.GetOrder()), trace_el.GetOrder()));
   else
   {
      order = Trans.Elem1->OrderW() + 2*max(el1.GetOrder(), trace_el.GetOrder());
   }
   if (el1.Space() == FunctionSpace::Pk)
   {
      order++;
   }
   return IntRules.Get(Trans.GetGeometryType(), order);
}

const IntegrationRule &HDGConvectionCenteredIntegrator::GetHDGFaceIntRule(
   int side, const FiniteElement &trace_el, const FiniteElement &el,
   FaceElementTransformations &Trans) const
{
   // The one-sided rule, and it is NOT the two-sided one with el2 == el1:
   // OrderW() is taken from the side being integrated rather than min'd over
   // the two, and the max runs over one element. On a shared face -- the case
   // the batched pass exists for -- Trans.Elem2No is >= 0 and yet only side 0
   // is this rank's, so asking the two-sided overload would sample the wrong
   // rule the moment the neighbour's order differed.
   // Assuming order(u)==order(mesh)
   int order = (side != 0) ? Trans.Elem2->OrderW() : Trans.Elem1->OrderW();
   order += 2*max(el.GetOrder(), trace_el.GetOrder());
   if (el.Space() == FunctionSpace::Pk)
   {
      order++;
   }
   return IntRules.Get(Trans.GetGeometryType(), order);
}

const IntegrationRule &HDGConvectionUpwindedIntegrator::GetHDGFaceIntRule(
   const FiniteElement &trace_el, const FiniteElement &el1,
   const FiniteElement &el2, FaceElementTransformations &Trans) const
{
   // The same rule as the centred form; they differ in the weights, not in
   // where they are sampled.
   int order;
   if (Trans.Elem2No >= 0)
      order = (min(Trans.Elem1->OrderW(), Trans.Elem2->OrderW()) +
               2*max(max(el1.GetOrder(), el2.GetOrder()), trace_el.GetOrder()));
   else
   {
      order = Trans.Elem1->OrderW() + 2*max(el1.GetOrder(), trace_el.GetOrder());
   }
   if (el1.Space() == FunctionSpace::Pk)
   {
      order++;
   }
   return IntRules.Get(Trans.GetGeometryType(), order);
}

const IntegrationRule &HDGConvectionUpwindedIntegrator::GetHDGFaceIntRule(
   int side, const FiniteElement &trace_el, const FiniteElement &el,
   FaceElementTransformations &Trans) const
{
   // The one-sided rule, and it is NOT the two-sided one with el2 == el1:
   // OrderW() is taken from the side being integrated rather than min'd over
   // the two, and the max runs over one element. On a shared face -- the case
   // the batched pass exists for -- Trans.Elem2No is >= 0 and yet only side 0
   // is this rank's, so asking the two-sided overload would sample the wrong
   // rule the moment the neighbour's order differed.
   // Assuming order(u)==order(mesh)
   int order = (side != 0) ? Trans.Elem2->OrderW() : Trans.Elem1->OrderW();
   order += 2*max(el.GetOrder(), trace_el.GetOrder());
   if (el.Space() == FunctionSpace::Pk)
   {
      order++;
   }
   return IntRules.Get(Trans.GetGeometryType(), order);
}

const IntegrationRule &HDGDiffusionIntegrator::GetHDGFaceIntRule(
   const FiniteElement &trace_el, const FiniteElement &el1,
   const FiniteElement &el2, FaceElementTransformations &Trans) const
{
   // Degree 2*max(element, trace): see the note at the top of this file for
   // why the trace element has to be in the max.
   const int order = (Trans.Elem2No >= 0)
                     ? 2*max(max(el1.GetOrder(), el2.GetOrder()),
                             trace_el.GetOrder())
                     : 2*max(el1.GetOrder(), trace_el.GetOrder());
   return IntRules.Get(Trans.GetGeometryType(), order);
}

const IntegrationRule &HDGDiffusionIntegrator::GetHDGFaceIntRule(
   const FiniteElement &trace_el, const FiniteElement &el,
   FaceElementTransformations &Trans) const
{
   // Degree 2*max(element, trace): see the note at the top of this file for
   // why the trace element has to be in the max.
   const int order = 2*max(el.GetOrder(), trace_el.GetOrder());
   return IntRules.Get(Trans.GetGeometryType(), order);
}

void HDGConvectionCenteredIntegrator::AssembleHDGFaceMatrix(
   const FiniteElement &trace_el, const FiniteElement &el1,
   const FiniteElement &el2, FaceElementTransformations &Trans,
   DenseMatrix &elmat)
{
#ifdef MFEM_THREAD_SAFE
   Vector tr_shape, shape1, shape2;
#endif
   MFEM_VERIFY(trace_el.GetMapType() == FiniteElement::VALUE, "");

   const int el_dim = el1.GetDim();
   const int tr_ndof = trace_el.GetDof();
   const int ndof1 = el1.GetDof();
   const int ndof2 = (Trans.Elem2No >= 0)?(el2.GetDof()):(0);
   const int el_ndof = ndof1 + ndof2;

   Vector vu(el_dim), nor(el_dim);

   tr_shape.SetSize(tr_ndof);
   shape1.SetSize(ndof1);
   shape2.SetSize(ndof2);

   elmat.SetSize(el_ndof + tr_ndof);
   elmat = 0.0;

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      ir = &GetHDGFaceIntRule(trace_el, el1, el2, Trans);
   }

   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);

      // Set the integration point in the face and the neighboring elements
      Trans.SetAllIntPoints(&ip);

      // Access the neighboring elements' integration point
      const IntegrationPoint &eip1 = Trans.GetElement1IntPoint();

      trace_el.CalcShape(ip, tr_shape);
      el1.CalcPhysShape(*Trans.Elem1, shape1);
      if (ndof2)
      {
         el2.CalcPhysShape(*Trans.Elem2, shape2);
      }

      u->Eval(vu, *Trans.Elem1, eip1);

      if (el_dim == 1)
      {
         nor(0) = 2*eip1.x - 1.0;
      }
      else
      {
         CalcOrtho(Trans.Jacobian(), nor);
      }

      const real_t un = HDGSnapNormalVelocity(vu * nor, vu, nor);
      const real_t a = alpha * un;
      const real_t b = fabs(alpha * un);
      // note: if |alpha/2|==|beta| then |a|==|b|, i.e. (a==b) or (a==-b)
      //       and therefore two blocks in the element matrix contribution
      //       (from the current quadrature point) are 0

      real_t w = ip.weight * b;
      if (w != 0.0)
      {
         // assemble the element matrix
         for (int i = 0; i < ndof1; i++)
            for (int j = 0; j < ndof1; j++)
            {
               elmat(i, j) += w * shape1(i) * shape1(j);
            }
         for (int i = 0; i < ndof2; i++)
            for (int j = 0; j < ndof2; j++)
            {
               elmat(ndof1+i, ndof1+j) += w * shape2(i) * shape2(j);
            }

         // assemble the constraint matrix
         for (int i = 0; i < tr_ndof; i++)
            for (int j = 0; j < ndof1; j++)
            {
               elmat(el_ndof+i, j) += w * tr_shape(i) * shape1(j);
            }
         for (int i = 0; i < tr_ndof; i++)
            for (int j = 0; j < ndof2; j++)
            {
               elmat(el_ndof+i, ndof1+j) += w * tr_shape(i) * shape2(j);
            }

      }

      // assemble the face matrix
      // note: that this term must be non-zero at the boundary for stability
      //       reasons, so the advective part is intentionally dropped here
      //       and must be compensated elsewhere
      w = ip.weight * ((ndof2)?(2.*b):(b));//<-- single face integration
      if (w != 0.0)
      {
         for (int i = 0; i < tr_ndof; i++)
            for (int j = 0; j < tr_ndof; j++)
            {
               elmat(el_ndof+i, el_ndof+j) -= w * tr_shape(i) * tr_shape(j);
            }
      }

      w = ip.weight * (b-a);
      if (w != 0.0)
      {
         // assemble the trace matrix (elem1)
         for (int i = 0; i < ndof1; i++)
            for (int j = 0; j < tr_ndof; j++)
            {
               elmat(i, el_ndof+j) -= w * shape1(i) * tr_shape(j);
            }
      }

      w = ip.weight * (b+a);
      if (w != 0.0)
      {
         // assemble the trace matrix (elem2)
         for (int i = 0; i < ndof2; i++)
            for (int j = 0; j < tr_ndof; j++)
            {
               elmat(ndof1+i, el_ndof+j) -= w * shape2(i) * tr_shape(j);
            }
      }
   }
}

void HDGConvectionCenteredIntegrator::AssembleHDGFaceMatrix(
   int side, const FiniteElement &trace_el, const FiniteElement &el,
   FaceElementTransformations &Trans, DenseMatrix &elmat)
{
#ifdef MFEM_THREAD_SAFE
   Vector tr_shape, shape1;
#endif
   MFEM_VERIFY(trace_el.GetMapType() == FiniteElement::VALUE, "");

   const int el_dim = el.GetDim();
   const int tr_ndof = trace_el.GetDof();
   const int el_ndof = el.GetDof();

   Vector vu(el_dim), nor(el_dim);
   Vector &el_shape = shape1;

   tr_shape.SetSize(tr_ndof);
   el_shape.SetSize(el_ndof);

   elmat.SetSize(el_ndof + tr_ndof);
   elmat = 0.0;

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      ir = &GetHDGFaceIntRule(side, trace_el, el, Trans);
   }

   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);

      // Set the integration point in the face and the neighboring elements
      Trans.SetAllIntPoints(&ip);

      // Access the neighboring elements' integration point
      const IntegrationPoint &eip1 = Trans.GetElement1IntPoint();

      trace_el.CalcShape(ip, tr_shape);

      if (side != 0)
      {
         el.CalcPhysShape(*Trans.Elem2, el_shape);
      }
      else
      {
         el.CalcPhysShape(*Trans.Elem1, el_shape);
      }

      u->Eval(vu, *Trans.Elem1, eip1);

      if (el_dim == 1)
      {
         nor(0) = 2*eip1.x - 1.0;
      }
      else
      {
         CalcOrtho(Trans.Jacobian(), nor);
      }

      if (side != 0) { nor.Neg(); }

      const real_t un = HDGSnapNormalVelocity(vu * nor, vu, nor);
      const real_t a = alpha * un;
      const real_t b = fabs(alpha * un);
      // note: if |alpha/2|==|beta| then |a|==|b|, i.e. (a==b) or (a==-b)
      //       and therefore two blocks in the element matrix contribution
      //       (from the current quadrature point) are 0

      real_t w = ip.weight * b;
      if (w != 0.0)
      {
         // assemble the element matrix
         for (int i = 0; i < el_ndof; i++)
            for (int j = 0; j < el_ndof; j++)
            {
               elmat(i, j) += w * el_shape(i) * el_shape(j);
            }

         // assemble the constraint matrix
         for (int i = 0; i < tr_ndof; i++)
            for (int j = 0; j < el_ndof; j++)
            {
               elmat(el_ndof+i, j) += w * tr_shape(i) * el_shape(j);
            }
      }

      // assemble the face matrix
      // note: that this term must be non-zero at the boundary for stability
      //       reasons, so the advective part is intentionally dropped here
      //       and must be compensated elsewhere
      w = ip.weight * ((Trans.Elem2No >= 0)?(b-a):(b));
      if (w != 0.0)
      {
         for (int i = 0; i < tr_ndof; i++)
            for (int j = 0; j < tr_ndof; j++)
            {
               elmat(el_ndof+i, el_ndof+j) -= w * tr_shape(i) * tr_shape(j);
            }
      }

      w = ip.weight * (b-a);
      if (w != 0.0)
      {
         // assemble the trace matrix
         for (int i = 0; i < el_ndof; i++)
            for (int j = 0; j < tr_ndof; j++)
            {
               elmat(i, el_ndof+j) -= w * el_shape(i) * tr_shape(j);
            }
      }
   }
}

void HDGConvectionCenteredIntegrator::AssembleHDGFaceVector(
   int type, const FiniteElement &trace_el, const FiniteElement &el,
   FaceElementTransformations &Trans, const Vector &trfun, const Vector &elfun,
   Vector &elvec)
{
#ifdef MFEM_THREAD_SAFE
   Vector tr_shape, shape1;
#endif
   MFEM_VERIFY(trace_el.GetMapType() == FiniteElement::VALUE, "");

   if (Trans.Elem2No < 0) { type &= ~1; }

   const int dim = el.GetDim();
   const int tr_ndof = trace_el.GetDof();
   const int el_ndof = el.GetDof();
   const int ioff = (type & (HDGFaceType::ELEM | HDGFaceType::TRACE))?
                    (el_ndof):(0);

   Vector vu(dim), nor(dim);
   Vector &el_shape = shape1;

   tr_shape.SetSize(tr_ndof);
   el_shape.SetSize(el_ndof);

   int ndofs = 0;
   if (type & (HDGFaceType::ELEM | HDGFaceType::TRACE)) { ndofs += el_ndof; }
   if (type & (HDGFaceType::CONSTR | HDGFaceType::FACE)) { ndofs += tr_ndof; }
   elvec.SetSize(ndofs);
   elvec = 0.0;

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      int order;
      // Assuming order(u)==order(mesh)
      if (type & 1)
      {
         order = Trans.Elem2->OrderW();
      }
      else
      {
         order = Trans.Elem1->OrderW();
      }
      order += 2*max(el.GetOrder(), trace_el.GetOrder());
      if (el.Space() == FunctionSpace::Pk)
      {
         order++;
      }
      ir = &IntRules.Get(Trans.GetGeometryType(), order);
   }

   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);

      // Set the integration point in the face and the neighboring elements
      Trans.SetAllIntPoints(&ip);

      // Access the neighboring elements' integration point
      const IntegrationPoint &eip = Trans.GetElement1IntPoint();

      trace_el.CalcShape(ip, tr_shape);
      if (type & 1)
      {
         el.CalcPhysShape(*Trans.Elem2, el_shape);
      }
      else
      {
         el.CalcPhysShape(*Trans.Elem1, el_shape);
      }

      u->Eval(vu, *Trans.Elem1, eip);

      if (dim == 1)
      {
         nor(0) = 2*eip.x - 1.0;
      }
      else
      {
         CalcOrtho(Trans.Jacobian(), nor);
      }

      if (type & 1) { nor.Neg(); }

      const real_t un = HDGSnapNormalVelocity(vu * nor, vu, nor);
      const real_t a = alpha * un;
      const real_t b = fabs(alpha * un);
      // note: if |alpha/2|==|beta| then |a|==|b|, i.e. (a==b) or (a==-b)
      //       and therefore two blocks in the element matrix contribution
      //       (from the current quadrature point) are 0

      if (type & (HDGFaceType::ELEM | HDGFaceType::CONSTR))
      {
         const real_t v_q = el_shape * elfun;
         const real_t w = ip.weight * b * v_q;

         if (w != 0.0)
         {
            if (type & HDGFaceType::ELEM)
            {
               // assemble the element term
               for (int i = 0; i < el_ndof; i++)
               {
                  elvec(i) += w * el_shape(i);
               }
            }

            if (type & HDGFaceType::CONSTR)
            {
               // assemble the constraint term
               for (int i = 0; i < tr_ndof; i++)
               {
                  elvec(ioff+i) += w * tr_shape(i);
               }
            }
         }
      }

      if (type & (HDGFaceType::TRACE | HDGFaceType::FACE))
      {
         const real_t tr_q = tr_shape * trfun;

         if (type & HDGFaceType::TRACE)
         {
            const real_t w = ip.weight * (b-a) * tr_q;
            if (w != 0.0)
            {
               // assemble the trace term
               for (int i = 0; i < el_ndof; i++)
               {
                  elvec(i) -= w * el_shape(i);
               }
            }
         }

         if (type & HDGFaceType::FACE)
         {
            // assemble the face term
            // note: that this term must be non-zero at the boundary for stability
            //       reasons, so the advective part is intentionally dropped here
            //       and must be compensated elsewhere
            const real_t w = ip.weight * tr_q * ((Trans.Elem2No >= 0)?(b-a):(b));
            if (w != 0.0)
            {
               for (int i = 0; i < tr_ndof; i++)
               {
                  elvec(ioff+i) -= w * tr_shape(i);
               }
            }
         }
      }
   }
}

void HDGConvectionUpwindedIntegrator::AssembleHDGFaceMatrix(
   const FiniteElement &trace_el, const FiniteElement &el1,
   const FiniteElement &el2, FaceElementTransformations &Trans,
   DenseMatrix &elmat)
{
#ifdef MFEM_THREAD_SAFE
   Vector tr_shape, shape1, shape2;
#endif
   MFEM_VERIFY(trace_el.GetMapType() == FiniteElement::VALUE, "");

   const int el_dim = el1.GetDim();
   const int tr_ndof = trace_el.GetDof();
   const int ndof1 = el1.GetDof();
   const int ndof2 = (Trans.Elem2No >= 0)?(el2.GetDof()):(0);
   const int el_ndof = ndof1 + ndof2;

   Vector vu(el_dim), nor(el_dim);

   tr_shape.SetSize(tr_ndof);
   shape1.SetSize(ndof1);
   shape2.SetSize(ndof2);

   elmat.SetSize(el_ndof + tr_ndof);
   elmat = 0.0;

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      ir = &GetHDGFaceIntRule(trace_el, el1, el2, Trans);
   }

   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);

      // Set the integration point in the face and the neighboring elements
      Trans.SetAllIntPoints(&ip);

      // Access the neighboring elements' integration point
      const IntegrationPoint &eip1 = Trans.GetElement1IntPoint();

      trace_el.CalcShape(ip, tr_shape);
      el1.CalcPhysShape(*Trans.Elem1, shape1);
      if (ndof2)
      {
         el2.CalcPhysShape(*Trans.Elem2, shape2);
      }

      u->Eval(vu, *Trans.Elem1, eip1);

      if (el_dim == 1)
      {
         nor(0) = 2*eip1.x - 1.0;
      }
      else
      {
         CalcOrtho(Trans.Jacobian(), nor);
      }

      const real_t un = HDGSnapNormalVelocity(vu * nor, vu, nor);
      const real_t a = 0.5 * alpha * un;
      const real_t b = beta * fabs(un);
      // note: if |alpha/2|==|beta| then |a|==|b|, i.e. (a==b) or (a==-b)
      //       and therefore two blocks in the element matrix contribution
      //       (from the current quadrature point) are 0

      real_t w = ip.weight * (b+a);
      if (w != 0.0)
      {
         // assemble the element matrix (elem1)
         for (int i = 0; i < ndof1; i++)
            for (int j = 0; j < ndof1; j++)
            {
               elmat(i, j) += w * shape1(i) * shape1(j);
            }
         // assemble the constraint matrix (elem1)
         for (int i = 0; i < tr_ndof; i++)
            for (int j = 0; j < ndof1; j++)
            {
               elmat(el_ndof+i, j) += w * tr_shape(i) * shape1(j);
            }
         // assemble the trace matrix (elem2)
         for (int i = 0; i < ndof2; i++)
            for (int j = 0; j < tr_ndof; j++)
            {
               elmat(ndof1+i, el_ndof+j) -= w * shape2(i) * tr_shape(j);
            }
      }

      w = ip.weight * (b-a);
      if (w != 0.0)
      {
         // assemble the element matrix (elem2)
         for (int i = 0; i < ndof2; i++)
            for (int j = 0; j < ndof2; j++)
            {
               elmat(ndof1+i, ndof1+j) += w * shape2(i) * shape2(j);
            }
         // assemble the constraint matrix (elem2)
         for (int i = 0; i < tr_ndof; i++)
            for (int j = 0; j < ndof2; j++)
            {
               elmat(el_ndof+i, ndof1+j) += w * tr_shape(i) * shape2(j);
            }
         // assemble the trace matrix (elem1)
         for (int i = 0; i < ndof1; i++)
            for (int j = 0; j < tr_ndof; j++)
            {
               elmat(i, el_ndof+j) -= w * shape1(i) * tr_shape(j);
            }
      }

      // assemble the face matrix
      // note: that this term must be non-zero at the boundary for stability
      //       reasons, so the advective part is intentionally dropped here
      //       and must be compensated elsewhere
      w = ip.weight * 2.*b;//<-- single face integration
      if (w != 0.0)
      {
         for (int i = 0; i < tr_ndof; i++)
            for (int j = 0; j < tr_ndof; j++)
            {
               elmat(el_ndof+i, el_ndof+j) -= w * tr_shape(i) * tr_shape(j);
            }
      }
   }
}

void HDGConvectionUpwindedIntegrator::AssembleHDGFaceMatrix(
   int side, const FiniteElement &trace_el, const FiniteElement &el,
   FaceElementTransformations &Trans, DenseMatrix &elmat)
{
#ifdef MFEM_THREAD_SAFE
   Vector tr_shape, shape1;
#endif
   MFEM_VERIFY(trace_el.GetMapType() == FiniteElement::VALUE, "");

   const int el_dim = el.GetDim();
   const int tr_ndof = trace_el.GetDof();
   const int el_ndof = el.GetDof();

   Vector vu(el_dim), nor(el_dim);
   Vector &el_shape = shape1;

   tr_shape.SetSize(tr_ndof);
   el_shape.SetSize(el_ndof);

   elmat.SetSize(el_ndof + tr_ndof);
   elmat = 0.0;

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      ir = &GetHDGFaceIntRule(side, trace_el, el, Trans);
   }

   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);

      // Set the integration point in the face and the neighboring elements
      Trans.SetAllIntPoints(&ip);

      // Access the neighboring elements' integration point
      const IntegrationPoint &eip1 = Trans.GetElement1IntPoint();

      trace_el.CalcShape(ip, tr_shape);

      if (side != 0)
      {
         el.CalcPhysShape(*Trans.Elem2, el_shape);
      }
      else
      {
         el.CalcPhysShape(*Trans.Elem1, el_shape);
      }

      u->Eval(vu, *Trans.Elem1, eip1);

      if (el_dim == 1)
      {
         nor(0) = 2*eip1.x - 1.0;
      }
      else
      {
         CalcOrtho(Trans.Jacobian(), nor);
      }

      if (side != 0) { nor.Neg(); }

      const real_t un = HDGSnapNormalVelocity(vu * nor, vu, nor);
      const real_t a = 0.5 * alpha * un;
      const real_t b = beta * fabs(un);
      // note: if |alpha/2|==|beta| then |a|==|b|, i.e. (a==b) or (a==-b)
      //       and therefore two blocks in the element matrix contribution
      //       (from the current quadrature point) are 0

      real_t w = ip.weight * (b+a);
      if (w != 0.0)
      {
         // assemble the element matrix
         for (int i = 0; i < el_ndof; i++)
            for (int j = 0; j < el_ndof; j++)
            {
               elmat(i, j) += w * el_shape(i) * el_shape(j);
            }
         // assemble the constraint matrix
         for (int i = 0; i < tr_ndof; i++)
            for (int j = 0; j < el_ndof; j++)
            {
               elmat(el_ndof+i, j) += w * tr_shape(i) * el_shape(j);
            }
      }

      w = ip.weight * (b-a);
      if (w != 0.0)
      {
         // assemble the trace matrix (elem1)
         for (int i = 0; i < el_ndof; i++)
            for (int j = 0; j < tr_ndof; j++)
            {
               elmat(i, el_ndof+j) -= w * el_shape(i) * tr_shape(j);
            }
      }

      // assemble the face matrix
      // note: that this term must be non-zero at the boundary for stability
      //       reasons, so the advective part is intentionally dropped here
      //       and must be compensated elsewhere
      w = ip.weight * ((Trans.Elem2No >= 0)?(b-a):(2.*b));
      if (w != 0.0)
      {
         for (int i = 0; i < tr_ndof; i++)
            for (int j = 0; j < tr_ndof; j++)
            {
               elmat(el_ndof+i, el_ndof+j) -= w * tr_shape(i) * tr_shape(j);
            }
      }
   }
}

void HDGConvectionUpwindedIntegrator::AssembleHDGFaceVector(
   int type, const FiniteElement &trace_el, const FiniteElement &el,
   FaceElementTransformations &Trans, const Vector &trfun, const Vector &elfun,
   Vector &elvec)
{
#ifdef MFEM_THREAD_SAFE
   Vector tr_shape, shape1;
#endif
   MFEM_VERIFY(trace_el.GetMapType() == FiniteElement::VALUE, "");

   if (Trans.Elem2No < 0) { type &= ~1; }

   int tr_ndof, el_ndof;

   dim = el.GetDim();
   tr_ndof = trace_el.GetDof();
   el_ndof = el.GetDof();
   const int ioff = (type & (HDGFaceType::ELEM | HDGFaceType::TRACE))?
                    (el_ndof):(0);
   Vector vu(dim), nor(dim);

   tr_shape.SetSize(tr_ndof);
   Vector &el_shape = shape1;
   el_shape.SetSize(el_ndof);

   int ndofs = 0;
   if (type & (HDGFaceType::ELEM | HDGFaceType::TRACE)) { ndofs += el_ndof; }
   if (type & (HDGFaceType::CONSTR | HDGFaceType::FACE)) { ndofs += tr_ndof; }
   elvec.SetSize(ndofs);
   elvec = 0.0;

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      int order;
      // Assuming order(u)==order(mesh)
      if (type & 1)
      {
         order = Trans.Elem2->OrderW();
      }
      else
      {
         order = Trans.Elem1->OrderW();
      }
      order += 2*max(el.GetOrder(), trace_el.GetOrder());
      if (el.Space() == FunctionSpace::Pk)
      {
         order++;
      }
      ir = &IntRules.Get(Trans.GetGeometryType(), order);
   }

   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);

      // Set the integration point in the face and the neighboring elements
      Trans.SetAllIntPoints(&ip);

      // Access the neighboring elements' integration point
      const IntegrationPoint &eip = Trans.GetElement1IntPoint();

      trace_el.CalcShape(ip, tr_shape);
      if (type & 1)
      {
         el.CalcPhysShape(*Trans.Elem2, el_shape);
      }
      else
      {
         el.CalcPhysShape(*Trans.Elem1, el_shape);
      }

      u->Eval(vu, *Trans.Elem1, eip);

      if (dim == 1)
      {
         nor(0) = 2*eip.x - 1.0;
      }
      else
      {
         CalcOrtho(Trans.Jacobian(), nor);
      }

      if (type & 1) { nor.Neg(); }

      const real_t un = HDGSnapNormalVelocity(vu * nor, vu, nor);
      const real_t a = 0.5 * alpha * un;
      const real_t b = beta * fabs(un);
      // note: if |alpha/2|==|beta| then |a|==|b|, i.e. (a==b) or (a==-b)
      //       and therefore two blocks in the element matrix contribution
      //       (from the current quadrature point) are 0

      if (type & (HDGFaceType::ELEM | HDGFaceType::CONSTR))
      {
         const real_t v_q = el_shape * elfun;
         const real_t w = ip.weight * (b+a) * v_q;

         if (w != 0.0)
         {
            if (type & HDGFaceType::ELEM)
            {
               // assemble the element term
               for (int i = 0; i < el_ndof; i++)
               {
                  elvec(i) += w * el_shape(i);
               }
            }

            if (type & HDGFaceType::CONSTR)
            {
               // assemble the constraint term
               for (int i = 0; i < tr_ndof; i++)
               {
                  elvec(ioff+i) += w * tr_shape(i);
               }
            }
         }
      }

      if (type & (HDGFaceType::TRACE | HDGFaceType::FACE))
      {
         const real_t tr_q = tr_shape * trfun;
         if (type & HDGFaceType::TRACE)
         {
            // assemble the trace term
            const real_t w = ip.weight * (b-a) * tr_q;
            if (w != 0.0)
            {
               for (int i = 0; i < el_ndof; i++)
               {
                  elvec(i) -= w * el_shape(i);
               }
            }
         }

         if (type & HDGFaceType::FACE)
         {
            // assemble the face term
            // note: that this term must be non-zero at the boundary for stability
            //       reasons, so the advective part is intentionally dropped here
            //       and must be compensated elsewhere
            const real_t w = ip.weight * tr_q * (((Trans.Elem2No >= 0)?(b-a):(2.*b)));
            if (w != 0.0)
            {
               for (int i = 0; i < tr_ndof; i++)
               {
                  elvec(ioff+i) -= w * tr_shape(i);
               }
            }
         }
      }
   }
}

void HDGDiffusionIntegrator::AssembleFaceMatrix(
   const FiniteElement &el1, const FiniteElement &el2,
   FaceElementTransformations &Trans, DenseMatrix &elmat)
{
#ifdef MFEM_THREAD_SAFE
   Vector shape1, shape2, nor, nh, ni;
   DenseMatrix mq;
#endif
   int dim, ndof1, ndof2, ndofs;

   dim = el1.GetDim();
   ndof1 = el1.GetDof();

   nor.SetSize(dim);
   nh.SetSize(dim);
   ni.SetSize(dim);
   if (MQ)
   {
      mq.SetSize(dim);
   }

   shape1.SetSize(ndof1);
   if (Trans.Elem2No >= 0)
   {
      ndof2 = el2.GetDof();
      shape2.SetSize(ndof2);
   }
   else
   {
      ndof2 = 0;
   }

   ndofs = ndof1 + ndof2;
   elmat.SetSize(ndofs);
   elmat = 0.0;

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      // No trace element on this route, so the element orders are the whole rule.
      int order;
      if (ndof2)
      {
         order = 2*max(el1.GetOrder(), el2.GetOrder());
      }
      else
      {
         order = 2*el1.GetOrder();
      }
      ir = &IntRules.Get(Trans.GetGeometryType(), order);
   }

   // assemble: alpha < {h^{-1} Q} [u],[v] >
   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);

      // Set the integration point in the face and the neighboring elements
      Trans.SetAllIntPoints(&ip);

      // Access the neighboring elements' integration points
      // Note: eip2 will only contain valid data if Elem2 exists
      const IntegrationPoint &eip1 = Trans.GetElement1IntPoint();
      const IntegrationPoint &eip2 = Trans.GetElement2IntPoint();

      if (dim == 1)
      {
         nor(0) = 2*eip1.x - 1.0;
      }
      else
      {
         CalcOrtho(Trans.Jacobian(), nor);
      }

      el1.CalcPhysShape(*Trans.Elem1, shape1);
      {
         real_t wn = ip.weight/Trans.Elem1->Weight();
         if (ndof2)
         {
            wn /= 2;
         }
         if (!MQ)
         {
            if (Q)
            {
               wn *= Q->Eval(*Trans.Elem1, eip1);
            }
            ni.Set(wn, nor);
         }
         else
         {
            nh.Set(wn, nor);
            MQ->Eval(mq, *Trans.Elem1, eip1);
            mq.MultTranspose(nh, ni);
         }
      }
      real_t wq = ni * nor;
      // Note: in the jump term, we use 1/h1 = |nor|/det(J1) which is
      // independent of Loc1 and always gives the size of element 1 in
      // direction perpendicular to the face. Indeed, for linear transformation
      //     |nor|=measure(face)/measure(ref. face),
      //   det(J1)=measure(element)/measure(ref. element),
      // and the ratios measure(ref. element)/measure(ref. face) are
      // compatible for all element/face pairs.
      // For example: meas(ref. tetrahedron)/meas(ref. triangle) = 1/3, and
      // for any tetrahedron vol(tet)=(1/3)*height*area(base).
      // For interior faces: q_e/h_e=(q1/h1+q2/h2)/2.

      if (ndof2)
      {
         el2.CalcPhysShape(*Trans.Elem2, shape2);
         real_t wn = ip.weight/2/Trans.Elem2->Weight();
         if (!MQ)
         {
            if (Q)
            {
               wn *= Q->Eval(*Trans.Elem2, eip2);
            }
            ni.Set(wn, nor);
         }
         else
         {
            nh.Set(wn, nor);
            MQ->Eval(mq, *Trans.Elem2, eip2);
            mq.MultTranspose(nh, ni);
         }
         wq += ni * nor;
      }

      wq *= 0.5 * beta;

      // only assemble the lower triangular part
      for (int i = 0; i < ndof1; i++)
      {
         const real_t wsi = wq*shape1(i);
         for (int j = 0; j <= i; j++)
         {
            elmat(i, j) += wsi * shape1(j);
         }
      }
      if (ndof2)
      {
         for (int i = 0; i < ndof2; i++)
         {
            const int i2 = ndof1 + i;
            const real_t wsi = wq*shape2(i);
            for (int j = 0; j < ndof1; j++)
            {
               elmat(i2, j) -= wsi * shape1(j);
            }
            for (int j = 0; j <= i; j++)
            {
               elmat(i2, ndof1 + j) += wsi * shape2(j);
            }
         }
      }
   }

   // complete the upper triangular part
   for (int i = 0; i < ndofs; i++)
      for (int j = 0; j < i; j++)
      {
         elmat(j,i) = elmat(i,j);
      }
}

void HDGDiffusionIntegrator::AssembleHDGFaceMatrix(
   const FiniteElement &trace_el, const FiniteElement &el1,
   const FiniteElement &el2, FaceElementTransformations &Trans,
   DenseMatrix &elmat)
{
#ifdef MFEM_THREAD_SAFE
   Vector tr_shape, shape1, shape2, vu, nor, nh, ni;
   DenseMatrix mq;
#endif
   MFEM_VERIFY(trace_el.GetMapType() == FiniteElement::VALUE, "");
   MFEM_VERIFY(!stab || stab->IsConstant(),
               "A state dependent stabilization makes the face term nonlinear; "
               "assemble it through AssembleHDGFaceVector/Grad instead of as a "
               "bilinear form.");

   const int dim = el1.GetDim();
   const int tr_ndof = trace_el.GetDof();
   const int ndof1 = el1.GetDof();
   const int ndof2 = (Trans.Elem2No >= 0)?(el2.GetDof()):(0);

   vu.SetSize(dim);
   nor.SetSize(dim);
   nh.SetSize(dim);
   ni.SetSize(dim);
   if (MQ)
   {
      mq.SetSize(dim);
   }

   tr_shape.SetSize(tr_ndof);
   shape1.SetSize(ndof1);
   if (ndof2)
   {
      shape2.SetSize(ndof2);
   }
   const int el_ndof = ndof1 + ndof2;

   elmat.SetSize(el_ndof + tr_ndof);
   elmat = 0.0;

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      ir = &GetHDGFaceIntRule(trace_el, el1, el2, Trans);
   }

   // assemble: alpha < {h^{-1} Q} [u],[v] >
   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);

      // Set the integration point in the face and the neighboring elements
      Trans.SetAllIntPoints(&ip);

      // Access the neighboring elements' integration points
      // Note: eip2 will only contain valid data if Elem2 exists
      const IntegrationPoint &eip1 = Trans.GetElement1IntPoint();
      const IntegrationPoint &eip2 = Trans.GetElement2IntPoint();

      if (dim == 1)
      {
         nor(0) = 2*eip1.x - 1.0;
      }
      else
      {
         CalcOrtho(Trans.Jacobian(), nor);
      }

      trace_el.CalcShape(ip, tr_shape);

      // evaluate the normal velocity
      real_t un;
      if (v)
      {
         v->Eval(vu, *Trans.Elem1, eip1);
         un = HDGSnapNormalVelocity(vu * nor, vu, nor);
      }
      else
      {
         un = 0.0;
      }

      // calculate the stabilization coefficient on side 1
      {
         el1.CalcPhysShape(*Trans.Elem1, shape1);
         real_t wn = ip.weight/Trans.Elem1->Weight();
         if (!MQ)
         {
            if (Q)
            {
               wn *= Q->Eval(*Trans.Elem1, eip1);
            }
            ni.Set(wn, nor);
         }
         else
         {
            nh.Set(wn, nor);
            MQ->Eval(mq, *Trans.Elem1, eip1);
            mq.MultTranspose(nh, ni);
         }
      }
      const real_t wq1 = ni * nor;
      // Note: in the jump term, we use 1/h1 = |nor|/det(J1) which is
      // independent of Loc1 and always gives the size of element 1 in
      // direction perpendicular to the face. Indeed, for linear transformation
      //     |nor|=measure(face)/measure(ref. face),
      //   det(J1)=measure(element)/measure(ref. element),
      // and the ratios measure(ref. element)/measure(ref. face) are
      // compatible for all element/face pairs.
      // For example: meas(ref. tetrahedron)/meas(ref. triangle) = 1/3, and
      // for any tetrahedron vol(tet)=(1/3)*height*area(base).
      // For interior faces: q_e/h_e=(q1/h1+q2/h2)/2.

      // calculate the stabilization coefficient on side 2
      real_t wq2;
      if (ndof2)
      {
         el2.CalcPhysShape(*Trans.Elem2, shape2);
         real_t wn = ip.weight/Trans.Elem2->Weight();
         if (!MQ)
         {
            if (Q)
            {
               wn *= Q->Eval(*Trans.Elem2, eip2);
            }
            ni.Set(wn, nor);
         }
         else
         {
            nh.Set(wn, nor);
            MQ->Eval(mq, *Trans.Elem2, eip2);
            mq.MultTranspose(nh, ni);
         }
         wq2 = ni * nor;
      }

      const real_t un_raw = un;
      real_t a, b;
      if (un != 0.)
      {
         un /= fabs(un);
         a = 0.5 * alpha * un;
         b = beta * fabs(un);
      }
      else
      {
         a = 0.0;
         b = beta;
      }
      const real_t face_w = ip.weight * nor.Norml2();

      // assemble side 1
      real_t w = StabValue(wq1, b+a, un_raw, face_w, 0., 0., *Trans.Elem1);
      if (w != 0.0)
      {
         // assemble the element matrix
         // (only the lower triangular part)
         for (int i = 0; i < ndof1; i++)
         {
            const real_t wsi = w*shape1(i);
            for (int j = 0; j <= i; j++)
            {
               elmat(i, j) += wsi * shape1(j);
            }
         }

         // assemble the constraint matrix
         for (int i = 0; i < ndof1; i++)
         {
            const real_t wsi = w*shape1(i);
            for (int j = 0; j < tr_ndof; j++)
            {
               elmat(i, el_ndof+j) -= wsi * tr_shape(j);
            }
         }
      }

      // assemble side 2
      if (ndof2)
      {
         w = StabValue(wq2, b-a, un_raw, face_w, 0., 0., *Trans.Elem2);
         if (w != 0.0)
         {
            // assemble the element matrix
            // (only the lower triangular part)
            for (int i = 0; i < ndof2; i++)
            {
               const real_t wsi = w*shape2(i);
               for (int j = 0; j <= i; j++)
               {
                  elmat(ndof1+i, ndof1+j) += wsi * shape2(j);
               }
            }

            // assemble the constraint matrix
            for (int i = 0; i < ndof2; i++)
            {
               const real_t wsi = w*shape2(i);
               for (int j = 0; j < tr_ndof; j++)
               {
                  elmat(i+ndof1, el_ndof+j) -= wsi * tr_shape(j);
               }
            }
         }
      }

      w = StabValue(wq1, b+a, un_raw, face_w, 0., 0., *Trans.Elem1);
      //<-- single face integration
      if (ndof2)
      {
         w += StabValue(wq2, b-a, un_raw, face_w, 0., 0., *Trans.Elem2);
      }
      if (w != 0.0)
      {
         // assemble the trace matrix
         for (int i = 0; i < tr_ndof; i++)
         {
            const real_t wsi = w*tr_shape(i);
            for (int j = 0; j <= i; j++)
            {
               elmat(el_ndof+i, el_ndof+j) -= wsi * tr_shape(j);
            }
         }
      }
   }

   // complete the element matrices
   // (the upper triangular part)
   for (int i = 0; i < ndof1; i++)
      for (int j = 0; j < i; j++)
      {
         elmat(j, i) = elmat(i, j);
      }

   for (int i = 0; i < ndof2; i++)
      for (int j = 0; j < i; j++)
      {
         elmat(ndof1+j, ndof1+i) = elmat(ndof1+i, ndof1+j);
      }

   // complete the constraint matrix
   for (int i = 0; i < el_ndof; i++)
      for (int j = 0; j < tr_ndof; j++)
      {
         elmat(el_ndof+j, i) = -elmat(i, el_ndof+j);
      }

   // complete the trace matrix
   for (int i = 0; i < tr_ndof; i++)
      for (int j = 0; j < i; j++)
      {
         elmat(el_ndof+j, el_ndof+i) = elmat(el_ndof+i, el_ndof+j);
      }
}

void HDGDiffusionIntegrator::AssembleHDGFaceMatrix(
   int side, const FiniteElement &trace_el, const FiniteElement &el,
   FaceElementTransformations &Trans, DenseMatrix &elmat)
{
#ifdef MFEM_THREAD_SAFE
   Vector tr_shape, shape1, vu, nor, nh, ni;
   DenseMatrix mq;
#endif
   MFEM_VERIFY(trace_el.GetMapType() == FiniteElement::VALUE, "");
   MFEM_VERIFY(!stab || stab->IsConstant(),
               "A state dependent stabilization makes the face term nonlinear; "
               "assemble it through AssembleHDGFaceVector/Grad instead of as a "
               "bilinear form.");

   const int dim = el.GetDim();
   const int tr_ndof = trace_el.GetDof();
   const int el_ndof = el.GetDof();

   vu.SetSize(dim);
   nor.SetSize(dim);
   nh.SetSize(dim);
   ni.SetSize(dim);
   if (MQ)
   {
      mq.SetSize(dim);
   }

   Vector &el_shape = shape1;
   tr_shape.SetSize(tr_ndof);
   el_shape.SetSize(el_ndof);

   elmat.SetSize(el_ndof + tr_ndof);
   elmat = 0.0;

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      ir = &GetHDGFaceIntRule(trace_el, el, Trans);
   }

   // assemble: alpha < {h^{-1} Q} [u],[v] >
   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);

      // Set the integration point in the face and the neighboring elements
      Trans.SetAllIntPoints(&ip);

      // Access the neighboring elements' integration points
      // Note: eip2 will only contain valid data if Elem2 exists
      const IntegrationPoint &eip1 = Trans.GetElement1IntPoint();
      const IntegrationPoint &eip2 = Trans.GetElement2IntPoint();

      if (dim == 1)
      {
         nor(0) = 2*eip1.x - 1.0;
      }
      else
      {
         CalcOrtho(Trans.Jacobian(), nor);
      }

      if (side != 0) { nor.Neg(); }

      trace_el.CalcShape(ip, tr_shape);

      // evaluate the normal velocity
      real_t un;
      if (v)
      {
         v->Eval(vu, *Trans.Elem1, eip1);
         un = HDGSnapNormalVelocity(vu * nor, vu, nor);
      }
      else
      {
         un = 0.0;
      }

      // calculate the stabilization coefficient
      ElementTransformation *ElTr = (side != 0)?(Trans.Elem2):(Trans.Elem1);
      const IntegrationPoint &eip = (side != 0)?(eip2):(eip1);

      el.CalcPhysShape(*ElTr, el_shape);
      real_t wn = ip.weight/ElTr->Weight();
      if (!MQ)
      {
         if (Q)
         {
            wn *= Q->Eval(*ElTr, eip);
         }
         ni.Set(wn, nor);
      }
      else
      {
         nh.Set(wn, nor);
         MQ->Eval(mq, *ElTr, eip);
         mq.MultTranspose(nh, ni);
      }
      const real_t wq = ni * nor;
      // Note: in the jump term, we use 1/h1 = |nor|/det(J1) which is
      // independent of Loc1 and always gives the size of element 1 in
      // direction perpendicular to the face. Indeed, for linear transformation
      //     |nor|=measure(face)/measure(ref. face),
      //   det(J1)=measure(element)/measure(ref. element),
      // and the ratios measure(ref. element)/measure(ref. face) are
      // compatible for all element/face pairs.
      // For example: meas(ref. tetrahedron)/meas(ref. triangle) = 1/3, and
      // for any tetrahedron vol(tet)=(1/3)*height*area(base).
      // For interior faces: q_e/h_e=(q1/h1+q2/h2)/2.

      const real_t un_raw = un;
      real_t a, b;
      if (un != 0.)
      {
         un /= fabs(un);
         a = 0.5 * alpha * un;
         b = beta * fabs(un);
      }
      else
      {
         a = 0.0;
         b = beta;
      }

      const real_t face_w = ip.weight * nor.Norml2();
      real_t w = StabValue(wq, b+a, un_raw, face_w, 0., 0., *ElTr);
      if (w != 0.0)
      {
         // assemble the element matrix
         // (only the lower triangular part)
         for (int i = 0; i < el_ndof; i++)
         {
            const real_t wsi = w*el_shape(i);
            for (int j = 0; j <= i; j++)
            {
               elmat(i, j) += wsi * el_shape(j);
            }
         }

         // assemble the constraint matrix
         for (int i = 0; i < el_ndof; i++)
         {
            const real_t wsi = w*el_shape(i);
            for (int j = 0; j < tr_ndof; j++)
            {
               elmat(i, el_ndof+j) -= wsi * tr_shape(j);
            }
         }

         // assemble the trace matrix
         for (int i = 0; i < tr_ndof; i++)
         {
            const real_t wsi = w*tr_shape(i);
            for (int j = 0; j <= i; j++)
            {
               elmat(el_ndof+i, el_ndof+j) -= wsi * tr_shape(j);
            }
         }
      }
   }

   // complete the element matrix
   // (the upper triangular part)
   for (int i = 0; i < el_ndof; i++)
      for (int j = 0; j < i; j++)
      {
         elmat(j, i) = elmat(i, j);
      }

   // complete the constraint matrix
   for (int i = 0; i < el_ndof; i++)
      for (int j = 0; j < tr_ndof; j++)
      {
         elmat(el_ndof+j, i) = -elmat(i, el_ndof+j);
      }

   // complete the trace matrix
   for (int i = 0; i < tr_ndof; i++)
      for (int j = 0; j < i; j++)
      {
         elmat(el_ndof+j, el_ndof+i) = elmat(el_ndof+i, el_ndof+j);
      }
}

void HDGDiffusionIntegrator::AssembleHDGFaceVector(
   int type, const FiniteElement &trace_el, const FiniteElement &el,
   FaceElementTransformations &Trans, const Vector &trfun, const Vector &elfun,
   Vector &elvec)
{
#ifdef MFEM_THREAD_SAFE
   Vector tr_shape, shape1, vu, nor, nh, ni;
   DenseMatrix mq;
#endif
   MFEM_VERIFY(trace_el.GetMapType() == FiniteElement::VALUE, "");

   if (Trans.Elem2No < 0) { type &= ~1; }

   const int dim = el.GetDim();
   const int tr_ndof = trace_el.GetDof();
   const int el_ndof = el.GetDof();
   const int ioff = (type & (HDGFaceType::ELEM | HDGFaceType::TRACE))?
                    (el_ndof):(0);

   vu.SetSize(dim);
   nor.SetSize(dim);
   nh.SetSize(dim);
   ni.SetSize(dim);
   if (MQ)
   {
      mq.SetSize(dim);
   }

   tr_shape.SetSize(tr_ndof);
   Vector &el_shape = shape1;
   el_shape.SetSize(el_ndof);

   int ndofs = 0;
   if (type & (HDGFaceType::ELEM | HDGFaceType::TRACE)) { ndofs += el_ndof; }
   if (type & (HDGFaceType::CONSTR | HDGFaceType::FACE)) { ndofs += tr_ndof; }
   elvec.SetSize(ndofs);
   elvec = 0.0;

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      // Degree 2*max(element, trace): see the note at the top of this file
      // for why the trace element has to be in the max.
      int order;
      order = 2*max(el.GetOrder(), trace_el.GetOrder());
      ir = &IntRules.Get(Trans.GetGeometryType(), order);
   }

   // assemble: alpha < {h^{-1} Q} [u],[v] >
   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);

      // Set the integration point in the face and the neighboring elements
      Trans.SetAllIntPoints(&ip);

      // Access the neighboring elements' integration points
      // Note: eip2 will only contain valid data if Elem2 exists
      const IntegrationPoint &eip1 = Trans.GetElement1IntPoint();
      const IntegrationPoint &eip2 = Trans.GetElement2IntPoint();

      if (dim == 1)
      {
         nor(0) = 2*eip1.x - 1.0;
      }
      else
      {
         CalcOrtho(Trans.Jacobian(), nor);
      }

      if (type & 1) { nor.Neg(); }

      trace_el.CalcShape(ip, tr_shape);

      // evaluate the normal velocity
      real_t un;
      if (v)
      {
         v->Eval(vu, *Trans.Elem1, eip1);
         un = HDGSnapNormalVelocity(vu * nor, vu, nor);
      }
      else
      {
         un = 0.0;
      }

      // calculate the stabilization coefficient
      ElementTransformation *ElTr = (type & 1)?(Trans.Elem2):(Trans.Elem1);
      const IntegrationPoint &eip = (type & 1)?(eip2):(eip1);

      el.CalcPhysShape(*ElTr, el_shape);
      real_t wn = ip.weight/ElTr->Weight();
      if (!MQ)
      {
         if (Q)
         {
            wn *= Q->Eval(*ElTr, eip);
         }
         ni.Set(wn, nor);
      }
      else
      {
         nh.Set(wn, nor);
         MQ->Eval(mq, *ElTr, eip);
         mq.MultTranspose(nh, ni);
      }
      const real_t wq = ni * nor;
      // Note: in the jump term, we use 1/h1 = |nor|/det(J1) which is
      // independent of Loc1 and always gives the size of element 1 in
      // direction perpendicular to the face. Indeed, for linear transformation
      //     |nor|=measure(face)/measure(ref. face),
      //   det(J1)=measure(element)/measure(ref. element),
      // and the ratios measure(ref. element)/measure(ref. face) are
      // compatible for all element/face pairs.
      // For example: meas(ref. tetrahedron)/meas(ref. triangle) = 1/3, and
      // for any tetrahedron vol(tet)=(1/3)*height*area(base).
      // For interior faces: q_e/h_e=(q1/h1+q2/h2)/2.

      const real_t un_raw = un;
      real_t a, b;
      if (un != 0.)
      {
         un /= fabs(un);
         a = 0.5 * alpha * un;
         b = beta * fabs(un);
      }
      else
      {
         a = 0.0;
         b = beta;
      }

      // Here wq = (ip.weight |nor|)(Q/h), so face_w below is the physical
      // measure at the point and the rest is the stabilization itself.
      real_t w;
      if (!stab)
      {
         w = wq * (b+a);
      }
      else
      {
         const real_t face_w = ip.weight * nor.Norml2();
         w = StabValue(wq, b+a, un_raw, face_w, el_shape * elfun,
                       tr_shape * trfun, *ElTr);
      }
      if (w == 0.) { continue; }

      if (type & (HDGFaceType::ELEM | HDGFaceType::CONSTR))
      {
         const real_t v_q = el_shape * elfun;
         const real_t wv = w * v_q;
         if (wv != 0.0)
         {
            if (type & HDGFaceType::ELEM)
            {
               // assemble the element term
               for (int i = 0; i < el_ndof; i++)
               {
                  elvec(i) += wv * el_shape(i);
               }
            }

            if (type & HDGFaceType::CONSTR)
            {
               // assemble the constraint term
               for (int i = 0; i < tr_ndof; i++)
               {
                  elvec(ioff+i) += wv * tr_shape(i);
               }
            }
         }
      }

      if (type & (HDGFaceType::TRACE | HDGFaceType::FACE))
      {
         const real_t tr_q = tr_shape * trfun;
         const real_t wt = w * tr_q;
         if (wt != 0.0)
         {
            if (type & HDGFaceType::TRACE)
            {
               // assemble the trace term
               for (int i = 0; i < el_ndof; i++)
               {
                  elvec(i) -= wt * el_shape(i);
               }
            }

            if (type & HDGFaceType::FACE)
            {
               // assemble the face term
               for (int i = 0; i < tr_ndof; i++)
               {
                  elvec(ioff+i) -= wt * tr_shape(i);
               }
            }
         }
      }
   }
}

void HDGDiffusionIntegrator::AssembleHDGFaceGrad(
   int type, const FiniteElement &trace_el, const FiniteElement &el,
   FaceElementTransformations &Trans, const Vector &trfun, const Vector &elfun,
   DenseMatrix &grad)
{
#ifdef MFEM_THREAD_SAFE
   Vector tr_shape, shape1, vu, nor, nh, ni;
   DenseMatrix mq;
#endif
   if (!stab || stab->IsConstant())
   {
      // Nothing state dependent to carry, so the base class building the
      // gradient out of the face matrix is exactly right. This is the path
      // every existing caller takes and it is left untouched.
      BilinearFormIntegrator::AssembleHDGFaceGrad(type, trace_el, el, Trans,
                                                  trfun, elfun, grad);
      return;
   }

   MFEM_VERIFY(trace_el.GetMapType() == FiniteElement::VALUE, "");

   if (Trans.Elem2No < 0) { type &= ~1; }

   const int dim = el.GetDim();
   const int tr_ndof = trace_el.GetDof();
   const int el_ndof = el.GetDof();

   MFEM_VERIFY(elfun.Size() == el_ndof && trfun.Size() == tr_ndof,
               "A state dependent stabilization is implemented for a single "
               "equation; for a system s becomes a matrix over the equations, "
               "which is a question about the formulation.");

   vu.SetSize(dim);
   nor.SetSize(dim);
   nh.SetSize(dim);
   ni.SetSize(dim);
   if (MQ) { mq.SetSize(dim); }

   tr_shape.SetSize(tr_ndof);
   Vector &el_shape = shape1;
   el_shape.SetSize(el_ndof);

   // Accumulate the full one-sided matrix in the [element | trace] layout that
   // AssembleHDGFaceMatrix() produces, so that the extraction at the end can
   // follow the base class exactly.
   DenseMatrix full(el_ndof + tr_ndof);
   full = 0.0;

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      ir = &GetHDGFaceIntRule(trace_el, el, Trans);
   }

   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);
      Trans.SetAllIntPoints(&ip);

      const IntegrationPoint &eip1 = Trans.GetElement1IntPoint();
      const IntegrationPoint &eip2 = Trans.GetElement2IntPoint();

      if (dim == 1) { nor(0) = 2*eip1.x - 1.0; }
      else { CalcOrtho(Trans.Jacobian(), nor); }

      if (type & 1) { nor.Neg(); }

      trace_el.CalcShape(ip, tr_shape);

      real_t un;
      if (v)
      {
         v->Eval(vu, *Trans.Elem1, eip1);
         un = HDGSnapNormalVelocity(vu * nor, vu, nor);
      }
      else
      {
         un = 0.0;
      }

      ElementTransformation *ElTr = (type & 1)?(Trans.Elem2):(Trans.Elem1);
      const IntegrationPoint &eip = (type & 1)?(eip2):(eip1);

      el.CalcPhysShape(*ElTr, el_shape);
      real_t wn = ip.weight/ElTr->Weight();
      if (!MQ)
      {
         if (Q) { wn *= Q->Eval(*ElTr, eip); }
         ni.Set(wn, nor);
      }
      else
      {
         nh.Set(wn, nor);
         MQ->Eval(mq, *ElTr, eip);
         mq.MultTranspose(nh, ni);
      }
      const real_t wq = ni * nor;

      const real_t un_raw = un;
      real_t a, b;
      if (un != 0.)
      {
         un /= fabs(un);
         a = 0.5 * alpha * un;
         b = beta * fabs(un);
      }
      else
      {
         a = 0.0;
         b = beta;
      }

      const real_t face_w = ip.weight * nor.Norml2();
      if (face_w == 0.) { continue; }
      const real_t s_diff = wq * (b+a) / face_w;

      const real_t u_q = el_shape * elfun;
      const real_t t_q = tr_shape * trfun;

      const real_t s = stab->Eval(s_diff, un_raw, u_q, t_q, *ElTr);
      real_t d1s, d2s;
      stab->EvalGrad(s_diff, un_raw, u_q, t_q, *ElTr, d1s, d2s);

      // The residual contributes s(u,uhat)(u - uhat) against both test spaces,
      // so its derivatives are s + d1s (u - uhat) with respect to the potential
      // and -s + d2s (u - uhat) with respect to the trace. Those are the
      // coefficients of the G, and of the E and H, blocks of Eq. (15) of
      // Nguyen, Peraire and Cockburn, once the convective term F'(uhat).n
      // carried by the convection integrators is set aside.
      const real_t jump = u_q - t_q;
      const real_t cu = face_w * ( s + d1s * jump);
      const real_t ct = face_w * (-s + d2s * jump);

      for (int i = 0; i < el_ndof; i++)
      {
         const real_t si = el_shape(i);
         for (int j = 0; j < el_ndof; j++)
         {
            full(i, j) += cu * si * el_shape(j);
         }
         for (int j = 0; j < tr_ndof; j++)
         {
            full(i, el_ndof + j) += ct * si * tr_shape(j);
         }
      }
      for (int i = 0; i < tr_ndof; i++)
      {
         const real_t si = tr_shape(i);
         for (int j = 0; j < el_ndof; j++)
         {
            full(el_ndof + i, j) += cu * si * el_shape(j);
         }
         for (int j = 0; j < tr_ndof; j++)
         {
            full(el_ndof + i, el_ndof + j) += ct * si * tr_shape(j);
         }
      }
   }

   int h = 0, w = 0;
   if (type & (HDGFaceType::ELEM | HDGFaceType::TRACE))  { h += el_ndof; }
   if (type & (HDGFaceType::CONSTR | HDGFaceType::FACE)) { h += tr_ndof; }
   if (type & (HDGFaceType::ELEM | HDGFaceType::CONSTR)) { w += el_ndof; }
   if (type & (HDGFaceType::TRACE | HDGFaceType::FACE))  { w += tr_ndof; }

   grad.SetSize(h, w);
   grad = 0.;

   int ioff = 0, joff = 0;
   if (type & HDGFaceType::ELEM)
   {
      grad.CopyMN(full, el_ndof, el_ndof, 0, 0, ioff, joff);
   }
   if (type & (HDGFaceType::ELEM | HDGFaceType::CONSTR)) { joff += el_ndof; }
   if (type & HDGFaceType::TRACE)
   {
      grad.CopyMN(full, el_ndof, tr_ndof, 0, el_ndof, ioff, joff);
   }
   if (type & (HDGFaceType::ELEM | HDGFaceType::TRACE)) { ioff += el_ndof; }
   joff = 0;
   if (type & HDGFaceType::CONSTR)
   {
      grad.CopyMN(full, tr_ndof, el_ndof, el_ndof, 0, ioff, joff);
   }
   if (type & (HDGFaceType::ELEM | HDGFaceType::CONSTR)) { joff += el_ndof; }
   if (type & HDGFaceType::FACE)
   {
      grad.CopyMN(full, tr_ndof, tr_ndof, el_ndof, el_ndof, ioff, joff);
   }
}

real_t HDGDiffusionIntegrator::ComputeHDGFaceEnergy(
   int side, const FiniteElement &trace_el, const FiniteElement &el,
   FaceElementTransformations &Trans, const Vector &trfun, const Vector &elfun,
   Vector *d_energy)
{
#ifdef MFEM_THREAD_SAFE
   Vector tr_shape, shape1, vu, nor, nh, ni;
   Vector nor_Jt, nor_Ji, ni_Jt, ni_Ji;
   DenseMatrix mq;
#endif
   MFEM_VERIFY(trace_el.GetMapType() == FiniteElement::VALUE, "");

   if (Trans.Elem2No < 0) { side = 0; }

   int dim, tr_ndof, el_ndof;

   dim = el.GetDim();
   tr_ndof = trace_el.GetDof();
   el_ndof = el.GetDof();

   vu.SetSize(dim);
   nor.SetSize(dim);
   nh.SetSize(dim);
   ni.SetSize(dim);
   if (MQ)
   {
      mq.SetSize(dim);
   }

   tr_shape.SetSize(tr_ndof);
   Vector &el_shape = shape1;
   el_shape.SetSize(el_ndof);

   if (d_energy)
   {
      d_energy->SetSize(dim);
      *d_energy = 0.;

      ni_Ji.SetSize(dim);
      nor_Jt.SetSize(dim);
      if (MQ)
      {
         nor_Ji.SetSize(dim);
         ni_Jt.SetSize(dim);
      }
   }
   real_t energy = 0.;

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      // Degree 2*max(element, trace): see the note at the top of this file
      // for why the trace element has to be in the max.
      int order;
      order = 2*max(el.GetOrder(), trace_el.GetOrder());
      ir = &IntRules.Get(Trans.GetGeometryType(), order);
   }

   // assemble: alpha < {h^{-1} Q} [u],[v] >
   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);

      // Set the integration point in the face and the neighboring elements
      Trans.SetAllIntPoints(&ip);

      // Access the neighboring elements' integration points
      // Note: eip2 will only contain valid data if Elem2 exists
      const IntegrationPoint &eip1 = Trans.GetElement1IntPoint();
      const IntegrationPoint &eip2 = Trans.GetElement2IntPoint();

      if (dim == 1)
      {
         nor(0) = 2*eip1.x - 1.0;
      }
      else
      {
         CalcOrtho(Trans.Jacobian(), nor);
      }

      if (side != 0) { nor.Neg(); }

      trace_el.CalcShape(ip, tr_shape);

      // evaluate the normal velocity
      real_t un;
      if (v)
      {
         v->Eval(vu, *Trans.Elem1, eip1);
         un = HDGSnapNormalVelocity(vu * nor, vu, nor);
      }
      else
      {
         un = 0.0;
      }

      // calculate the stabilization coefficient
      ElementTransformation *ElTr = (side != 0)?(Trans.Elem2):(Trans.Elem1);
      const IntegrationPoint &eip = (side != 0)?(eip2):(eip1);

      el.CalcPhysShape(*ElTr, el_shape);
      real_t wn = ip.weight/ElTr->Weight();
      if (!MQ)
      {
         if (Q)
         {
            wn *= Q->Eval(*ElTr, eip);
         }
         ni.Set(wn, nor);
      }
      else
      {
         nh.Set(wn, nor);
         MQ->Eval(mq, *ElTr, eip);
         mq.MultTranspose(nh, ni);
      }
      const real_t wq = ni * nor;
      // Note: in the jump term, we use 1/h1 = |nor|/det(J1) which is
      // independent of Loc1 and always gives the size of element 1 in
      // direction perpendicular to the face. Indeed, for linear transformation
      //     |nor|=measure(face)/measure(ref. face),
      //   det(J1)=measure(element)/measure(ref. element),
      // and the ratios measure(ref. element)/measure(ref. face) are
      // compatible for all element/face pairs.
      // For example: meas(ref. tetrahedron)/meas(ref. triangle) = 1/3, and
      // for any tetrahedron vol(tet)=(1/3)*height*area(base).
      // For interior faces: q_e/h_e=(q1/h1+q2/h2)/2.

      const real_t un_raw = un;
      real_t a, b;
      if (un != 0.)
      {
         un /= fabs(un);
         a = 0.5 * alpha * un;
         b = beta * fabs(un);
      }
      else
      {
         a = 0.0;
         b = beta;
      }

      const real_t v_q = el_shape * elfun;
      const real_t tr_q = tr_shape * trfun;
      const real_t d_q = v_q - tr_q;

      // The weighted stabilization, taken exactly as the four assembly paths
      // take it. With no hook StabValue() returns wq*(b+a), so the energy is
      // the same number as before to the last bit; with one installed this is
      // the only place the hook's value can enter, and the estimator reported
      // the built-in expression instead until it did.
      const real_t face_w = ip.weight * nor.Norml2();
      const real_t s_w = StabValue(wq, b+a, un_raw, face_w, v_q, tr_q, *ElTr);

      const real_t w = d_q*d_q * fabs(s_w);
      if (w == 0.) { continue; }

      energy += w;

      if (d_energy)
      {
         // The split is geometry: the weights below sum to ni.nor over the
         // directions, so dividing by it distributes exactly the energy just
         // added, whatever the stabilization was. A face where the diffusion
         // vanishes has no directions to split along and gets none of it.
         const real_t wg = (wq != 0.) ? (w / wq) : 0.;

         ElTr->InverseJacobian().Mult(ni, ni_Ji);
         ElTr->Jacobian().MultTranspose(nor, nor_Jt);
         if (!MQ)
         {
            for (int d = 0; d < dim; d++)
            {
               (*d_energy)(d) += wg * ni_Ji(d) * nor_Jt(d);
            }
         }
         else
         {
            // symmetrize the product as:
            // 1/2 * (n J J^-1 MQ J^-T J^T n + n J^-T J^T MQ J^-1 J n) =
            // 1/2 * (J^T n . J^-1 MQ n + J^-1 n . J^T MQ n)
            ElTr->Jacobian().MultTranspose(ni, ni_Jt);
            ElTr->InverseJacobian().Mult(nor, nor_Ji);

            for (int d = 0; d < dim; d++)
            {
               (*d_energy)(d) += 0.5 * wg * (ni_Jt(d) * nor_Ji(d) + ni_Ji(d) * nor_Jt(d));
            }
         }
      }
   }

   return energy;
}

namespace
{

/** @brief Whether one integration rule, asked of the FIRST element (or face),
    is every element's (or face's) rule -- so that a batched predicate need
    build no transformation beyond that one.

    An integrator's rule is a function of its element's order and geometry and
    of the transformation's ElementTransformation::OrderW(), which is a
    function of the transformation's own finite element: the mesh's linear one
    per geometry without nodes, the nodal space's with them. One element
    geometry, one order of @a fes and nodes of one order make all three the
    same everywhere. This replaces loops that built a transformation per
    element or per face to ask each the same question -- the predicates' share
    of the host time meq measured under a Device, paid twice per assembly
    because every batched routine re-asks its predicate. */
bool HDGOneRule(const FiniteElementSpace &fes)
{
   const Mesh &mesh = *fes.GetMesh();
   if (mesh.GetNE() == 0) { return false; }
   if (mesh.GetNumGeometries(mesh.Dimension()) != 1) { return false; }
   if (fes.IsVariableOrder()) { return false; }
   const GridFunction *nodes = mesh.GetNodes();
   if (nodes && nodes->FESpace()->IsVariableOrder()) { return false; }
   return true;
}

/** @brief Whether every transformation of geometry @a g on @a mesh is
    AFFINE, so that its Jacobian -- and with it a face's normal and an
    element's weight -- is one value per entity rather than one per point.

    A mesh without nodes maps each entity by the linear element of its
    geometry, and on a simplex (a segment, a triangle, a tetrahedron) that
    element's derivatives are constants: the Jacobian is the same NUMBER at
    every point, bit for bit, so computing it once per entity changes nothing
    but the cost. Not a quadrilateral or a hexahedron, which are bilinear. */
bool HDGAffine(const Mesh &mesh, Geometry::Type g)
{
   if (mesh.GetNodes()) { return false; }
   return g == Geometry::SEGMENT || g == Geometry::TRIANGLE
          || g == Geometry::TETRAHEDRON;
}

} // namespace

real_t HDGRuleStabilization::Eval(real_t s_diff, real_t un, real_t u,
                                  real_t uhat, ElementTransformation &Tr) const
{
   MFEM_CONTRACT_VAR(s_diff);
   MFEM_CONTRACT_VAR(un);
   MFEM_CONTRACT_VAR(u);
   MFEM_CONTRACT_VAR(uhat);
   real_t x[3] = { 0.0, 0.0, 0.0 };
   if (rule.coord >= 0)
   {
      MFEM_ASSERT(rule.coord < Tr.GetSpaceDim(), "coordinate out of range");
      Vector X(x, Tr.GetSpaceDim());
      Tr.Transform(Tr.GetIntPoint(), X);
   }
   return rule.Eval(x);
}

namespace
{

/// The weight of a Jacobian @a m, column-major sd x d, in DenseMatrix::Weight()'s
/// expressions case by case.
MFEM_HOST_DEVICE inline real_t HDGJacobianWeight(const real_t *m, int sd, int d)
{
   if (sd == d && d == 1) { return m[0]; }
   if (sd == d && d == 2) { return m[0] * m[3] - m[1] * m[2]; }
   if (sd == d && d == 3)
   {
      return m[0] * (m[4] * m[8] - m[5] * m[7]) +
             m[3] * (m[2] * m[7] - m[1] * m[8]) +
             m[6] * (m[1] * m[5] - m[2] * m[4]);
   }
   if (d == 1 && sd == 2) { return sqrt(m[0] * m[0] + m[1] * m[1]); }
   if (d == 1) { return sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]); }
   const real_t E = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
   const real_t G = m[3] * m[3] + m[4] * m[4] + m[5] * m[5];
   const real_t F = m[0] * m[3] + m[1] * m[4] + m[2] * m[5];
   return sqrt(E * G - F * F);
}

/** @brief Every element's point matrix, (NV, SDIM, NE) -- the layout an
    ElementRestriction gives -- and the transformation element it goes with.

    The values are what Mesh::GetElementTransformation() puts in PointMat: the
    vertices and the geometry's linear element on a mesh without nodes, the
    nodes and their space's element on a mesh with them. Gathered on the host,
    a read and a copy per entry, so that the caller's nodes are not read on
    the device by a routine that only wanted their values. One element
    geometry and nodes (if any) of one order, which the callers establish. */
const FiniteElement &HDGElementPointMatrices(const Mesh &mesh, Vector &X)
{
   const int NE = mesh.GetNE(), sdim = mesh.SpaceDimension();
   const GridFunction *nodes = mesh.GetNodes();
   const FiniteElement &tfe = nodes ? *nodes->FESpace()->GetFE(0)
                              : *Mesh::GetTransformationFEforElementType(
                                 mesh.GetElementType(0));
   const int NV = tfe.GetDof();
   X.UseDevice(true);
   X.SetSize(NV * sdim * NE);
   real_t *px = X.HostWrite();
   if (!nodes)
   {
      for (int e = 0; e < NE; e++)
      {
         const int *v = mesh.GetElement(e)->GetVertices();
         for (int k = 0; k < NV; k++)
         {
            const real_t *x = mesh.GetVertex(v[k]);
            for (int i = 0; i < sdim; i++) { px[k + NV * (i + sdim * e)] = x[i]; }
         }
      }
   }
   else
   {
      const real_t *pn = nodes->HostRead();
      Array<int> vdofs;
      for (int e = 0; e < NE; e++)
      {
         nodes->FESpace()->GetElementVDofs(e, vdofs);
         MFEM_ASSERT(vdofs.Size() == NV * sdim, "nodes of one order");
         for (int i = 0; i < sdim; i++)
            for (int k = 0; k < NV; k++)
            {
               px[k + NV * (i + sdim * e)] = pn[vdofs[NV * i + k]];
            }
      }
   }
   return tfe;
}

/// HDGElementGeometry's kernel, a free function because nvcc refuses an
/// extended lambda inside a constructor.
void HDGVertexGeometryKernel(int NQ, int NV, int sdim, int dim, int NE,
                             const Vector &dsh, const Vector &X, Vector &J,
                             Vector &detJ, bool want_J, bool want_det)
{
   const auto d_ds = Reshape(dsh.Read(), NQ, NV, dim);
   const auto d_X = Reshape(X.Read(), NV, sdim, NE);
   real_t *d_J = want_J ? J.Write() : nullptr;
   real_t *d_det = want_det ? detJ.Write() : nullptr;
   const int nq = NQ, nv = NV, sd = sdim, d = dim;
   mfem::forall(NQ * NE, [=] MFEM_HOST_DEVICE (int qe)
   {
      const int q = qe % nq, e = qe / nq;
      // Column-major sd x d, as DenseMatrix holds dFdx. Each entry summed
      // over the vertices from zero in order, as kernels::AddMult() does.
      real_t Jq[9];
      for (int j = 0; j < d; j++)
         for (int i = 0; i < sd; i++)
         {
            real_t s = 0.0;
            for (int k = 0; k < nv; k++) { s += d_ds(q, k, j) * d_X(k, i, e); }
            Jq[i + sd * j] = s;
         }
      if (d_J)
      {
         for (int j = 0; j < d; j++)
            for (int i = 0; i < sd; i++)
            {
               d_J[q + nq * (i + sd * (j + d * e))] = Jq[i + sd * j];
            }
      }
      if (d_det) { d_det[qe] = HDGJacobianWeight(Jq, sd, d); }
   });
}

} // namespace

HDGElementGeometry::HDGElementGeometry(Mesh &mesh, const IntegrationRule &ir,
                                       int flags)
{
   if (mesh.GetNodes())
   {
      gf = mesh.GetGeometricFactors(ir, flags);
      return;
   }

   const int NE = mesh.GetNE(), NQ = ir.GetNPoints();
   const int sdim = mesh.SpaceDimension(), dim = mesh.Dimension();
   const bool want_J = (flags & GeometricFactors::JACOBIANS);
   const bool want_det = (flags & GeometricFactors::DETERMINANTS);
   J_.UseDevice(true);
   detJ_.UseDevice(true);
   if (want_J) { J_.SetSize(NQ * sdim * dim * NE); }
   if (want_det) { detJ_.SetSize(NQ * NE); }
   if (NE == 0 || !(want_J || want_det)) { return; }
   MFEM_VERIFY(mesh.GetNumGeometries(dim) == 1,
               "one element geometry, as the batched kernels require");
   MFEM_VERIFY(sdim == dim || (sdim == 2 && dim == 1) ||
               (sdim == 3 && dim <= 2), "unsupported dimensions");

   // The reference derivatives of the transformation element, one table, and
   // every element's vertices, which is all Mesh::GetPointMatrix() reads.
   Vector X;
   const FiniteElement &tfe = HDGElementPointMatrices(mesh, X);
   const int NV = tfe.GetDof();
   Vector dsh(NQ * NV * dim);
   dsh.UseDevice(true);
   {
      DenseMatrix ds(NV, dim);
      real_t *pd = dsh.HostWrite();
      for (int q = 0; q < NQ; q++)
      {
         tfe.CalcDShape(ir.IntPoint(q), ds);
         for (int j = 0; j < dim; j++)
            for (int k = 0; k < NV; k++) { pd[q + NQ * (k + NV * j)] = ds(k, j); }
      }
   }

   HDGVertexGeometryKernel(NQ, NV, sdim, dim, NE, dsh, X, J_, detJ_,
                           want_J, want_det);
}

bool HDGElementPointsOnDevice(const Mesh &mesh)
{
   // A NURBS element's shapes depend on the element through its knots, so one
   // table cannot serve the mesh.
   if (mesh.GetNE() == 0 || mesh.NURBSext) { return false; }
   const int dim = mesh.Dimension(), sdim = mesh.SpaceDimension();
   if (mesh.GetNumGeometries(dim) != 1) { return false; }
   if (!(sdim == dim || (sdim == 2 && dim == 1) || (sdim == 3 && dim <= 2)))
   {
      return false;
   }
   const GridFunction *nodes = mesh.GetNodes();
   return !nodes || !nodes->FESpace()->IsVariableOrder();
}

void HDGElementPointsAndWeights(const Mesh &mesh, const IntegrationRule &ir,
                                Vector &X, Vector &W)
{
   MFEM_VERIFY(HDGElementPointsOnDevice(mesh),
               "element points and weights on the host for this mesh");
   const int NE = mesh.GetNE(), NQ = ir.GetNPoints();
   const int sdim = mesh.SpaceDimension(), dim = mesh.Dimension();
   Vector PM;
   const FiniteElement &tfe = HDGElementPointMatrices(mesh, PM);
   const int NV = tfe.GetDof();

   Vector sh(NQ * NV), ds(NQ * NV * dim), qw(NQ);
   sh.UseDevice(true);
   ds.UseDevice(true);
   qw.UseDevice(true);
   {
      Vector s(NV);
      DenseMatrix dsk(NV, dim);
      real_t *ps = sh.HostWrite(), *pd = ds.HostWrite(), *pw = qw.HostWrite();
      for (int q = 0; q < NQ; q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         tfe.CalcShape(ip, s);
         tfe.CalcDShape(ip, dsk);
         for (int k = 0; k < NV; k++) { ps[q + NQ * k] = s(k); }
         for (int j = 0; j < dim; j++)
            for (int k = 0; k < NV; k++) { pd[q + NQ * (k + NV * j)] = dsk(k, j); }
         pw[q] = ip.weight;
      }
   }

   X.UseDevice(true);
   W.UseDevice(true);
   X.SetSize(sdim * NQ * NE);
   W.SetSize(NQ * NE);
   const auto d_sh = Reshape(sh.Read(), NQ, NV);
   const auto d_ds = Reshape(ds.Read(), NQ, NV, dim);
   const auto d_P = Reshape(PM.Read(), NV, sdim, NE);
   const real_t *d_qw = qw.Read();
   real_t *d_x = X.Write(), *d_w = W.Write();
   const int nq = NQ, nv = NV, sd = sdim, d = dim;
   mfem::forall(NQ * NE, [=] MFEM_HOST_DEVICE (int qe)
   {
      const int q = qe % nq, e = qe / nq;
      // Transform(): PointMat * shape, each coordinate summed over the
      // vertices in order. Weight(): J = PointMat * DShape the same way, and
      // its weight as DenseMatrix::Weight() takes it.
      for (int i = 0; i < sd; i++)
      {
         real_t s = 0.0;
         for (int k = 0; k < nv; k++) { s += d_P(k, i, e) * d_sh(q, k); }
         d_x[i + sd * qe] = s;
      }
      real_t Jq[9];
      for (int j = 0; j < d; j++)
         for (int i = 0; i < sd; i++)
         {
            real_t s = 0.0;
            for (int k = 0; k < nv; k++) { s += d_ds(q, k, j) * d_P(k, i, e); }
            Jq[i + sd * j] = s;
         }
      d_w[qe] = d_qw[q] * HDGJacobianWeight(Jq, sd, d);
   });
}

namespace
{

/** @brief Whether @a qr and @a ir are the same rule for a
    QuadratureFunctionCoefficient's purposes: the same points with the same
    weights, in the same order, and every point of @a ir carrying its own
    position as IntegrationPoint::index.

    The index condition is the host route's. QuadratureFunctionCoefficient::
    Eval() looks a value up by `ip.index` of the point it is HANDED, which is
    the integrator's rule, while the device reads point q's value at q. The
    two read the same value exactly when the integrator's point q says q.

    **Only the @a dim coordinates the element uses are compared**, and one
    rule object is the same rule whatever its points hold. A 2-D rule built by
    IntegrationRule's tensor-product constructor -- every quadrilateral rule
    IntRules hands out -- never writes IntegrationPoint::z, so z is whatever
    the heap held. Compared, it made the answer depend on which allocation
    came before: a NaN there refused the integrator's own rule against
    itself, and the unit suite failed or passed by the order of its cases
    (an inert boundary flux mass case, run first, left the NaN). */
bool HDGSameQuadratureRule(const IntegrationRule &qr, const IntegrationRule &ir,
                           int dim)
{
   const int n = ir.GetNPoints();
   if (qr.GetNPoints() != n) { return false; }
   const bool same = (&qr == &ir);
   for (int q = 0; q < n; q++)
   {
      const IntegrationPoint &a = qr.IntPoint(q), &b = ir.IntPoint(q);
      if (!same)
      {
         if (a.x != b.x || a.weight != b.weight) { return false; }
         if (dim > 1 && a.y != b.y) { return false; }
         if (dim > 2 && a.z != b.z) { return false; }
      }
      if (b.index != q) { return false; }
   }
   return true;
}

/** @brief HDGCoefficientOnDevice(), and with @a el_ir also a
    QuadratureFunctionCoefficient on that rule -- see HDGElementMassOnDevice(),
    the one caller that passes a rule. A QuadratureFunction holds values at
    ELEMENT points, so a face routine, which passes none, never sees one. */
bool HDGCoefficientOnDeviceAt(Coefficient *Q, const Mesh &mesh,
                              const IntegrationRule *el_ir)
{
   if (!Q) { return false; }
   if (dynamic_cast<ConstantCoefficient*>(Q)) { return true; }
   if (auto *pq = dynamic_cast<ProductCoefficient*>(Q))
   {
      // ProductCoefficient::Eval() is `(a ? a->Eval() : aConst) * b->Eval()`;
      // HDGEvalCoefficient() forms the same product of the same two values.
      Coefficient *a = pq->GetACoef(), *b = pq->GetBCoef();
      return b && (!a || HDGCoefficientOnDeviceAt(a, mesh, el_ir))
             && HDGCoefficientOnDeviceAt(b, mesh, el_ir);
   }
   if (auto *qq = dynamic_cast<QuadratureFunctionCoefficient*>(Q))
   {
      if (!el_ir) { return false; }
      const QuadratureFunction &qf = qq->GetQuadFunction();
      auto *qs = dynamic_cast<const QuadratureSpace*>(qf.GetSpace());
      if (!qs || qs->GetMesh() != &mesh || qf.GetVDim() != 1) { return false; }
      const int NE = mesh.GetNE();
      if (NE == 0 || mesh.GetNumGeometries(mesh.Dimension()) != 1)
      { return false; }
      // One geometry, so QuadratureSpace lays the values out element-major
      // with a uniform stride (QuadratureSpace::ConstructOffsets()); the
      // device gathers point q of element e at q + nq e.
      const int nq = el_ir->GetNPoints();
      if (qs->GetSize() != nq * NE || qf.Size() != nq * NE) { return false; }
      return HDGSameQuadratureRule(qs->GetIntRule(0), *el_ir,
                                   mesh.Dimension());
   }
   auto *gq = dynamic_cast<GridFunctionCoefficient*>(Q);
   if (!gq || !gq->GetGridFunction()) { return false; }
   const FiniteElementSpace &gfes = *gq->GetGridFunction()->FESpace();
   // The coefficient's own mesh, element for element: GridFunctionCoefficient
   // takes a different route on a mesh of another size.
   if (gfes.GetMesh() != &mesh || mesh.GetNE() == 0) { return false; }
   if (mesh.GetNumGeometries(mesh.Dimension()) != 1) { return false; }
   if (gfes.IsVariableOrder()) { return false; }
   const int comp = gq->GetComponent();
   if (comp < 1 || comp > gfes.GetVDim()) { return false; }
   const FiniteElement &fe = *gfes.GetFE(0);
   return fe.GetMapType() == FiniteElement::VALUE
          && fe.GetRangeType() == FiniteElement::SCALAR;
}

} // namespace

bool HDGCoefficientOnDevice(Coefficient *Q, const Mesh &mesh)
{
   return HDGCoefficientOnDeviceAt(Q, mesh, nullptr);
}

namespace
{

/** @brief NS sets of NQ reference points, on the device, as (dim, NQ, NS):
    a rule's points (NS = 1), or the points of each (local face, orientation)
    slot (HDGFaceSlotPoints()). The tables the batched kernels read are built
    from @a pts by HDGDeviceShapes(); host IntegrationRules are made from it
    only for a host fallback that asks (Rules()), so the device route never
    builds one. */
struct HDGPointSets
{
   int dim = 0, NQ = 0, NS = 0;
   Vector pts;
   mutable std::vector<IntegrationRule> rules;

   HDGPointSets() = default;
   /// One set, @a ir's points.
   HDGPointSets(const IntegrationRule &ir, int d)
      : dim(d), NQ(ir.GetNPoints()), NS(1)
   {
      HDGRulePoints(ir, d, pts);
   }
   /// From host rules (a fallback that has them already).
   void SetFromRules(const std::vector<IntegrationRule> &r, int d)
   {
      dim = d;
      NS = (int)r.size();
      NQ = NS ? r[0].GetNPoints() : 0;
      pts.UseDevice(true);
      pts.SetSize(dim * NQ * NS);
      real_t *pp = pts.HostWrite();
      for (int s = 0; s < NS; s++)
         for (int q = 0; q < NQ; q++)
         {
            const IntegrationPoint &ip = r[s].IntPoint(q);
            real_t *x = pp + dim * (q + NQ * s);
            x[0] = ip.x;
            if (dim > 1) { x[1] = ip.y; }
            if (dim > 2) { x[2] = ip.z; }
         }
      rules = r;
   }
   /// The sets as host rules, made from @a pts on first request.
   const std::vector<IntegrationRule> &Rules() const
   {
      if ((int)rules.size() == NS) { return rules; }
      rules.assign(NS, IntegrationRule(NQ));
      const real_t *pp = pts.HostRead();
      for (int s = 0; s < NS; s++)
         for (int q = 0; q < NQ; q++)
         {
            IntegrationPoint &ip = rules[s].IntPoint(q);
            const real_t *x = pp + dim * (q + NQ * s);
            ip.x = x[0];
            ip.y = (dim > 1) ? x[1] : 0.0;
            ip.z = (dim > 2) ? x[2] : 0.0;
            ip.weight = 0.0;
         }
      return rules;
   }
};

/** @brief @a fe's shapes (and optionally derivatives) at the sets @a P, as
    HDGDeviceShapes() builds them -- or, for an element it does not build, on
    the host from P.Rules(), in the same layouts. */
void HDGShapesAt(const FiniteElement &fe, const HDGPointSets &P,
                 Vector *shape, Vector *dshape)
{
   if (HDGDeviceShapesCanBuild(fe))
   {
      HDGDeviceShapes(fe, P.NQ, P.NS, P.pts, shape, dshape);
      return;
   }
   const int NQ = P.NQ, NS = P.NS, ND = fe.GetDof(), dim = fe.GetDim();
   const std::vector<IntegrationRule> &R = P.Rules();
   Vector sh(ND);
   DenseMatrix ds(ND, dim);
   real_t *ps = nullptr, *pd = nullptr;
   if (shape)
   {
      shape->UseDevice(true);
      shape->SetSize(NQ * ND * NS);
      ps = shape->HostWrite();
   }
   if (dshape)
   {
      dshape->UseDevice(true);
      dshape->SetSize(NQ * ND * dim * NS);
      pd = dshape->HostWrite();
   }
   for (int s = 0; s < NS; s++)
      for (int q = 0; q < NQ; q++)
      {
         const IntegrationPoint &ip = R[s].IntPoint(q);
         if (ps)
         {
            fe.CalcShape(ip, sh);
            for (int i = 0; i < ND; i++) { ps[q + NQ * (i + ND * s)] = sh(i); }
         }
         if (pd)
         {
            fe.CalcDShape(ip, ds);
            for (int c = 0; c < dim; c++)
               for (int i = 0; i < ND; i++)
               { pd[q + NQ * (i + ND * (c + dim * s))] = ds(i, c); }
         }
      }
}

/** @brief @a Q at points of elements, on the device: @a out(q, k) is @a Q at
    point q of set @a item_slot[k] of @a pts on element @a item_el[k].

    @a Q must pass HDGCoefficientOnDevice(), or HDGCoefficientOnDeviceAt()
    with the one rule in @a pts. A GridFunctionCoefficient is gathered by its
    space's ElementRestriction and summed against one shape table per rule in
    @a pts, which is GridFunction::GetValue()'s arithmetic at a VALUE-mapped
    element. A QuadratureFunctionCoefficient is read: point q of element e is
    the function's value q + NQ e. A ProductCoefficient is its two factors,
    each evaluated so, multiplied in ProductCoefficient::Eval()'s order. */
void HDGEvalCoefficient(Coefficient &Q, int NQ, const HDGPointSets &pts,
                        const Array<int> &item_el, const Array<int> &item_slot,
                        Vector &out)
{
   const int NI = item_el.Size();
   out.UseDevice(true);
   out.SetSize(NQ * NI);
   if (auto *cq = dynamic_cast<ConstantCoefficient*>(&Q))
   {
      out = cq->constant;
      return;
   }
   if (auto *pq = dynamic_cast<ProductCoefficient*>(&Q))
   {
      Vector bv;
      HDGEvalCoefficient(*pq->GetBCoef(), NQ, pts, item_el, item_slot, bv);
      const real_t *d_b = bv.Read();
      real_t *d_o = out.Write();
      if (Coefficient *a = pq->GetACoef())
      {
         Vector av;
         HDGEvalCoefficient(*a, NQ, pts, item_el, item_slot, av);
         const real_t *d_a = av.Read();
         mfem::forall(NQ * NI, [=] MFEM_HOST_DEVICE (int i)
         { d_o[i] = d_a[i] * d_b[i]; });
      }
      else
      {
         const real_t c = pq->GetAConst();
         mfem::forall(NQ * NI, [=] MFEM_HOST_DEVICE (int i)
         { d_o[i] = c * d_b[i]; });
      }
      return;
   }
   if (auto *qq = dynamic_cast<QuadratureFunctionCoefficient*>(&Q))
   {
      MFEM_ASSERT(pts.NS == 1 && pts.NQ == NQ,
                  "a quadrature function is read at its own rule");
      const real_t *d_q = qq->GetQuadFunction().Read();
      const int *d_el = item_el.Read();
      real_t *d_o = out.Write();
      const int nq = NQ;
      mfem::forall(NQ * NI, [=] MFEM_HOST_DEVICE (int qk)
      {
         const int q = qk % nq, k = qk / nq;
         d_o[qk] = d_q[q + nq * d_el[k]];
      });
      return;
   }
   auto &gq = static_cast<GridFunctionCoefficient&>(Q);
   const GridFunction &gf = *gq.GetGridFunction();
   const FiniteElementSpace &gfes = *gf.FESpace();
   const FiniteElement &fe = *gfes.GetFE(0);
   const int ND = fe.GetDof(), VD = gfes.GetVDim(), NE = gfes.GetNE();
   const int NS = pts.NS, comp = gq.GetComponent() - 1;
   MFEM_ASSERT(pts.NQ == NQ, "the point sets hold " << pts.NQ << " points");

   // One shape table per set, built on the device (see HDGShapesAt()).
   Vector tab;
   HDGShapesAt(fe, pts, &tab, nullptr);
   const Operator *R = gfes.GetElementRestriction(ElementDofOrdering::NATIVE);
   Vector ev(R->Height());
   ev.UseDevice(true);
   R->Mult(gf, ev);

   const auto d_t = Reshape(tab.Read(), NQ, ND, NS);
   const auto d_v = Reshape(ev.Read(), ND, VD, NE);
   const int *d_el = item_el.Read(), *d_sl = item_slot.Read();
   real_t *d_o = out.Write();
   const int nq = NQ, nd = ND, c = comp;
   mfem::forall(NQ * NI, [=] MFEM_HOST_DEVICE (int qk)
   {
      const int q = qk % nq, k = qk / nq;
      const int e = d_el[k], s = d_sl[k];
      real_t sum = 0.0;
      for (int i = 0; i < nd; i++) { sum += d_t(q, i, s) * d_v(i, c, e); }
      d_o[qk] = sum;
   });
}

/** @brief Whether the face kernels can take a face's geometry on the device
    on @a mesh: dimension 2 or 3 equal to the space dimension, one element
    geometry with one face geometry (not a prism or a pyramid), and no nodes
    or CONTINUOUS nodes of one order -- the cases in which
    Mesh::GetFaceTransformation() reads a face's own vertices or node dofs.
    Discontinuous nodes, a periodic mesh's, go through an element there, and
    stay on the host here. A NURBS mesh is refused, as its shapes vary by
    element; the per-face route does not run there either (ConstructC()
    faults in NURBS1DFiniteElement::CalcDShape(), probed 2026-10-28). */
bool HDGFaceGeometryOnDevice(const Mesh &mesh)
{
   if (mesh.GetNE() == 0 || mesh.NURBSext) { return false; }
   const int dim = mesh.Dimension();
   if ((dim != 2 && dim != 3) || mesh.SpaceDimension() != dim) { return false; }
   if (mesh.GetNumGeometries(dim) != 1) { return false; }
   const Geometry::Type g = mesh.GetElementBaseGeometry(0);
   if (g == Geometry::PRISM || g == Geometry::PYRAMID) { return false; }
   const GridFunction *nodes = mesh.GetNodes();
   if (!nodes) { return true; }
   const FiniteElementSpace &nfes = *nodes->FESpace();
   return !nfes.IsVariableOrder() && nfes.FEColl()->GetContType()
          == FiniteElementCollection::CONTINUOUS;
}

/** @brief The point matrices of @a faces, (NVF, SDIM, NF), and the
    transformation element they go with -- what
    Mesh::GetFaceTransformation() puts in PointMat on a mesh that
    HDGFaceGeometryOnDevice() admits: the face's vertices without nodes, its
    node dofs with them. Gathered on the host, as HDGElementPointMatrices()
    gathers elements. */
const FiniteElement &HDGFacePointMatrices(const Mesh &mesh,
                                          const Array<int> &faces, Vector &X)
{
   const int NF = faces.Size(), sdim = mesh.SpaceDimension();
   const GridFunction *nodes = mesh.GetNodes();
   const FiniteElement &tfe = nodes
                              ? *nodes->FESpace()->GetFaceElement(faces[0])
                              : *Mesh::GetTransformationFEforElementType(
                                 mesh.GetFaceElementType(faces[0]));
   const int NV = tfe.GetDof();
   X.UseDevice(true);
   X.SetSize(NV * sdim * NF);
   real_t *px = X.HostWrite();
   if (!nodes)
   {
      Array<int> v;
      for (int k = 0; k < NF; k++)
      {
         mesh.GetFaceVertices(faces[k], v);
         MFEM_ASSERT(v.Size() == NV, "one face geometry");
         for (int j = 0; j < NV; j++)
         {
            const real_t *x = mesh.GetVertex(v[j]);
            for (int i = 0; i < sdim; i++) { px[j + NV * (i + sdim * k)] = x[i]; }
         }
      }
   }
   else
   {
      const real_t *pn = nodes->HostRead();
      Array<int> vdofs;
      for (int k = 0; k < NF; k++)
      {
         nodes->FESpace()->GetFaceVDofs(faces[k], vdofs);
         MFEM_ASSERT(vdofs.Size() == NV * sdim, "nodes of one order");
         for (int i = 0; i < sdim; i++)
            for (int j = 0; j < NV; j++)
            {
               px[j + NV * (i + sdim * k)] = pn[vdofs[NV * i + j]];
            }
      }
   }
   return tfe;
}

/** @brief The geometry of a set of one-sided face items, packed for a
    kernel: everything a face routine used to ask a face transformation and
    an element transformation for, at every quadrature point of every item,
    with neither built.

    An item is (face, element, slot): a face of @a faces, the element whose
    side of it is integrated, and that side's (local face, orientation) slot.
    The NORMAL is taken from the face's own map, in the order
    IsoparametricTransformation::EvalJacobian() takes it, so it is
    CalcOrtho() of the face transformation's Jacobian exactly. The element's
    JACOBIAN and PHYSICAL POINT are taken from the element's map at the slot's
    reference points, as the element transformation the per-face routines
    set to those points gives them. On the host the arithmetic is theirs in
    their order, so the weights come out as the per-face loops' bits; a GPU
    contracts to FMAs and gives round-off instead.

    Tables are O(slots) and O(points); the point matrices are the only
    O(elements) and O(faces) parts. */
struct HDGSideMaps
{
   int NQ = 0, dim = 0;
   int NV = 0, NS = 0, NE = 0;   // the element maps
   int NVF = 0, NF = 0;          // the face maps
   Vector X;    ///< (NV, dim, NE) element point matrices
   Vector tsh;  ///< (NQ, NV, NS) element transformation shapes at the slots
   Vector tds;  ///< (NQ, NV, dim, NS) and their reference derivatives
   Vector XF;   ///< (NVF, dim, NF) face point matrices
   Vector fds;  ///< (NQ, NVF, dim-1) face transformation derivatives

   /// @a elements false packs the face maps alone, for the normals.
   HDGSideMaps(const Mesh &mesh, const IntegrationRule &ir,
               const HDGPointSets &slot_eip,
               const Array<int> &faces, bool elements = true)
   {
      MFEM_VERIFY(HDGFaceGeometryOnDevice(mesh), "face geometry on the host");
      NQ = ir.GetNPoints();
      NS = slot_eip.NS;
      dim = mesh.Dimension();
      NE = mesh.GetNE();
      NF = faces.Size();
      X.UseDevice(true);
      tsh.UseDevice(true);
      tds.UseDevice(true);
      fds.UseDevice(true);
      if (elements) { PackElements(mesh, slot_eip); }
      if (NF == 0) { return; }
      const FiniteElement &ffe = HDGFacePointMatrices(mesh, faces, XF);
      NVF = ffe.GetDof();
      // (NQ, NVF, dim - 1), the face map's derivatives at the face rule.
      HDGShapesAt(ffe, HDGPointSets(ir, dim - 1), nullptr, &fds);
   }

private:
   void PackElements(const Mesh &mesh, const HDGPointSets &slot_eip)
   {
      const FiniteElement &tfe = HDGElementPointMatrices(mesh, X);
      NV = tfe.GetDof();
      // (NQ, NV, NS) and (NQ, NV, dim, NS): the element map's shapes and
      // derivatives at each slot's points.
      HDGShapesAt(tfe, slot_eip, &tsh, &tds);
   }
};

/** @brief CalcOrtho() of face @a f's Jacobian at point @a q, the Jacobian
    summed over the face's points in order as EvalJacobian() sums it. */
MFEM_HOST_DEVICE inline void HDGFaceNormal(
   int q, int f, int nvf, int d, const DeviceTensor<3, const real_t> &fds,
   const DeviceTensor<3, const real_t> &XF, real_t *n)
{
   real_t Jf[6];
   for (int c = 0; c < d - 1; c++)
      for (int i = 0; i < d; i++)
      {
         real_t sum = 0.0;
         for (int v = 0; v < nvf; v++) { sum += XF(v, i, f) * fds(q, v, c); }
         Jf[i + d * c] = sum;
      }
   if (d == 2)
   {
      n[0] = Jf[1];
      n[1] = -Jf[0];
   }
   else
   {
      n[0] = Jf[1] * Jf[5] - Jf[2] * Jf[4];
      n[1] = Jf[2] * Jf[3] - Jf[0] * Jf[5];
      n[2] = Jf[0] * Jf[4] - Jf[1] * Jf[3];
   }
}

/** @brief The face normal of every item at every point, on the device, as
    `CalcOrtho(face transformation Jacobian)` gives it, negated where
    @a item_neg is nonzero. @a nor is (dim, NQ, NI). See HDGSideMaps. */
void HDGFaceNormalsDevice(const HDGSideMaps &m, const Array<int> &item_face,
                          const Array<int> &item_neg, Vector &nor)
{
   const int NI = item_face.Size(), NQ = m.NQ, dim = m.dim;
   nor.UseDevice(true);
   nor.SetSize(dim * NQ * NI);
   if (NI == 0) { return; }
   const auto d_fds = Reshape(m.fds.Read(), NQ, m.NVF, dim - 1);
   const auto d_XF = Reshape(m.XF.Read(), m.NVF, dim, m.NF);
   const int *d_f = item_face.Read(), *d_ng = item_neg.Read();
   real_t *d_n = nor.Write();
   const int nq = NQ, nvf = m.NVF, d = dim;
   mfem::forall(NQ * NI, [=] MFEM_HOST_DEVICE (int qk)
   {
      const int q = qk % nq, k = qk / nq;
      real_t n[3];
      HDGFaceNormal(q, d_f[k], nvf, d, d_fds, d_XF, n);
      // -x where the per-face routine calls Vector::Neg(): the same number.
      for (int i = 0; i < d; i++) { d_n[i + d * qk] = d_ng[k] ? -n[i] : n[i]; }
   });
}

/** @brief HDGDiffusionIntegrator's one-sided face weight -- what its
    StabValue() returns, at `b + a = beta` -- at every point of every item,
    on the device. See HDGSideMaps for what an item is.

    Without a velocity the normal's sign is never read -- only `n.n` and `|n|`
    enter the weight -- so one routine serves either side of a face.

    @a dif must pass HDGFaceWeightsOnDevice(). @a w is (NQ, NI). */
void HDGFaceWeightsDevice(const HDGDiffusionIntegrator &dif,
                          const HDGSideMaps &m, const IntegrationRule &ir,
                          const HDGPointSets &slot_eip,
                          const Array<int> &item_face,
                          const Array<int> &item_el,
                          const Array<int> &item_slot, Vector &w)
{
   const int NQ = m.NQ, NI = item_el.Size();
   w.UseDevice(true);
   w.SetSize(NQ * NI);
   if (NI == 0) { return; }

   HDGStabilizationRule rule;
   const HDGStabilization *st = dif.GetStabilization();
   const bool has_rule = st && st->GetRule(rule);
   MFEM_VERIFY(!st || has_rule, "a stabilization without a rule");

   Vector qw(NQ);
   qw.UseDevice(true);
   {
      real_t *pw = qw.HostWrite();
      for (int q = 0; q < NQ; q++) { pw[q] = ir.IntPoint(q).weight; }
   }

   // The coefficient, where the built-in stabilization reads it. A rule does
   // not: it never sees s_diff, which is the only place the coefficient goes.
   Coefficient *Q = has_rule ? nullptr : dif.GetCoefficient();
   Vector qv;
   if (Q) { HDGEvalCoefficient(*Q, NQ, slot_eip, item_el, item_slot, qv); }

   const int dim = m.dim;
   const auto d_sh = Reshape(m.tsh.Read(), NQ, m.NV, m.NS);
   const auto d_ds = Reshape(m.tds.Read(), NQ, m.NV, dim, m.NS);
   const auto d_X = Reshape(m.X.Read(), m.NV, dim, m.NE);
   const auto d_fds = Reshape(m.fds.Read(), NQ, m.NVF, dim - 1);
   const auto d_XF = Reshape(m.XF.Read(), m.NVF, dim, m.NF);
   const real_t *d_qw = qw.Read();
   const real_t *d_q = Q ? qv.Read() : nullptr;
   const int *d_f = item_face.Read();
   const int *d_el = item_el.Read(), *d_sl = item_slot.Read();
   real_t *d_w = w.Write();
   const int nq = NQ, nv = m.NV, nvf = m.NVF, d = dim;
   const real_t beta = dif.GetBeta();
   const bool rl = has_rule, wx = has_rule && rule.coord >= 0;

   mfem::forall(NQ * NI, [=] MFEM_HOST_DEVICE (int qk)
   {
      const int q = qk % nq, k = qk / nq;
      const int e = d_el[k], s = d_sl[k];
      real_t n[3];
      HDGFaceNormal(q, d_f[k], nvf, d, d_fds, d_XF, n);

      const real_t ipw = d_qw[q];
      if (rl)
      {
         // Vector::Norml2()'s scaled sum, in order.
         real_t scale = 0.0, ssq = 0.0;
         for (int i = 0; i < d; i++)
         {
            const real_t a = fabs(n[i]);
            if (a > 0.0)
            {
               if (scale <= a)
               {
                  const real_t r = scale / a;
                  ssq = ssq * (r * r) + 1.0;
                  scale = a;
               }
               else
               {
                  const real_t r = a / scale;
                  ssq += r * r;
               }
            }
         }
         const real_t face_w = ipw * (scale * sqrt(ssq));
         real_t x[3] = { 0.0, 0.0, 0.0 };
         if (wx)
         {
            // The physical point on the element, as
            // IsoparametricTransformation::Transform() takes it: what a
            // stabilization's Eval() reads off the transformation.
            for (int i = 0; i < d; i++)
            {
               real_t sum = 0.0;
               for (int v = 0; v < nv; v++) { sum += d_X(v, i, e) * d_sh(q, v, s); }
               x[i] = sum;
            }
         }
         d_w[qk] = face_w * rule.Eval(x);
      }
      else
      {
         // The element's Jacobian at the face point, and its weight.
         real_t J[9];
         for (int j = 0; j < d; j++)
            for (int i = 0; i < d; i++)
            {
               real_t sum = 0.0;
               for (int v = 0; v < nv; v++) { sum += d_X(v, i, e) * d_ds(q, v, j, s); }
               J[i + d * j] = sum;
            }
         const real_t wn = ipw / HDGJacobianWeight(J, d, d);
         const real_t c = d_q ? (wn * d_q[qk]) : wn;
         real_t wq = 0.0;
         for (int i = 0; i < d; i++) { wq += (c * n[i]) * n[i]; }
         d_w[qk] = wq * beta;
      }
   });
}

} // namespace

bool HDGFaceWeightsOnDevice(const HDGDiffusionIntegrator &dif,
                            const FiniteElementSpace &el_fes)
{
   const Mesh *mesh = el_fes.GetMesh();
   if (!mesh || !HDGFaceGeometryOnDevice(*mesh)) { return false; }
   if (dif.GetVelocity() || dif.GetMatrixCoefficient()) { return false; }
   if (const HDGStabilization *st = dif.GetStabilization())
   {
      HDGStabilizationRule r;
      return st->IsConstant() && st->GetRule(r)
             && r.coord < mesh->SpaceDimension();
   }
   Coefficient *Q = dif.GetCoefficient();
   return !Q || HDGCoefficientOnDevice(Q, *mesh);
}

bool HDGFaceSpacesCanBatch(const FiniteElementSpace &tr_fes,
                           const FiniteElementSpace &el_fes)
{
   const Mesh *mesh = el_fes.GetMesh();
   if (!mesh || mesh->GetNE() == 0) { return false; }
   if (mesh->Nonconforming()) { return false; }
   // ONE vector dimension across the two spaces, and it may be > 1.
   //
   // The face constraint of a system is block diagonal in the equation index
   // -- equation k's trace multiplies equation k's field and nothing else --
   // so a trace space of a different vector dimension from the field space is
   // a different operator shape, not a harder case of this one. No caller in
   // the tree has one: navierstokes, examples/hdg/ex17 and ex21 and
   // tests/unit/fem/test_darcy_system.cpp all carry vdim on both.
   if (tr_fes.GetVDim() != el_fes.GetVDim()) { return false; }
   if (el_fes.GetVDim() < 1) { return false; }
   if (!dynamic_cast<const DG_Interface_FECollection*>(tr_fes.FEColl()))
   { return false; }

   // One element geometry and one order, so every face matrix is the same
   // size and the reference trace shapes are one table -- and one rule.
   return HDGOneRule(el_fes);
}

bool HDGDiffusionFaceMatricesCanBatch(const FiniteElementSpace &tr_fes,
                                      const FiniteElementSpace &el_fes)
{
   // The two routines this gates -- HDGDiffusionFaceMatricesBatched() and
   // HDGDiffusionFaceScatterBatched() -- take a bare Coefficient and a beta
   // rather than an integrator, so they have no way to be told what each
   // equation's coefficient is and stay SCALAR. The vdim > 1 generalisation
   // lives on HDGFaceScatterCanBatch()/HDGFaceScatterBatched(), which take
   // the integrators themselves.
   return HDGFaceSpacesCanBatch(tr_fes, el_fes) && el_fes.GetVDim() == 1;
}

void HDGDiffusionFaceMatricesBatched(const FiniteElementSpace &tr_fes,
                                     const FiniteElementSpace &el_fes,
                                     Coefficient *Q, real_t beta,
                                     const HDGStabilization *stab,
                                     DenseTensor &elmats)
{
   MFEM_VERIFY(HDGDiffusionFaceMatricesCanBatch(tr_fes, el_fes),
               "the spaces do not admit the batched face assembly");
   MFEM_VERIFY(!stab || stab->IsConstant(),
               "a state dependent stabilization makes the face term nonlinear");

   Mesh *mesh = el_fes.GetMesh();
   const int nfaces = mesh->GetNumFaces();

   Array<int> flist;
   for (int f = 0; f < nfaces; f++)
   {
      if (mesh->FaceIsInterior(f)) { flist.Append(f); }
   }
   const int NF = flist.Size();

   const FiniteElement *tr_fe0 = tr_fes.GetFaceElement(flist.Size() ? flist[0] :
                                                       0);
   const int TRD = tr_fe0->GetDof();
   const int ND = el_fes.GetFE(0)->GetDof();
   const int SZ = 2 * ND + TRD;

   elmats.SetSize(SZ, SZ, NF);
   // Without this the kernel below runs on the HOST whatever the Device is
   // configured as -- Read() hands back a host pointer and mfem::forall
   // degrades to a plain loop. It is the same trap as the raw-pointer
   // DenseTensor in DarcyHybridization::InvertA(), measured there and walked
   // into again here: the first version of this kernel was silently host-only
   // and 1.5x SLOWER under -d cuda than under -d cpu.
   elmats.GetMemory().UseDevice(true);
   if (NF == 0) { return; }

   // The rule the per-face path would pick, so the two agree by construction.
   const int order = 2 * std::max(el_fes.GetFE(0)->GetOrder(),
                                  tr_fe0->GetOrder());
   FaceElementTransformations *ftr0 = mesh->GetInteriorFaceTransformations(
                                         flist[0]);
   MFEM_VERIFY(ftr0, "no interior face transformation");
   const IntegrationRule &ir = IntRules.Get(ftr0->GetGeometryType(), order);
   const int NQ = ir.GetNPoints();

   // ---- host precompute: two weights and the shapes per quadrature point ----
   Vector w1(NQ * NF), w2(NQ * NF);
   Vector sh1(NQ * ND * NF), sh2(NQ * ND * NF);
   Vector trs(NQ * TRD);
   w1.UseDevice(true);
   w2.UseDevice(true);
   sh1.UseDevice(true);
   sh2.UseDevice(true);
   trs.UseDevice(true);

   {
      Vector t(TRD);
      for (int q = 0; q < NQ; q++)
      {
         tr_fe0->CalcShape(ir.IntPoint(q), t);
         for (int i = 0; i < TRD; i++) { trs(q + i * NQ) = t(i); }
      }
   }

   {
      const int dim = mesh->Dimension();
      Vector nor(dim), s1(ND), s2(ND);
      real_t *pw1 = w1.HostWrite(), *pw2 = w2.HostWrite();
      real_t *ps1 = sh1.HostWrite(), *ps2 = sh2.HostWrite();

      for (int fi = 0; fi < NF; fi++)
      {
         FaceElementTransformations *ftr =
            mesh->GetInteriorFaceTransformations(flist[fi]);
         const FiniteElement &e1 = *el_fes.GetFE(ftr->Elem1No);
         const FiniteElement &e2 = *el_fes.GetFE(ftr->Elem2No);

         for (int q = 0; q < NQ; q++)
         {
            const IntegrationPoint &ip = ir.IntPoint(q);
            ftr->SetAllIntPoints(&ip);
            const IntegrationPoint &eip1 = ftr->GetElement1IntPoint();
            const IntegrationPoint &eip2 = ftr->GetElement2IntPoint();

            if (dim == 1) { nor(0) = 2 * eip1.x - 1.0; }
            else { CalcOrtho(ftr->Jacobian(), nor); }

            e1.CalcPhysShape(*ftr->Elem1, s1);
            e2.CalcPhysShape(*ftr->Elem2, s2);

            const real_t nn = nor * nor;
            const real_t face_w = ip.weight * nor.Norml2();

            real_t wn1 = ip.weight / ftr->Elem1->Weight();
            if (Q) { wn1 *= Q->Eval(*ftr->Elem1, eip1); }
            real_t wn2 = ip.weight / ftr->Elem2->Weight();
            if (Q) { wn2 *= Q->Eval(*ftr->Elem2, eip2); }

            // v is null on this path, so un == 0 and a == 0, b == beta.
            const real_t wq1 = wn1 * nn, wq2 = wn2 * nn;
            const real_t v1 = stab
                              ? face_w * stab->Eval((face_w != 0.) ? (wq1 * beta / face_w) : 0.,
                                                    0., 0., 0., *ftr->Elem1)
                              : wq1 * beta;
            const real_t v2 = stab
                              ? face_w * stab->Eval((face_w != 0.) ? (wq2 * beta / face_w) : 0.,
                                                    0., 0., 0., *ftr->Elem2)
                              : wq2 * beta;
            pw1[q + fi * NQ] = v1;
            pw2[q + fi * NQ] = v2;
            for (int i = 0; i < ND; i++)
            {
               ps1[q + NQ * (i + ND * fi)] = s1(i);
               ps2[q + NQ * (i + ND * fi)] = s2(i);
            }
         }
      }
   }

   // ---- the kernel ----
   // Measured, 2-D quads, steady state (first call is 100x on either backend,
   // allocation and first touch -- do not time one call):
   //
   //   n=64 order 3   precompute   kernel   copy-back
   //     -d cpu         16.8 ms    26.3 ms     0.0 ms
   //     -d cuda        16.9 ms    32.7 ms    10.9 ms
   //
   // THE COPY-BACK IS THE FINDING, not the kernel time. This routine's output
   // is consumed by host code (ComputeAndAssemblePotFaceMatrix splitting it
   // into E/G/H/D), so every face matrix has to come back -- at n=96 order 3
   // that is 193 MB and 183 ms against an 85 ms kernel. An isolated device
   // kernel whose consumer is on the host pays more in transfer than it saves
   // in arithmetic, which is the plan's own gate argument arriving from the
   // integrator side. The kernel is worth having; it is not worth switching on
   // until the consumers are device-resident too.
   //
   // The kernel share is what makes it worth having at all: 47% of this
   // routine at order 1, 72% at order 2, 83% at order 3, because the outer
   // products are O(NQ*SZ^2) against O(NQ*ND) for the shapes.
   //
   // GPU timings here are from a consumer card shared with a desktop under
   // WSL2 and are not a verdict on the approach.
   // ---- one face per thread ----
   const auto d_w1 = Reshape(w1.Read(), NQ, NF);
   const auto d_w2 = Reshape(w2.Read(), NQ, NF);
   const auto d_s1 = Reshape(sh1.Read(), NQ, ND, NF);
   const auto d_s2 = Reshape(sh2.Read(), NQ, ND, NF);
   const auto d_tr = Reshape(trs.Read(), NQ, TRD);
   auto d_M = Reshape(elmats.Write(), SZ, SZ, NF);

   const int nd = ND, trd = TRD, nq = NQ, sz = SZ;

   mfem::forall(NF, [=] MFEM_HOST_DEVICE (int f)
   {
      for (int j = 0; j < sz; j++)
         for (int i = 0; i < sz; i++)
         {
            d_M(i, j, f) = 0.0;
         }

      for (int q = 0; q < nq; q++)
      {
         const real_t a1 = d_w1(q, f), a2 = d_w2(q, f);

         // D blocks, both sides
         for (int i = 0; i < nd; i++)
         {
            const real_t b1 = a1 * d_s1(q, i, f);
            const real_t b2 = a2 * d_s2(q, i, f);
            for (int j = 0; j < nd; j++)
            {
               d_M(i, j, f)           += b1 * d_s1(q, j, f);
               d_M(nd + i, nd + j, f) += b2 * d_s2(q, j, f);
            }
            // E blocks, and G = -E^T
            for (int j = 0; j < trd; j++)
            {
               const real_t e1 = b1 * d_tr(q, j);
               const real_t e2 = b2 * d_tr(q, j);
               d_M(i, 2 * nd + j, f)      -= e1;
               d_M(nd + i, 2 * nd + j, f) -= e2;
               d_M(2 * nd + j, i, f)      += e1;
               d_M(2 * nd + j, nd + i, f) += e2;
            }
         }

         // the face block, once, with both sides' weights
         const real_t aa = a1 + a2;
         for (int i = 0; i < trd; i++)
         {
            const real_t t = aa * d_tr(q, i);
            for (int j = 0; j < trd; j++)
            {
               d_M(2 * nd + i, 2 * nd + j, f) -= t * d_tr(q, j);
            }
         }
      }
   });

}


namespace
{

/// Which of the three face terms the batched kernel implements @a bfi is.
enum class HDGBatchKind { Diffusion, ConvCentered, ConvUpwinded, Unsupported };

HDGBatchKind HDGBatchKindOf(const BilinearFormIntegrator *bfi)
{
   // Order matters only in that the convection pair are siblings; a
   // dynamic_cast to either cannot match the other.
   if (dynamic_cast<const HDGDiffusionIntegrator*>(bfi))
   { return HDGBatchKind::Diffusion; }
   if (dynamic_cast<const HDGConvectionCenteredIntegrator*>(bfi))
   { return HDGBatchKind::ConvCentered; }
   if (dynamic_cast<const HDGConvectionUpwindedIntegrator*>(bfi))
   { return HDGBatchKind::ConvUpwinded; }
   return HDGBatchKind::Unsupported;
}

/** @brief The rule @a bfi integrates this face at, asked of the integrator
    rather than reconstructed. A rule the caller set explicitly wins, exactly
    as it does in AssembleHDGFaceMatrix(). */
const IntegrationRule *HDGBatchRule(const BilinearFormIntegrator *bfi,
                                    const FiniteElement &tr_fe,
                                    const FiniteElement &e1,
                                    const FiniteElement &e2,
                                    FaceElementTransformations &ftr)
{
   if (const IntegrationRule *ir = bfi->GetIntRule()) { return ir; }
   if (auto *d = dynamic_cast<const HDGDiffusionIntegrator*>(bfi))
   { return &d->GetHDGFaceIntRule(tr_fe, e1, e2, ftr); }
   if (auto *c = dynamic_cast<const HDGConvectionCenteredIntegrator*>(bfi))
   { return &c->GetHDGFaceIntRule(tr_fe, e1, e2, ftr); }
   if (auto *u = dynamic_cast<const HDGConvectionUpwindedIntegrator*>(bfi))
   { return &u->GetHDGFaceIntRule(tr_fe, e1, e2, ftr); }
   return NULL;
}

/** @brief The rule @a bfi integrates ONE SIDE of this face at, asked of the
    integrator exactly as HDGBatchRule() asks for the two-sided one.

    Not the same rule, and the difference is not cosmetic: the one-sided
    routines take their OrderW() from the side being integrated and their max
    over one element, so on a mesh whose neighbours differ in order the two
    expressions part company. The shared-face pass is one-sided from this rank
    and must sample where ComputeAndAssemblePotFaceMatrix()'s own shared
    branch does. */
const IntegrationRule *HDGBatchSideRule(const BilinearFormIntegrator *bfi,
                                        int side,
                                        const FiniteElement &tr_fe,
                                        const FiniteElement &el,
                                        FaceElementTransformations &ftr)
{
   if (const IntegrationRule *ir = bfi->GetIntRule()) { return ir; }
   if (auto *d = dynamic_cast<const HDGDiffusionIntegrator*>(bfi))
   { return &d->GetHDGFaceIntRule(tr_fe, el, ftr); }
   if (auto *c = dynamic_cast<const HDGConvectionCenteredIntegrator*>(bfi))
   { return &c->GetHDGFaceIntRule(side, tr_fe, el, ftr); }
   if (auto *u = dynamic_cast<const HDGConvectionUpwindedIntegrator*>(bfi))
   { return &u->GetHDGFaceIntRule(side, tr_fe, el, ftr); }
   return NULL;
}

/** @brief One diagonal block of a face constraint: which equation it belongs
    to and the SCALAR integrator that supplies it. */
struct HDGFaceBlock
{
   int eq;                             ///< the equation index, 0 at vdim == 1
   const BilinearFormIntegrator *bfi;  ///< the scalar integrator for it
};

/** @brief Resolve @a bfi into one HDGFaceBlock per equation, or refuse.

    At vdim == 1 that is the integrator itself, on equation 0. At vdim > 1 the
    only shape any caller in the tree installs is a
    VectorBlockDiagonalIntegrator over the scalar HDG face families, in both
    of its forms: one integrator per equation (navierstokes,
    test_darcy_system) or one repeated (examples/hdg/ex17, ex21). Both are
    admitted; anything else is refused.

    THE NULL BLOCK IS REFUSED AND THE REASON IS NOT FASTIDIOUSNESS.
    VectorBlockDiagonalIntegrator::AssembleMat() accumulates its row and
    column extents only for non-null blocks, so a null one SHRINKS the
    element matrix rather than zeroing that block -- the per-face route then
    reads a matrix one block short against offsets sized for vdim of them,
    and MFEM_ASSERT is compiled out in a release build. The batched route
    would be wrong in a different way from the per-face route, which is worse
    than either being wrong. A caller wanting a zero block passes a
    zero-valued integrator, which is what navierstokes' pressure row does. */
bool HDGFaceBlocksOf(const BilinearFormIntegrator *bfi, int vdim,
                     std::vector<HDGFaceBlock> &out)
{
   out.clear();
   if (vdim == 1 && !dynamic_cast<const VectorBlockDiagonalIntegrator*>(bfi))
   {
      if (HDGBatchKindOf(bfi) == HDGBatchKind::Unsupported) { return false; }
      out.push_back({0, bfi});
      return true;
   }

   auto *vb = dynamic_cast<const VectorBlockDiagonalIntegrator*>(bfi);
   if (!vb) { return false; }
   if (vb->GetNumBlocks() != vdim) { return false; }

   const int ni = vb->GetNumIntegrators();
   const bool repeated = (ni < vdim);
   if (repeated && ni != 1) { return false; }

   for (int k = 0; k < vdim; k++)
   {
      const BilinearFormIntegrator *b = vb->GetIntegrator(repeated ? 0 : k);
      if (!b) { return false; }
      if (HDGBatchKindOf(b) == HDGBatchKind::Unsupported) { return false; }
      out.push_back({k, b});
   }
   return true;
}

/// The seven per-(point, face) weight streams of HDGFaceScatterBatched().
struct HDGFaceWeights
{
   Vector d1, d2, e1, e2, g1, g2, h;

   void Init(int n)
   {
      Vector *all[7] = { &d1, &d2, &e1, &e2, &g1, &g2, &h };
      for (Vector *v : all) { v->SetSize(n); *v = 0.; v->UseDevice(true); }
   }
};

} // namespace

namespace
{

/** @brief Everything the face weight loop used to ask a
    FaceElementTransformations for, precomputed per FACE or per CODE.

    **The whole point is that the loop no longer builds a
    FaceElementTransformations per face**, which is where that loop's time
    was: ablation inside it found the shape evaluation, the coefficient
    evaluation, the per-point transformation update and the shape-table
    stores ALL innocent, and the cost survived deleting the entire quadrature
    loop -- so it was the per-face frame, not the integrand. The ablation is
    the attribution; the wall-clock pairs behind it are on
    HDGFaceScatterBatched() in the header, which is the routine this serves.

    Two facts make this exact, and both were measured rather than reasoned:

    - **The element reference points at a face's quadrature points depend only
      on (local face id, orientation, q).** So one table per CODE serves the
      mesh: 4 distinct codes on 2-D quads and 6 on 3-D hexes, against one per
      face. Checked by observing every face's own CalcPhysShape and requiring
      faces that share a code to agree -- 0.0 at every order and dimension
      tried.
    - **The normal comes from the FACE's own transformation**, which is what
      a FaceElementTransformations' Jacobian() already is -- so
      `Mesh::GetFaceTransformation()` gives the identical `CalcOrtho()` input
      with one transformation object instead of three plus the two element
      frames.

    **This deliberately does NOT use FaceGeometricFactors, and an earlier
    version did.** `Mesh::GetFaceGeometricFactors()` SEGFAULTS on a simplex
    mesh (inside ConformingFaceRestriction, via GetFaceRestriction), which
    would have made this whole path tensor-only, and at the time the weight
    loop could not be a kernel anyway: its weight went through host virtuals.
    **A restriction that buys nothing is not a trade-off, it is a defect**,
    and the version that had it was wrong. The weights did become a kernel
    since (HDGFaceWeightsDevice()), and still not through the factors: the
    normal comes from each face's own point matrix and the element weight from
    the element's, at this table's reference points, which serves simplices
    and gives the per-face routines' own bits on the host.

    The shape tables need `map_type == VALUE`, where CalcPhysShape reduces to
    CalcShape; an INTEGRAL space divides by the transformation weight and is
    refused -- that is the one refusal left, and it is about the SPACE, not
    the mesh. */
struct HDGFaceTables
{
   int NQ = 0, ND = 0, dim = 0;
   bool have_shape = false;       ///< false unless map_type == VALUE

   Array<int> el1, el2;           ///< (NF) the two elements of each face
   Array<int> c1, c2;             ///< (NF) each side's (local face, orient) slot
   /// (NQ, ND, ncode) element shape at the face points, one table per slot
   Vector sref;
   /// (ncode) the element reference points, one set per slot
   HDGPointSets eip;
};

/** @brief Whether HDGFaceSlotPoints() gives @a mesh's slots: one element
    geometry it takes, a conforming mesh (a slave face's map is not its
    slot's). */
bool HDGSlotPointsOnDevice(const Mesh &mesh)
{
   if (mesh.GetNE() == 0 || mesh.Nonconforming()) { return false; }
   if (mesh.GetNumGeometries(mesh.Dimension()) != 1) { return false; }
   const Geometry::Type g = mesh.GetElementBaseGeometry(0);
   return g == Geometry::TRIANGLE || g == Geometry::SQUARE
          || g == Geometry::TETRAHEDRON || g == Geometry::CUBE;
}

/// Build @a t for @a face_list at @a ir. Never fails: the two `have_*` flags
/// say which halves are usable and the caller falls back for the rest.
void HDGFaceBuildTables(Mesh &mesh, const FiniteElementSpace &el_fes,
                        const Array<int> &face_list,
                        const IntegrationRule &ir, HDGFaceTables &t)
{
   const int NF = face_list.Size();
   t.NQ = ir.GetNPoints();
   t.ND = el_fes.GetFE(0)->GetDof();
   t.dim = mesh.Dimension();
   t.el1.SetSize(NF);
   t.el2.SetSize(NF);
   t.c1.SetSize(NF);
   t.c2.SetSize(NF);

   // The slot table, keyed on the (local face id, orientation) info word each
   // side carries. Populated from the FIRST face exhibiting a slot, which is
   // what makes this O(ncode) transformations instead of O(NF).
   std::map<int,int> slot_of;
   std::vector<int> slot_info;
   auto slot = [&](int info) -> int
   {
      auto it = slot_of.find(info);
      if (it != slot_of.end()) { return it->second; }
      const int s = (int)slot_info.size();
      slot_of[info] = s;
      slot_info.push_back(info);
      return s;
   };

   for (int fi = 0; fi < NF; fi++)
   {
      const int f = face_list[fi];
      const Mesh::FaceInformation fin = mesh.GetFaceInformation(f);
      t.el1[fi] = fin.element[0].index;
      t.el2[fi] = fin.element[1].index;
      t.c1[fi] = slot(fin.element[0].local_face_id * 64
                      + fin.element[0].orientation);
      t.c2[fi] = slot(fin.element[1].local_face_id * 64
                      + fin.element[1].orientation);
   }

   // The shape tables, one per SLOT. Only valid where CalcPhysShape is
   // CalcShape. On the device from the slots' points (HDGFaceSlotPoints(),
   // HDGDeviceShapes()) where the mesh admits it; otherwise one
   // transformation per slot on the host, as before.
   const int ncode = (int)slot_info.size();
   t.have_shape = (el_fes.GetFE(0)->GetMapType() == FiniteElement::VALUE);
   if (t.have_shape && HDGSlotPointsOnDevice(mesh))
   {
      Array<int> slots(ncode);
      for (int c = 0; c < ncode; c++) { slots[c] = slot_info[c]; }
      t.eip.dim = t.dim;
      t.eip.NQ = t.NQ;
      t.eip.NS = ncode;
      HDGFaceSlotPoints(mesh.GetElementBaseGeometry(0), slots, ir, t.eip.pts);
      HDGShapesAt(*el_fes.GetFE(0), t.eip, &t.sref, nullptr);
      return;
   }
   if (t.have_shape)
   {
      std::vector<IntegrationRule> eip(ncode, IntegrationRule(t.NQ));
      t.sref.SetSize(t.NQ * t.ND * ncode);
      t.sref.UseDevice(true);
      t.sref = 0.0;
      std::vector<bool> done(ncode, false);
      Vector sh(t.ND);
      real_t *ps = t.sref.HostWrite();
      for (int fi = 0; fi < NF; fi++)
      {
         for (int side = 0; side < 2; side++)
         {
            const int c = side ? t.c2[fi] : t.c1[fi];
            if (done[c]) { continue; }
            FaceElementTransformations *ftr =
               mesh.GetInteriorFaceTransformations(face_list[fi]);
            if (!ftr) { t.have_shape = false; return; }
            const FiniteElement &fe =
               *el_fes.GetFE(side ? ftr->Elem2No : ftr->Elem1No);
            for (int q = 0; q < t.NQ; q++)
            {
               ftr->SetAllIntPoints(&ir.IntPoint(q));
               const IntegrationPoint &e =
                  side ? ftr->GetElement2IntPoint() : ftr->GetElement1IntPoint();
               eip[c].IntPoint(q) = e;
               fe.CalcPhysShape(side ? *ftr->Elem2 : *ftr->Elem1, sh);
               for (int i = 0; i < t.ND; i++)
               { ps[q + t.NQ*(i + t.ND*c)] = sh(i); }
            }
            done[c] = true;
         }
      }
      t.eip.SetFromRules(eip, t.dim);
   }
}

/** @brief The element side of a set of one-sided face items, tabulated.

    Each item (face, side) is reduced to a SLOT, the (local face id,
    orientation) of that side's element, and the element's shapes at the face
    quadrature points depend on the slot alone -- the fact HDGFaceTables rests
    on, which it measured. Unlike HDGFaceTables this takes boundary faces
    (side 0) as well as either side of an interior one. */
struct HDGSideTables
{
   int NQ = 0, ND = 0, nslot = 0;
   Array<int> slot;                   ///< (NI) each item's slot
   Array<int> el;                     ///< (NI) each item's element
   Vector sref;                       ///< (NQ, ND, nslot) element shapes
   HDGPointSets eip;                  ///< (nslot) element reference points
};

void HDGBuildSideTables(Mesh &mesh, const FiniteElementSpace &el_fes,
                        const Array<int> &faces, const Array<int> &sides,
                        const IntegrationRule &ir, HDGSideTables &t)
{
   const int NI = faces.Size();
   t.NQ = ir.GetNPoints();
   t.ND = el_fes.GetFE(0)->GetDof();
   t.slot.SetSize(NI);
   t.el.SetSize(NI);

   std::map<int, int> slot_of;
   std::vector<int> rep;            // the first item showing each slot
   for (int k = 0; k < NI; k++)
   {
      const Mesh::FaceInformation fin = mesh.GetFaceInformation(faces[k]);
      const auto &e = fin.element[sides[k]];
      t.el[k] = e.index;
      const int key = e.local_face_id * 64 + e.orientation;
      auto it = slot_of.find(key);
      if (it == slot_of.end())
      {
         it = slot_of.emplace(key, (int)rep.size()).first;
         rep.push_back(k);
      }
      t.slot[k] = it->second;
   }

   t.nslot = (int)rep.size();
   // On the device from the slots' points where the mesh admits it (see
   // HDGFaceTables); otherwise one transformation per slot on the host.
   if (HDGSlotPointsOnDevice(mesh))
   {
      Array<int> slots(t.nslot);
      for (const auto &kv : slot_of) { slots[kv.second] = kv.first; }
      t.eip.dim = mesh.Dimension();
      t.eip.NQ = t.NQ;
      t.eip.NS = t.nslot;
      HDGFaceSlotPoints(mesh.GetElementBaseGeometry(0), slots, ir, t.eip.pts);
      HDGShapesAt(*el_fes.GetFE(0), t.eip, &t.sref, nullptr);
      return;
   }
   std::vector<IntegrationRule> eip(t.nslot, IntegrationRule(t.NQ));
   t.sref.SetSize(t.NQ * t.ND * t.nslot);
   t.sref.UseDevice(true);
   real_t *ps = t.sref.HostWrite();
   Vector sh(t.ND);
   for (int s = 0; s < t.nslot; s++)
   {
      const int k = rep[s];
      FaceElementTransformations *ftr =
         mesh.GetFaceElementTransformations(faces[k]);
      const int side = sides[k];
      MFEM_VERIFY(side == 0 || ftr->Elem2No >= 0,
                  "side 2 of face " << faces[k] << ", which has none");
      const FiniteElement &fe =
         *el_fes.GetFE(side ? ftr->Elem2No : ftr->Elem1No);
      for (int q = 0; q < t.NQ; q++)
      {
         ftr->SetAllIntPoints(&ir.IntPoint(q));
         const IntegrationPoint &e =
            side ? ftr->GetElement2IntPoint() : ftr->GetElement1IntPoint();
         eip[s].IntPoint(q) = e;
         // VALUE-mapped, so CalcPhysShape() is CalcShape() at the point.
         fe.CalcShape(e, sh);
         for (int i = 0; i < t.ND; i++) { ps[q + t.NQ * (i + t.ND * s)] = sh(i); }
      }
   }
   t.eip.SetFromRules(eip, mesh.Dimension());
}

} // namespace

bool HDGFaceScatterCanBatch(const FiniteElementSpace &tr_fes,
                            const FiniteElementSpace &el_fes,
                            const Array<BilinearFormIntegrator*> &integs,
                            const Array<int> &face_list)
{
   if (integs.Size() == 0) { return false; }
   if (!HDGFaceSpacesCanBatch(tr_fes, el_fes)) { return false; }
   if (face_list.Size() == 0) { return true; }

   Mesh *mesh = el_fes.GetMesh();
   const int VD = el_fes.GetVDim();
   std::vector<HDGFaceBlock> blocks;
   for (BilinearFormIntegrator *bfi : integs)
   {
      // One SCALAR integrator per equation; see HDGFaceBlocksOf(). At
      // vdim == 1 this is the integrator itself and the loop runs once.
      if (!HDGFaceBlocksOf(bfi, VD, blocks)) { return false; }
      for (const HDGFaceBlock &blk : blocks)
      {
         // A state dependent stabilization is not a bilinear form at all; the
         // per-face routine refuses it too.
         if (auto *d = dynamic_cast<const HDGDiffusionIntegrator*>(blk.bfi))
         {
            const HDGStabilization *st = d->GetStabilization();
            if (st && !st->IsConstant()) { return false; }
         }

         // ONE rule for the whole face list, PER BLOCK -- each equation's
         // integrator is asked separately, because that is how the per-face
         // route calls them: VectorBlockDiagonalIntegrator invokes each
         // block's AssembleHDGFaceMatrix() in turn, so each picks its own
         // rule. The convection forms take ElementTransformation::OrderW()
         // into theirs, so a mesh whose elements do not all report the same
         // one would want a different number of points on different faces --
         // which the kernel, sampling every face at one rule, cannot do.
         // Asked of the faces because that is where the answer is;
         // HDGFaceSpacesCanBatch() checks the geometry and the dof counts and
         // could not see this.
         //
         // Asked of the FIRST face: HDGFaceSpacesCanBatch() has established
         // what makes it every face's rule (see HDGOneRule()). The faces are
         // checked to be interior without building their transformations.
         FaceElementTransformations *ftr =
            mesh->GetInteriorFaceTransformations(face_list[0]);
         if (!ftr) { return false; }
         if (!HDGBatchRule(blk.bfi, *tr_fes.GetFaceElement(face_list[0]),
                           *el_fes.GetFE(ftr->Elem1No),
                           *el_fes.GetFE(ftr->Elem2No), *ftr))
         { return false; }
      }
   }
   for (int fi = 0; fi < face_list.Size(); fi++)
   {
      if (!mesh->FaceIsInterior(face_list[fi])) { return false; }
   }
   return true;
}

/** @brief Colour the faces of one batched D scatter so that no two faces of
    a colour add into the same element block, and order the faces by colour.

    The batched face kernels add each face's contribution into the D block of
    every element beside it. An element has several faces, so two face threads
    can add into one block at once; with AtomicAdd that sum is correct but its
    ORDER follows the thread schedule, and a floating-point sum in a different
    order is a different number. Under CUDA the same input then gave a
    different D, and a different residual, from run to run (3e-11 in single on
    meq's card, enough to move an outer Gauss-Newton from one attractor to
    another).

    Greedy in face order: each face takes the lowest colour none of its
    element blocks has used yet. Launching the colours one after another with
    a plain += then adds every element's faces in the same order on any device
    and any schedule. The colours are bounded by the faces an element has (3 to
    6 on the meshes here), so the extra launches are few.

    @a keys holds @a nsides element-block offsets per face (negative for none);
    @a order receives the faces colour by colour, face order within a colour,
    and @a offsets the start of each colour (one more entry than colours). */
static void HDGFaceColours(int NF, int nsides, const Array<int> &keys,
                           Array<int> &order, Array<int> &offsets)
{
   MFEM_ASSERT(keys.Size() >= NF * nsides, "one key per face side");
   const int *k = keys.HostRead();
   std::map<int, unsigned long long> used;
   Array<int> colour(NF);
   int ncol = 0;
   for (int f = 0; f < NF; f++)
   {
      unsigned long long busy = 0;
      for (int s = 0; s < nsides; s++)
      {
         const int key = k[nsides * f + s];
         if (key < 0) { continue; }
         auto it = used.find(key);
         if (it != used.end()) { busy |= it->second; }
      }
      int c = 0;
      while (c < 64 && (busy >> c) & 1ULL) { c++; }
      MFEM_VERIFY(c < 64, "more than 64 faces on one element block");
      colour[f] = c;
      ncol = std::max(ncol, c + 1);
      for (int s = 0; s < nsides; s++)
      {
         const int key = k[nsides * f + s];
         if (key >= 0) { used[key] |= (1ULL << c); }
      }
   }
   offsets.SetSize(ncol + 1);
   offsets = 0;
   for (int f = 0; f < NF; f++) { offsets[colour[f] + 1]++; }
   offsets.PartialSum();
   order.SetSize(NF);
   Array<int> fill(offsets);
   for (int f = 0; f < NF; f++) { order[fill[colour[f]]++] = f; }
}

/** @brief mfem::forall over the faces of HDGFaceColours(), one launch per
    colour in colour order, handing @a body the face index. */
template <typename Body>
static void HDGForallColoured(const Array<int> &order,
                              const Array<int> &offsets,
                              Body &&body)
{
   const int *d_ord = order.Read();
   for (int c = 0; c + 1 < offsets.Size(); c++)
   {
      const int c0 = offsets[c], n = offsets[c + 1] - c0;
      if (n == 0) { continue; }
      mfem::forall(n, [=] MFEM_HOST_DEVICE (int t) { body(d_ord[c0 + t]); });
   }
}

void HDGFaceScatterBatched(const FiniteElementSpace &tr_fes,
                           const FiniteElementSpace &el_fes,
                           const Array<BilinearFormIntegrator*> &integs,
                           const Array<int> &face_list,
                           const Array<int> &E_offsets,
                           const Array<int> &H_offsets,
                           const Array<int> &Df_offsets,
                           Vector &E_data, Vector &G_data,
                           Vector &H_data, Vector &Df_data)
{
   MFEM_VERIFY(HDGFaceScatterCanBatch(tr_fes, el_fes, integs, face_list),
               "these integrators do not admit the batched face assembly");

   Mesh *mesh = el_fes.GetMesh();
   const int NF = face_list.Size();
   if (NF == 0) { return; }

   const FiniteElement *tr_fe0 = tr_fes.GetFaceElement(face_list[0]);
   const int TRD = tr_fe0->GetDof();
   const int ND = el_fes.GetFE(0)->GetDof();
   // The vector dimension, and the block dimensions it multiplies.
   //
   // E, G, H and D are stored at the sizes DarcyHybridization's offsets carry,
   // which are the SPACE's: Df_offsets[el] holds (ND*VD)^2, E_offsets[f] holds
   // (TRD*VD)*(ND*VD) per side and H_offsets[f] holds (TRD*VD)^2. Within a
   // block the layout is field-outermost -- equation k's dofs occupy the
   // contiguous run [k*ND, (k+1)*ND) -- because that is what
   // VectorBlockDiagonalIntegrator::AssembleMat() produces and what
   // ComputeAndAssemblePotFaceMatrix() then CopyMN()s out of, and it is
   // Ordering::byNODES's layout as well.
   const int VD = el_fes.GetVDim();
   const int NDT = ND * VD, TRDT = TRD * VD;

   // Face-indexed offsets, shared by every pass. The two elements are the
   // mesh's face table's, which is what a FaceElementTransformations reports
   // for Elem1No and Elem2No -- without building one per face, which was a
   // measurable share of this routine's host time on meq's mesh.
   Array<int> eo(NF), ho(NF), d1o(NF), d2o(NF);
   for (int fi = 0; fi < NF; fi++)
   {
      const int face = face_list[fi];
      int el1, el2;
      mesh->GetFaceElements(face, &el1, &el2);
      eo[fi] = E_offsets[face];
      ho[fi] = H_offsets[face];
      d1o[fi] = Df_offsets[el1];
      d2o[fi] = Df_offsets[el2];
   }

   {
      // E, G and H belong to a face alone, so they are zeroed once here and
      // every integrator's pass then accumulates. D is NOT zeroed: it
      // accumulates across the faces of an element and across the potential
      // mass form as well, so whoever owns it zeroes it.
      const int *d_eo = eo.Read(), *d_ho = ho.Read();
      real_t *d_E = E_data.ReadWrite();
      real_t *d_G = G_data.ReadWrite();
      real_t *d_H = H_data.ReadWrite();
      // The WHOLE block, every equation, including the off-diagonal ones the
      // passes below never touch. That is what makes zero-then-accumulate
      // reproduce the per-face route: it CopyMN()s the whole (NDT x TRDT)
      // sub-block out of an element matrix whose off-diagonal equation
      // entries are exactly zero.
      const int nd = NDT, trd = TRDT;
      mfem::forall(NF, [=] MFEM_HOST_DEVICE (int f)
      {
         const int e0 = d_eo[f], h0 = d_ho[f];
         const int e2off = e0 + trd * nd;      // side 2 follows side 1
         for (int j = 0; j < trd; j++)
            for (int i = 0; i < nd; i++)
            {
               d_E[e0 + i + nd * j] = 0.0;
               d_E[e2off + i + nd * j] = 0.0;
               d_G[e0 + j + trd * i] = 0.0;
               d_G[e2off + j + trd * i] = 0.0;
            }
         for (int j = 0; j < trd; j++)
            for (int i = 0; i < trd; i++)
            {
               d_H[h0 + i + trd * j] = 0.0;
            }
      });
   }

   const int dim = mesh->Dimension();

   // ONE PASS PER (integrator, equation) PAIR, rather than one per integrator
   // with an equation loop inside the kernel. Two reasons, and the first is
   // correctness: each equation's integrator picks its OWN integration rule,
   // exactly as it does on the per-face route, so a pass is the largest unit
   // that can share a rule. The second is that it keeps the kernel index
   // arithmetic at one thread per FACE with plain inner loops -- adding an
   // equation component to a flat index decomposition is the shape that cost
   // 0.37 s of a 0.95 s loop in ComputeElementsHBatched().
   std::vector<HDGFaceBlock> blocks;
   for (BilinearFormIntegrator *bfi_v : integs)
   {
      MFEM_VERIFY(HDGFaceBlocksOf(bfi_v, VD, blocks),
                  "integrator does not resolve into scalar diagonal blocks");
      for (const HDGFaceBlock &blk : blocks)
      {
         const BilinearFormIntegrator *bfi = blk.bfi;
         const int EQ = blk.eq;
         const HDGBatchKind kind = HDGBatchKindOf(bfi);
         auto *dif = dynamic_cast<const HDGDiffusionIntegrator*>(bfi);
         auto *tr_bfi = dynamic_cast<const DGTraceIntegrator*>(bfi);

         FaceElementTransformations *ftr0 =
            mesh->GetInteriorFaceTransformations(face_list[0]);
         const IntegrationRule &ir =
            *HDGBatchRule(bfi, *tr_fe0, *el_fes.GetFE(ftr0->Elem1No),
                          *el_fes.GetFE(ftr0->Elem2No), *ftr0);
         const int NQ = ir.GetNPoints();

         HDGFaceWeights w;
         w.Init(NQ * NF);
         Vector trs(NQ * TRD);
         trs.UseDevice(true);

         {
            Vector t(TRD);
            for (int q = 0; q < NQ; q++)
            {
               tr_fe0->CalcShape(ir.IntPoint(q), t);
               for (int i = 0; i < TRD; i++) { trs(q + i * NQ) = t(i); }
            }
         }

         // The tables that replace a FaceElementTransformations per face; see
         // HDGFaceTables. Built per PASS because each pass has its own rule,
         // and cheap because it costs one transformation per (local face,
         // orientation) slot rather than one per face.
         HDGFaceTables tab;
         HDGFaceBuildTables(*mesh, el_fes, face_list, ir, tab);
         // One refusal now, and it is about the SPACE rather than the mesh:
         // the shape tables need map_type == VALUE. An earlier version ANDed
         // this with a tensor-mesh test it had no need of -- see HDGFaceTables
         // -- which silently sent every simplex mesh down the slow path.
         const bool fast = tab.have_shape;
         //
         // **Measured, A/B in one build against an env gate that is now
         // removed**, Assemble() on the host, n=64:
         //
         //     order  1     2     2 (n=128)  3
         //     quads  1.42x 1.06x 1.13x      1.12x
         //     tris   1.34x 1.29x --         1.28x
         //
         // Triangles gain MORE than quads at order 2 and 3, which is worth
         // knowing because the first version of this used
         // FaceGeometricFactors and so refused simplices outright -- it would
         // have delivered nothing on the meshes that benefit most.
         //
         // The first A/B run of this was against a STALE probe binary whose
         // makefile rule depended on the .cpp and not on libmfem.a; it
         // reported 0.95x at order 3 and the trend backwards. Relink before
         // believing a probe.

         // The element shapes, read by SLOT: the tables' own on the fast path,
         // and otherwise one slot per (face, side), filled by the loop below.
         // The fast path used to copy its table into a per-face array on the
         // host, NQ*ND*NF reals a side, for the kernel to read back.
         Vector sh_face;
         Array<int> fs1, fs2;
         if (!fast)
         {
            sh_face.SetSize(NQ * ND * 2 * NF);
            sh_face.UseDevice(true);
            fs1.SetSize(NF);
            fs2.SetSize(NF);
            for (int fi = 0; fi < NF; fi++)
            {
               fs1[fi] = 2 * fi;
               fs2[fi] = 2 * fi + 1;
            }
         }
         const Vector &sh = fast ? tab.sref : sh_face;
         const Array<int> &sl1 = fast ? tab.c1 : fs1;
         const Array<int> &sl2 = fast ? tab.c2 : fs2;
         const int NSL = fast ? tab.eip.NS : 2 * NF;

         // The weights on the DEVICE where HDGFaceWeightsOnDevice() admits the
         // integrator: two items per face, one per side, from the element maps
         // and the slot tables. Nothing below then runs per face on the host.
         const bool dev_w = fast && kind == HDGBatchKind::Diffusion
                            && HDGFaceWeightsOnDevice(*dif, el_fes);
         if (dev_w)
         {
            Array<int> item_face(2 * NF), item_el(2 * NF), item_slot(2 * NF);
            for (int fi = 0; fi < NF; fi++)
            {
               item_face[2 * fi] = item_face[2 * fi + 1] = fi;
               item_el[2 * fi] = tab.el1[fi];
               item_el[2 * fi + 1] = tab.el2[fi];
               item_slot[2 * fi] = tab.c1[fi];
               item_slot[2 * fi + 1] = tab.c2[fi];
            }
            const HDGSideMaps maps(*mesh, ir, tab.eip, face_list);
            Vector wi;
            HDGFaceWeightsDevice(*dif, maps, ir, tab.eip, item_face, item_el,
                                 item_slot, wi);
            // Side 1's weight on D, E and G of side 1, side 2's on side 2's,
            // and their sum on H, as the host loop below accumulates them.
            const auto d_wi = Reshape(wi.Read(), NQ, 2, NF);
            real_t *d_d1 = w.d1.Write(), *d_d2 = w.d2.Write();
            real_t *d_e1 = w.e1.Write(), *d_e2 = w.e2.Write();
            real_t *d_g1 = w.g1.Write(), *d_g2 = w.g2.Write();
            real_t *d_hh = w.h.Write();
            const int nq = NQ;
            mfem::forall(NQ * NF, [=] MFEM_HOST_DEVICE (int qf)
            {
               const int q = qf % nq, f = qf / nq;
               const real_t w1 = d_wi(q, 0, f), w2 = d_wi(q, 1, f);
               d_d1[qf] = w1;  d_e1[qf] = w1;  d_g1[qf] = w1;
               d_d2[qf] = w2;  d_e2[qf] = w2;  d_g2[qf] = w2;
               d_hh[qf] = w1 + w2;
            });
         }

         if (!dev_w)
         {
            Vector nor(dim), vu(dim), nh(dim), ni(dim), s1(ND), s2(ND);
            DenseMatrix mq(dim);
            // CALLER-PROVIDED and not Mesh::GetElementTransformation(i),
            // which returns a pointer to the mesh's ONE shared
            // Transformation -- two calls would alias and both sides would
            // read the second element's geometry.
            IsoparametricTransformation tr1, tr2, ftr_f;
            real_t *pd1 = w.d1.HostWrite(), *pd2 = w.d2.HostWrite();
            real_t *pe1 = w.e1.HostWrite(), *pe2 = w.e2.HostWrite();
            real_t *pg1 = w.g1.HostWrite(), *pg2 = w.g2.HostWrite();
            real_t *ph = w.h.HostWrite();
            real_t *psf = fast ? NULL : sh_face.HostWrite();

            for (int fi = 0; fi < NF; fi++)
            {
               // On the fast path NOTHING here builds a face transformation:
               // the elements come from the tables and their transformations
               // are the mesh's own, which is one object rather than three
               // plus the face geometry.
               FaceElementTransformations *ftr =
                  fast ? NULL : mesh->GetInteriorFaceTransformations(face_list[fi]);
               const int e1no = fast ? tab.el1[fi] : ftr->Elem1No;
               const int e2no = fast ? tab.el2[fi] : ftr->Elem2No;
               const FiniteElement &e1 = *el_fes.GetFE(e1no);
               const FiniteElement &e2 = *el_fes.GetFE(e2no);
               if (fast)
               {
                  mesh->GetElementTransformation(e1no, &tr1);
                  mesh->GetElementTransformation(e2no, &tr2);
                  // The face frame, which is what a FaceElementTransformations
                  // IS for the purposes of Jacobian() -- one object instead of
                  // three, and it exists for every element geometry.
                  mesh->GetFaceTransformation(face_list[fi], &ftr_f);
               }
               ElementTransformation *t1 = fast ? (ElementTransformation*)&tr1
                                           : (ElementTransformation*)ftr->Elem1;
               ElementTransformation *t2 = fast ? (ElementTransformation*)&tr2
                                           : (ElementTransformation*)ftr->Elem2;
               const int cc1 = fast ? tab.c1[fi] : 0;
               const int cc2 = fast ? tab.c2[fi] : 0;

               for (int q = 0; q < NQ; q++)
               {
                  const IntegrationPoint &ip = ir.IntPoint(q);
                  if (!fast) { ftr->SetAllIntPoints(&ip); }
                  const IntegrationPoint &eip1 =
                     fast ? tab.eip.Rules()[cc1].IntPoint(q)
                     : ftr->GetElement1IntPoint();
                  const IntegrationPoint &eip2 =
                     fast ? tab.eip.Rules()[cc2].IntPoint(q)
                     : ftr->GetElement2IntPoint();
                  if (fast)
                  {
                     // The coefficient and stabilization calls below take an
                     // ElementTransformation, and Weight() needs the point set
                     // on it. Measured free: ablating the per-point
                     // transformation update changed nothing.
                     t1->SetIntPoint(&eip1);
                     t2->SetIntPoint(&eip2);
                  }

                  if (dim == 1) { nor(0) = 2 * eip1.x - 1.0; }
                  else if (fast)
                  {
                     ftr_f.SetIntPoint(&ip);
                     CalcOrtho(ftr_f.Jacobian(), nor);
                  }
                  else { CalcOrtho(ftr->Jacobian(), nor); }

                  if (!fast)
                  {
                     e1.CalcPhysShape(*ftr->Elem1, s1);
                     e2.CalcPhysShape(*ftr->Elem2, s2);
                     for (int i = 0; i < ND; i++)
                     {
                        psf[q + NQ * (i + ND * (2 * fi))] = s1(i);
                        psf[q + NQ * (i + ND * (2 * fi + 1))] = s2(i);
                     }
                  }

                  const int o = q + fi * NQ;
                  if (kind == HDGBatchKind::Diffusion)
                  {
                     // The velocity enters only through sign(u.n) and |u.n|; see
                     // HDGDiffusionIntegrator::AssembleHDGFaceMatrix().
                     real_t un = 0.;
                     if (VectorCoefficient *v = dif->GetVelocity())
                     {
                        v->Eval(vu, *t1, eip1);
                        un = HDGSnapNormalVelocity(vu * nor, vu, nor);
                     }
                     const real_t un_raw = un;
                     real_t a, b;
                     if (un != 0.)
                     {
                        un /= std::fabs(un);
                        a = 0.5 * dif->GetAlpha() * un;
                        b = dif->GetBeta() * std::fabs(un);
                     }
                     else { a = 0.; b = dif->GetBeta(); }

                     Coefficient *Q = dif->GetCoefficient();
                     MatrixCoefficient *MQ = dif->GetMatrixCoefficient();
                     real_t wq[2];
                     ElementTransformation *el[2] = { t1, t2 };
                     const IntegrationPoint *eip[2] = { &eip1, &eip2 };
                     for (int side = 0; side < 2; side++)
                     {
                        const real_t wn = ip.weight / el[side]->Weight();
                        if (!MQ)
                        {
                           ni.Set(Q ? (wn * Q->Eval(*el[side], *eip[side])) : wn,
                                  nor);
                        }
                        else
                        {
                           nh.Set(wn, nor);
                           MQ->Eval(mq, *el[side], *eip[side]);
                           mq.MultTranspose(nh, ni);
                        }
                        wq[side] = ni * nor;
                     }

                     const real_t face_w = ip.weight * nor.Norml2();
                     const real_t w1 = dif->EvalStabilization(
                                          wq[0], b + a, un_raw, face_w, 0., 0., *t1);
                     const real_t w2 = dif->EvalStabilization(
                                          wq[1], b - a, un_raw, face_w, 0., 0., *t2);
                     pd1[o] += w1;  pe1[o] += w1;  pg1[o] += w1;
                     pd2[o] += w2;  pe2[o] += w2;  pg2[o] += w2;
                     ph[o] += w1 + w2;
                  }
                  else
                  {
                     tr_bfi->GetVelocity()->Eval(vu, *t1, eip1);
                     const real_t un = HDGSnapNormalVelocity(vu * nor, vu, nor);
                     const real_t alpha = tr_bfi->GetAlpha();
                     real_t wp, wm, wd;
                     if (kind == HDGBatchKind::ConvCentered)
                     {
                        // D and G take |a u.n| on both sides; E takes b-a on
                        // side 1 and b+a on side 2.
                        const real_t a = alpha * un, b = std::fabs(alpha * un);
                        wd = ip.weight * b;
                        wm = ip.weight * (b - a);
                        wp = ip.weight * (b + a);
                        pd1[o] += wd;  pg1[o] += wd;  pe1[o] += wm;
                        pd2[o] += wd;  pg2[o] += wd;  pe2[o] += wp;
                        ph[o] += 2. * wd;
                     }
                     else
                     {
                        // Upwinded: D and G take their own side's weight and E
                        // takes the OTHER side's. That crossing is the whole
                        // difference from the centred form.
                        const real_t a = 0.5 * alpha * un;
                        const real_t b = tr_bfi->GetBeta() * std::fabs(un);
                        wp = ip.weight * (b + a);
                        wm = ip.weight * (b - a);
                        pd1[o] += wp;  pg1[o] += wp;  pe1[o] += wm;
                        pd2[o] += wm;  pg2[o] += wm;  pe2[o] += wp;
                        ph[o] += wp + wm;
                     }
                  }
               }
            }
         }

         // Coloured, so that each element's faces add into its D in a fixed
         // order; see HDGFaceColours(). Before any device read of the keys:
         // a host read after one faults under Device("debug").
         Array<int> keys(2 * NF), c_order, c_offs;
         {
            const int *h1 = d1o.HostRead(), *h2 = d2o.HostRead();
            for (int f = 0; f < NF; f++) { keys[2*f] = h1[f]; keys[2*f+1] = h2[f]; }
         }
         HDGFaceColours(NF, 2, keys, c_order, c_offs);

         const auto d_d1 = Reshape(w.d1.Read(), NQ, NF);
         const auto d_d2 = Reshape(w.d2.Read(), NQ, NF);
         const auto d_e1 = Reshape(w.e1.Read(), NQ, NF);
         const auto d_e2 = Reshape(w.e2.Read(), NQ, NF);
         const auto d_g1 = Reshape(w.g1.Read(), NQ, NF);
         const auto d_g2 = Reshape(w.g2.Read(), NQ, NF);
         const auto d_h  = Reshape(w.h.Read(),  NQ, NF);
         const auto d_S = Reshape(sh.Read(), NQ, ND, NSL);
         const int *d_c1 = sl1.Read(), *d_c2 = sl2.Read();
         const auto d_tr = Reshape(trs.Read(), NQ, TRD);
         const int *d_eo = eo.Read(), *d_ho = ho.Read();
         const int *d_o1 = d1o.Read(), *d_o2 = d2o.Read();

         real_t *d_E = E_data.ReadWrite();
         real_t *d_G = G_data.ReadWrite();
         real_t *d_H = H_data.ReadWrite();
         real_t *d_D = Df_data.ReadWrite();

         // The SCALAR shape counts, and the BLOCK strides they are written at.
         // A pass writes only equation EQ's diagonal sub-block, which sits at
         // row/column offset EQ*nd inside a block of leading dimension ndt (and
         // EQ*trd inside trdt for the trace). At VD == 1 these collapse to the
         // scalar kernel exactly -- roff and toff are 0, ndt == nd, trdt == trd
         // -- so the arithmetic is bit-for-bit what it was.
         const int nd = ND, trd = TRD, nq = NQ;
         const int ndt = NDT, trdt = TRDT;
         const int roff = EQ * ND, toff = EQ * TRD;

         HDGForallColoured(c_order, c_offs, [=] MFEM_HOST_DEVICE (int f)
         {
            const int e0 = d_eo[f], h0 = d_ho[f];
            const int o1 = d_o1[f], o2 = d_o2[f];
            const int k1 = d_c1[f], k2 = d_c2[f];
            const int e2off = e0 + trdt * ndt;

            for (int q = 0; q < nq; q++)
            {
               const real_t ad1 = d_d1(q, f), ad2 = d_d2(q, f);
               const real_t ae1 = d_e1(q, f), ae2 = d_e2(q, f);
               const real_t ag1 = d_g1(q, f), ag2 = d_g2(q, f);

               for (int i = 0; i < nd; i++)
               {
                  const real_t s1i = d_S(q, i, k1), s2i = d_S(q, i, k2);
                  const int ri = roff + i;

                  // D accumulates per ELEMENT, and two faces of one element
                  // would collide; the colouring keeps them in different
                  // launches, so this is a plain, ordered sum.
                  for (int j = 0; j < nd; j++)
                  {
                     const int rj = roff + j;
                     d_D[o1 + ri + ndt * rj] += ad1 * s1i * d_S(q, j, k1);
                     d_D[o2 + ri + ndt * rj] += ad2 * s2i * d_S(q, j, k2);
                  }
                  for (int j = 0; j < trd; j++)
                  {
                     const real_t t = d_tr(q, j);
                     const int tj = toff + j;
                     d_E[e0 + ri + ndt * tj]    -= ae1 * s1i * t;
                     d_E[e2off + ri + ndt * tj] -= ae2 * s2i * t;
                     d_G[e0 + tj + trdt * ri]    += ag1 * t * s1i;
                     d_G[e2off + tj + trdt * ri] += ag2 * t * s2i;
                  }
               }

               const real_t ah = d_h(q, f);
               for (int i = 0; i < trd; i++)
               {
                  const real_t t = ah * d_tr(q, i);
                  for (int j = 0; j < trd; j++)
                  {
                     d_H[h0 + (toff + i) + trdt * (toff + j)] -= t * d_tr(q, j);
                  }
               }
            }
         });
      }
   }
}



namespace
{

/// The rule @a bfi integrates @a el at, asked of the integrator.
const IntegrationRule *HDGMassRule(const BilinearFormIntegrator *bfi,
                                   const FiniteElement &el,
                                   ElementTransformation &Tr)
{
   if (auto *m = dynamic_cast<const MassIntegrator*>(bfi))
   { return &m->GetElementIntRule(el, Tr); }
   if (auto *v = dynamic_cast<const VectorMassIntegrator*>(bfi))
   { return &v->GetElementIntRule(el, Tr); }
   return NULL;
}

/** @brief The element mass blocks from weights and shapes, added into
    @a emat: @a wt is (WK, NQ, NE) -- one weight per point, VD of them
    (diagonal) or VD*VD (coupled) -- and @a sh (NQ, ND), one reference table,
    when @a tabled, else (NQ, ND, NE). */
void HDGElementMassContract(int NE, int ND, int VD, int NQ, int WK,
                            bool tabled, bool coupled, bool diagonal,
                            const Vector &wt, const Vector &sh, Vector &emat)
{
   const real_t *d_w = wt.Read();
   const real_t *d_s = sh.Read();
   real_t *d_M = emat.ReadWrite();

   const int nd = ND, vd = VD, nq = NQ, n = ND * VD, wk = WK;
   const int sstride = tabled ? 0 : NQ * ND;

   // ONE THREAD PER ENTRY, its sum over the points held in a register and
   // written once. The one-thread-per-element version this replaces read
   // and wrote its element's whole block from global memory at every
   // point, which a GPU does slowly: 180 ms a call on meq's enriched flux
   // (103k triangles, 20 dofs) on an RTX 2070, nsys. The sum runs over the
   // points in the same order, so each entry is the same number.
   mfem::forall(NE * n * n, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int r = idx % n, c = (idx / n) % n, e = idx / (n * n);
      const int k = r / nd, a = r % nd, l = c / nd, b = c % nd;
      // The block (k, l): a coupled weight, or the diagonal one -- per
      // component, or one shared -- and nothing off it.
      if (!coupled && k != l) { return; }
      const real_t *S = d_s + sstride * e;
      real_t sum = 0.0;
      for (int q = 0; q < nq; q++)
      {
         const real_t *W = d_w + wk * (q + nq * e);
         const real_t w = coupled ? W[k + vd * l] : (diagonal ? W[k] : W[0]);
         if (w == 0.0) { continue; }
         // Field-outermost, native dof order: block (k,l) at rows nd*k
         // and columns nd*l, which is what
         // VectorMassIntegrator::AssembleElementMatrix() writes and what
         // Ordering::byNODES indexes.
         sum += (w * S[q + nq * b]) * S[q + nq * a];
      }
      d_M[(nd * k + a) + n * (nd * l + b) + n * n * e] += sum;
   });
}

} // namespace

bool HDGElementMassCanBatch(const FiniteElementSpace &fes,
                            const Array<BilinearFormIntegrator*> &integs)
{
   if (integs.Size() == 0) { return false; }

   Mesh *mesh = fes.GetMesh();
   const int NE = fes.GetNE();
   if (!mesh || NE == 0) { return false; }

   // One element geometry and one dof count, so every block is the same size
   // and one shape table serves the mesh -- and one rule; see HDGOneRule().
   if (!HDGOneRule(fes)) { return false; }

   const int vd = fes.GetVDim();
   for (BilinearFormIntegrator *bfi : integs)
   {
      auto *m = dynamic_cast<const MassIntegrator*>(bfi);
      auto *v = dynamic_cast<const VectorMassIntegrator*>(bfi);
      if (!m && !v) { return false; }
      // A scalar MassIntegrator on a vector space would assemble one block
      // where the space wants vd of them; the per-element route would too, so
      // this is a configuration nobody has, not a case to support.
      if (m && vd != 1) { return false; }
      if (v)
      {
         // vdim == -1 is VectorMassIntegrator's LAZY DEFAULT, not an error:
         // AssembleElementMatrix() resolves it to Trans.GetSpaceDim() on
         // first use, so before any assembly the accessor reports -1 on every
         // integrator built from a scalar Coefficient. Refusing on that would
         // refuse the flux mass of every miniapp in the tree -- which it did,
         // silently, until the report said "flux n" on a case that plainly
         // qualified.
         const int ivd = (v->GetVDim() == -1)
                         ? mesh->SpaceDimension() : v->GetVDim();
         if (ivd != vd) { return false; }
      }

      ElementTransformation *Tr = mesh->GetElementTransformation(0);
      if (!HDGMassRule(bfi, *fes.GetFE(0), *Tr)) { return false; }
   }
   return true;
}

bool HDGElementMassOnDevice(const BilinearFormIntegrator &bfi,
                            const FiniteElementSpace &fes)
{
   Mesh *mesh = fes.GetMesh();
   if (!mesh || mesh->GetNE() == 0) { return false; }
   const Coefficient *Q = nullptr;
   if (auto *v = dynamic_cast<const VectorMassIntegrator*>(&bfi))
   {
      auto *vm = const_cast<VectorMassIntegrator*>(v);
      // Constant ones are taken (HDGElementMassBatched() forms them on the
      // device); varying ones are evaluated on the host.
      if (VectorCoefficient *vq = vm->GetVectorCoefficient())
      { return dynamic_cast<VectorConstantCoefficient*>(vq) != nullptr; }
      if (MatrixCoefficient *mq = vm->GetMatrixCoefficient())
      { return dynamic_cast<MatrixConstantCoefficient*>(mq) != nullptr; }
      Q = vm->GetCoefficient();
   }
   else if (auto *m = dynamic_cast<const MassIntegrator*>(&bfi))
   {
      Q = m->GetCoefficient();
   }
   else { return false; }
   if (!Q) { return true; }
   // The rule HDGElementMassBatched() integrates at, asked of the integrator
   // on element 0 as that routine asks it: a QuadratureFunctionCoefficient
   // must hold its values at exactly these points.
   const IntegrationRule *ir = HDGMassRule(&bfi, *fes.GetFE(0),
                                           *mesh->GetElementTransformation(0));
   return ir && HDGCoefficientOnDeviceAt(const_cast<Coefficient*>(Q), *mesh,
                                         ir);
}

void HDGElementMassBatched(const FiniteElementSpace &fes,
                           const Array<BilinearFormIntegrator*> &integs,
                           Vector &emat)
{
   MFEM_VERIFY(HDGElementMassCanBatch(fes, integs),
               "these integrators do not admit the batched element assembly");

   Mesh *mesh = fes.GetMesh();
   const int NE = fes.GetNE();
   const int ND = fes.GetFE(0)->GetDof();
   const int VD = fes.GetVDim();
   const int N = ND * VD;

   emat.SetSize(N * N * NE);
   emat.UseDevice(true);
   emat = 0.;
   if (NE == 0) { return; }

   // VALUE-mapped elements -- every L2 space the Darcy forms carry -- have
   // CalcPhysShape() equal to CalcShape(), so ONE reference table serves the
   // mesh. The per-element table this replaces was NE*NQ*ND reals built on the
   // host and uploaded, 59 MB at meq's 103k triangles at k = 2.
   const FiniteElement &fe0 = *fes.GetFE(0);
   const bool tabled = (fe0.GetMapType() == FiniteElement::VALUE);

   for (BilinearFormIntegrator *bfi : integs)
   {
      auto *vm = dynamic_cast<const VectorMassIntegrator*>(bfi);
      auto *sm = dynamic_cast<const MassIntegrator*>(bfi);

      ElementTransformation *Tr0 = mesh->GetElementTransformation(0);
      const IntegrationRule &ir = *HDGMassRule(bfi, fe0, *Tr0);
      const int NQ = ir.GetNPoints();

      // MassIntegrator::GetCoefficient() is const-qualified on its return and
      // VectorMassIntegrator's is not, so the two cannot meet in a ternary;
      // and Coefficient::Eval() is non-const, so the const one has to be cast.
      // Upstream's asymmetry, not ours.
      const int ivd = vm ? ((vm->GetVDim() == -1) ? mesh->SpaceDimension()
                            : vm->GetVDim()) : 1;
      MFEM_VERIFY(ivd == VD, "vdim mismatch");
      Coefficient *Q = vm ? vm->GetCoefficient()
                       : const_cast<Coefficient*>(sm->GetCoefficient());
      VectorCoefficient *VQ = vm ? vm->GetVectorCoefficient() : NULL;
      MatrixCoefficient *MQ = vm ? vm->GetMatrixCoefficient() : NULL;

      // The weights' SHAPE: one per (point, element) for a scalar or no
      // coefficient, VD for a diagonal one, VD*VD for a coupled one -- the
      // last is what a MatrixCoefficient needs and the only one that costs.
      const int WK = MQ ? VD * VD : (VQ ? VD : 1);
      // And whether the host need be involved at all: without a coefficient,
      // or with one HDGCoefficientOnDevice() takes, a weight is ip.weight *
      // det J * Q, with det J from HDGElementGeometry, computed wherever the
      // mesh's nodes or vertices are, and Q from HDGEvalCoefficient().
      auto *cq = dynamic_cast<ConstantCoefficient*>(Q);
      const bool dev_q = Q && !cq && HDGElementMassOnDevice(*bfi, fes);
      // A CONSTANT vector or matrix coefficient is WK constants times
      // ip.weight * det J, which the device forms as it forms the scalar
      // case; a varying one is evaluated on the host below.
      auto *cvq = dynamic_cast<VectorConstantCoefficient*>(VQ);
      auto *cmq = dynamic_cast<MatrixConstantCoefficient*>(MQ);
      const bool geom_only = (!MQ && !VQ && (!Q || cq || dev_q))
                             || (MQ && cmq) || (!MQ && VQ && cvq);

      Vector wt(WK * NQ * NE), sh(NQ * ND * (tabled ? 1 : NE));
      wt.UseDevice(true);
      sh.UseDevice(true);

      {
         Vector shape(ND), vec(VD);
         DenseMatrix mc(VD);
         real_t *ps = sh.HostWrite();
         if (tabled)
         {
            for (int q = 0; q < NQ; q++)
            {
               fe0.CalcShape(ir.IntPoint(q), shape);
               for (int i = 0; i < ND; i++) { ps[q + NQ * i] = shape(i); }
            }
         }
         if (geom_only)
         {
            // Not Mesh::GetGeometricFactors(), which would add nodes to a
            // mesh without them; see HDGElementGeometry.
            const HDGElementGeometry geom(*mesh, ir,
                                          GeometricFactors::DETERMINANTS);
            Vector wq(NQ);
            wq.UseDevice(true);
            {
               real_t *pq = wq.HostWrite();
               for (int q = 0; q < NQ; q++) { pq[q] = ir.IntPoint(q).weight; }
            }
            const real_t c = cq ? cq->constant : 1.0;
            // The constant vector or matrix, (WK), in the host loop's
            // w[k + VD * l] order; one entry of 1 (or the scalar) otherwise.
            Vector cw(WK);
            cw.UseDevice(true);
            {
               real_t *pc = cw.HostWrite();
               if (cmq)
               {
                  const DenseMatrix &mcst = cmq->GetMatrix();
                  for (int k = 0; k < VD; k++)
                     for (int l = 0; l < VD; l++) { pc[k + VD * l] = mcst(k, l); }
               }
               else if (cvq)
               {
                  const Vector &vcst = cvq->GetVec();
                  for (int k = 0; k < VD; k++) { pc[k] = vcst(k); }
               }
               else { pc[0] = c; }
            }
            // The coefficient at every point of every element, one rule.
            Vector qv;
            if (dev_q)
            {
               Array<int> els(NE), slot(NE);
               for (int e = 0; e < NE; e++) { els[e] = e; }
               slot = 0;
               HDGEvalCoefficient(*Q, NQ, HDGPointSets(ir, mesh->Dimension()),
                                  els, slot, qv);
            }
            const auto d_det = Reshape(geom.DetJ().Read(), NQ, NE);
            const real_t *d_wq = wq.Read();
            const real_t *d_qv = dev_q ? qv.Read() : nullptr;
            const real_t *d_cw = cw.Read();
            real_t *d_wt = wt.Write();
            const int nq = NQ, wk = WK;
            mfem::forall(NQ * NE, [=] MFEM_HOST_DEVICE (int qe)
            {
               const int q = qe % nq, e = qe / nq;
               const real_t norm = d_wq[q] * d_det(q, e);
               if (d_qv) { d_wt[qe] = norm * d_qv[qe]; }
               else
               {
                  for (int k = 0; k < wk; k++) { d_wt[k + wk * qe] = norm * d_cw[k]; }
               }
            });
         }
         if (!tabled || !geom_only)
         {
            real_t *pw = geom_only ? NULL : wt.HostWrite();
            // One weight per element where it is affine; see HDGAffine().
            const bool affine = HDGAffine(*mesh, fe0.GetGeomType());
            real_t el_w = 0.0;
            for (int e = 0; e < NE; e++)
            {
               const FiniteElement &el = *fes.GetFE(e);
               ElementTransformation *Tr = mesh->GetElementTransformation(e);
               for (int q = 0; q < NQ; q++)
               {
                  const IntegrationPoint &ip = ir.IntPoint(q);
                  Tr->SetIntPoint(&ip);
                  if (!geom_only && (q == 0 || !affine)) { el_w = Tr->Weight(); }
                  if (!tabled)
                  {
                     el.CalcPhysShape(*Tr, shape);
                     for (int i = 0; i < ND; i++)
                     {
                        ps[q + NQ * (i + ND * e)] = shape(i);
                     }
                  }
                  if (geom_only) { continue; }

                  const real_t norm = ip.weight * el_w;
                  real_t *w = pw + WK * (q + NQ * e);
                  if (MQ)
                  {
                     MQ->Eval(mc, *Tr, ip);
                     for (int k = 0; k < VD; k++)
                        for (int l = 0; l < VD; l++)
                        {
                           w[k + VD * l] = norm * mc(k, l);
                        }
                  }
                  else if (VQ)
                  {
                     VQ->Eval(vec, *Tr, ip);
                     for (int k = 0; k < VD; k++) { w[k] = norm * vec(k); }
                  }
                  else
                  {
                     w[0] = Q ? (norm * Q->Eval(*Tr, ip)) : norm;
                  }
               }
            }
         }
      }

      HDGElementMassContract(NE, ND, VD, NQ, WK, tabled, MQ != NULL,
                             VQ != NULL, wt, sh, emat);
   }
}

void HDGElementMassBatched(const FiniteElementSpace &fes,
                           const IntegrationRule &ir, const Vector &wt,
                           Vector &emat)
{
   const int NE = fes.GetNE();
   const int ND = fes.GetFE(0)->GetDof();
   const int VD = fes.GetVDim();
   const int N = ND * VD;
   const int NQ = ir.GetNPoints();
   const FiniteElement &fe0 = *fes.GetFE(0);
   MFEM_VERIFY(HDGOneRule(fes) && fe0.GetMapType() == FiniteElement::VALUE,
               "the mass from weights needs one VALUE-mapped element");
   MFEM_VERIFY(wt.Size() == VD * VD * NQ * NE, "weights of size " << wt.Size()
               << ", not " << VD * VD * NQ * NE);

   emat.SetSize(N * N * NE);
   emat.UseDevice(true);
   emat = 0.;
   if (NE == 0) { return; }

   Vector sh(NQ * ND);
   sh.UseDevice(true);
   {
      Vector shape(ND);
      real_t *ps = sh.HostWrite();
      for (int q = 0; q < NQ; q++)
      {
         fe0.CalcShape(ir.IntPoint(q), shape);
         for (int i = 0; i < ND; i++) { ps[q + NQ * i] = shape(i); }
      }
   }
   HDGElementMassContract(NE, ND, VD, NQ, VD * VD, true, true, false, wt, sh,
                          emat);
}


namespace
{

/// The MixedConductionNLFIntegrator @a integ is, or NULL if it is not one.
MixedConductionNLFIntegrator *AsMixedConduction(
   BlockNonlinearFormIntegrator *integ)
{
   return dynamic_cast<MixedConductionNLFIntegrator*>(integ);
}

} // namespace

bool HDGMixedConductionResidualCanBatch(const FiniteElementSpace &fes,
                                        BlockNonlinearFormIntegrator *integ)
{
   MixedConductionNLFIntegrator *mc = AsMixedConduction(integ);
   if (!mc) { return false; }

   // The law, and this is the one condition that is about the PHYSICS rather
   // than about the mesh. See the doxygen.
   const MixedFluxFunction &fun = mc->GetFluxFunction();
   if (!dynamic_cast<const LinearDiffusionFlux*>(&fun)) { return false; }
   if (fun.num_equations != 1) { return false; }

   Mesh *mesh = fes.GetMesh();
   const int NE = fes.GetNE();
   if (!mesh || NE == 0) { return false; }

   const int sdim = mesh->SpaceDimension();
   if (fes.GetVDim() != sdim) { return false; }
   if (fun.dim != sdim) { return false; }
   // The kernel holds the point values of the flux and the dual flux in
   // fixed-size registers, which is what keeps them off the stack on a
   // device. Three is every mesh MFEM builds, so this is a bound on the
   // kernel rather than a restriction on the caller.
   if (sdim > 3) { return false; }

   // One geometry and one order, so one rule and one range type; see
   // HDGOneRule(). GetElementIntRule() always answers, so the rule needs no
   // asking here.
   if (!HDGOneRule(fes)) { return false; }
   return fes.GetFE(0)->GetRangeType() == FiniteElement::SCALAR;
}

void HDGMixedConductionResidualBatched(const FiniteElementSpace &fes,
                                       BlockNonlinearFormIntegrator *integ,
                                       const Vector &u_all, Vector &ru_all)
{
   MFEM_VERIFY(HDGMixedConductionResidualCanBatch(fes, integ),
               "this integrator does not admit the batched local residual");

   MixedConductionNLFIntegrator *mc = AsMixedConduction(integ);
   const MixedFluxFunction &fun = mc->GetFluxFunction();

   Mesh *mesh = fes.GetMesh();
   const int NE = fes.GetNE();
   const int ND = fes.GetFE(0)->GetDof();
   const int SDIM = mesh->SpaceDimension();
   const int N = ND * SDIM;

   ElementTransformation *Tr0 = mesh->GetElementTransformation(0);
   const IntegrationRule &ir = mc->GetElementIntRule(*fes.GetFE(0), *Tr0);
   const int NQ = ir.GetNPoints();

   MFEM_VERIFY(u_all.Size() == N * NE, "Incompatible size");
   ru_all.SetSize(N * NE);
   ru_all.UseDevice(true);
   ru_all = 0.;
   if (NE == 0) { return; }

   // CalcShape and NOT CalcPhysShape, because that is what
   // AssembleElementVector() calls -- and it is what makes one table serve
   // the mesh. An L2 collection with map_type INTEGRAL divides the physical
   // shape by detJ, so the physical table would be per element while the
   // reference one is not, and the two answers would differ.
   Vector sh(NQ * ND), wt(NQ * NE), kk(SDIM * SDIM * NQ * NE);
   sh.UseDevice(true);
   wt.UseDevice(true);
   kk.UseDevice(true);

   {
      Vector shape(ND);
      real_t *ps = sh.HostWrite();
      const FiniteElement &fe0 = *fes.GetFE(0);
      for (int q = 0; q < NQ; q++)
      {
         fe0.CalcShape(ir.IntPoint(q), shape);
         for (int i = 0; i < ND; i++) { ps[q + NQ * i] = shape(i); }
      }
   }

   {
      // One conductivity read per point per element -- the same number of
      // coefficient evaluations AssembleElementVector() makes -- and it is
      // read through the LAW rather than reconstructed from its coefficient.
      // ComputeDualFluxJacobian() is exactly the linear map ComputeDualFlux()
      // applies: dualFlux(0,d) = sum_d' flux(0,d') J_F(d,d'), which is what
      // Set(), RightScaling() and MultABt() do in the law's three branches.
      Vector state(1);
      DenseMatrix flux0(1, SDIM), J_u, J_F;
      state = 0.;
      flux0 = 0.;
      real_t *pw = wt.HostWrite(), *pk = kk.HostWrite();
      for (int e = 0; e < NE; e++)
      {
         ElementTransformation *Tr = mesh->GetElementTransformation(e);
         for (int q = 0; q < NQ; q++)
         {
            const IntegrationPoint &ip = ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            fun.ComputeDualFluxJacobian(state, flux0, *Tr, J_u, J_F);
            // Checked at the first point and only there, so it runs in a
            // release build without costing the loop: a VERIFY per point
            // would be NQ*NE norms. The gate admits the law by TYPE, and
            // this is the same statement by VALUE -- J_u is d(dual
            // flux)/d(state), and it has to vanish or the per-point map
            // frozen here is not the law. A guard nothing ever reaches is
            // worse than none, and this one at least runs.
            if (e == 0 && q == 0)
            {
               MFEM_VERIFY(J_F.Height() == SDIM && J_F.Width() == SDIM,
                           "J_F must be dim squared for one equation");
               MFEM_VERIFY(J_u.MaxMaxNorm() == 0.0,
                           "the law depends on the state and cannot be frozen");
            }
            MFEM_ASSERT(J_F.Height() == SDIM && J_F.Width() == SDIM,
                        "J_F must be dim squared for one equation");
            pw[q + NQ * e] = ip.weight * Tr->Weight();
            for (int d = 0; d < SDIM; d++)
               for (int dp = 0; dp < SDIM; dp++)
               {
                  pk[d + SDIM * (dp + SDIM * (q + NQ * e))] = J_F(d, dp);
               }
         }
      }
   }

   const auto d_s = Reshape(sh.Read(), NQ, ND);
   const auto d_w = Reshape(wt.Read(), NQ, NE);
   const auto d_k = Reshape(kk.Read(), SDIM, SDIM, NQ, NE);
   const auto d_u = u_all.Read();
   real_t *d_r = ru_all.ReadWrite();

   const int nd = ND, sd = SDIM, nq = NQ, n = N;

   // One thread per ELEMENT with the quadrature and dof loops inside it. One
   // thread per output ENTRY would need three integer divisions to recover
   // (i, component, element), and this branch has already paid for learning
   // that such arithmetic IS the kernel -- 0.37 s of a 0.95 s loop in
   // ComputeElementsHBatched()'s first draft.
   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      constexpr int MAX_SDIM = 3;
      real_t mu[MAX_SDIM], mF[MAX_SDIM];
      const real_t *u = d_u + n * e;
      real_t *r = d_r + n * e;

      for (int q = 0; q < nq; q++)
      {
         for (int d = 0; d < sd; d++)
         {
            real_t t = 0.;
            for (int i = 0; i < nd; i++) { t += u[d * nd + i] * d_s(q, i); }
            mu[d] = t;
         }
         for (int d = 0; d < sd; d++)
         {
            real_t t = 0.;
            for (int dp = 0; dp < sd; dp++) { t += mu[dp] * d_k(d, dp, q, e); }
            mF[d] = t;
         }
         const real_t w = d_w(q, e);
         for (int d = 0; d < sd; d++)
            for (int i = 0; i < nd; i++)
            {
               // `w * shape(i) * mF` and not `(w * mF) * shape(i)`: the
               // per-element route writes it in this order and floating-point
               // multiplication is not associative, so the other grouping
               // costs the bitwise agreement for nothing.
               r[d * nd + i] += w * d_s(q, i) * mF[d];
            }
      }
   });
}


bool HDGElementDivCanBatch(const FiniteElementSpace &trial_fes,
                           const FiniteElementSpace &test_fes,
                           const Array<BilinearFormIntegrator*> &integs)
{
   if (integs.Size() == 0) { return false; }

   Mesh *mesh = trial_fes.GetMesh();
   const int NE = trial_fes.GetNE();
   if (!mesh || NE == 0) { return false; }
   if (mesh != test_fes.GetMesh()) { return false; }

   // The trial space carries one scalar basis per space dimension, which is
   // what makes the block (test dofs) x (sdim * trial dofs) and what the hat
   // dof mask assumes. An H(div) flux is a different element entirely and
   // takes VectorFEDivergenceIntegrator, which this does not implement.
   if (trial_fes.GetVDim() != mesh->SpaceDimension()) { return false; }
   if (test_fes.GetVDim() != 1) { return false; }

   // One geometry and one order of each space, so one rule; see
   // HDGOneRule(). The rule itself is asked of nothing: GetElementIntRule()
   // always answers, so there is nothing per integrator to refuse on but the
   // kind.
   if (!HDGOneRule(trial_fes) || test_fes.IsVariableOrder()) { return false; }

   for (BilinearFormIntegrator *bfi : integs)
   {
      if (!dynamic_cast<const VectorDivergenceIntegrator*>(bfi)) { return false; }
   }
   return true;
}

void HDGElementDivBatched(const FiniteElementSpace &trial_fes,
                          const FiniteElementSpace &test_fes,
                          const Array<BilinearFormIntegrator*> &integs,
                          Vector &emat)
{
   MFEM_VERIFY(HDGElementDivCanBatch(trial_fes, test_fes, integs),
               "these integrators do not admit the batched divergence "
               "assembly");

   Mesh *mesh = trial_fes.GetMesh();
   const int NE = trial_fes.GetNE();
   const int NDU = trial_fes.GetFE(0)->GetDof();
   const int NDP = test_fes.GetFE(0)->GetDof();
   const int SDIM = mesh->SpaceDimension();
   const int DIM = mesh->Dimension();
   const int W = NDU * SDIM;

   emat.SetSize(NDP * W * NE);
   emat.UseDevice(true);
   emat = 0.;
   if (NE == 0) { return; }

   const FiniteElement &fu0 = *trial_fes.GetFE(0);
   const FiniteElement &fp0 = *test_fes.GetFE(0);

   for (BilinearFormIntegrator *bfi : integs)
   {
      auto *dv = dynamic_cast<const VectorDivergenceIntegrator*>(bfi);

      ElementTransformation *Tr0 = mesh->GetElementTransformation(0);
      const IntegrationRule &ir = dv->GetElementIntRule(fu0, fp0, *Tr0);
      const int NQ = ir.GetNPoints();
      Coefficient *Q = dv->GetCoefficient();
      real_t *d_B = NULL;
      const int ndu = NDU, ndp = NDP, sdim = SDIM, dim = DIM, nq = NQ, w = W;

      // WITHOUT a coefficient, on a VALUE-mapped test space of full dimension
      // -- every Darcy divergence form in the tree -- nothing per element is
      // needed from the host: the trial gradients are a reference table
      // times adj(J), and J comes from HDGElementGeometry, computed wherever
      // the mesh's nodes or vertices are. The host-packed route below it
      // uploaded NE*NQ*NDU*SDIM gradients, 264 MB on meq's enriched flux.
      // A coefficient the device can evaluate at these points (a constant,
      // a GridFunction on this mesh, a quadrature function at this rule, a
      // product of those) is taken here too, at `c = ip.weight * Q` as the
      // host loop below forms it; anything else stays on the host.
      const bool dev_q = Q && HDGCoefficientOnDeviceAt(Q, *mesh, &ir);
      if ((!Q || dev_q) && DIM == SDIM && (DIM == 2 || DIM == 3)
          && fp0.GetMapType() == FiniteElement::VALUE)
      {
         Vector dsh(NQ * NDU * DIM), psh(NQ * NDP), wq(NQ);
         for (Vector *v : {&dsh, &psh, &wq}) { v->UseDevice(true); }
         {
            DenseMatrix dshape(NDU, DIM);
            Vector shape(NDP);
            real_t *pd = dsh.HostWrite(), *pp = psh.HostWrite();
            real_t *pw = wq.HostWrite();
            for (int q = 0; q < NQ; q++)
            {
               const IntegrationPoint &ip = ir.IntPoint(q);
               fu0.CalcDShape(ip, dshape);
               fp0.CalcShape(ip, shape);
               pw[q] = ip.weight;
               for (int d = 0; d < DIM; d++)
                  for (int a = 0; a < NDU; a++)
                  {
                     pd[q + NQ * (a + NDU * d)] = dshape(a, d);
                  }
               for (int i = 0; i < NDP; i++) { pp[q + NQ * i] = shape(i); }
            }
         }
         const HDGElementGeometry geom(*mesh, ir, GeometricFactors::JACOBIANS);
         Vector qv;
         if (dev_q)
         {
            Array<int> els(NE), slot(NE);
            for (int e = 0; e < NE; e++) { els[e] = e; }
            slot = 0;
            HDGEvalCoefficient(*Q, NQ, HDGPointSets(ir, mesh->Dimension()),
                               els, slot, qv);
         }
         const auto d_J = Reshape(geom.J().Read(), NQ, DIM, DIM, NE);
         const auto d_ds = Reshape(dsh.Read(), NQ, NDU, DIM);
         const auto d_ps = Reshape(psh.Read(), NQ, NDP);
         const real_t *d_wq = wq.Read();
         const real_t *d_qv = dev_q ? qv.Read() : nullptr;
         d_B = emat.ReadWrite();

         mfem::forall(NE * ndp * w, [=] MFEM_HOST_DEVICE (int idx)
         {
            const int i = idx % ndp, col = (idx / ndp) % w;
            const int e = idx / (ndp * w);
            const int k = col / ndu, a = col % ndu;
            real_t sum = 0.0;
            for (int q = 0; q < nq; q++)
            {
               // Column k of adj(J), CalcAdjugate()'s expressions.
               real_t g = 0.0;
               if (dim == 2)
               {
                  const real_t J00 = d_J(q, 0, 0, e), J01 = d_J(q, 0, 1, e);
                  const real_t J10 = d_J(q, 1, 0, e), J11 = d_J(q, 1, 1, e);
                  const real_t a0 = (k == 0) ? J11 : -J01;
                  const real_t a1 = (k == 0) ? -J10 : J00;
                  g = d_ds(q, a, 0) * a0 + d_ds(q, a, 1) * a1;
               }
               else
               {
                  // adj(J)(d, k) is the (k, d) cofactor of J.
                  for (int d = 0; d < 3; d++)
                  {
                     const int k1 = (k + 1) % 3, k2 = (k + 2) % 3;
                     const int d1 = (d + 1) % 3, d2 = (d + 2) % 3;
                     const real_t cof = d_J(q, k1, d1, e) * d_J(q, k2, d2, e)
                                        - d_J(q, k1, d2, e) * d_J(q, k2, d1, e);
                     g += d_ds(q, a, d) * cof;
                  }
               }
               const real_t c = d_qv ? (d_wq[q] * d_qv[q + nq * e]) : d_wq[q];
               sum += (c * g) * d_ps(q, i);
            }
            d_B[i + ndp * col + ndp * w * e] += sum;
         });
         continue;
      }

      // The physical gradient of every trial basis function, and the test
      // shape, at every point of every element -- plus one scalar weight.
      // That is all the kernel needs: the divergence of the vector basis
      // function (a, k) is d_k phi_a, so gshape IS the divergence table,
      // which is what DenseMatrix::GradToDiv() says by copying it verbatim.
      Vector gsh(NQ * NDU * SDIM * NE), psh(NQ * NDP * NE), wt(NQ * NE);
      gsh.UseDevice(true);
      psh.UseDevice(true);
      wt = 0.;
      wt.UseDevice(true);

      {
         DenseMatrix dshape(NDU, DIM), gshape(NDU, SDIM), Jadj(DIM, SDIM);
         Vector shape(NDP);
         real_t *pg = gsh.HostWrite(), *pp = psh.HostWrite();
         real_t *pw = wt.HostWrite();

         for (int e = 0; e < NE; e++)
         {
            const FiniteElement &fu = *trial_fes.GetFE(e);
            const FiniteElement &fp = *test_fes.GetFE(e);
            ElementTransformation *Tr = mesh->GetElementTransformation(e);

            for (int q = 0; q < NQ; q++)
            {
               const IntegrationPoint &ip = ir.IntPoint(q);
               Tr->SetIntPoint(&ip);

               fu.CalcDShape(ip, dshape);
               fp.CalcPhysShape(*Tr, shape);
               CalcAdjugate(Tr->Jacobian(), Jadj);
               Mult(dshape, Jadj, gshape);

               real_t c = ip.weight;
               if (DIM != SDIM) { c /= Tr->Weight(); }
               if (Q) { c *= Q->Eval(*Tr, ip); }
               pw[q + NQ * e] += c;

               for (int k = 0; k < SDIM; k++)
                  for (int a = 0; a < NDU; a++)
                  {
                     pg[q + NQ * (a + NDU * (k + SDIM * e))] = gshape(a, k);
                  }
               for (int i = 0; i < NDP; i++)
               {
                  pp[q + NQ * (i + NDP * e)] = shape(i);
               }
            }
         }
      }

      const auto d_g = Reshape(gsh.Read(), NQ, NDU, SDIM, NE);
      const auto d_p = Reshape(psh.Read(), NQ, NDP, NE);
      const auto d_w = Reshape(wt.Read(), NQ, NE);
      d_B = emat.ReadWrite();

      // One thread per entry; see HDGElementMassBatched().
      mfem::forall(NE * ndp * w, [=] MFEM_HOST_DEVICE (int idx)
      {
         const int i = idx % ndp, col = (idx / ndp) % w;
         const int e = idx / (ndp * w);
         const int k = col / ndu, a = col % ndu;
         real_t sum = 0.0;
         for (int q = 0; q < nq; q++)
         {
            sum += (d_w(q, e) * d_g(q, a, k, e)) * d_p(q, i, e);
         }
         d_B[i + ndp * col + ndp * w * e] += sum;
      });
      (void)sdim;
   }
}

bool HDGBdrFaceScatterCanBatch(const FiniteElementSpace &tr_fes,
                               const FiniteElementSpace &el_fes,
                               const Array<BilinearFormIntegrator*> &integs,
                               const std::vector<Array<int>> &face_lists)
{
   if (integs.Size() == 0) { return false; }
   MFEM_ASSERT((size_t)integs.Size() == face_lists.size(), "one list each");
   if (!HDGFaceSpacesCanBatch(tr_fes, el_fes)) { return false; }

   Mesh *mesh = el_fes.GetMesh();
   const int VD = el_fes.GetVDim();
   std::vector<HDGFaceBlock> blocks;
   for (int k = 0; k < integs.Size(); k++)
   {
      if (!HDGFaceBlocksOf(integs[k], VD, blocks)) { return false; }
      for (const HDGFaceBlock &blk : blocks)
      {
         if (auto *d = dynamic_cast<const HDGDiffusionIntegrator*>(blk.bfi))
         {
            const HDGStabilization *st = d->GetStabilization();
            if (st && !st->IsConstant()) { return false; }
         }

         // One rule across this integrator's own face list; see
         // HDGFaceScatterCanBatch(). Elem2 is absent, so the rule takes only
         // Elem1's OrderW() -- but that can still vary element to element.
         // Asked of the first face, for the reason HDGOneRule() gives; the
         // faces are checked to be boundary ones without a transformation.
         if (face_lists[k].Size() == 0) { continue; }
         const int face = face_lists[k][0];
         FaceElementTransformations *ftr =
            mesh->GetFaceElementTransformations(face);
         if (!ftr || ftr->Elem2No >= 0) { return false; }
         const FiniteElement &fe = *el_fes.GetFE(ftr->Elem1No);
         if (!HDGBatchRule(blk.bfi, *tr_fes.GetFaceElement(face), fe, fe, *ftr))
         { return false; }
      }
      for (int fi = 0; fi < face_lists[k].Size(); fi++)
      {
         if (mesh->FaceIsInterior(face_lists[k][fi])) { return false; }
      }
   }
   return true;
}

void HDGBdrFaceScatterBatched(const FiniteElementSpace &tr_fes,
                              const FiniteElementSpace &el_fes,
                              const Array<BilinearFormIntegrator*> &integs,
                              const std::vector<Array<int>> &face_lists,
                              const Array<int> &all_faces,
                              const Array<int> &E_offsets,
                              const Array<int> &H_offsets,
                              const Array<int> &Df_offsets,
                              Vector &E_data, Vector &G_data,
                              Vector &H_data, Vector &Df_data)
{
   MFEM_VERIFY(HDGBdrFaceScatterCanBatch(tr_fes, el_fes, integs, face_lists),
               "these integrators do not admit the batched boundary assembly");

   Mesh *mesh = el_fes.GetMesh();
   if (all_faces.Size() == 0) { return; }

   const int TRD = tr_fes.GetFaceElement(all_faces[0])->GetDof();
   const int ND = el_fes.GetFE(0)->GetDof();
   const int dim = mesh->Dimension();
   // See HDGFaceScatterBatched(): the stored blocks carry the space's vector
   // dimension and a pass writes one equation's diagonal sub-block of them.
   const int VD = el_fes.GetVDim();
   const int NDT = ND * VD, TRDT = TRD * VD;

   {
      // E, G and H over the union of the lists. The per-face route ASSIGNS
      // them with CopyMN, so zeroing here and accumulating below reproduces
      // it; D accumulates in both.
      Array<int> eo(all_faces.Size()), ho(all_faces.Size());
      for (int fi = 0; fi < all_faces.Size(); fi++)
      {
         eo[fi] = E_offsets[all_faces[fi]];
         ho[fi] = H_offsets[all_faces[fi]];
      }
      const int *d_eo = eo.Read(), *d_ho = ho.Read();
      real_t *d_E = E_data.ReadWrite();
      real_t *d_G = G_data.ReadWrite();
      real_t *d_H = H_data.ReadWrite();
      // The whole block, every equation; see HDGFaceScatterBatched().
      const int nd = NDT, trd = TRDT;
      mfem::forall(all_faces.Size(), [=] MFEM_HOST_DEVICE (int f)
      {
         const int e0 = d_eo[f], h0 = d_ho[f];
         for (int j = 0; j < trd; j++)
            for (int i = 0; i < nd; i++)
            {
               d_E[e0 + i + nd * j] = 0.0;
               d_G[e0 + j + trd * i] = 0.0;
            }
         for (int j = 0; j < trd; j++)
            for (int i = 0; i < trd; i++)
            {
               d_H[h0 + i + trd * j] = 0.0;
            }
      });
   }

   std::vector<HDGFaceBlock> blocks;
   for (int k = 0; k < integs.Size(); k++)
   {
      const Array<int> &flist = face_lists[k];
      const int NF = flist.Size();
      if (NF == 0) { continue; }

      MFEM_VERIFY(HDGFaceBlocksOf(integs[k], VD, blocks),
                  "integrator does not resolve into scalar diagonal blocks");
      for (const HDGFaceBlock &blk : blocks)
      {
         const BilinearFormIntegrator *bfi = blk.bfi;
         const int EQ = blk.eq;
         const HDGBatchKind kind = HDGBatchKindOf(bfi);
         auto *dif = dynamic_cast<const HDGDiffusionIntegrator*>(bfi);
         auto *tr_bfi = dynamic_cast<const DGTraceIntegrator*>(bfi);

         const FiniteElement *tr_fe0 = tr_fes.GetFaceElement(flist[0]);
         FaceElementTransformations *ftr0 =
            mesh->GetFaceElementTransformations(flist[0]);
         const FiniteElement &fe0 = *el_fes.GetFE(ftr0->Elem1No);
         const IntegrationRule &ir =
            *HDGBatchRule(bfi, *tr_fe0, fe0, fe0, *ftr0);
         const int NQ = ir.GetNPoints();

         // ZEROED, and not merely sized. Vector(int) does not initialise, the
         // loop below only accumulates into these, and an uninitialised weight
         // is not a crash -- it is a plausible-looking face integral. Measured:
         // the E block of a face whose true weight is exactly zero came back
         // carrying another face's upwinded values, and the answer was 46% out.
         // HDGFaceWeights::Init() does this for the interior kernel; this loop
         // was open-coded and dropped it.
         Vector wd(NQ * NF), we(NQ * NF), wg(NQ * NF), wh(NQ * NF);
         Vector sh, trs(NQ * TRD);
         Array<int> eo(NF), ho(NF), dof(NF), slot(NF);
         wd = 0.;
         we = 0.;
         wg = 0.;
         wh = 0.;
         wd.UseDevice(true);
         we.UseDevice(true);
         wg.UseDevice(true);
         wh.UseDevice(true);
         sh.UseDevice(true);
         trs.UseDevice(true);
         int NSL = NF;

         {
            Vector t(TRD);
            for (int q = 0; q < NQ; q++)
            {
               tr_fe0->CalcShape(ir.IntPoint(q), t);
               for (int i = 0; i < TRD; i++) { trs(q + i * NQ) = t(i); }
            }
         }

         // On the DEVICE where HDGFaceWeightsOnDevice() admits the integrator
         // and the shapes can be tabled: one item per face, side 1, its shapes
         // from one table per (local face, orientation) slot and its weight
         // from the element maps. Otherwise per face on the host, below, with
         // each face its own slot.
         const bool dev_w =
            kind == HDGBatchKind::Diffusion
            && el_fes.GetFE(0)->GetMapType() == FiniteElement::VALUE
            && HDGFaceWeightsOnDevice(*dif, el_fes);
         if (dev_w)
         {
            Array<int> sides(NF);
            sides = 0;
            HDGSideTables tab;
            HDGBuildSideTables(*mesh, el_fes, flist, sides, ir, tab);
            for (int fi = 0; fi < NF; fi++)
            {
               eo[fi] = E_offsets[flist[fi]];
               ho[fi] = H_offsets[flist[fi]];
               dof[fi] = Df_offsets[tab.el[fi]];
            }
            slot = tab.slot;
            NSL = tab.nslot;
            sh = tab.sref;
            Array<int> item_face(NF);
            for (int fi = 0; fi < NF; fi++) { item_face[fi] = fi; }
            const HDGSideMaps maps(*mesh, ir, tab.eip, flist);
            Vector wi;
            HDGFaceWeightsDevice(*dif, maps, ir, tab.eip, item_face, tab.el,
                                 tab.slot, wi);
            // One weight for all four, as below.
            wd = wi;
            we = wi;
            wg = wi;
            wh = wi;
         }
         else
         {
            sh.SetSize(NQ * ND * NF);
            for (int fi = 0; fi < NF; fi++) { slot[fi] = fi; }

            Vector nor(dim), vu(dim), nh(dim), ni(dim), sv(ND);
            DenseMatrix mq(dim);
            real_t *pd = wd.HostWrite(), *pe = we.HostWrite();
            real_t *pg = wg.HostWrite(), *ph = wh.HostWrite();
            real_t *ps = sh.HostWrite();

            for (int fi = 0; fi < NF; fi++)
            {
               const int face = flist[fi];
               FaceElementTransformations *ftr =
                  mesh->GetFaceElementTransformations(face);
               const FiniteElement &fe = *el_fes.GetFE(ftr->Elem1No);
               eo[fi] = E_offsets[face];
               ho[fi] = H_offsets[face];
               dof[fi] = Df_offsets[ftr->Elem1No];

               for (int q = 0; q < NQ; q++)
               {
                  const IntegrationPoint &ip = ir.IntPoint(q);
                  ftr->SetAllIntPoints(&ip);
                  const IntegrationPoint &eip1 = ftr->GetElement1IntPoint();

                  if (dim == 1) { nor(0) = 2 * eip1.x - 1.0; }
                  else { CalcOrtho(ftr->Jacobian(), nor); }

                  fe.CalcPhysShape(*ftr->Elem1, sv);
                  for (int i = 0; i < ND; i++)
                  {
                     ps[q + NQ * (i + ND * fi)] = sv(i);
                  }

                  const int o = q + fi * NQ;
                  if (kind == HDGBatchKind::Diffusion)
                  {
                     real_t un = 0.;
                     if (VectorCoefficient *v = dif->GetVelocity())
                     {
                        v->Eval(vu, *ftr->Elem1, eip1);
                        un = HDGSnapNormalVelocity(vu * nor, vu, nor);
                     }
                     const real_t un_raw = un;
                     real_t a, b;
                     if (un != 0.)
                     {
                        un /= std::fabs(un);
                        a = 0.5 * dif->GetAlpha() * un;
                        b = dif->GetBeta() * std::fabs(un);
                     }
                     else { a = 0.; b = dif->GetBeta(); }

                     Coefficient *Q = dif->GetCoefficient();
                     MatrixCoefficient *MQ = dif->GetMatrixCoefficient();
                     const real_t wn = ip.weight / ftr->Elem1->Weight();
                     if (!MQ)
                     {
                        ni.Set(Q ? (wn * Q->Eval(*ftr->Elem1, eip1)) : wn, nor);
                     }
                     else
                     {
                        nh.Set(wn, nor);
                        MQ->Eval(mq, *ftr->Elem1, eip1);
                        mq.MultTranspose(nh, ni);
                     }
                     const real_t wq1 = ni * nor;
                     const real_t face_w = ip.weight * nor.Norml2();
                     const real_t w1 = dif->EvalStabilization(
                                          wq1, b + a, un_raw, face_w, 0., 0., *ftr->Elem1);
                     // One weight for all four: the trace block takes side 1's
                     // alone, side 2 being absent.
                     pd[o] += w1;  pe[o] += w1;  pg[o] += w1;  ph[o] += w1;
                  }
                  else
                  {
                     tr_bfi->GetVelocity()->Eval(vu, *ftr->Elem1, eip1);
                     const real_t un = HDGSnapNormalVelocity(vu * nor, vu, nor);
                     const real_t alpha = tr_bfi->GetAlpha();
                     if (kind == HDGBatchKind::ConvCentered)
                     {
                        const real_t a = alpha * un, b = std::fabs(alpha * un);
                        pd[o] += ip.weight * b;
                        pg[o] += ip.weight * b;
                        pe[o] += ip.weight * (b - a);
                        // b and not 2b: the centred form halves its trace term
                        // at a boundary, where the upwinded one does not.
                        ph[o] += ip.weight * b;
                     }
                     else
                     {
                        const real_t a = 0.5 * alpha * un;
                        const real_t b = tr_bfi->GetBeta() * std::fabs(un);
                        pd[o] += ip.weight * (b + a);
                        pg[o] += ip.weight * (b + a);
                        pe[o] += ip.weight * (b - a);
                        // 2b even here -- "this term must be non-zero at the
                        // boundary for stability reasons, so the advective part
                        // is intentionally dropped", says the per-face routine.
                        ph[o] += ip.weight * 2. * b;
                     }
                  }
               }
            }
         }

         // Coloured, so that each element's faces add into its D in a fixed
         // order; see HDGFaceColours(). Before any device read of the keys:
         // a host read after one faults under Device("debug").
         Array<int> c_order, c_offs;
         HDGFaceColours(NF, 1, dof, c_order, c_offs);

         const auto d_wd = Reshape(wd.Read(), NQ, NF);
         const auto d_we = Reshape(we.Read(), NQ, NF);
         const auto d_wg = Reshape(wg.Read(), NQ, NF);
         const auto d_wh = Reshape(wh.Read(), NQ, NF);
         const auto d_s = Reshape(sh.Read(), NQ, ND, NSL);
         const auto d_tr = Reshape(trs.Read(), NQ, TRD);
         const int *d_eo = eo.Read(), *d_ho = ho.Read(), *d_do = dof.Read();
         const int *d_sl = slot.Read();

         real_t *d_E = E_data.ReadWrite();
         real_t *d_G = G_data.ReadWrite();
         real_t *d_H = H_data.ReadWrite();
         real_t *d_D = Df_data.ReadWrite();

         const int nd = ND, trd = TRD, nq = NQ;
         const int ndt = NDT, trdt = TRDT;
         const int roff = EQ * ND, toff = EQ * TRD;

         HDGForallColoured(c_order, c_offs, [=] MFEM_HOST_DEVICE (int f)
         {
            const int e0 = d_eo[f], h0 = d_ho[f], o1 = d_do[f];
            const int c = d_sl[f];

            for (int q = 0; q < nq; q++)
            {
               const real_t ad = d_wd(q, f), ae = d_we(q, f);
               const real_t ag = d_wg(q, f), ah = d_wh(q, f);

               for (int i = 0; i < nd; i++)
               {
                  const real_t si = d_s(q, i, c);
                  const int ri = roff + i;
                  // Two boundary faces of one element collide in D -- any
                  // corner element has them -- so they are coloured apart, as
                  // on the interior, and this is a plain, ordered sum.
                  for (int j = 0; j < nd; j++)
                  {
                     d_D[o1 + ri + ndt * (roff + j)] += ad * si * d_s(q, j, c);
                  }
                  for (int j = 0; j < trd; j++)
                  {
                     const real_t t = d_tr(q, j);
                     const int tj = toff + j;
                     d_E[e0 + ri + ndt * tj] -= ae * si * t;
                     d_G[e0 + tj + trdt * ri] += ag * t * si;
                  }
               }

               for (int i = 0; i < trd; i++)
               {
                  const real_t t = ah * d_tr(q, i);
                  for (int j = 0; j < trd; j++)
                  {
                     d_H[h0 + (toff + i) + trdt * (toff + j)] -= t * d_tr(q, j);
                  }
               }
            }
         });
      }
   }
}

#ifdef MFEM_USE_MPI

bool HDGSharedFaceScatterCanBatch(const FiniteElementSpace &tr_fes,
                                  const FiniteElementSpace &el_fes,
                                  ParMesh &pmesh,
                                  const Array<BilinearFormIntegrator*> &integs,
                                  const Array<int> &face_list)
{
   if (integs.Size() == 0) { return false; }
   if (!HDGFaceSpacesCanBatch(tr_fes, el_fes)) { return false; }
   if (face_list.Size() == 0) { return true; }

   const int VD = el_fes.GetVDim();
   std::vector<HDGFaceBlock> blocks;
   for (BilinearFormIntegrator *bfi : integs)
   {
      if (!HDGFaceBlocksOf(bfi, VD, blocks)) { return false; }
      for (const HDGFaceBlock &blk : blocks)
      {
         // A state dependent stabilization is not a bilinear form at all; the
         // per-face routine refuses it too.
         if (auto *d = dynamic_cast<const HDGDiffusionIntegrator*>(blk.bfi))
         {
            const HDGStabilization *st = d->GetStabilization();
            if (st && !st->IsConstant()) { return false; }
         }

         // ONE rule across the shared list, PER BLOCK, and taken from the
         // ONE-SIDED accessor because that is what the routine this replaces
         // calls. See HDGSharedFaceScatterBatched().
         const IntegrationRule *ir0 = NULL;
         for (int fi = 0; fi < face_list.Size(); fi++)
         {
            const int face = face_list[fi];
            if (!pmesh.FaceIsTrueInterior(face)) { return false; }
            FaceElementTransformations *ftr =
               pmesh.GetSharedFaceTransformationsByLocalIndex(face);
            if (!ftr) { return false; }
            const IntegrationRule *ir =
               HDGBatchSideRule(blk.bfi, 0, *tr_fes.GetFaceElement(face),
                                *el_fes.GetFE(ftr->Elem1No), *ftr);
            if (!ir) { return false; }
            if (!ir0) { ir0 = ir; }
            else if (ir != ir0) { return false; }
         }
      }
   }
   return true;
}

void HDGSharedFaceScatterBatched(const FiniteElementSpace &tr_fes,
                                 const FiniteElementSpace &el_fes,
                                 ParMesh &pmesh,
                                 const Array<BilinearFormIntegrator*> &integs,
                                 const Array<int> &face_list,
                                 const Array<int> &E_offsets,
                                 const Array<int> &H_offsets,
                                 const Array<int> &Df_offsets,
                                 Vector &E_data, Vector &G_data,
                                 Vector &H_data, Vector &Df_data)
{
   MFEM_VERIFY(HDGSharedFaceScatterCanBatch(tr_fes, el_fes, pmesh, integs,
                                            face_list),
               "these integrators do not admit the batched shared-face "
               "assembly");

   const int NF = face_list.Size();
   if (NF == 0) { return; }

   const int TRD = tr_fes.GetFaceElement(face_list[0])->GetDof();
   const int ND = el_fes.GetFE(0)->GetDof();
   const int dim = pmesh.Dimension();
   // See HDGFaceScatterBatched(): the stored blocks carry the space's vector
   // dimension and a pass writes one equation's diagonal sub-block of them.
   const int VD = el_fes.GetVDim();
   const int NDT = ND * VD, TRDT = TRD * VD;

   {
      // E, G and H, zeroed once. The stored E and G of a shared face are
      // ONE-SIDED -- AllocEG() sizes a face from its local elements alone and
      // a shared face has one -- so this is the boundary kernel's zero pass
      // and not the interior one's, which has a second side to clear.
      Array<int> eo(NF), ho(NF);
      for (int fi = 0; fi < NF; fi++)
      {
         eo[fi] = E_offsets[face_list[fi]];
         ho[fi] = H_offsets[face_list[fi]];
      }
      const int *d_eo = eo.Read(), *d_ho = ho.Read();
      real_t *d_E = E_data.ReadWrite();
      real_t *d_G = G_data.ReadWrite();
      real_t *d_H = H_data.ReadWrite();
      const int nd = NDT, trd = TRDT;
      mfem::forall(NF, [=] MFEM_HOST_DEVICE (int f)
      {
         const int e0 = d_eo[f], h0 = d_ho[f];
         for (int j = 0; j < trd; j++)
            for (int i = 0; i < nd; i++)
            {
               d_E[e0 + i + nd * j] = 0.0;
               d_G[e0 + j + trd * i] = 0.0;
            }
         for (int j = 0; j < trd; j++)
            for (int i = 0; i < trd; i++)
            {
               d_H[h0 + i + trd * j] = 0.0;
            }
      });
   }

   std::vector<HDGFaceBlock> blocks;
   for (BilinearFormIntegrator *bfi_v : integs)
   {
      MFEM_VERIFY(HDGFaceBlocksOf(bfi_v, VD, blocks),
                  "integrator does not resolve into scalar diagonal blocks");
      for (const HDGFaceBlock &blk : blocks)
      {
         const BilinearFormIntegrator *bfi = blk.bfi;
         const int EQ = blk.eq;
         const HDGBatchKind kind = HDGBatchKindOf(bfi);
         auto *dif = dynamic_cast<const HDGDiffusionIntegrator*>(bfi);
         auto *tr_bfi = dynamic_cast<const DGTraceIntegrator*>(bfi);

         const FiniteElement *tr_fe0 = tr_fes.GetFaceElement(face_list[0]);
         FaceElementTransformations *ftr0 =
            pmesh.GetSharedFaceTransformationsByLocalIndex(face_list[0]);
         const IntegrationRule &ir =
            *HDGBatchSideRule(bfi, 0, *tr_fe0, *el_fes.GetFE(ftr0->Elem1No),
                              *ftr0);
         const int NQ = ir.GetNPoints();

         // Zeroed as well as sized; Vector(int) does not initialise and these
         // are accumulated into. The boundary kernel's own comment records
         // what an uninitialised weight looked like: a plausible face integral
         // and an answer 46% out.
         Vector wd(NQ * NF), we(NQ * NF), wg(NQ * NF), wh(NQ * NF);
         Vector sh(NQ * ND * NF), trs(NQ * TRD);
         Array<int> eo(NF), ho(NF), dof(NF);
         wd = 0.;
         we = 0.;
         wg = 0.;
         wh = 0.;
         wd.UseDevice(true);
         we.UseDevice(true);
         wg.UseDevice(true);
         wh.UseDevice(true);
         sh.UseDevice(true);
         trs.UseDevice(true);

         {
            Vector t(TRD);
            for (int q = 0; q < NQ; q++)
            {
               tr_fe0->CalcShape(ir.IntPoint(q), t);
               for (int i = 0; i < TRD; i++) { trs(q + i * NQ) = t(i); }
            }
         }

         {
            Vector nor(dim), vu(dim), nh(dim), ni(dim), sv(ND);
            DenseMatrix mq(dim);
            // Caller-allocated, for the reason at the call below.
            FaceElementTransformations ws_face;
            IsoparametricTransformation ws_e1, ws_e2;
            real_t *pd = wd.HostWrite(), *pe = we.HostWrite();
            real_t *pg = wg.HostWrite(), *ph = wh.HostWrite();
            real_t *ps = sh.HostWrite();

            for (int fi = 0; fi < NF; fi++)
            {
               const int face = face_list[fi];
               // CALLER-ALLOCATED, and that is not a preference: the
               // no-argument overload returns a pointer into the ParMesh's ONE
               // cached FaceElementTransformations, so a second call would
               // move the first face's geometry underneath this loop. The
               // interior kernel makes the same point about
               // Mesh::GetElementTransformation().
               pmesh.GetSharedFaceTransformationsByLocalIndex(face, ws_face,
                                                              ws_e1, ws_e2);
               FaceElementTransformations *ftr = &ws_face;
               const FiniteElement &fe = *el_fes.GetFE(ftr->Elem1No);
               eo[fi] = E_offsets[face];
               ho[fi] = H_offsets[face];
               dof[fi] = Df_offsets[ftr->Elem1No];

               for (int q = 0; q < NQ; q++)
               {
                  const IntegrationPoint &ip = ir.IntPoint(q);
                  ftr->SetAllIntPoints(&ip);
                  const IntegrationPoint &eip1 = ftr->GetElement1IntPoint();

                  if (dim == 1) { nor(0) = 2 * eip1.x - 1.0; }
                  else { CalcOrtho(ftr->Jacobian(), nor); }

                  fe.CalcPhysShape(*ftr->Elem1, sv);
                  for (int i = 0; i < ND; i++)
                  {
                     ps[q + NQ * (i + ND * fi)] = sv(i);
                  }

                  const int o = q + fi * NQ;
                  if (kind == HDGBatchKind::Diffusion)
                  {
                     real_t un = 0.;
                     if (VectorCoefficient *v = dif->GetVelocity())
                     {
                        v->Eval(vu, *ftr->Elem1, eip1);
                        un = HDGSnapNormalVelocity(vu * nor, vu, nor);
                     }
                     const real_t un_raw = un;
                     real_t a, b;
                     if (un != 0.)
                     {
                        un /= std::fabs(un);
                        a = 0.5 * dif->GetAlpha() * un;
                        b = dif->GetBeta() * std::fabs(un);
                     }
                     else { a = 0.; b = dif->GetBeta(); }

                     Coefficient *Q = dif->GetCoefficient();
                     MatrixCoefficient *MQ = dif->GetMatrixCoefficient();
                     const real_t wn = ip.weight / ftr->Elem1->Weight();
                     if (!MQ)
                     {
                        ni.Set(Q ? (wn * Q->Eval(*ftr->Elem1, eip1)) : wn, nor);
                     }
                     else
                     {
                        nh.Set(wn, nor);
                        MQ->Eval(mq, *ftr->Elem1, eip1);
                        mq.MultTranspose(nh, ni);
                     }
                     const real_t wq1 = ni * nor;
                     const real_t face_w = ip.weight * nor.Norml2();
                     const real_t w1 = dif->EvalStabilization(
                                          wq1, b + a, un_raw, face_w, 0., 0., *ftr->Elem1);
                     // One weight for all four, the diffusion form's one-sided
                     // routine writing side 1's stabilization into every block
                     // -- which is the BOUNDARY kernel's arithmetic exactly.
                     // The other rank supplies the trace row's other half from
                     // its own element, and the two sum to the interior
                     // kernel's w1 + w2 under the global assembly.
                     pd[o] += w1;  pe[o] += w1;  pg[o] += w1;  ph[o] += w1;
                  }
                  else
                  {
                     tr_bfi->GetVelocity()->Eval(vu, *ftr->Elem1, eip1);
                     const real_t un = HDGSnapNormalVelocity(vu * nor, vu, nor);
                     const real_t alpha = tr_bfi->GetAlpha();
                     if (kind == HDGBatchKind::ConvCentered)
                     {
                        const real_t a = alpha * un, b = std::fabs(alpha * un);
                        pd[o] += ip.weight * b;
                        pg[o] += ip.weight * b;
                        pe[o] += ip.weight * (b - a);
                        // **(b - a), where the BOUNDARY kernel takes b and the
                        // interior one takes 2b.** The one-sided routine
                        // branches on Trans.Elem2No, and a shared face has one
                        // -- the neighbour's shifted index -- so it is the
                        // interior expression that fires, halved. The advective
                        // part is dropped only where there is genuinely no
                        // second element, and a partition boundary is not that.
                        ph[o] += ip.weight * (b - a);
                     }
                     else
                     {
                        const real_t a = 0.5 * alpha * un;
                        const real_t b = tr_bfi->GetBeta() * std::fabs(un);
                        pd[o] += ip.weight * (b + a);
                        pg[o] += ip.weight * (b + a);
                        pe[o] += ip.weight * (b - a);
                        // (b - a) and not 2b, for the reason above. The other
                        // rank's own pass sees the opposite normal and so
                        // contributes (b + a); the two sum to the interior
                        // kernel's wp + wm on the trace row they share.
                        ph[o] += ip.weight * (b - a);
                     }
                  }
               }
            }
         }

         // Coloured, so that each element's faces add into its D in a fixed
         // order; see HDGFaceColours(). Before any device read of the keys:
         // a host read after one faults under Device("debug").
         Array<int> c_order, c_offs;
         HDGFaceColours(NF, 1, dof, c_order, c_offs);

         const auto d_wd = Reshape(wd.Read(), NQ, NF);
         const auto d_we = Reshape(we.Read(), NQ, NF);
         const auto d_wg = Reshape(wg.Read(), NQ, NF);
         const auto d_wh = Reshape(wh.Read(), NQ, NF);
         const auto d_s = Reshape(sh.Read(), NQ, ND, NF);
         const auto d_tr = Reshape(trs.Read(), NQ, TRD);
         const int *d_eo = eo.Read(), *d_ho = ho.Read(), *d_do = dof.Read();

         real_t *d_E = E_data.ReadWrite();
         real_t *d_G = G_data.ReadWrite();
         real_t *d_H = H_data.ReadWrite();
         real_t *d_D = Df_data.ReadWrite();

         const int nd = ND, trd = TRD, nq = NQ;
         const int ndt = NDT, trdt = TRDT;
         const int roff = EQ * ND, toff = EQ * TRD;

         HDGForallColoured(c_order, c_offs, [=] MFEM_HOST_DEVICE (int f)
         {
            const int e0 = d_eo[f], h0 = d_ho[f], o1 = d_do[f];

            for (int q = 0; q < nq; q++)
            {
               const real_t ad = d_wd(q, f), ae = d_we(q, f);
               const real_t ag = d_wg(q, f), ah = d_wh(q, f);

               for (int i = 0; i < nd; i++)
               {
                  const real_t si = d_s(q, i, f);
                  const int ri = roff + i;
                  // Two shared faces of one element collide in D -- a corner
                  // element of a partition has them -- so they are coloured
                  // apart, as on the interior; D is accumulated into by the
                  // interior and boundary passes as well, in that fixed order.
                  for (int j = 0; j < nd; j++)
                  {
                     d_D[o1 + ri + ndt * (roff + j)] += ad * si * d_s(q, j, f);
                  }
                  for (int j = 0; j < trd; j++)
                  {
                     const real_t t = d_tr(q, j);
                     const int tj = toff + j;
                     d_E[e0 + ri + ndt * tj] -= ae * si * t;
                     d_G[e0 + tj + trdt * ri] += ag * t * si;
                  }
               }

               for (int i = 0; i < trd; i++)
               {
                  const real_t t = ah * d_tr(q, i);
                  for (int j = 0; j < trd; j++)
                  {
                     d_H[h0 + (toff + i) + trdt * (toff + j)] -= t * d_tr(q, j);
                  }
               }
            }
         });
      }
   }
}

#endif // MFEM_USE_MPI

void HDGDiffusionFaceScatterBatched(const FiniteElementSpace &tr_fes,
                                    const FiniteElementSpace &el_fes,
                                    Coefficient *Q, real_t beta,
                                    const HDGStabilization *stab,
                                    const Array<int> &face_list,
                                    const Array<int> &E_offsets,
                                    const Array<int> &H_offsets,
                                    const Array<int> &Df_offsets,
                                    Vector &E_data, Vector &G_data,
                                    Vector &H_data, Vector &Df_data)
{
   MFEM_VERIFY(HDGDiffusionFaceMatricesCanBatch(tr_fes, el_fes),
               "the spaces do not admit the batched face assembly");
   MFEM_VERIFY(!stab || stab->IsConstant(),
               "a state dependent stabilization makes the face term nonlinear");

   Mesh *mesh = el_fes.GetMesh();
   const int NF = face_list.Size();
   if (NF == 0) { return; }

   const FiniteElement *tr_fe0 = tr_fes.GetFaceElement(face_list[0]);
   const int TRD = tr_fe0->GetDof();
   const int ND = el_fes.GetFE(0)->GetDof();

   const int order = 2 * std::max(el_fes.GetFE(0)->GetOrder(),
                                  tr_fe0->GetOrder());
   FaceElementTransformations *ftr0 =
      mesh->GetInteriorFaceTransformations(face_list[0]);
   MFEM_VERIFY(ftr0, "no interior face transformation");
   const IntegrationRule &ir = IntRules.Get(ftr0->GetGeometryType(), order);
   const int NQ = ir.GetNPoints();

   // Same host precompute as the dense form; see the note there on what it
   // would take to remove it.
   Vector w1(NQ * NF), w2(NQ * NF);
   Vector sh1(NQ * ND * NF), sh2(NQ * ND * NF);
   Vector trs(NQ * TRD);
   Array<int> eo(NF), ho(NF), d1(NF), d2(NF);
   w1.UseDevice(true);
   w2.UseDevice(true);
   sh1.UseDevice(true);
   sh2.UseDevice(true);
   trs.UseDevice(true);

   {
      Vector t(TRD);
      for (int q = 0; q < NQ; q++)
      {
         tr_fe0->CalcShape(ir.IntPoint(q), t);
         for (int i = 0; i < TRD; i++) { trs(q + i * NQ) = t(i); }
      }
   }

   {
      const int dim = mesh->Dimension();
      Vector nor(dim), s1(ND), s2(ND);
      real_t *pw1 = w1.HostWrite(), *pw2 = w2.HostWrite();
      real_t *ps1 = sh1.HostWrite(), *ps2 = sh2.HostWrite();

      for (int fi = 0; fi < NF; fi++)
      {
         const int face = face_list[fi];
         FaceElementTransformations *ftr =
            mesh->GetInteriorFaceTransformations(face);
         const FiniteElement &e1 = *el_fes.GetFE(ftr->Elem1No);
         const FiniteElement &e2 = *el_fes.GetFE(ftr->Elem2No);
         eo[fi] = E_offsets[face];
         ho[fi] = H_offsets[face];
         d1[fi] = Df_offsets[ftr->Elem1No];
         d2[fi] = Df_offsets[ftr->Elem2No];

         for (int q = 0; q < NQ; q++)
         {
            const IntegrationPoint &ip = ir.IntPoint(q);
            ftr->SetAllIntPoints(&ip);
            const IntegrationPoint &eip1 = ftr->GetElement1IntPoint();
            const IntegrationPoint &eip2 = ftr->GetElement2IntPoint();

            if (dim == 1) { nor(0) = 2 * eip1.x - 1.0; }
            else { CalcOrtho(ftr->Jacobian(), nor); }

            e1.CalcPhysShape(*ftr->Elem1, s1);
            e2.CalcPhysShape(*ftr->Elem2, s2);

            const real_t nn = nor * nor;
            const real_t face_w = ip.weight * nor.Norml2();
            real_t wn1 = ip.weight / ftr->Elem1->Weight();
            if (Q) { wn1 *= Q->Eval(*ftr->Elem1, eip1); }
            real_t wn2 = ip.weight / ftr->Elem2->Weight();
            if (Q) { wn2 *= Q->Eval(*ftr->Elem2, eip2); }
            const real_t wq1 = wn1 * nn, wq2 = wn2 * nn;
            pw1[q + fi * NQ] = stab
                               ? face_w * stab->Eval((face_w != 0.) ? (wq1 * beta / face_w) : 0.,
                                                     0., 0., 0., *ftr->Elem1)
                               : wq1 * beta;
            pw2[q + fi * NQ] = stab
                               ? face_w * stab->Eval((face_w != 0.) ? (wq2 * beta / face_w) : 0.,
                                                     0., 0., 0., *ftr->Elem2)
                               : wq2 * beta;
            for (int i = 0; i < ND; i++)
            {
               ps1[q + NQ * (i + ND * fi)] = s1(i);
               ps2[q + NQ * (i + ND * fi)] = s2(i);
            }
         }
      }
   }

   // Coloured, so that each element's faces add into its D in a fixed order;
   // see HDGFaceColours(). Before any device read of the keys: a host read
   // after one faults under Device("debug").
   Array<int> keys(2 * NF), c_order, c_offs;
   {
      const int *h1 = d1.HostRead(), *h2 = d2.HostRead();
      for (int f = 0; f < NF; f++) { keys[2*f] = h1[f]; keys[2*f+1] = h2[f]; }
   }
   HDGFaceColours(NF, 2, keys, c_order, c_offs);

   const auto d_w1 = Reshape(w1.Read(), NQ, NF);
   const auto d_w2 = Reshape(w2.Read(), NQ, NF);
   const auto d_s1 = Reshape(sh1.Read(), NQ, ND, NF);
   const auto d_s2 = Reshape(sh2.Read(), NQ, ND, NF);
   const auto d_tr = Reshape(trs.Read(), NQ, TRD);
   const int *d_eo = eo.Read(), *d_ho = ho.Read();
   const int *d_d1 = d1.Read(), *d_d2 = d2.Read();

   real_t *d_E = E_data.ReadWrite();
   real_t *d_G = G_data.ReadWrite();
   real_t *d_H = H_data.ReadWrite();
   real_t *d_D = Df_data.ReadWrite();

   const int nd = ND, trd = TRD, nq = NQ;

   HDGForallColoured(c_order, c_offs, [=] MFEM_HOST_DEVICE (int f)
   {
      const int e0 = d_eo[f], h0 = d_ho[f];
      const int o1 = d_d1[f], o2 = d_d2[f];
      const int e2off = e0 + trd * nd;      // side 2 follows side 1

      // E, G and H belong to this face alone: overwrite, no atomics.
      for (int j = 0; j < trd; j++)
         for (int i = 0; i < nd; i++)
         {
            d_E[e0 + i + nd * j] = 0.0;
            d_E[e2off + i + nd * j] = 0.0;
            d_G[e0 + j + trd * i] = 0.0;
            d_G[e2off + j + trd * i] = 0.0;
         }
      for (int j = 0; j < trd; j++)
         for (int i = 0; i < trd; i++)
         {
            d_H[h0 + i + trd * j] = 0.0;
         }

      for (int q = 0; q < nq; q++)
      {
         const real_t a1 = d_w1(q, f), a2 = d_w2(q, f);

         for (int i = 0; i < nd; i++)
         {
            const real_t b1 = a1 * d_s1(q, i, f);
            const real_t b2 = a2 * d_s2(q, i, f);

            // D accumulates per ELEMENT, and two faces of one element would
            // collide; the colouring keeps them in different launches, so
            // this is a plain, ordered sum.
            for (int j = 0; j < nd; j++)
            {
               d_D[o1 + i + nd * j] += b1 * d_s1(q, j, f);
               d_D[o2 + i + nd * j] += b2 * d_s2(q, j, f);
            }
            for (int j = 0; j < trd; j++)
            {
               const real_t e1v = b1 * d_tr(q, j);
               const real_t e2v = b2 * d_tr(q, j);
               d_E[e0 + i + nd * j]    -= e1v;
               d_E[e2off + i + nd * j] -= e2v;
               d_G[e0 + j + trd * i]    += e1v;
               d_G[e2off + j + trd * i] += e2v;
            }
         }

         const real_t aa = a1 + a2;
         for (int i = 0; i < trd; i++)
         {
            const real_t t = aa * d_tr(q, i);
            for (int j = 0; j < trd; j++)
            {
               d_H[h0 + i + trd * j] -= t * d_tr(q, j);
            }
         }
      }
   });
}


namespace
{

/// What HDGNLFaceGradScatterBatched() knows how to weigh.
enum class HDGNLGradKind { Unsupported, Diffusion, MixedConduction, Hyperbolic };

HDGNLGradKind HDGNLGradKindOf(const NonlinearFormIntegrator *nlfi)
{
   if (dynamic_cast<const HDGDiffusionIntegrator*>(nlfi))
   {
      // A state-dependent stabilization included: both passes weigh it at
      // the point's own state, the gradient through
      // HDGDiffusionIntegrator::EvalStabilizationGrad() -- s + d1s*jump and
      // -s + d2s*jump rather than +w and -w. It was refused while nothing in
      // the tree installed one; meq's reaction-following tau does.
      return HDGNLGradKind::Diffusion;
   }
   if (dynamic_cast<const HyperbolicFormIntegrator*>(nlfi))
   { return HDGNLGradKind::Hyperbolic; }
   return HDGNLGradKind::Unsupported;
}

HDGNLGradKind HDGNLGradKindOf(const BlockNonlinearFormIntegrator *nlfi)
{
   if (dynamic_cast<const MixedConductionNLFIntegrator*>(nlfi))
   { return HDGNLGradKind::MixedConduction; }
   return HDGNLGradKind::Unsupported;
}

/// The one-sided rule @a nlfi integrates this pair at, asked of it.
const IntegrationRule *HDGNLGradRule(const NonlinearFormIntegrator *nlfi,
                                     const FiniteElement &tr_fe,
                                     const FiniteElement &el_fe,
                                     const FiniteElement *fl_fe,
                                     FaceElementTransformations &ftr)
{
   MFEM_CONTRACT_VAR(fl_fe);
   if (auto *d = dynamic_cast<const HDGDiffusionIntegrator*>(nlfi))
   {
      if (const IntegrationRule *ir = d->GetIntRule()) { return ir; }
      return &d->GetHDGFaceIntRule(tr_fe, el_fe, ftr);
   }
   if (auto *h = dynamic_cast<const HyperbolicFormIntegrator*>(nlfi))
   { return &h->GetHDGFaceIntRule(tr_fe, el_fe, ftr); }
   return NULL;
}

const IntegrationRule *HDGNLGradRule(const BlockNonlinearFormIntegrator *nlfi,
                                     const FiniteElement &tr_fe,
                                     const FiniteElement &el_fe,
                                     const FiniteElement *fl_fe,
                                     FaceElementTransformations &ftr)
{
   if (auto *m = dynamic_cast<const MixedConductionNLFIntegrator*>(nlfi))
   {
      if (!fl_fe) { return NULL; }
      return &m->GetHDGFaceIntRule(*fl_fe, el_fe, ftr);
   }
   return NULL;
}

/// The geometry, dof-count and space conditions the kernel needs.
/** @brief Where a batched face pass gets its transformations, and how many
    PAIRS one face of its list contributes.

    Two sources rather than two kernels, and the reason is arithmetic: a
    shared face is one-sided from this rank -- a local Elem1, no local Elem2 --
    so it contributes ONE pair where an interior face contributes two, and
    Mesh::GetInteriorFaceTransformations() returns NULL for it because
    Mesh::FaceIsInterior() is `Elem2No >= 0`. Nothing else about the two
    passes differs: the weights are the one-sided routines' either way, the
    destinations are caller-supplied per pair, and the side-2 arithmetic is
    reached only through the side loop this bounds. Duplicating the two
    kernels for the shared case would have been six hundred lines of near
    copy, and the copy is where the two would then have parted company.

    The transformation pointer is the mesh's own cached object in both cases
    and so must be consumed before the next call, which is what every caller
    here does. */
struct HDGFacePairSource
{
   Mesh *mesh;
#ifdef MFEM_USE_MPI
   ParMesh *pmesh;
   HDGFacePairSource(Mesh *m, ParMesh *pm) : mesh(m), pmesh(pm) { }
   int NumSides() const { return pmesh ? 1 : 2; }
   FaceElementTransformations *Get(int face) const
   {
      if (pmesh)
      {
         return pmesh->FaceIsTrueInterior(face)
                ? pmesh->GetSharedFaceTransformationsByLocalIndex(face) : NULL;
      }
      return mesh->GetInteriorFaceTransformations(face);
   }
#else
   HDGFacePairSource(Mesh *m, ParMesh *) : mesh(m) { }
   int NumSides() const { return 2; }
   FaceElementTransformations *Get(int face) const
   { return mesh->GetInteriorFaceTransformations(face); }
#endif
};

bool HDGNLFaceGradGeometryOK(const FiniteElementSpace &tr_fes,
                             const FiniteElementSpace &el_fes,
                             const Array<int> &face_list,
                             int &ND, int &TRD)
{
   const Mesh *mesh = el_fes.GetMesh();
   if (!mesh || mesh->GetNE() == 0) { return false; }
   if (mesh->Nonconforming()) { return false; }
   // The weight precompute sizes its normal by Dimension(); an embedded mesh
   // needs SpaceDimension() and is refused rather than mis-sized.
   if (mesh->Dimension() != mesh->SpaceDimension()) { return false; }
   if (!dynamic_cast<const DG_Interface_FECollection*>(tr_fes.FEColl()))
   { return false; }
   if (tr_fes.GetVDim() != el_fes.GetVDim()) { return false; }

   const Geometry::Type g = mesh->GetElementBaseGeometry(0);
   ND = el_fes.GetFE(0)->GetDof();
   for (int e = 1; e < mesh->GetNE(); e++)
   {
      if (mesh->GetElementBaseGeometry(e) != g) { return false; }
      if (el_fes.GetFE(e)->GetDof() != ND) { return false; }
   }
   if (face_list.Size() == 0) { TRD = 0; return true; }
   TRD = tr_fes.GetFaceElement(face_list[0])->GetDof();
   for (int fi = 0; fi < face_list.Size(); fi++)
   {
      const FiniteElement *tfe = tr_fes.GetFaceElement(face_list[fi]);
      if (tfe->GetDof() != TRD) { return false; }
      if (tfe->GetMapType() != FiniteElement::VALUE) { return false; }
   }
   return true;
}

} // namespace

bool HDGNLFaceGradCanBatch(const FiniteElementSpace &tr_fes,
                           const FiniteElementSpace &el_fes,
                           const FiniteElementSpace *fl_fes,
                           const Array<NonlinearFormIntegrator*> &integs,
                           const Array<BlockNonlinearFormIntegrator*> &bintegs,
                           const Array<int> &face_list, ParMesh *pmesh)
{
   if (integs.Size() + bintegs.Size() == 0) { return false; }

   int ND = 0, TRD = 0;
   if (!HDGNLFaceGradGeometryOK(tr_fes, el_fes, face_list, ND, TRD))
   { return false; }

   const int neq = el_fes.GetVDim();
   const HDGFacePairSource src(el_fes.GetMesh(), pmesh);
   const int ns = src.NumSides();

   for (int k = 0; k < integs.Size(); k++)
   {
      const HDGNLGradKind kind = HDGNLGradKindOf(integs[k]);
      if (kind == HDGNLGradKind::Unsupported) { return false; }
      // HDGDiffusionIntegrator builds an (el + tr) square with no notion of
      // vdim; a system wraps it, and the wrapper is not one of these kinds.
      if (kind == HDGNLGradKind::Diffusion && neq != 1) { return false; }
   }
   for (int k = 0; k < bintegs.Size(); k++)
   {
      if (HDGNLGradKindOf(bintegs[k]) == HDGNLGradKind::Unsupported)
      { return false; }
      if (!fl_fes) { return false; }
   }
   if (face_list.Size() == 0) { return true; }

   // ONE rule per integrator across every pair, asked of the integrator on
   // each pair because that is where the answer is -- the one-sided rules
   // take the max over one element and the trace, so two neighbours of
   // different order want different rules on the same face.
   for (int k = 0; k < integs.Size() + bintegs.Size(); k++)
   {
      const IntegrationRule *ir0 = NULL;
      for (int fi = 0; fi < face_list.Size(); fi++)
      {
         FaceElementTransformations *ftr = src.Get(face_list[fi]);
         if (!ftr) { return false; }
         const FiniteElement &tr_fe = *tr_fes.GetFaceElement(face_list[fi]);
         // Elem2No on a SHARED face is the neighbour's shifted index and is
         // not an el_fes element at all; ns == 1 is what keeps it unread.
         const int els[2] = { ftr->Elem1No, (ns == 2) ? ftr->Elem2No : -1 };
         for (int side = 0; side < ns; side++)
         {
            const FiniteElement &el_fe = *el_fes.GetFE(els[side]);
            const FiniteElement *fl_fe =
               fl_fes ? fl_fes->GetFE(els[side]) : NULL;
            const IntegrationRule *ir = (k < integs.Size())
                                        ? HDGNLGradRule(integs[k], tr_fe, el_fe, fl_fe, *ftr)
                                        : HDGNLGradRule(bintegs[k - integs.Size()], tr_fe, el_fe, fl_fe,
                                                        *ftr);
            if (!ir) { return false; }
            if (!ir0) { ir0 = ir; }
            else if (ir != ir0) { return false; }
         }
      }
   }
   return true;
}

bool HDGNLFaceResidualCanBatch(
   const FiniteElementSpace &tr_fes, const FiniteElementSpace &el_fes,
   const FiniteElementSpace *fl_fes,
   const Array<NonlinearFormIntegrator*> &integs,
   const Array<BlockNonlinearFormIntegrator*> &bintegs,
   const Array<int> &face_list, ParMesh *pmesh)
{
   // Everything the GRADIENT pass needs, because the families and the
   // geometry conditions are the same and there must not be two dispatches.
   if (!HDGNLFaceGradCanBatch(tr_fes, el_fes, fl_fes, integs, bintegs,
                              face_list, pmesh)) { return false; }

   // **And one refusal the gradient does not have.** That pass implements
   // MixedConductionNLFIntegrator and this one does not, deliberately: the
   // integrator is unreachable as a hybridized face constraint from every
   // miniapp in the tree, established by printing which slot
   // EnableHybridization() fills across all 152 serial references. A kernel
   // for a slot nothing fills is untested code, and this file has recorded
   // that mistake twice. Refused here rather than aborted in the kernel.
   for (int k = 0; k < bintegs.Size(); k++)
   {
      if (HDGNLGradKindOf(bintegs[k]) == HDGNLGradKind::MixedConduction)
      { return false; }
   }
   for (int k = 0; k < integs.Size(); k++)
   {
      if (HDGNLGradKindOf(integs[k]) == HDGNLGradKind::MixedConduction)
      { return false; }
   }
   return true;
}

void HDGNLFaceResidualBatched(
   const FiniteElementSpace &tr_fes, const FiniteElementSpace &el_fes,
   const FiniteElementSpace *fl_fes,
   const Array<NonlinearFormIntegrator*> &integs,
   const Array<BlockNonlinearFormIntegrator*> &bintegs,
   const Array<int> &face_list,
   const Vector &el_state, const Vector &tr_state,
   Vector &r_el, Vector &r_tr, ParMesh *pmesh)
{
   MFEM_VERIFY(HDGNLFaceResidualCanBatch(tr_fes, el_fes, fl_fes, integs,
                                         bintegs, face_list, pmesh),
               "these integrators do not admit the batched face residual");

   Mesh *mesh = el_fes.GetMesh();
   const HDGFacePairSource src(mesh, pmesh);
   const int ns = src.NumSides();
   const int NF = face_list.Size();
   if (NF == 0) { r_el.SetSize(0); r_tr.SetSize(0); return; }
   const int NP = ns * NF;
   const int neq = el_fes.GetVDim();

   int ND = 0, TRD = 0;
   HDGNLFaceGradGeometryOK(tr_fes, el_fes, face_list, ND, TRD);
   const int LDD = neq * ND, LDC = neq * TRD;

   MFEM_ASSERT(el_state.Size() == NP * LDD && tr_state.Size() == NP * LDC, "");

   r_el.SetSize(NP * LDD);
   r_tr.SetSize(NP * LDC);
   r_el.UseDevice(true);
   r_tr.UseDevice(true);
   r_el = 0.;
   r_tr = 0.;

   const int dim = mesh->Dimension();
   const int NI = integs.Size() + bintegs.Size();

   for (int k = 0; k < NI; k++)
   {
      NonlinearFormIntegrator *nlfi = (k < integs.Size()) ? integs[k] : NULL;
      BlockNonlinearFormIntegrator *bnlfi =
         nlfi ? NULL : bintegs[k - integs.Size()];
      const HDGNLGradKind kind = nlfi ? HDGNLGradKindOf(nlfi)
                                 : HDGNLGradKindOf(bnlfi);

      FaceElementTransformations *ftr0 = src.Get(face_list[0]);
      const FiniteElement &tr_fe0 = *tr_fes.GetFaceElement(face_list[0]);
      const IntegrationRule &ir = nlfi
                                  ? *HDGNLGradRule(nlfi, tr_fe0, *el_fes.GetFE(ftr0->Elem1No),
                                                   fl_fes ? fl_fes->GetFE(ftr0->Elem1No) : NULL, *ftr0)
                                  : *HDGNLGradRule(bnlfi, tr_fe0, *el_fes.GetFE(ftr0->Elem1No),
                                                   fl_fes ? fl_fes->GetFE(ftr0->Elem1No) : NULL, *ftr0);
      const int NQ = ir.GetNPoints();

      // ONE weight VECTOR per (point, pair) for each row, where the gradient
      // pass carries a matrix. Sized AND ZEROED, for the reason its own
      // comment gives: Vector(int) does not initialise, and a face whose
      // weight is exactly zero would otherwise carry heap -- which read as a
      // plausible face integral with a 46% wrong answer once already.
      Vector wel(NQ * neq * NP), wtr(NQ * neq * NP);
      Vector sel(NQ * ND * NP), str(NQ * TRD);
      wel = 0.; wtr = 0.; sel = 0.; str = 0.;
      wel.UseDevice(true); wtr.UseDevice(true);
      sel.UseDevice(true); str.UseDevice(true);

      {
         Vector t(TRD);
         real_t *ps = str.HostWrite();
         for (int q = 0; q < NQ; q++)
         {
            tr_fe0.CalcShape(ir.IntPoint(q), t);
            for (int i = 0; i < TRD; i++) { ps[q + i * NQ] = t(i); }
         }
      }

      {
         auto *dif = dynamic_cast<HDGDiffusionIntegrator*>(nlfi);
         auto *hyp = dynamic_cast<const HyperbolicFormIntegrator*>(nlfi);
         auto *mix = dynamic_cast<const MixedConductionNLFIntegrator*>(bnlfi);

         Vector nor(dim), vu(dim), nh(dim), ni(dim), s(ND);
         Vector st_el(neq), st_tr(neq), tq(TRD), fl(neq);
         DenseMatrix mq(dim);

         real_t *pwel = wel.HostWrite(), *pwtr = wtr.HostWrite();
         real_t *psel = sel.HostWrite();
         const real_t *pes = el_state.HostRead(), *pts = tr_state.HostRead();
         // Hoisted: this sat inside the quadrature loop, so the Memory<>
         // validity check ran NQ*2*NF times for a table that never moves.
         const real_t *pstr = str.HostRead();

         for (int fi = 0; fi < NF; fi++)
         {
            FaceElementTransformations *ftr = src.Get(face_list[fi]);
            // Elem2No on a SHARED face is the neighbour's shifted index, not
            // an el_fes element; ns == 1 is what keeps it unread.
            const int els[2] = { ftr->Elem1No, (ns == 2) ? ftr->Elem2No : -1 };

            for (int side = 0; side < ns; side++)
            {
               const int p = ns * fi + side;
               const FiniteElement &el_fe = *el_fes.GetFE(els[side]);
               const DenseMatrix el_mat(const_cast<real_t*>(pes + p * LDD),
                                        ND, neq);
               const DenseMatrix tr_mat(const_cast<real_t*>(pts + p * LDC),
                                        TRD, neq);

               for (int q = 0; q < NQ; q++)
               {
                  const IntegrationPoint &ip = ir.IntPoint(q);
                  ftr->SetAllIntPoints(&ip);
                  const IntegrationPoint &eip1 = ftr->GetElement1IntPoint();
                  const IntegrationPoint &eip2 = ftr->GetElement2IntPoint();
                  const IntegrationPoint &eip = side ? eip2 : eip1;
                  ElementTransformation *ElTr = side ? ftr->Elem2 : ftr->Elem1;

                  if (dim == 1) { nor(0) = 2 * eip1.x - 1.0; }
                  else { CalcOrtho(ftr->Jacobian(), nor); }

                  // The trace table is (NQ x TRD) with stride NQ, so a row is
                  // not contiguous; copy rather than alias, per the gradient
                  // pass's note about Vector's move assignment.
                  for (int i = 0; i < TRD; i++)
                  { tq(i) = pstr[q + i * NQ]; }

                  real_t *we = pwel + (q + NQ * neq * p);
                  real_t *wt = pwtr + (q + NQ * neq * p);
                  const int wstride = NQ;

                  if (kind == HDGNLGradKind::Hyperbolic)
                  {
                     el_fe.CalcShape(eip, s);
                     if (side) { nor.Neg(); }
                     el_mat.MultTranspose(s, st_el);
                     tr_mat.MultTranspose(tq, st_tr);
                     const real_t w = -ip.weight * hyp->GetSign();
                     // Average() where the gradient pass calls AverageGrad():
                     // the numerical flux AT the state, a neq-vector, instead
                     // of its Jacobian. That substitution IS this routine.
                     const NumericalFlux &nf = hyp->GetNumericalFlux();
                     nf.Average(st_tr, st_el, nor, *ftr, fl);
                     for (int di = 0; di < neq; di++)
                     {
                        we[wstride * di] += w * fl(di);
                        wt[wstride * di] += w * fl(di);
                     }
                  }
                  else if (kind == HDGNLGradKind::Diffusion)
                  {
                     if (side) { nor.Neg(); }
                     real_t un = 0.;
                     if (VectorCoefficient *v = dif->GetVelocity())
                     { v->Eval(vu, *ftr->Elem1, eip1); un = HDGSnapNormalVelocity(vu * nor, vu, nor); }
                     el_fe.CalcPhysShape(*ElTr, s);
                     real_t wn = ip.weight / ElTr->Weight();
                     Coefficient *Q = dif->GetCoefficient();
                     MatrixCoefficient *MQ = dif->GetMatrixCoefficient();
                     if (!MQ)
                     {
                        if (Q) { wn *= Q->Eval(*ElTr, eip); }
                        ni.Set(wn, nor);
                     }
                     else
                     {
                        nh.Set(wn, nor);
                        MQ->Eval(mq, *ElTr, eip);
                        mq.MultTranspose(nh, ni);
                     }
                     const real_t wq = ni * nor;
                     const real_t un_raw = un;
                     real_t a, b;
                     if (un != 0.)
                     {
                        const real_t su = un / std::fabs(un);
                        a = 0.5 * dif->GetAlpha() * su;
                        b = dif->GetBeta() * std::fabs(un);
                     }
                     else { a = 0.; b = dif->GetBeta(); }

                     // The scalar state at the point, which the stabilization
                     // is a function of -- this is where a residual differs
                     // from a Jacobian by more than a rank.
                     // An explicit dot and NOT `s * Vector(el_mat.GetData(),
                     // ND)`: Vector has a move assignment, so a prvalue binds
                     // to it and ALIASES the pointer -- a trap this branch
                     // has already paid for with a silently corrupted
                     // residual. Read-only here, but not worth writing in a
                     // form that has to be argued safe.
                     real_t v_q = 0., t_q = 0.;
                     for (int i = 0; i < ND; i++)
                     { v_q += s(i) * el_mat.GetData()[i]; }
                     for (int i = 0; i < TRD; i++)
                     { t_q += tq(i) * tr_mat.GetData()[i]; }
                     const real_t face_w = ip.weight * nor.Norml2();
                     const real_t w = dif->EvalStabilization(
                                         wq, b + a, un_raw, face_w, v_q, t_q, *ElTr);
                     // AssembleHDGFaceVector() adds w*v_q against both shapes
                     // and subtracts w*t_q against both, so the weight is one
                     // scalar times the jump.
                     const real_t wj = w * (v_q - t_q);
                     we[0] += wj;
                     wt[0] += wj;
                  }
                  else if (kind == HDGNLGradKind::MixedConduction)
                  {
                     // Deliberately not implemented, and refused rather than
                     // approximated. MixedConductionNLFIntegrator is
                     // unreachable as a hybridized face constraint from every
                     // miniapp -- established by printing which slot
                     // EnableHybridization() fills across all 152 serial
                     // references -- so a kernel for it would be untested
                     // code for a slot nothing fills. See the plan.
                     MFEM_ABORT("the batched face residual does not implement "
                                "MixedConductionNLFIntegrator; "
                                "HDGNLFaceResidualCanBatch() should have "
                                "refused it");
                  }
                  MFEM_CONTRACT_VAR(mix);

                  for (int i = 0; i < ND; i++)
                  { psel[q + NQ * (i + ND * p)] = s(i); }
               }
            }
         }
      }

      // ---- the contraction. One thread per PAIR, the rank-one accumulation
      // by inner loops: NQ*neq*(ND+TRD) per pair, and no index decomposition
      // beyond the pair itself.
      {
         const auto d_we = wel.Read(), d_wt = wtr.Read();
         const auto d_se = sel.Read(), d_st = str.Read();
         auto d_re = r_el.ReadWrite();
         auto d_rt = r_tr.ReadWrite();
         const int nq = NQ, nd_ = ND, trd = TRD, ne = neq;
         const int ldd = LDD, ldc = LDC;
         mfem::forall(NP, [=] MFEM_HOST_DEVICE (int p)
         {
            for (int c = 0; c < ne; c++)
            {
               for (int q = 0; q < nq; q++)
               {
                  const real_t we = d_we[q + nq * (c + ne * p)];
                  const real_t wt = d_wt[q + nq * (c + ne * p)];
                  if (we != 0.0)
                  {
                     for (int i = 0; i < nd_; i++)
                     { d_re[p * ldd + c * nd_ + i] += we * d_se[q + nq * (i + nd_ * p)]; }
                  }
                  if (wt != 0.0)
                  {
                     for (int j = 0; j < trd; j++)
                     { d_rt[p * ldc + c * trd + j] += wt * d_st[q + nq * j]; }
                  }
               }
            }
         });
      }
   }
}

void HDGNLFaceGradScatterBatched(
   const FiniteElementSpace &tr_fes, const FiniteElementSpace &el_fes,
   const FiniteElementSpace *fl_fes,
   const Array<NonlinearFormIntegrator*> &integs,
   const Array<BlockNonlinearFormIntegrator*> &bintegs,
   const Array<int> &face_list,
   const Vector &el_state, const Vector &tr_state,
   const Array<int> &D_off, const Array<int> &E_off,
   const Array<int> &G_off, const Array<int> &H_off,
   Vector &Df_data, Vector &E_data, Vector &G_data, Vector &H_data,
   ParMesh *pmesh)
{
   MFEM_VERIFY(HDGNLFaceGradCanBatch(tr_fes, el_fes, fl_fes, integs, bintegs,
                                     face_list, pmesh),
               "these integrators do not admit the batched face gradient");

   Mesh *mesh = el_fes.GetMesh();
   const HDGFacePairSource src(mesh, pmesh);
   const int ns = src.NumSides();
   const int NF = face_list.Size();
   if (NF == 0) { return; }
   const int NP = ns * NF;
   const int neq = el_fes.GetVDim();

   int ND = 0, TRD = 0;
   HDGNLFaceGradGeometryOK(tr_fes, el_fes, face_list, ND, TRD);
   const int LDD = neq * ND, LDC = neq * TRD;

   MFEM_ASSERT(el_state.Size() == NP * LDD && tr_state.Size() == NP * LDC &&
               D_off.Size() == NP && E_off.Size() == NP &&
               G_off.Size() == NP && H_off.Size() == NP, "");

   // Coloured, so that each element's faces add into its D in a fixed order;
   // see HDGFaceColours(). Before the device read of D_off: a host read
   // after one faults under Device("debug").
   Array<int> c_order, c_offs;
   HDGFaceColours(NF, ns, D_off, c_order, c_offs);
   const int *d_Do = D_off.Read(), *d_Eo = E_off.Read();
   const int *d_Go = G_off.Read(), *d_Ho = H_off.Read();

   {
      // E and G hold one block per (face, side) and are not reset between
      // gradient evaluations, so they are cleared once here and every
      // integrator's pass then accumulates. That IS ConstructGrad()'s
      // eg_written rule -- clear on the first writer of a face and side --
      // without the flag, and getting it wrong either way has been paid for:
      // accumulating unconditionally made GetGradient() depend on how many
      // times it had been called, overwriting kept only the last integrator.
      real_t *d_E = E_data.ReadWrite();
      real_t *d_G = G_data.ReadWrite();
      const int ldd = LDD, ldc = LDC;
      mfem::forall(NP, [=] MFEM_HOST_DEVICE (int p)
      {
         const int e0 = d_Eo[p], g0 = d_Go[p];
         for (int j = 0; j < ldc; j++)
            for (int i = 0; i < ldd; i++)
            { d_E[e0 + i + ldd * j] = 0.0; }
         for (int j = 0; j < ldd; j++)
            for (int i = 0; i < ldc; i++)
            { d_G[g0 + i + ldc * j] = 0.0; }
      });
   }

   const int dim = mesh->Dimension();
   const int NI = integs.Size() + bintegs.Size();

   for (int k = 0; k < NI; k++)
   {
      NonlinearFormIntegrator *nlfi = (k < integs.Size()) ? integs[k] : NULL;
      BlockNonlinearFormIntegrator *bnlfi =
         nlfi ? NULL : bintegs[k - integs.Size()];
      const HDGNLGradKind kind = nlfi ? HDGNLGradKindOf(nlfi)
                                 : HDGNLGradKindOf(bnlfi);

      FaceElementTransformations *ftr0 = src.Get(face_list[0]);
      const FiniteElement &tr_fe0 = *tr_fes.GetFaceElement(face_list[0]);
      const IntegrationRule &ir = nlfi
                                  ? *HDGNLGradRule(nlfi, tr_fe0, *el_fes.GetFE(ftr0->Elem1No),
                                                   fl_fes ? fl_fes->GetFE(ftr0->Elem1No) : NULL, *ftr0)
                                  : *HDGNLGradRule(bnlfi, tr_fe0, *el_fes.GetFE(ftr0->Elem1No),
                                                   fl_fes ? fl_fes->GetFE(ftr0->Elem1No) : NULL, *ftr0);
      const int NQ = ir.GetNPoints();

      // Two weight matrices per (point, pair) and the two shape tables. Sized
      // AND ZEROED: Vector(int) does not initialise and a face whose weight
      // is exactly zero would otherwise carry whatever was in the heap -- a
      // defect already paid for in the boundary kernel, where it read as a
      // plausible face integral with the right sparsity and a 46% wrong
      // answer.
      Vector Wel(NQ * neq * neq * NP), Wtr(NQ * neq * neq * NP);
      Vector sel(NQ * ND * NP), str(NQ * TRD);
      Wel = 0.; Wtr = 0.; sel = 0.; str = 0.;
      Wel.UseDevice(true); Wtr.UseDevice(true);
      sel.UseDevice(true); str.UseDevice(true);

      {
         Vector t(TRD);
         real_t *ps = str.HostWrite();
         for (int q = 0; q < NQ; q++)
         {
            tr_fe0.CalcShape(ir.IntPoint(q), t);
            for (int i = 0; i < TRD; i++) { ps[q + i * NQ] = t(i); }
         }
      }

      {
         auto *dif = dynamic_cast<const HDGDiffusionIntegrator*>(nlfi);
         auto *hyp = dynamic_cast<const HyperbolicFormIntegrator*>(nlfi);
         auto *mix = dynamic_cast<const MixedConductionNLFIntegrator*>(bnlfi);

         Vector nor(dim), vu(dim), nh(dim), ni(dim), s(ND);
         Vector st_el(neq), st_tr(neq), pv(1), tq(TRD);
         DenseMatrix mq(dim), JDotN(neq), J_u, J_F, uzero(1, dim);
         DenseMatrixInverse J_Fi;
         uzero = 0.;

         real_t *pWel = Wel.HostWrite(), *pWtr = Wtr.HostWrite();
         real_t *psel = sel.HostWrite();
         const real_t *pes = el_state.HostRead(), *pts = tr_state.HostRead();

         for (int fi = 0; fi < NF; fi++)
         {
            FaceElementTransformations *ftr = src.Get(face_list[fi]);
            // Elem2No on a SHARED face is the neighbour's shifted index, not
            // an el_fes element; ns == 1 is what keeps it unread.
            const int els[2] = { ftr->Elem1No, (ns == 2) ? ftr->Elem2No : -1 };

            for (int side = 0; side < ns; side++)
            {
               const int p = ns * fi + side;
               const FiniteElement &el_fe = *el_fes.GetFE(els[side]);
               const DenseMatrix el_mat(const_cast<real_t*>(pes + p * LDD),
                                        ND, neq);
               const DenseMatrix tr_mat(const_cast<real_t*>(pts + p * LDC),
                                        TRD, neq);

               for (int q = 0; q < NQ; q++)
               {
                  const IntegrationPoint &ip = ir.IntPoint(q);
                  ftr->SetAllIntPoints(&ip);
                  const IntegrationPoint &eip1 = ftr->GetElement1IntPoint();
                  const IntegrationPoint &eip2 = ftr->GetElement2IntPoint();
                  const IntegrationPoint &eip = side ? eip2 : eip1;
                  ElementTransformation *ElTr = side ? ftr->Elem2 : ftr->Elem1;

                  if (dim == 1) { nor(0) = 2 * eip1.x - 1.0; }
                  else { CalcOrtho(ftr->Jacobian(), nor); }

                  // The trace shape table is (NQ x TRD) with stride NQ in the
                  // dof, so a row is not contiguous; copy it out rather than
                  // aliasing a Vector onto it. Vector has a move assignment,
                  // so a prvalue on the right ALIASES the pointer rather than
                  // copying -- which has corrupted a stored residual on this
                  // branch before.
                  for (int i = 0; i < TRD; i++)
                  { tq(i) = str.HostRead()[q + i * NQ]; }

                  real_t *wel = pWel + (q + NQ * neq * neq * p);
                  real_t *wtr = pWtr + (q + NQ * neq * neq * p);
                  const int wstride = NQ;

                  if (kind == HDGNLGradKind::Hyperbolic)
                  {
                     // fe.CalcShape at the SIDE's element integration point;
                     // the element basis belongs to the side being assembled.
                     el_fe.CalcShape(eip, s);
                     if (side) { nor.Neg(); }
                     el_mat.MultTranspose(s, st_el);
                     tr_mat.MultTranspose(tq, st_tr);
                     const real_t w = -ip.weight * hyp->GetSign();
                     const NumericalFlux &nf = hyp->GetNumericalFlux();
                     nf.AverageGrad(2, st_tr, st_el, nor, *ftr, JDotN);
                     for (int dj = 0; dj < neq; dj++)
                        for (int di = 0; di < neq; di++)
                        { wel[wstride * (di + neq * dj)] += w * JDotN(di, dj); }
                     nf.AverageGrad(1, st_tr, st_el, nor, *ftr, JDotN);
                     for (int dj = 0; dj < neq; dj++)
                        for (int di = 0; di < neq; di++)
                        { wtr[wstride * (di + neq * dj)] += w * JDotN(di, dj); }
                  }
                  else if (kind == HDGNLGradKind::Diffusion)
                  {
                     if (side) { nor.Neg(); }
                     real_t un = 0.;
                     if (VectorCoefficient *v = dif->GetVelocity())
                     { v->Eval(vu, *ftr->Elem1, eip1); un = HDGSnapNormalVelocity(vu * nor, vu, nor); }
                     el_fe.CalcPhysShape(*ElTr, s);
                     real_t wn = ip.weight / ElTr->Weight();
                     Coefficient *Q = dif->GetCoefficient();
                     MatrixCoefficient *MQ = dif->GetMatrixCoefficient();
                     if (!MQ)
                     {
                        if (Q) { wn *= Q->Eval(*ElTr, eip); }
                        ni.Set(wn, nor);
                     }
                     else
                     {
                        nh.Set(wn, nor);
                        MQ->Eval(mq, *ElTr, eip);
                        mq.MultTranspose(nh, ni);
                     }
                     const real_t wq = ni * nor;
                     const real_t un_raw = un;
                     real_t a, b;
                     if (un != 0.)
                     {
                        un /= std::fabs(un);
                        a = 0.5 * dif->GetAlpha() * un;
                        b = dif->GetBeta() * std::fabs(un);
                     }
                     else { a = 0.; b = dif->GetBeta(); }
                     const real_t face_w = ip.weight * nor.Norml2();
                     // The state at the point, which a state-dependent
                     // stabilization is a function of; a constant one
                     // ignores it. Explicit dots, as the residual pass's.
                     real_t v_q = 0., t_q = 0.;
                     const HDGStabilization *st = dif->GetStabilization();
                     if (st && !st->IsConstant())
                     {
                        for (int i = 0; i < ND; i++)
                        { v_q += s(i) * el_mat.GetData()[i]; }
                        for (int i = 0; i < TRD; i++)
                        { t_q += tq(i) * tr_mat.GetData()[i]; }
                     }
                     real_t w_el, w_tr;
                     dif->EvalStabilizationGrad(wq, b + a, un_raw, face_w,
                                                v_q, t_q, *ElTr, w_el, w_tr);
                     wel[0] += w_el;
                     wtr[0] += w_tr;
                  }
                  else // MixedConduction
                  {
                     real_t un = 0.;
                     if (VectorCoefficient *v = mix->GetVelocity())
                     { v->Eval(vu, *ftr->Elem1, eip1); un = HDGSnapNormalVelocity(vu * nor, vu, nor); }
                     if (side) { un *= -1.; }
                     el_fe.CalcPhysShape(*ElTr, s);
                     const real_t wn = ip.weight / ElTr->Weight();
                     real_t wq = 0.;
                     if (neq == 1)
                     {
                        el_mat.MultTranspose(s, st_el);
                        pv(0) = st_el(0);
                        nh.Set(wn, nor);
                        mix->GetFluxFunction().ComputeDualFluxJacobian(
                           pv, uzero, *ftr, J_u, J_F);
                        J_Fi.Factor(J_F);
                        J_Fi.Mult(nh, ni);
                        wq = ni * nor;
                     }
                     // The commented-out upwinding in the integrator: a = 0
                     // and b = beta, whatever the velocity. Kept identical
                     // here -- the residual defines the operator.
                     const real_t a = 0., b = mix->GetBeta();
                     const real_t face_w = ip.weight * nor.Norml2();
                     for (int e = 0; e < neq; e++)
                     {
                        const real_t w_e = (neq == 1)
                                           ? (wq * (b + a))
                                           : (face_w * mix->GetVariableStabilization(e) * (b + a));
                        wel[wstride * (e + neq * e)] += w_e;
                        wtr[wstride * (e + neq * e)] -= w_e;
                     }
                  }

                  for (int i = 0; i < ND; i++)
                  { psel[q + NQ * (i + ND * p)] = s(i); }
               }
            }
         }
      }

      const auto d_Wel = Reshape(Wel.Read(), NQ, neq * neq, NP);
      const auto d_Wtr = Reshape(Wtr.Read(), NQ, neq * neq, NP);
      const auto d_sel = Reshape(sel.Read(), NQ, ND, NP);
      const auto d_str = Reshape(str.Read(), NQ, TRD);

      real_t *d_D = Df_data.ReadWrite();
      real_t *d_E = E_data.ReadWrite();
      real_t *d_G = G_data.ReadWrite();
      real_t *d_H = H_data.ReadWrite();

      const int nd = ND, trd = TRD, nq = NQ, ne = neq;
      const int ldd = LDD, ldc = LDC;

      // ONE THREAD PER FACE, both sides inside, and the inner indices are
      // loops rather than a decomposed flat index. Both halves of that are
      // deliberate: a thread per output entry needs four integer divisions to
      // recover (i, j, point, pair) and that arithmetic was 0.37 s of a 0.95 s
      // loop in ComputeElementsHBatched()'s first version; and a thread per
      // FACE rather than per PAIR makes H exclusive, since only the two sides
      // of one face write it.
      const int nsides = ns;
      HDGForallColoured(c_order, c_offs, [=] MFEM_HOST_DEVICE (int f)
      {
         for (int side = 0; side < nsides; side++)
         {
            const int p = nsides * f + side;
            const int dO = d_Do[p], eO = d_Eo[p];
            const int gO = d_Go[p], hO = d_Ho[p];

            for (int q = 0; q < nq; q++)
               for (int dj = 0; dj < ne; dj++)
                  for (int di = 0; di < ne; di++)
                  {
                     const real_t wel = d_Wel(q, di + ne * dj, p);
                     const real_t wtr = d_Wtr(q, di + ne * dj, p);
                     if (wel == 0.0 && wtr == 0.0) { continue; }

                     for (int i = 0; i < nd; i++)
                     {
                        const real_t si = d_sel(q, i, p);
                        // D is the one block two faces of an element collide
                        // on; the colouring keeps them in different launches,
                        // so this is a plain, ordered sum.
                        for (int j = 0; j < nd; j++)
                        {
                           d_D[dO + (di * nd + i) + ldd * (dj * nd + j)] +=
                              wel * si * d_sel(q, j, p);
                        }
                        for (int j = 0; j < trd; j++)
                        {
                           d_E[eO + (di * nd + i) + ldd * (dj * trd + j)] +=
                              wtr * si * d_str(q, j);
                        }
                     }
                     for (int i = 0; i < trd; i++)
                     {
                        const real_t ti = d_str(q, i);
                        for (int j = 0; j < nd; j++)
                        {
                           d_G[gO + (di * trd + i) + ldc * (dj * nd + j)] +=
                              wel * ti * d_sel(q, j, p);
                        }
                        for (int j = 0; j < trd; j++)
                        {
                           d_H[hO + (di * trd + i) + ldc * (dj * trd + j)] +=
                              wtr * ti * d_str(q, j);
                        }
                     }
                  }
         }
      });
   }
}


const Array<int> *GetRestrictedFluxComponents(const BilinearFormIntegrator *bfi)
{
   if (auto *d = dynamic_cast<const RestrictedVectorDivergenceIntegrator*>(bfi))
   {
      return &d->GetFluxComponents();
   }
   if (auto *c = dynamic_cast<const RestrictedNormalTraceJumpIntegrator*>(bfi))
   {
      return &c->GetFluxComponents();
   }
   return NULL;
}

void CheckFluxComponents(const Array<int> &comps, int sdim, const char *what)
{
   for (int c = 0; c < comps.Size(); c++)
   {
      MFEM_VERIFY(comps[c] >= 0 && comps[c] < sdim,
                  what << ": flux component " << c << " names direction "
                  << comps[c] << ", which is not in [0, " << sdim << ")");
      MFEM_VERIFY(c == 0 || comps[c] > comps[c-1],
                  what << ": the flux components must be strictly increasing, "
                  "the order being the layout of the flux space itself; got "
                  << comps[c-1] << " then " << comps[c]);
   }
   MFEM_VERIFY(comps.Size() <= sdim,
               what << ": " << comps.Size() << " flux components in "
               << sdim << " dimensions");
}

void RestrictedVectorDivergenceIntegrator::AssembleElementMatrix2(
   const FiniteElement &trial_fe, const FiniteElement &test_fe,
   ElementTransformation &Trans, DenseMatrix &elmat)
{
#ifdef MFEM_THREAD_SAFE
   DenseMatrix full;
#endif
   MFEM_VERIFY(trial_fe.GetRangeType() == FiniteElement::SCALAR,
               "RestrictedVectorDivergenceIntegrator needs a SCALAR-range flux "
               "space -- one scalar basis per direction. An H(div) element's "
               "components are intrinsic and there is no column block to drop; "
               "use VectorFEDivergenceIntegrator and a full flux.");
   const int sdim = Trans.GetSpaceDim();
   CheckFluxComponents(comps, sdim, "RestrictedVectorDivergenceIntegrator");

   base.AssembleElementMatrix2(trial_fe, test_fe, Trans, full);

   const int nd = trial_fe.GetDof();
   const int m = comps.Size();
   MFEM_ASSERT(full.Width() == sdim * nd, "the base block is not sdim wide");
   elmat.SetSize(full.Height(), m * nd);
   for (int c = 0; c < m; c++)
   {
      const int off = comps[c] * nd;
      for (int j = 0; j < nd; j++)
         for (int i = 0; i < full.Height(); i++)
         {
            elmat(i, c * nd + j) = full(i, off + j);
         }
   }
}

void RestrictedNormalTraceJumpIntegrator::AssembleFaceMatrix(
   const FiniteElement &trial_face_fe, const FiniteElement &test_fe1,
   const FiniteElement &test_fe2, FaceElementTransformations &Trans,
   DenseMatrix &elmat)
{
#ifdef MFEM_THREAD_SAFE
   DenseMatrix full;
#endif
   MFEM_VERIFY(test_fe1.GetRangeType() == FiniteElement::SCALAR,
               "RestrictedNormalTraceJumpIntegrator needs a SCALAR-range flux "
               "space -- one scalar basis per direction. An H(div) element's "
               "components are intrinsic and there are no rows to drop; use "
               "NormalTraceJumpIntegrator and a full flux.");
   // test_fe1.GetDim() and not Trans.GetSpaceDim(): the base indexes its rows
   // by the ELEMENT's dimension, which is what its own `const int dim =
   // test_fe1.GetDim()` says, so the slice has to agree with that and not with
   // the space dimension it may differ from on a surface mesh.
   const int dim = test_fe1.GetDim();
   CheckFluxComponents(comps, dim, "RestrictedNormalTraceJumpIntegrator");

   base.AssembleFaceMatrix(trial_face_fe, test_fe1, test_fe2, Trans, full);

   const int nd1 = test_fe1.GetDof();
   const int nd2 = (Trans.Elem2No >= 0) ? test_fe2.GetDof() : 0;
   const int nf = trial_face_fe.GetDof();
   const int m = comps.Size();
   MFEM_ASSERT(full.Height() == (nd1 + nd2) * dim,
               "the base block is not dim tall");
   elmat.SetSize((nd1 + nd2) * m, nf);
   elmat = 0.0;
   for (int c = 0; c < m; c++)
   {
      const int off1 = comps[c] * nd1;
      for (int i = 0; i < nd1; i++)
         for (int j = 0; j < nf; j++)
         {
            elmat(c * nd1 + i, j) = full(off1 + i, j);
         }
      // Element 2 sits at dim*nd1 in the base and at m*nd1 here, which is the
      // whole reason the unrestricted block cannot simply be truncated.
      const int off2 = dim * nd1 + comps[c] * nd2;
      for (int i = 0; i < nd2; i++)
         for (int j = 0; j < nf; j++)
         {
            elmat(m * nd1 + c * nd2 + i, j) = full(off2 + i, j);
         }
   }
}

void RestrictedVectorBoundaryFluxLFIntegrator::AssembleRHSElementVect(
   const FiniteElement &el, ElementTransformation &Tr, Vector &elvect)
{
   MFEM_CONTRACT_VAR(el);
   MFEM_CONTRACT_VAR(Tr);
   MFEM_CONTRACT_VAR(elvect);
   MFEM_ABORT("RestrictedVectorBoundaryFluxLFIntegrator carries a normal, so "
              "it belongs on the FACES: use "
              "LinearForm::AddBdrFaceIntegrator() and not "
              "AddBoundaryIntegrator().");
}

void RestrictedVectorBoundaryFluxLFIntegrator::AssembleRHSElementVect(
   const FiniteElement &el, FaceElementTransformations &Tr, Vector &elvect)
{
#ifdef MFEM_THREAD_SAFE
   Vector full;
#endif
   MFEM_VERIFY(el.GetRangeType() == FiniteElement::SCALAR,
               "RestrictedVectorBoundaryFluxLFIntegrator needs a SCALAR-range "
               "flux space -- one scalar basis per direction. An H(div) "
               "element's components are intrinsic and there is nothing to "
               "slice; use VectorFEBoundaryFluxLFIntegrator and a full flux.");
   // el.GetDim() and not Tr.GetSpaceDim(), for the reason
   // RestrictedNormalTraceJumpIntegrator::AssembleFaceMatrix() gives: the base
   // indexes by the ELEMENT dimension and the slice has to agree with it.
   const int dim = el.GetDim();
   CheckFluxComponents(comps, dim, "RestrictedVectorBoundaryFluxLFIntegrator");

   base.AssembleRHSElementVect(el, Tr, full);

   const int dof = el.GetDof();
   const int m = comps.Size();
   MFEM_ASSERT(full.Size() == dim * dof, "the base vector is not dim tall");
   elvect.SetSize(m * dof);
   for (int c = 0; c < m; c++)
   {
      const int off = comps[c] * dof;
      for (int j = 0; j < dof; j++)
      {
         elvect(c * dof + j) = full(off + j);
      }
   }
}

void CheckRestrictedFluxLoad(LinearForm *b_u, int vdim, int sdim)
{
   if (!b_u || vdim >= sdim) { return; }

   // The boundary FACE list is the one a DG flux space uses; the boundary
   // ELEMENT list cannot carry a normal-trace datum at all and the class
   // above refuses it by name, so there is nothing to check there.
   const Array<LinearFormIntegrator*> *bfli = b_u->GetBFLFI();
   if (!bfli) { return; }
   for (int i = 0; i < bfli->Size(); i++)
   {
      MFEM_VERIFY(!dynamic_cast<VectorBoundaryFluxLFIntegrator*>((*bfli)[i]),
                  "the flux space carries " << vdim << " of " << sdim
                  << " directions, and VectorBoundaryFluxLFIntegrator sizes "
                  "its element vector from the MESH dimension: the load would "
                  "be read into the wrong component and no size check would "
                  "notice. Use RestrictedVectorBoundaryFluxLFIntegrator with "
                  "the same component list the divergence and the constraint "
                  "carry.");
   }
}

// ---------------------------------------------------------------------------
// The ONE-SIDED face kernels: NormalTraceJumpIntegrator's constraint block
// and HDGDiffusionIntegrator's one-sided HDG matrix, per (face, side) item.
// ---------------------------------------------------------------------------

namespace
{

/** @brief One element geometry, one order, and nodes (if any) of one order:
    what lets one integration rule and one shape table per (local face,
    orientation) slot serve every face of the mesh.

    Asked of the spaces and the mesh rather than face by face, so it builds no
    transformation. The face rules these kernels use take their OrderW() from
    the face's transformation, and with nodes of one order that is one number
    for every face of one geometry. */
bool HDGUniformMesh(const Mesh &mesh, const FiniteElementSpace &el_fes)
{
   if (mesh.GetNE() == 0 || mesh.Nonconforming()) { return false; }
   const int dim = mesh.Dimension();
   if (dim < 2 || mesh.SpaceDimension() != dim) { return false; }
   if (mesh.GetNumGeometries(dim) != 1) { return false; }
   if (el_fes.IsVariableOrder()) { return false; }
   const GridFunction *nodes = mesh.GetNodes();
   if (nodes && nodes->FESpace()->IsVariableOrder()) { return false; }
   return true;
}

/// The rule NormalTraceJumpIntegrator::AssembleFaceMatrix() takes on @a f.
const IntegrationRule &HDGNormalTraceJumpRule(const BilinearFormIntegrator &bfi,
                                              const FiniteElementSpace &tr_fes,
                                              const FiniteElementSpace &el_fes,
                                              Mesh &mesh, int f)
{
   if (const IntegrationRule *ir = bfi.GetIntRule()) { return *ir; }
   FaceElementTransformations *ftr = mesh.GetFaceElementTransformations(f);
   // max(o1, o2) on an interior face and o1 on a boundary one, which is the
   // same number at one order.
   const int order = el_fes.GetFE(ftr->Elem1No)->GetOrder()
                     + tr_fes.GetFaceElement(f)->GetOrder() + ftr->OrderW();
   return IntRules.Get(ftr->GetGeometryType(), order);
}

} // namespace

bool HDGNormalTraceJumpCanBatch(const FiniteElementSpace &tr_fes,
                                const FiniteElementSpace &el_fes,
                                const BilinearFormIntegrator *bfi)
{
   // The integrator itself, not anything deriving from it: a subclass may
   // assemble something else under the same AssembleFaceMatrix().
   if (!bfi || typeid(*bfi) != typeid(NormalTraceJumpIntegrator))
   { return false; }

   const Mesh *mesh = el_fes.GetMesh();
   if (!mesh || !HDGUniformMesh(*mesh, el_fes)) { return false; }
   const int dim = mesh->Dimension();
   if (el_fes.GetVDim() != dim || tr_fes.GetVDim() != 1) { return false; }
   if (!dynamic_cast<const DG_Interface_FECollection*>(tr_fes.FEColl()))
   { return false; }
   const FiniteElement *fe = el_fes.GetFE(0);
   return fe->GetRangeType() == FiniteElement::SCALAR
          && fe->GetMapType() == FiniteElement::VALUE;
}

void HDGNormalTraceJumpBatched(const FiniteElementSpace &tr_fes,
                               const FiniteElementSpace &el_fes,
                               const BilinearFormIntegrator &bfi,
                               const Array<int> &faces,
                               const Array<int> &sides,
                               Vector &blocks)
{
   MFEM_ASSERT(HDGNormalTraceJumpCanBatch(tr_fes, el_fes, &bfi),
               "this integrator does not admit the batched constraint");
   MFEM_VERIFY(faces.Size() == sides.Size(), "one side per face item");

   Mesh &mesh = *el_fes.GetMesh();
   const int NI = faces.Size();
   const int dim = mesh.Dimension();
   const int ND = el_fes.GetFE(0)->GetDof();
   const int NR = ND * dim;
   blocks.UseDevice(true);
   if (NI == 0) { blocks.SetSize(0); return; }

   const FiniteElement &tr_fe = *tr_fes.GetFaceElement(faces[0]);
   const int TRD = tr_fe.GetDof();
   blocks.SetSize(NR * TRD * NI);

   const IntegrationRule &ir =
      HDGNormalTraceJumpRule(bfi, tr_fes, el_fes, mesh, faces[0]);
   const int NQ = ir.GetNPoints();

   HDGSideTables tab;
   HDGBuildSideTables(mesh, el_fes, faces, sides, ir, tab);

   // The trace shape scaled by `ip.weight * sign` -- the integrator's own
   // `face_shape *= ip.weight * sign`, done once rather than per face.
   const real_t sign =
      static_cast<const NormalTraceJumpIntegrator&>(bfi).GetSign();
   Vector ftw(NQ * TRD);
   ftw.UseDevice(true);
   {
      Vector fs(TRD);
      real_t *p = ftw.HostWrite();
      for (int q = 0; q < NQ; q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         tr_fe.CalcShape(ip, fs);
         fs *= ip.weight * sign;
         for (int j = 0; j < TRD; j++) { p[q + NQ * j] = fs(j); }
      }
   }

   // The normals: CalcOrtho() of the face transformation's Jacobian, as
   // the integrator takes it, side 2's negated so that both sides are
   // written with a plus. -(a*b*c) and a*b*(-c) are the same number in IEEE
   // arithmetic, so the subtraction the integrator does for side 2 is
   // reproduced exactly. On the device from the faces' own point matrices
   // where HDGFaceGeometryOnDevice() admits the mesh -- the same arithmetic
   // in the same order, so the same bits on the host -- and otherwise one
   // face transformation per face on the host.
   Vector nor(dim * NQ * NI);
   nor.UseDevice(true);
   Array<int> slot(tab.slot);
   if (HDGFaceGeometryOnDevice(mesh))
   {
      Array<int> item_face(NI), neg(NI);
      for (int k = 0; k < NI; k++)
      {
         item_face[k] = k;
         neg[k] = sides[k] ? 1 : 0;
      }
      const HDGSideMaps maps(mesh, ir, tab.eip, faces, false);
      HDGFaceNormalsDevice(maps, item_face, neg, nor);
   }
   else
   {
      real_t *pn = nor.HostWrite();
      IsoparametricTransformation ftr;
      Vector n(dim);
      int f_last = -1;
      // An affine face has one normal; see HDGAffine().
      const bool affine = HDGAffine(mesh, tr_fe.GetGeomType());
      for (int k = 0; k < NI; k++)
      {
         if (faces[k] != f_last)
         {
            mesh.GetFaceTransformation(faces[k], &ftr);
            f_last = faces[k];
         }
         for (int q = 0; q < NQ; q++)
         {
            if (q == 0 || !affine)
            {
               ftr.SetIntPoint(&ir.IntPoint(q));
               CalcOrtho(ftr.Jacobian(), n);
               if (sides[k]) { n.Neg(); }
            }
            for (int d = 0; d < dim; d++) { pn[d + dim * (q + NQ * k)] = n(d); }
         }
      }
   }

   const auto d_s = Reshape(tab.sref.Read(), NQ, ND, tab.nslot);
   const auto d_t = Reshape(ftw.Read(), NQ, TRD);
   const auto d_n = Reshape(nor.Read(), dim, NQ, NI);
   const int *d_slot = slot.Read();
   real_t *d_B = blocks.Write();
   const int nq = NQ, nd = ND, trd = TRD, nr = NR, sdim = dim;

   // One thread per entry, summed over the points in a register in the
   // integrator's order -- `+= shape * face_shape * normal` per point -- so
   // each entry is the integrator's number.
   mfem::forall(NI * nr * trd, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int r = idx % nr, j = (idx / nr) % trd, k = idx / (nr * trd);
      const int d = r / nd, i = r % nd;
      const int c = d_slot[k];
      real_t sum = 0.0;
      for (int q = 0; q < nq; q++)
      {
         sum += d_s(q, i, c) * d_t(q, j) * d_n(d, q, k);
      }
      d_B[r + nr * j + nr * trd * k] = sum;
   });
   (void)sdim;
}

bool HDGFaceSideCanBatch(const FiniteElementSpace &tr_fes,
                         const FiniteElementSpace &el_fes,
                         const Array<BilinearFormIntegrator*> &integs)
{
   if (integs.Size() == 0) { return false; }
   const Mesh *mesh = el_fes.GetMesh();
   if (!mesh || !HDGUniformMesh(*mesh, el_fes)) { return false; }
   if (el_fes.GetVDim() != 1 || tr_fes.GetVDim() != 1) { return false; }
   if (!dynamic_cast<const DG_Interface_FECollection*>(tr_fes.FEColl()))
   { return false; }
   const FiniteElement *fe = el_fes.GetFE(0);
   if (fe->GetRangeType() != FiniteElement::SCALAR
       || fe->GetMapType() != FiniteElement::VALUE) { return false; }
   for (const BilinearFormIntegrator *bfi : integs)
   {
      auto *d = dynamic_cast<const HDGDiffusionIntegrator*>(bfi);
      if (!d) { return false; }
      const HDGStabilization *st = d->GetStabilization();
      if (st && !st->IsConstant()) { return false; }
   }
   return true;
}

namespace
{
/** @brief HDGFaceSideBatched()'s contraction, once the weights @a wt (NQ, NI)
    are known: the one-sided matrix of every item into @a out. Moved out of
    that routine unchanged so that a caller holding its own weights -- the
    batched reconstruction under a frozen state-dependent stabilization, see
    DarcyHybridization::FreezeFaceStabilization() -- reaches the same
    arithmetic. */
void HDGFaceSideContract(int NI, int NQ, int ND, int TRD,
                         const HDGSideTables &tab, const Vector &trs,
                         const Vector &wt, Vector &out)
{
   const int N = ND + TRD;
   out.SetSize(N * N * NI);
   Array<int> slot(tab.slot);
   const auto d_s = Reshape(tab.sref.Read(), NQ, ND, tab.nslot);
   const auto d_t = Reshape(trs.Read(), NQ, TRD);
   const auto d_w = Reshape(wt.Read(), NQ, NI);
   const int *d_slot = slot.Read();
   real_t *d_B = out.Write();
   const int nq = NQ, nd = ND, trd = TRD, n = N;

   // One thread per entry, each summed over the points in a register in
   // the association the integrator uses -- `(w * s_i) * s_j` over the
   // lower triangle, mirrored -- so each entry is the integrator's number.
   mfem::forall(NI * n * n, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int r = idx % n, cl = (idx / n) % n, k = idx / (n * n);
      const int c = d_slot[k];
      real_t sum = 0.0;
      if (r < nd && cl < nd)
      {
         // D, lower triangle accumulated, upper mirrored.
         const int i = (r >= cl) ? r : cl, j = (r >= cl) ? cl : r;
         for (int q = 0; q < nq; q++)
         {
            const real_t w = d_w(q, k);
            if (w == 0.0) { continue; }
            sum += (w * d_s(q, i, c)) * d_s(q, j, c);
         }
      }
      else if (r < nd)
      {
         // E = -w s t^T.
         const int i = r, j = cl - nd;
         for (int q = 0; q < nq; q++)
         {
            const real_t w = d_w(q, k);
            if (w == 0.0) { continue; }
            sum -= (w * d_s(q, i, c)) * d_t(q, j);
         }
      }
      else if (cl < nd)
      {
         // G = -E^T, which is how the integrator completes it.
         const int i = cl, j = r - nd;
         real_t e = 0.0;
         for (int q = 0; q < nq; q++)
         {
            const real_t w = d_w(q, k);
            if (w == 0.0) { continue; }
            e -= (w * d_s(q, i, c)) * d_t(q, j);
         }
         sum = -e;
      }
      else
      {
         // H = -w t t^T, lower triangle accumulated, upper mirrored.
         const int ri = r - nd, ci = cl - nd;
         const int i = (ri >= ci) ? ri : ci, j = (ri >= ci) ? ci : ri;
         for (int q = 0; q < nq; q++)
         {
            const real_t w = d_w(q, k);
            if (w == 0.0) { continue; }
            sum -= (w * d_t(q, i)) * d_t(q, j);
         }
      }
      d_B[r + n * cl + n * n * k] = sum;
   });
}

/// The trace shapes at @a ir's points, (NQ, TRD).
void HDGFaceSideTraceTable(const FiniteElement &tr_fe,
                           const IntegrationRule &ir, Vector &trs)
{
   const int NQ = ir.GetNPoints(), TRD = tr_fe.GetDof();
   trs.SetSize(NQ * TRD);
   trs.UseDevice(true);
   Vector t(TRD);
   real_t *p = trs.HostWrite();
   for (int q = 0; q < NQ; q++)
   {
      tr_fe.CalcShape(ir.IntPoint(q), t);
      for (int j = 0; j < TRD; j++) { p[q + NQ * j] = t(j); }
   }
}
} // namespace

void HDGFaceSideBatched(const FiniteElementSpace &tr_fes,
                        const FiniteElementSpace &el_fes,
                        const Array<BilinearFormIntegrator*> &integs,
                        const Array<int> &faces,
                        const Array<int> &sides,
                        Vector &blocks)
{
   MFEM_ASSERT(HDGFaceSideCanBatch(tr_fes, el_fes, integs),
               "these integrators do not admit the batched one-sided matrix");
   MFEM_VERIFY(faces.Size() == sides.Size(), "one side per face item");

   Mesh &mesh = *el_fes.GetMesh();
   const int NI = faces.Size();
   const int dim = mesh.Dimension();
   const int ND = el_fes.GetFE(0)->GetDof();
   blocks.UseDevice(true);
   if (NI == 0) { blocks.SetSize(0); return; }

   const FiniteElement &tr_fe = *tr_fes.GetFaceElement(faces[0]);
   const int TRD = tr_fe.GetDof();
   const int N = ND + TRD;
   blocks.SetSize(N * N * NI);

   Vector pass;
   pass.UseDevice(true);
   for (int ii = 0; ii < integs.Size(); ii++)
   {
      auto *dif = static_cast<const HDGDiffusionIntegrator*>(integs[ii]);

      // The one-sided rule, asked of the integrator on the first item; one
      // order and one geometry make it every item's.
      const IntegrationRule *ir = dif->GetIntRule();
      if (!ir)
      {
         FaceElementTransformations *ftr0 =
            mesh.GetFaceElementTransformations(faces[0]);
         const FiniteElement &el0 =
            *el_fes.GetFE(sides[0] ? ftr0->Elem2No : ftr0->Elem1No);
         ir = &dif->GetHDGFaceIntRule(tr_fe, el0, *ftr0);
      }
      const int NQ = ir->GetNPoints();

      HDGSideTables tab;
      HDGBuildSideTables(mesh, el_fes, faces, sides, *ir, tab);

      Vector trs(NQ * TRD);
      trs.UseDevice(true);
      {
         Vector t(TRD);
         real_t *p = trs.HostWrite();
         for (int q = 0; q < NQ; q++)
         {
            tr_fe.CalcShape(ir->IntPoint(q), t);
            for (int j = 0; j < TRD; j++) { p[q + NQ * j] = t(j); }
         }
      }

      // The weights: on the device from the element maps where
      // HDGFaceWeightsOnDevice() admits the integrator, and otherwise on the
      // host, HDGDiffusionIntegrator's one-sided AssembleHDGFaceMatrix() line
      // for line up to the point where it has its w. Everything after that is
      // the kernel's.
      Vector wt(NQ * NI);
      wt.UseDevice(true);
      if (HDGFaceWeightsOnDevice(*dif, el_fes))
      {
         Array<int> item_face(NI);
         for (int k = 0; k < NI; k++) { item_face[k] = k; }
         const HDGSideMaps maps(mesh, *ir, tab.eip, faces);
         HDGFaceWeightsDevice(*dif, maps, *ir, tab.eip, item_face, tab.el,
                              tab.slot, wt);
      }
      else
      {
         real_t *pw = wt.HostWrite();
         Coefficient *Q = dif->GetCoefficient();
         MatrixCoefficient *MQ = dif->GetMatrixCoefficient();
         VectorCoefficient *V = dif->GetVelocity();
         IsoparametricTransformation ftr, etr, etr1;
         Vector nor(dim), vu(dim), nh(dim), ni(dim);
         DenseMatrix mq(dim);
         const bool face_affine = HDGAffine(mesh, tr_fe.GetGeomType());
         const bool el_affine =
            HDGAffine(mesh, el_fes.GetFE(0)->GetGeomType());
         for (int k = 0; k < NI; k++)
         {
            const int f = faces[k], side = sides[k];
            const Mesh::FaceInformation fin = mesh.GetFaceInformation(f);
            const int el = fin.element[side].index;
            mesh.GetFaceTransformation(f, &ftr);
            mesh.GetElementTransformation(el, &etr);
            const IntegrationRule &eips = tab.eip.Rules()[tab.slot[k]];
            // The velocity is evaluated on side 1's element whatever the
            // side, as the integrator does.
            if (V && side != 0)
            {
               mesh.GetElementTransformation(fin.element[0].index, &etr1);
            }
            real_t el_w = 0.0;
            for (int q = 0; q < NQ; q++)
            {
               const IntegrationPoint &ip = ir->IntPoint(q);
               // The normal and the element weight are constants on an affine
               // face and element; see HDGAffine(). The element point is still
               // set for the coefficient.
               if (q == 0 || !face_affine)
               {
                  ftr.SetIntPoint(&ip);
                  CalcOrtho(ftr.Jacobian(), nor);
                  if (side != 0) { nor.Neg(); }
               }

               const IntegrationPoint &eip = eips.IntPoint(q);
               etr.SetIntPoint(&eip);
               if (q == 0 || !el_affine) { el_w = etr.Weight(); }

               real_t un = 0.;
               if (V)
               {
                  if (side != 0)
                  {
                     // Side 1's reference point at this face point, which
                     // the side-2 table does not hold.
                     FaceElementTransformations *fet =
                        mesh.GetFaceElementTransformations(f);
                     fet->SetAllIntPoints(&ip);
                     const IntegrationPoint &e1 = fet->GetElement1IntPoint();
                     etr1.SetIntPoint(&e1);
                     V->Eval(vu, etr1, e1);
                  }
                  else { V->Eval(vu, etr, eip); }
                  un = HDGSnapNormalVelocity(vu * nor, vu, nor);
               }

               real_t wn = ip.weight / el_w;
               if (!MQ)
               {
                  if (Q) { wn *= Q->Eval(etr, eip); }
                  ni.Set(wn, nor);
               }
               else
               {
                  nh.Set(wn, nor);
                  MQ->Eval(mq, etr, eip);
                  mq.MultTranspose(nh, ni);
               }
               const real_t wq = ni * nor;

               const real_t un_raw = un;
               real_t a, b;
               if (un != 0.)
               {
                  un /= std::fabs(un);
                  a = 0.5 * dif->GetAlpha() * un;
                  b = dif->GetBeta() * std::fabs(un);
               }
               else { a = 0.0; b = dif->GetBeta(); }

               const real_t face_w = ip.weight * nor.Norml2();
               pw[q + NQ * k] = dif->EvalStabilization(wq, b + a, un_raw,
                                                       face_w, 0., 0., etr);
            }
         }
      }

      Vector &out = (ii == 0) ? blocks : pass;
      HDGFaceSideContract(NI, NQ, ND, TRD, tab, trs, wt, out);

      if (ii > 0) { blocks += pass; }
   }
}

void HDGFaceSideBatched(const FiniteElementSpace &tr_fes,
                        const FiniteElementSpace &el_fes,
                        const IntegrationRule &ir,
                        const Array<int> &faces, const Array<int> &sides,
                        const Vector &wt, Vector &blocks)
{
   MFEM_VERIFY(faces.Size() == sides.Size(), "one side per face item");
   Mesh &mesh = *el_fes.GetMesh();
   const int NI = faces.Size();
   const int ND = el_fes.GetFE(0)->GetDof();
   blocks.UseDevice(true);
   if (NI == 0) { blocks.SetSize(0); return; }
   const FiniteElement &tr_fe = *tr_fes.GetFaceElement(faces[0]);
   const int TRD = tr_fe.GetDof();
   const int NQ = ir.GetNPoints();
   MFEM_VERIFY(wt.Size() == NQ * NI, "the weights are (NQ, items): "
               << wt.Size() << " against " << NQ << " x " << NI);
   HDGSideTables tab;
   HDGBuildSideTables(mesh, el_fes, faces, sides, ir, tab);
   Vector trs;
   HDGFaceSideTraceTable(tr_fe, ir, trs);
   HDGFaceSideContract(NI, NQ, ND, TRD, tab, trs, wt, blocks);
}

bool HDGFaceStabTablesOnDevice(const HDGDiffusionIntegrator &dif,
                               const FiniteElementSpace &el_fes)
{
   const Mesh *mesh = el_fes.GetMesh();
   if (!mesh || !HDGFaceGeometryOnDevice(*mesh)) { return false; }
   if (!HDGOneRule(el_fes)) { return false; }
   if (el_fes.GetFE(0)->GetMapType() != FiniteElement::VALUE) { return false; }
   if (dif.GetVelocity() || dif.GetMatrixCoefficient()) { return false; }
   Coefficient *Q = dif.GetCoefficient();
   return !Q || HDGCoefficientOnDevice(Q, *mesh);
}

void HDGFaceStabTablesDevice(const HDGDiffusionIntegrator &dif,
                             const FiniteElementSpace &el_fes,
                             const IntegrationRule &ir,
                             const Array<int> &faces, const Array<int> &sides,
                             const Array<int> &item_pair,
                             Vector &coord, Vector &facew, Vector &sdiff,
                             Vector &sel)
{
   MFEM_ASSERT(HDGFaceStabTablesOnDevice(dif, el_fes),
               "the face stabilization tables are taken on the host here");
   MFEM_VERIFY(faces.Size() == sides.Size() && faces.Size() == item_pair.Size(),
               "one side and one pair per face item");
   const int NI = faces.Size();
   if (NI == 0) { return; }
   Mesh &mesh = *el_fes.GetMesh();
   const int NQ = ir.GetNPoints();
   const int ND = el_fes.GetFE(0)->GetDof();

   // The element side: its slot, its element, its shapes at the slot's
   // reference points (one table per slot, built from one transformation per
   // slot), and the point matrices of elements and faces.
   HDGSideTables tab;
   HDGBuildSideTables(mesh, el_fes, faces, sides, ir, tab);
   const HDGSideMaps m(mesh, ir, tab.eip, faces);

   Vector qw(NQ);
   qw.UseDevice(true);
   {
      real_t *pw = qw.HostWrite();
      for (int q = 0; q < NQ; q++) { pw[q] = ir.IntPoint(q).weight; }
   }
   Coefficient *Q = dif.GetCoefficient();
   Vector qv;
   if (Q) { HDGEvalCoefficient(*Q, NQ, tab.eip, tab.el, tab.slot, qv); }

   const int dim = m.dim;
   const auto d_sh = Reshape(m.tsh.Read(), NQ, m.NV, m.NS);
   const auto d_ds = Reshape(m.tds.Read(), NQ, m.NV, dim, m.NS);
   const auto d_X = Reshape(m.X.Read(), m.NV, dim, m.NE);
   const auto d_fds = Reshape(m.fds.Read(), NQ, m.NVF, dim - 1);
   const auto d_XF = Reshape(m.XF.Read(), m.NVF, dim, m.NF);
   const auto d_sr = Reshape(tab.sref.Read(), NQ, ND, tab.nslot);
   const real_t *d_qw = qw.Read();
   const real_t *d_q = Q ? qv.Read() : nullptr;
   const int *d_el = tab.el.Read(), *d_sl = tab.slot.Read();
   const int *d_p = item_pair.Read();
   real_t *d_c = coord.ReadWrite();
   real_t *d_fw = facew.ReadWrite();
   real_t *d_sd = sdiff.ReadWrite();
   real_t *d_se = sel.ReadWrite();
   const int nq = NQ, nv = m.NV, nvf = m.NVF, d = dim, nd = ND;
   const real_t beta = dif.GetBeta();

   mfem::forall(NQ * NI, [=] MFEM_HOST_DEVICE (int qk)
   {
      const int q = qk % nq, k = qk / nq;
      const int e = d_el[k], s = d_sl[k], p = d_p[k];
      const int idx = q + nq * p;

      // CalcOrtho() of the face Jacobian. Its sign (negated on side 2 by
      // the host) never reaches a stored value: only n.n and |n| do.
      real_t n[3];
      HDGFaceNormal(q, k, nvf, d, d_fds, d_XF, n);

      // The element's Jacobian at the face point, ElTr->Weight(), and
      // wn = ip.weight / Weight() times the coefficient.
      real_t J[9];
      for (int j = 0; j < d; j++)
         for (int i = 0; i < d; i++)
         {
            real_t sum = 0.0;
            for (int v = 0; v < nv; v++) { sum += d_X(v, i, e) * d_ds(q, v, j, s); }
            J[i + d * j] = sum;
         }
      const real_t ipw = d_qw[q];
      real_t wn = ipw / HDGJacobianWeight(J, d, d);
      if (d_q) { wn *= d_q[qk]; }
      // ni = wn n, wq = ni . n, as Vector::Set() and operator* form them.
      real_t wq = 0.0;
      for (int i = 0; i < d; i++) { wq += (wn * n[i]) * n[i]; }

      // Vector::Norml2()'s scaled sum, in order.
      real_t scale = 0.0, ssq = 0.0;
      for (int i = 0; i < d; i++)
      {
         const real_t a = fabs(n[i]);
         if (a > 0.0)
         {
            if (scale <= a)
            {
               const real_t r = scale / a;
               ssq = ssq * (r * r) + 1.0;
               scale = a;
            }
            else
            {
               const real_t r = a / scale;
               ssq += r * r;
            }
         }
      }
      const real_t face_w = ipw * (scale * sqrt(ssq));
      d_fw[idx] = face_w;
      // No velocity: un = 0, so a = 0 and b = beta.
      d_sd[idx] = (face_w != 0.) ? wq * (beta + 0.0) / face_w : 0.;

      // The physical point, as IsoparametricTransformation::Transform().
      for (int i = 0; i < d; i++)
      {
         real_t sum = 0.0;
         for (int v = 0; v < nv; v++) { sum += d_X(v, i, e) * d_sh(q, v, s); }
         d_c[i + d * idx] = sum;
      }
      for (int i = 0; i < nd; i++) { d_se[q + nq * (i + nd * p)] = d_sr(q, i, s); }
   });
}


// ---------------------------------------------------------------------------
// The compensated assembly of B and C (DarcyHybridization::
// SetCompensatedAssembly()): every entry its exact value rounded once.
// ---------------------------------------------------------------------------

namespace
{

/** @name Double-word arithmetic in real_t

    A value is the unevaluated pair hi + lo, |lo| <= ulp(hi)/2, so hi is the
    pair rounded to real_t. The algorithms are the QD library's (Hida, Li and
    Bailey), with TwoProduct by one FMA; about twice real_t's precision, and
    no FP64 in a single-precision build. Nothing here may be reassociated;
    see HDGTwoSum() in darcyhybridization.cpp for what the compilers do. */
///@{
struct HDGDW { real_t hi, lo; };

MFEM_HOST_DEVICE inline real_t HDGDWFma(real_t a, real_t b, real_t c)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
   return fma(a, b, c);
#else
   return std::fma(a, b, c);
#endif
}

MFEM_HOST_DEVICE inline HDGDW HDGDWTwoSum(real_t a, real_t b)
{
   const real_t s = a + b, z = s - a;
   return { s, (a - (s - z)) + (b - z) };
}

MFEM_HOST_DEVICE inline HDGDW HDGDWQuick(real_t a, real_t b)
{
   const real_t s = a + b;
   return { s, b - (s - a) };
}

MFEM_HOST_DEVICE inline HDGDW HDGDWAdd(HDGDW a, HDGDW b)
{
   HDGDW s = HDGDWTwoSum(a.hi, b.hi);
   const HDGDW t = HDGDWTwoSum(a.lo, b.lo);
   s.lo += t.hi;
   s = HDGDWQuick(s.hi, s.lo);
   s.lo += t.lo;
   return HDGDWQuick(s.hi, s.lo);
}

MFEM_HOST_DEVICE inline HDGDW HDGDWNeg(HDGDW a) { return { -a.hi, -a.lo }; }

MFEM_HOST_DEVICE inline HDGDW HDGDWMul(HDGDW a, HDGDW b)
{
   const real_t p = a.hi * b.hi;
   real_t e = HDGDWFma(a.hi, b.hi, -p);
   e += a.hi * b.lo + a.lo * b.hi;
   return HDGDWQuick(p, e);
}

MFEM_HOST_DEVICE inline HDGDW HDGDWDiv(HDGDW a, HDGDW b)
{
   const real_t q1 = a.hi / b.hi;
   HDGDW r = HDGDWAdd(a, HDGDWNeg(HDGDWMul({ q1, 0.0 }, b)));
   const real_t q2 = r.hi / b.hi;
   r = HDGDWAdd(r, HDGDWNeg(HDGDWMul({ q2, 0.0 }, b)));
   const real_t q3 = r.hi / b.hi;
   return HDGDWAdd(HDGDWQuick(q1, q2), { q3, 0.0 });
}
///@}

/// C(n, k), exactly, for the small n these tables take.
MFEM_HOST_DEVICE inline int HDGBinom(int n, int k)
{
   if (k < 0 || k > n) { return 0; }
   int r = 1;
   for (int i = 1; i <= k; i++) { r = r * (n - k + i) / i; }
   return r;
}

/// p^n for a small integer p, 0^0 = 1.
MFEM_HOST_DEVICE inline int HDGIPow(int p, int n)
{
   int r = 1;
   for (int i = 0; i < n; i++) { r *= p; }
   return r;
}

/** @brief The reference stage, on the device: each basis rebuilt from its
    element's nodes, its integrals exact.

    @a Cu / @a Cp / @a Ct: phi_j = sum_m C(m, j) X^a_m Y^b_m, the monomial
    Vandermonde of the element's nodes inverted in double-word arithmetic.
    On a triangle X = x, Y = y; on a square X = 2x - 1, Y = 2y - 1, centred
    and scaled to [-1, 1] -- plain monomials on [0, 1]^2 are so ill
    conditioned at Q_4 that double-word arithmetic lost the identity to
    1.2 float eps (measured on the RTX 2070), and these keep the integrals
    as simple: int_0^1 (2x - 1)^n dx = 1/(n + 1) for n even, 0 for n odd.
    The trace's segment keeps s^a on [0, 1].
    @a T(s, k, j, d) = int_ref m_s psi_k d_d phi_j, m_0 = 1, m_1 = xi,
    m_2 = eta (the moments a bilinear map's adj(J) needs), each the exact
    monomial integrals' combination. @a S(slot, i, j) = int_0^1 phi_i(xi(s))
    mu_j(s) ds on the element's local edge `slot / 2` in orientation
    `slot % 2`, xi(s) as Mesh::GetLocalSegToTriTransformation() maps it.
    Every table a (hi, lo) pair of arrays. */
struct HDGCompRef
{
   int tri {0};          ///< triangle (1) or square (0)
   int nu {0}, np {0}, nt {0}, ns {0}, nslot {0}, nv {0};
   Vector Th, Tl;        ///< (2, nu, np, ns) as T[((s*np + k)*nu + j)*2 + d]
   Vector Sh, Sl;        ///< (nt, nu, nslot) as S[(slot*nu + i)*nt + j]
   Array<int> edges;     ///< 2 per local edge, the element's vertex numbers
};

/// The monomials of P_k (triangle) or Q_k (square), or of P_k on a segment.
void HDGMonomials(int geom, int k, Array<int> &ab)
{
   ab.SetSize(0);
   for (int a = 0; a <= k; a++)
   {
      for (int b = 0; b <= (geom == Geometry::SEGMENT ? 0 : k); b++)
      {
         if (geom == Geometry::TRIANGLE && a + b > k) { continue; }
         ab.Append(a);
         ab.Append(b);
      }
   }
}

void HDGCompBuildRef(const FiniteElement &fu, const FiniteElement &fp,
                     const FiniteElement *ft, HDGCompRef &R)
{
   const Geometry::Type g = fu.GetGeomType();
   R.tri = (g == Geometry::TRIANGLE) ? 1 : 0;
   R.nu = fu.GetDof();
   R.np = fp.GetDof();
   R.nt = ft ? ft->GetDof() : 0;
   R.ns = R.tri ? 1 : 3;
   R.nv = R.tri ? 3 : 4;
   const int ku = fu.GetOrder(), kp = fp.GetOrder();
   const int kt = ft ? ft->GetOrder() : -1;

   // Configuration, uploaded: the monomials' exponents, the nodes, the
   // reference element's vertices and edges.
   Array<int> mu, mp, mt;
   HDGMonomials(g, ku, mu);
   HDGMonomials(g, kp, mp);
   if (ft) { HDGMonomials(Geometry::SEGMENT, kt, mt); }
   MFEM_VERIFY(mu.Size() == 2 * R.nu && mp.Size() == 2 * R.np
               && mt.Size() == 2 * R.nt, "the elements' dofs are not the full "
               "polynomial spaces the compensated assembly rebuilds");
   const int NM = R.nu + R.np + R.nt;
   Array<int> mono(2 * NM), moff(4), noff(4);
   moff[0] = 0; moff[1] = R.nu; moff[2] = R.nu + R.np; moff[3] = NM;
   for (int i = 0; i < mu.Size(); i++) { mono[i] = mu[i]; }
   for (int i = 0; i < mp.Size(); i++) { mono[2 * R.nu + i] = mp[i]; }
   for (int i = 0; i < mt.Size(); i++) { mono[2 * (R.nu + R.np) + i] = mt[i]; }
   Vector nodes(2 * NM);
   {
      const FiniteElement *fes[3] = { &fu, &fp, ft };
      int c = 0;
      for (int f = 0; f < 3; f++)
      {
         if (!fes[f]) { continue; }
         const IntegrationRule &nd = fes[f]->GetNodes();
         for (int i = 0; i < nd.GetNPoints(); i++, c++)
         {
            nodes(2 * c) = nd.IntPoint(i).x;
            nodes(2 * c + 1) = (f == 2) ? 0.0 : nd.IntPoint(i).y;
         }
      }
   }
   const IntegrationRule &rv = *Geometries.GetVertices(g);
   const int ne = R.tri ? 3 : 4;
   R.nslot = 2 * ne;
   R.edges.SetSize(2 * ne);
   Array<int> refv(2 * R.nv);
   for (int v = 0; v < R.nv; v++)
   {
      refv[2 * v] = (int)rv.IntPoint(v).x;
      refv[2 * v + 1] = (int)rv.IntPoint(v).y;
   }
   for (int e = 0; e < ne; e++)
   {
      R.edges[2 * e] = R.tri ? Geometry::Constants<Geometry::TRIANGLE>::Edges[e][0]
                       : Geometry::Constants<Geometry::SQUARE>::Edges[e][0];
      R.edges[2 * e + 1] = R.tri ?
                           Geometry::Constants<Geometry::TRIANGLE>::Edges[e][1]
                           : Geometry::Constants<Geometry::SQUARE>::Edges[e][1];
   }

   // ---- the three Vandermonde inverses, one thread each.
   Vector Ch(NM * NM), Cl(NM * NM), Vh(NM * NM), Vl(NM * NM);
   for (Vector *v : { &Ch, &Cl, &Vh, &Vl, &nodes }) { v->UseDevice(true); }
   {
      const int *d_mono = mono.Read(), *d_moff = moff.Read();
      const real_t *d_nod = nodes.Read();
      real_t *d_Ch = Ch.Write(), *d_Cl = Cl.Write();
      real_t *d_Vh = Vh.Write(), *d_Vl = Vl.Write();
      const int nm_all = NM, tri = R.tri;
      mfem::forall(3, [=] MFEM_HOST_DEVICE (int f)
      {
         const int o = d_moff[f], n = d_moff[f + 1] - o;
         // Square blocks laid out in the (NM, NM) arrays at row o, column o.
         auto V = [&](int i, int m) -> int { return (o + i) * nm_all + o + m; };
         const bool shift = (f < 2) && !tri;
         for (int i = 0; i < n; i++)
         {
            const real_t x = d_nod[2 * (o + i)], y = d_nod[2 * (o + i) + 1];
            // 2x - 1 exactly, as a pair
            const HDGDW X = shift ? HDGDWTwoSum(2 * x, -1.0) : HDGDW{ x, 0.0 };
            const HDGDW Y = shift ? HDGDWTwoSum(2 * y, -1.0) : HDGDW{ y, 0.0 };
            for (int m = 0; m < n; m++)
            {
               HDGDW v = { 1.0, 0.0 };
               for (int t = 0; t < d_mono[2 * (o + m)]; t++) { v = HDGDWMul(v, X); }
               for (int t = 0; t < d_mono[2 * (o + m) + 1]; t++) { v = HDGDWMul(v, Y); }
               d_Vh[V(i, m)] = v.hi;
               d_Vl[V(i, m)] = v.lo;
               d_Ch[V(i, m)] = (i == m) ? 1.0 : 0.0;
               d_Cl[V(i, m)] = 0.0;
            }
         }
         // Gauss-Jordan with partial pivoting on [V | I]: V C = I.
         for (int c = 0; c < n; c++)
         {
            int pv = c;
            for (int r = c + 1; r < n; r++)
            {
               if (fabs(d_Vh[V(r, c)]) > fabs(d_Vh[V(pv, c)])) { pv = r; }
            }
            if (pv != c)
            {
               for (int t = 0; t < n; t++)
               {
                  real_t w;
                  w = d_Vh[V(c, t)]; d_Vh[V(c, t)] = d_Vh[V(pv, t)]; d_Vh[V(pv, t)] = w;
                  w = d_Vl[V(c, t)]; d_Vl[V(c, t)] = d_Vl[V(pv, t)]; d_Vl[V(pv, t)] = w;
                  w = d_Ch[V(c, t)]; d_Ch[V(c, t)] = d_Ch[V(pv, t)]; d_Ch[V(pv, t)] = w;
                  w = d_Cl[V(c, t)]; d_Cl[V(c, t)] = d_Cl[V(pv, t)]; d_Cl[V(pv, t)] = w;
               }
            }
            const HDGDW piv = { d_Vh[V(c, c)], d_Vl[V(c, c)] };
            for (int t = 0; t < n; t++)
            {
               HDGDW a = HDGDWDiv({ d_Vh[V(c, t)], d_Vl[V(c, t)] }, piv);
               d_Vh[V(c, t)] = a.hi; d_Vl[V(c, t)] = a.lo;
               a = HDGDWDiv({ d_Ch[V(c, t)], d_Cl[V(c, t)] }, piv);
               d_Ch[V(c, t)] = a.hi; d_Cl[V(c, t)] = a.lo;
            }
            for (int r = 0; r < n; r++)
            {
               if (r == c) { continue; }
               const HDGDW fct = { d_Vh[V(r, c)], d_Vl[V(r, c)] };
               for (int t = 0; t < n; t++)
               {
                  HDGDW a = HDGDWAdd({ d_Vh[V(r, t)], d_Vl[V(r, t)] },
                                     HDGDWNeg(HDGDWMul(fct, { d_Vh[V(c, t)], d_Vl[V(c, t)] })));
                  d_Vh[V(r, t)] = a.hi; d_Vl[V(r, t)] = a.lo;
                  a = HDGDWAdd({ d_Ch[V(r, t)], d_Cl[V(r, t)] },
                               HDGDWNeg(HDGDWMul(fct, { d_Ch[V(c, t)], d_Cl[V(c, t)] })));
                  d_Ch[V(r, t)] = a.hi; d_Cl[V(r, t)] = a.lo;
               }
            }
         }
      });
   }

   // ---- T: one thread per entry, the exact monomial integrals.
   const int nu = R.nu, np = R.np, nt = R.nt, ns = R.ns, tri = R.tri;
   R.Th.SetSize(2 * nu * np * ns); R.Tl.SetSize(2 * nu * np * ns);
   R.Th.UseDevice(true); R.Tl.UseDevice(true);
   {
      const int *d_mono = mono.Read(), *d_moff = moff.Read();
      const real_t *d_Ch = Ch.Read(), *d_Cl = Cl.Read();
      real_t *d_Th = R.Th.Write(), *d_Tl = R.Tl.Write();
      const int nm_all = NM;
      mfem::forall(2 * nu * np * ns, [=] MFEM_HOST_DEVICE (int idx)
      {
         const int d = idx % 2, j = (idx / 2) % nu, k = (idx / (2 * nu)) % np;
         const int sm = idx / (2 * nu * np);
         const int ou = d_moff[0], op = d_moff[1];
         HDGDW acc = { 0.0, 0.0 };
         for (int m = 0; m < np; m++)
         {
            const HDGDW cp = { d_Ch[(op + m) * nm_all + op + k], d_Cl[(op + m) * nm_all + op + k] };
            for (int mm = 0; mm < nu; mm++)
            {
               const int au = d_mono[2 * (ou + mm)], bu = d_mono[2 * (ou + mm) + 1];
               const int fac = d ? bu : au;
               if (fac == 0) { continue; }
               HDGDW I;
               if (tri)
               {
                  // int x^a y^b over the reference triangle = a! b!/(a+b+2)!
                  const int a = d_mono[2 * (op + m)] + au - (d ? 0 : 1) + (sm == 1 ? 1 : 0);
                  const int b = d_mono[2 * (op + m) + 1] + bu - (d ? 1 : 0) + (sm == 2 ? 1 : 0);
                  const int den = HDGBinom(a + b, a) * (a + b + 1) * (a + b + 2);
                  I = HDGDWDiv({ (real_t)fac, 0.0 }, { (real_t)den, 0.0 });
               }
               else
               {
                  // X = 2x - 1: d/dx X^a = 2a X^(a-1); int_0^1 X^n dx is
                  // 1/(n+1), n even, else 0; the moment xi = (X + 1)/2 keeps
                  // exactly one parity, 1/(2(n+1)) or 1/(2(n+2)).
                  const int A = d_mono[2 * (op + m)] + au - (d ? 0 : 1);
                  const int Bx = d_mono[2 * (op + m) + 1] + bu - (d ? 1 : 0);
                  auto I1 = [](int n, bool mom, int &num, int &den)
                  {
                     if (!mom) { num = (n % 2 == 0) ? 1 : 0; den = n + 1; }
                     else if (n % 2 == 0) { num = 1; den = 2 * (n + 1); }
                     else { num = 1; den = 2 * (n + 2); }
                  };
                  int na, da, nb, db;
                  I1(A, sm == 1, na, da);
                  I1(Bx, sm == 2, nb, db);
                  if (na * nb == 0) { continue; }
                  I = HDGDWDiv({ (real_t)(2 * fac), 0.0 }, { (real_t)(da * db), 0.0 });
               }
               const HDGDW cu = { d_Ch[(ou + mm) * nm_all + ou + j], d_Cl[(ou + mm) * nm_all + ou + j] };
               acc = HDGDWAdd(acc, HDGDWMul(HDGDWMul(cp, cu), I));
            }
         }
         d_Th[idx] = acc.hi;
         d_Tl[idx] = acc.lo;
      });
   }

   // ---- S: one thread per entry; phi_i along the edge is a polynomial in
   // s with integer coefficients, integrated against mu_j exactly.
   R.Sh.SetSize(R.nslot * nu * nt); R.Sl.SetSize(R.nslot * nu * nt);
   R.Sh.UseDevice(true); R.Sl.UseDevice(true);
   if (nt > 0)
   {
      const int *d_mono = mono.Read(), *d_moff = moff.Read();
      const int *d_ref = refv.Read(), *d_edg = R.edges.Read();
      const real_t *d_Ch = Ch.Read(), *d_Cl = Cl.Read();
      real_t *d_Sh = R.Sh.Write(), *d_Sl = R.Sl.Write();
      const int nm_all = NM;
      constexpr int MAXD = 2 * HDGCompensatedMaxOrder() + 1;
      mfem::forall(R.nslot * nu * nt, [=] MFEM_HOST_DEVICE (int idx)
      {
         const int j = idx % nt, i = (idx / nt) % nu, slot = idx / (nt * nu);
         const int le = slot / 2, o = slot % 2;
         const int ou = d_moff[0], ot = d_moff[2];
         // xi(s) = P0 + s (P1 - P0): column so[q] of the local point matrix
         // is the edge's vertex q, so[] = {0,1} or {1,0}.
         const int v0 = d_edg[2 * le + (o ? 1 : 0)], v1 = d_edg[2 * le + (o ? 0 : 1)];
         // In the basis's own variables: X(s) = c0 + c1 s, integer
         // coefficients either way (X = 2x - 1 on a square).
         const int sc = tri ? 1 : 2, sh = tri ? 0 : 1;
         const int x0 = sc * d_ref[2 * v0] - sh, y0 = sc * d_ref[2 * v0 + 1] - sh;
         const int dx = sc * (d_ref[2 * v1] - d_ref[2 * v0]);
         const int dy = sc * (d_ref[2 * v1 + 1] - d_ref[2 * v0 + 1]);
         // M_n = int_0^1 s^n mu_j(s) ds
         HDGDW M[MAXD];
         for (int n = 0; n < MAXD; n++)
         {
            M[n] = { 0.0, 0.0 };
            for (int t = 0; t < nt; t++)
            {
               const HDGDW ct = { d_Ch[(ot + t) * nm_all + ot + j], d_Cl[(ot + t) * nm_all + ot + j] };
               const int tt = d_mono[2 * (ot + t)];
               M[n] = HDGDWAdd(M[n], HDGDWDiv(ct, { (real_t)(n + tt + 1), 0.0 }));
            }
         }
         HDGDW acc = { 0.0, 0.0 };
         for (int m = 0; m < nu; m++)
         {
            const int a = d_mono[2 * (ou + m)], b = d_mono[2 * (ou + m) + 1];
            HDGDW pm = { 0.0, 0.0 };
            for (int p = 0; p <= a; p++)
            {
               const int cx = HDGBinom(a, p) * HDGIPow(x0, a - p) * HDGIPow(dx, p);
               if (cx == 0) { continue; }
               for (int q = 0; q <= b; q++)
               {
                  const int cy = HDGBinom(b, q) * HDGIPow(y0, b - q) * HDGIPow(dy, q);
                  if (cy == 0) { continue; }
                  pm = HDGDWAdd(pm, HDGDWMul({ (real_t)(cx * cy), 0.0 }, M[p + q]));
               }
            }
            const HDGDW cu = { d_Ch[(ou + m) * nm_all + ou + i], d_Cl[(ou + m) * nm_all + ou + i] };
            acc = HDGDWAdd(acc, HDGDWMul(cu, pm));
         }
         d_Sh[idx] = acc.hi;
         d_Sl[idx] = acc.lo;
      });
   }
}

/// The element vertices, (NV, 2, NE), the transformation's point matrices.
const FiniteElement &HDGCompVertices(const Mesh &mesh, Vector &X)
{
   return HDGElementPointMatrices(mesh, X);
}

} // namespace

bool HDGCompensatedAssemblyCanBatch(const FiniteElementSpace &u_fes,
                                    const FiniteElementSpace &p_fes,
                                    const FiniteElementSpace &tr_fes,
                                    std::string *why)
{
   auto no = [&](const char *w) { if (why) { *why = w; } return false; };
   const Mesh *mesh = u_fes.GetMesh();
   if (!mesh || mesh != p_fes.GetMesh() || mesh != tr_fes.GetMesh())
   { return no("the spaces are not on one mesh"); }
   if (mesh->NURBSext) { return no("a NURBS mesh"); }
   if (mesh->Dimension() != 2 || mesh->SpaceDimension() != 2)
   { return no("not a 2-D mesh in 2-D"); }
   // The trace too: the C kernel takes one trace element for every face,
   // and a per-face order (SetTraceOrders(), p-adaptivity) is a different
   // element on some of them.
   if (!HDGUniformMesh(*mesh, u_fes) || p_fes.IsVariableOrder()
       || tr_fes.IsVariableOrder())
   { return no("not a conforming mesh of one geometry and one order"); }
   const Geometry::Type g = mesh->GetElementBaseGeometry(0);
   if (g != Geometry::TRIANGLE && g != Geometry::SQUARE)
   { return no("elements other than triangles or squares"); }
   const GridFunction *nodes = mesh->GetNodes();
   if (nodes && nodes->FESpace()->GetFE(0)->GetOrder() != 1)
   { return no("curved elements (nodes of order above 1)"); }
   if (u_fes.GetVDim() != 2 || p_fes.GetVDim() != 1 || tr_fes.GetVDim() != 1)
   { return no("a flux space of vdim other than 2, or a vector potential or trace"); }
   if (!dynamic_cast<const DG_Interface_FECollection*>(tr_fes.FEColl()))
   { return no("a trace space other than DG_Interface"); }
   const FiniteElement *fes[2] = { u_fes.GetFE(0), p_fes.GetFE(0) };
   for (const FiniteElement *fe : fes)
   {
      if (!dynamic_cast<const NodalFiniteElement*>(fe))
      { return no("a non-nodal element basis"); }
      if (fe->GetMapType() != FiniteElement::VALUE
          || fe->GetRangeType() != FiniteElement::SCALAR)
      { return no("an element that is not VALUE-mapped and scalar"); }
      const int k = fe->GetOrder();
      if (k > HDGCompensatedMaxOrder()) { return no("an order above the maximum"); }
      const int n = (g == Geometry::TRIANGLE) ? (k + 1) * (k + 2) / 2 : (k + 1) *
                    (k + 1);
      if (fe->GetDof() != n) { return no("dofs other than the full P_k or Q_k"); }
   }
   Array<int> ev, eo;
   mesh->GetElementEdges(0, ev, eo);
   const FiniteElement *tf = tr_fes.GetFaceElement(ev[0]);
   if (!tf || !dynamic_cast<const NodalFiniteElement*>(tf)
       || tf->GetDof() != tf->GetOrder() + 1
       || tf->GetOrder() > HDGCompensatedMaxOrder())
   { return no("a trace element that is not one nodal segment element"); }
   for (int e = 0; e < mesh->GetNE(); e++)
   {
      if (u_fes.GetFE(e) != fes[0] || p_fes.GetFE(e) != fes[1])
      { return no("not one element per space"); }
   }
   return true;
}

void HDGCompensatedDivBatched(const FiniteElementSpace &u_fes,
                              const FiniteElementSpace &p_fes,
                              Vector &emat)
{
   Mesh &mesh = *u_fes.GetMesh();
   Array<int> ev, eo;
   mesh.GetElementEdges(0, ev, eo);
   HDGCompRef R;
   HDGCompBuildRef(*u_fes.GetFE(0), *p_fes.GetFE(0), nullptr, R);
   (void)ev;
   const int NE = mesh.GetNE(), nu = R.nu, np = R.np, w = 2 * nu;
   Vector X;
   HDGCompVertices(mesh, X);
   emat.SetSize(np * w * NE);
   emat.UseDevice(true);
   const real_t *d_X = X.Read();
   const real_t *d_Th = R.Th.Read(), *d_Tl = R.Tl.Read();
   real_t *d_B = emat.Write();
   const int nv = R.nv, tri = R.tri;
   mfem::forall(NE * np * w, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int i = idx % np, col = (idx / np) % w, e = idx / (np * w);
      const int c = col / nu, a = col % nu;
      auto Xv = [&](int v, int x) { return d_X[v + nv * (x + 2 * e)]; };
      auto T = [&](int sm, int d) -> HDGDW
      {
         const int t = ((sm * np + i) * nu + a) * 2 + d;
         return { d_Th[t], d_Tl[t] };
      };
      HDGDW acc;
      if (tri)
      {
         // J = [x1 - x0, x2 - x0], exact as pairs; adj(J) row d, column c.
         const HDGDW t1x = HDGDWTwoSum(Xv(1, 0), -Xv(0, 0));
         const HDGDW t1y = HDGDWTwoSum(Xv(1, 1), -Xv(0, 1));
         const HDGDW t2x = HDGDWTwoSum(Xv(2, 0), -Xv(0, 0));
         const HDGDW t2y = HDGDWTwoSum(Xv(2, 1), -Xv(0, 1));
         const HDGDW a0 = c ? HDGDWNeg(t2x) : t2y;   // adj(0, c)
         const HDGDW a1 = c ? t1x : HDGDWNeg(t1y);   // adj(1, c)
         acc = HDGDWAdd(HDGDWMul(T(0, 0), a0), HDGDWMul(T(0, 1), a1));
      }
      else
      {
         // x = v0 + xi b + eta cc + xi eta dv: J = [b + eta dv, cc + xi dv].
         HDGDW b[2], cc[2], dv[2];
         for (int x = 0; x < 2; x++)
         {
            b[x] = HDGDWTwoSum(Xv(1, x), -Xv(0, x));
            cc[x] = HDGDWTwoSum(Xv(3, x), -Xv(0, x));
            dv[x] = HDGDWAdd(HDGDWTwoSum(Xv(0, x), -Xv(1, x)),
                             HDGDWTwoSum(Xv(2, x), -Xv(3, x)));
         }
         // adj(0, c) = alpha + xi beta, adj(1, c) = gamma + eta delta
         const HDGDW al = c ? HDGDWNeg(cc[0]) : cc[1];
         const HDGDW be = c ? HDGDWNeg(dv[0]) : dv[1];
         const HDGDW ga = c ? b[0] : HDGDWNeg(b[1]);
         const HDGDW de = c ? dv[0] : HDGDWNeg(dv[1]);
         acc = HDGDWAdd(HDGDWAdd(HDGDWMul(T(0, 0), al), HDGDWMul(T(1, 0), be)),
                        HDGDWAdd(HDGDWMul(T(0, 1), ga), HDGDWMul(T(2, 1), de)));
      }
      d_B[i + np * col + np * w * e] = acc.hi;
   });
}

void HDGCompensatedTraceJumpBatched(const FiniteElementSpace &tr_fes,
                                    const FiniteElementSpace &u_fes,
                                    const FiniteElementSpace &p_fes,
                                    real_t sign, const Array<int> &faces,
                                    const Array<int> &sides, Vector &blocks)
{
   MFEM_VERIFY(faces.Size() == sides.Size(), "one side per face item");
   Mesh &mesh = *u_fes.GetMesh();
   const int NI = faces.Size();
   blocks.UseDevice(true);
   if (NI == 0) { blocks.SetSize(0); return; }
   const FiniteElement &tf = *tr_fes.GetFaceElement(faces[0]);
   HDGCompRef R;
   HDGCompBuildRef(*u_fes.GetFE(0), *p_fes.GetFE(0), &tf, R);
   const int nu = R.nu, nt = R.nt, nr = 2 * nu;
   blocks.SetSize(nr * nt * NI);

   // Topology, uploaded: per item its element, its slot, and element 1's
   // slot (whose edge the face parametrises, and whose normal it takes).
   Array<int> it_e1(NI), it_s1(NI), it_s(NI);
   Vector it_sg(NI);
   for (int k = 0; k < NI; k++)
   {
      int e1, e2, inf1, inf2;
      mesh.GetFaceElements(faces[k], &e1, &e2);
      mesh.GetFaceInfos(faces[k], &inf1, &inf2);
      MFEM_VERIFY(sides[k] == 0 || e2 >= 0, "side 2 of a boundary face");
      it_e1[k] = e1;
      it_s1[k] = 2 * (inf1 / 64) + (inf1 % 64);
      it_s[k] = sides[k] ? 2 * (inf2 / 64) + (inf2 % 64) : it_s1[k];
      it_sg[k] = sides[k] ? -sign : sign;
   }
   it_sg.UseDevice(true);
   Vector X;
   HDGCompVertices(mesh, X);
   const real_t *d_X = X.Read(), *d_sg = it_sg.Read();
   const int *d_e1 = it_e1.Read(), *d_s1 = it_s1.Read(), *d_s = it_s.Read();
   const int *d_edg = R.edges.Read();
   const real_t *d_Sh = R.Sh.Read(), *d_Sl = R.Sl.Read();
   real_t *d_B = blocks.Write();
   const int nv = R.nv;
   mfem::forall(NI * nr * nt, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int r = idx % nr, j = (idx / nr) % nt, k = idx / (nr * nt);
      const int d = r / nu, i = r % nu;
      const int e = d_e1[k], s1 = d_s1[k], le = s1 / 2, o = s1 % 2;
      // The face's own direction: element 1's local edge as the face maps
      // onto it, start to end; CalcOrtho() of that tangent. On a 2-D
      // conforming mesh element 1's orientation is always 0 (MFEM orients an
      // edge by its first element; checked on generated and file meshes), so
      // the swap is for completeness, and a falsification of it is inert.
      const int vs = d_edg[2 * le + (o ? 1 : 0)], ve = d_edg[2 * le + (o ? 0 : 1)];
      const HDGDW tx = HDGDWTwoSum(d_X[ve + nv * (0 + 2 * e)],
                                   -d_X[vs + nv * (0 + 2 * e)]);
      const HDGDW ty = HDGDWTwoSum(d_X[ve + nv * (1 + 2 * e)],
                                   -d_X[vs + nv * (1 + 2 * e)]);
      const HDGDW n = d ? HDGDWNeg(tx) : ty;
      const int t = (d_s[k] * nu + i) * nt + j;
      const HDGDW v = HDGDWMul(HDGDWMul(n, { d_Sh[t], d_Sl[t] }), { d_sg[k], 0.0 });
      d_B[r + nr * j + nr * nt * k] = v.hi;
   });
}


namespace
{

/// The largest 1D order the device shape builder's per-thread arrays hold.
constexpr int HDGShapeMaxP = 16;

/** @brief Poly_1D::Basis::Eval(y, u) and Eval(y, u, d) for a Barycentric
    basis on nodes @a x (p + 1 of them), with the weights its constructor
    forms, in its order. @a d may be null. */
MFEM_HOST_DEVICE inline void HDGBary1D(int p, const real_t *x, real_t y,
                                       real_t *u, real_t *d)
{
   if (p == 0)
   {
      u[0] = 1.0;
      if (d) { d[0] = 0.0; }
      return;
   }
   real_t w[HDGShapeMaxP + 1];
   for (int i = 0; i <= p; i++) { w[i] = 1.0; }
   for (int i = 0; i <= p; i++)
   {
      for (int j = 0; j < i; j++)
      {
         const real_t xij = x[i] - x[j];
         w[i] *= xij;
         w[j] *= -xij;
      }
   }
   for (int i = 0; i <= p; i++) { w[i] = 1.0/w[i]; }

   int i, k;
   real_t l, lk = 1.0;
   for (k = 0; k < p; k++)
   {
      if (y >= (x[k] + x[k+1])/2)
      {
         lk *= y - x[k];
      }
      else
      {
         for (i = k+1; i <= p; i++)
         {
            lk *= y - x[i];
         }
         break;
      }
   }
   l = lk * (y - x[k]);
   if (!d)
   {
      for (i = 0; i < k; i++)
      {
         u[i] = l * w[i] / (y - x[i]);
      }
      u[k] = lk * w[k];
      for (i++; i <= p; i++)
      {
         u[i] = l * w[i] / (y - x[i]);
      }
      return;
   }
   real_t sk = 0.0, si;
   for (i = 0; i < k; i++)
   {
      si = 1.0/(y - x[i]);
      sk += si;
      u[i] = l * si * w[i];
   }
   u[k] = lk * w[k];
   for (i++; i <= p; i++)
   {
      si = 1.0/(y - x[i]);
      sk += si;
      u[i] = l * si * w[i];
   }
   const real_t lp = l * sk + lk;
   for (i = 0; i < k; i++)
   {
      d[i] = (lp * w[i] - u[i])/(y - x[i]);
   }
   d[k] = sk * u[k];
   for (i++; i <= p; i++)
   {
      d[i] = (lp * w[i] - u[i])/(y - x[i]);
   }
}

/// Poly_1D::CalcChebyshev(p, x, u) and (p, x, u, d); @a d may be null.
MFEM_HOST_DEVICE inline void HDGCheb1D(int p, real_t x, real_t *u, real_t *d)
{
   real_t z;
   u[0] = 1.;
   if (d) { d[0] = 0.; }
   if (p == 0) { return; }
   u[1] = z = 2.*x - 1.;
   if (d) { d[1] = 2.; }
   for (int n = 1; n < p; n++)
   {
      u[n+1] = 2*z*u[n] - u[n-1];
      if (d) { d[n+1] = (n + 1)*(z*d[n]/n + 2*u[n]); }
   }
}

/** @brief The Chebyshev product basis of a simplex at one point, in the
    L2/H1 triangle and tetrahedron elements' order: @a u (ND) and, when
    @a du is given, its reference derivatives (ND, dim) column-major, each
    as those elements' CalcShape()/CalcDShape() forms them. */
MFEM_HOST_DEVICE inline void HDGSimplexBasis(int p, int dim, const real_t *X,
                                             real_t *u, real_t *du, int nd)
{
   real_t sx[HDGShapeMaxP + 1], sy[HDGShapeMaxP + 1], sz[HDGShapeMaxP + 1],
          sl[HDGShapeMaxP + 1];
   real_t dx[HDGShapeMaxP + 1], dy[HDGShapeMaxP + 1], dz[HDGShapeMaxP + 1],
          dl[HDGShapeMaxP + 1];
   const bool g = (du != nullptr);
   if (dim == 2)
   {
      HDGCheb1D(p, X[0], sx, g ? dx : nullptr);
      HDGCheb1D(p, X[1], sy, g ? dy : nullptr);
      HDGCheb1D(p, 1. - X[0] - X[1], sl, g ? dl : nullptr);
      for (int o = 0, j = 0; j <= p; j++)
         for (int i = 0; i + j <= p; i++)
         {
            const int k = p - i - j;
            if (u) { u[o] = sx[i]*sy[j]*sl[k]; }
            if (g)
            {
               du[o] = ((dx[i]* sl[k]) - ( sx[i]*dl[k]))*sy[j];
               du[o + nd] = ((dy[j]* sl[k]) - ( sy[j]*dl[k]))*sx[i];
            }
            o++;
         }
   }
   else
   {
      HDGCheb1D(p, X[0], sx, g ? dx : nullptr);
      HDGCheb1D(p, X[1], sy, g ? dy : nullptr);
      HDGCheb1D(p, X[2], sz, g ? dz : nullptr);
      HDGCheb1D(p, 1. - X[0] - X[1] - X[2], sl, g ? dl : nullptr);
      for (int o = 0, k = 0; k <= p; k++)
         for (int j = 0; j + k <= p; j++)
            for (int i = 0; i + j + k <= p; i++)
            {
               const int l = p - i - j - k;
               if (u) { u[o] = sx[i]*sy[j]*sz[k]*sl[l]; }
               if (g)
               {
                  du[o] = ((dx[i]* sl[l]) - ( sx[i]*dl[l]))*sy[j]*sz[k];
                  du[o + nd] = ((dy[j]* sl[l]) - ( sy[j]*dl[l]))*sx[i]*sz[k];
                  du[o + 2*nd] = ((dz[k]* sl[l]) - ( sz[k]*dl[l]))*sx[i]*sy[j];
               }
               o++;
            }
   }
}

/// Which of the builder's families @a fe is; -1 if none.
enum HDGShapeKind
{
   HDGShapeNone = -1, HDGShapeTensor = 0, HDGShapeSimplex = 1,
   HDGShapeLinear = 2
};

HDGShapeKind HDGShapeKindOf(const FiniteElement &fe)
{
   const std::type_info &t = typeid(fe);
   if (t == typeid(Linear1DFiniteElement) || t == typeid(Linear2DFiniteElement)
       || t == typeid(Linear3DFiniteElement)
       || t == typeid(BiLinear2DFiniteElement)
       || t == typeid(TriLinear3DFiniteElement))
   { return HDGShapeLinear; }
   if (t == typeid(L2_TriangleElement) || t == typeid(H1_TriangleElement)
       || t == typeid(L2_TetrahedronElement) || t == typeid(H1_TetrahedronElement))
   {
      return (fe.GetOrder() <= HDGShapeMaxP) ? HDGShapeSimplex : HDGShapeNone;
   }
   if (t == typeid(L2_SegmentElement) || t == typeid(H1_SegmentElement)
       || t == typeid(L2_QuadrilateralElement)
       || t == typeid(H1_QuadrilateralElement)
       || t == typeid(L2_HexahedronElement) || t == typeid(H1_HexahedronElement))
   {
      auto *tb = dynamic_cast<const TensorBasisElement*>(&fe);
      if (!tb) { return HDGShapeNone; }
      const int bt = tb->GetBasisType();
      if (bt == BasisType::Positive || bt == BasisType::IntegratedGLL)
      { return HDGShapeNone; }
      return (fe.GetOrder() <= HDGShapeMaxP) ? HDGShapeTensor : HDGShapeNone;
   }
   return HDGShapeNone;
}

} // namespace

bool HDGDeviceShapesCanBuild(const FiniteElement &fe)
{
   return HDGShapeKindOf(fe) != HDGShapeNone;
}

void HDGRulePoints(const IntegrationRule &ir, int dim, Vector &pts)
{
   const int NQ = ir.GetNPoints();
   pts.UseDevice(true);
   pts.SetSize(dim * NQ);
   real_t *pp = pts.HostWrite();
   for (int q = 0; q < NQ; q++)
   {
      const IntegrationPoint &ip = ir.IntPoint(q);
      pp[dim * q] = ip.x;
      if (dim > 1) { pp[1 + dim * q] = ip.y; }
      if (dim > 2) { pp[2 + dim * q] = ip.z; }
   }
}

void HDGDeviceShapes(const FiniteElement &fe, int NQ, int NS,
                     const Vector &pts, Vector *shape, Vector *dshape)
{
   const HDGShapeKind kind = HDGShapeKindOf(fe);
   MFEM_VERIFY(kind != HDGShapeNone, "HDGDeviceShapes() does not build this "
               "element's tables; see HDGDeviceShapesCanBuild()");
   const int dim = fe.GetDim(), ND = fe.GetDof(), p = fe.GetOrder();
   MFEM_VERIFY(pts.Size() == dim * NQ * NS, "the points are (dim, NQ, NS)");
   const int NP = NQ * NS;
   if (shape) { shape->UseDevice(true); shape->SetSize(NQ * ND * NS); }
   if (dshape) { dshape->UseDevice(true); dshape->SetSize(NQ * ND * dim * NS); }
   if (NP == 0) { return; }

   const real_t *d_x = pts.Read();
   real_t *d_s = shape ? shape->Write() : nullptr;
   real_t *d_d = dshape ? dshape->Write() : nullptr;
   const int nq = NQ, nd = ND, d = dim, pp = p;

   if (kind == HDGShapeLinear)
   {
      const int g = fe.GetGeomType();
      mfem::forall(NP, [=] MFEM_HOST_DEVICE (int qs)
      {
         const int q = qs % nq, s = qs / nq;
         const real_t *X = d_x + d * qs;
         // CalcShape()/CalcDShape() of Linear1D/2D/3D, BiLinear2D and
         // TriLinear3D, expression for expression.
         real_t sh[8], ds[24];
         const real_t x = X[0], y = (d > 1) ? X[1] : 0.0,
                      z = (d > 2) ? X[2] : 0.0;
         if (g == Geometry::SEGMENT)
         {
            sh[0] = 1. - x; sh[1] = x;
            ds[0] = -1.; ds[1] = 1.;
         }
         else if (g == Geometry::TRIANGLE)
         {
            sh[0] = 1. - x - y; sh[1] = x; sh[2] = y;
            ds[0] = -1.; ds[1] = 1.; ds[2] = 0.;
            ds[3] = -1.; ds[4] = 0.; ds[5] = 1.;
         }
         else if (g == Geometry::SQUARE)
         {
            sh[0] = (1. - x) * (1. - y);
            sh[1] = x * (1. - y);
            sh[2] = x * y;
            sh[3] = (1. - x) * y;
            ds[0] = -1. + y; ds[1] = 1. - y; ds[2] = y; ds[3] = -y;
            ds[4] = -1. + x; ds[5] = -x; ds[6] = x; ds[7] = 1. - x;
         }
         else if (g == Geometry::TETRAHEDRON)
         {
            sh[0] = 1. - x - y - z; sh[1] = x; sh[2] = y; sh[3] = z;
            ds[0] = -1.; ds[1] = 1.; ds[2] = 0.; ds[3] = 0.;
            ds[4] = -1.; ds[5] = 0.; ds[6] = 1.; ds[7] = 0.;
            ds[8] = -1.; ds[9] = 0.; ds[10] = 0.; ds[11] = 1.;
         }
         else
         {
            const real_t ox = 1.-x, oy = 1.-y, oz = 1.-z;
            sh[0] = ox * oy * oz; sh[1] =  x * oy * oz;
            sh[2] =  x *  y * oz; sh[3] = ox *  y * oz;
            sh[4] = ox * oy *  z; sh[5] =  x * oy *  z;
            sh[6] =  x *  y *  z; sh[7] = ox *  y *  z;
            ds[0] = - oy * oz; ds[8] = - ox * oz; ds[16] = - ox * oy;
            ds[1] =   oy * oz; ds[9] = -  x * oz; ds[17] = -  x * oy;
            ds[2] =    y * oz; ds[10] =   x * oz; ds[18] = -  x *  y;
            ds[3] = -  y * oz; ds[11] =  ox * oz; ds[19] = - ox *  y;
            ds[4] = - oy *  z; ds[12] = - ox *  z; ds[20] =   ox * oy;
            ds[5] =   oy *  z; ds[13] = -  x *  z; ds[21] =    x * oy;
            ds[6] =    y *  z; ds[14] =    x *  z; ds[22] =    x *  y;
            ds[7] = -  y *  z; ds[15] =   ox *  z; ds[23] =   ox *  y;
         }
         for (int i = 0; i < nd; i++)
         {
            if (d_s) { d_s[q + nq * (i + nd * s)] = sh[i]; }
            for (int c = 0; d_d && c < d; c++)
            { d_d[q + nq * (i + nd * (c + d * s))] = ds[i + nd * c]; }
         }
      });
      return;
   }

   if (kind == HDGShapeTensor)
   {
      // The 1D nodes and the lexicographic-to-dof map: configuration.
      auto &tb = dynamic_cast<const TensorBasisElement&>(fe);
      const int bt = tb.GetBasisType();
      Vector x1(p + 1);
      x1.UseDevice(true);
      {
         const real_t *nodes = poly1d.GetPoints(p, bt);
         real_t *px = x1.HostWrite();
         for (int i = 0; i <= p; i++) { px[i] = nodes[i]; }
      }
      const int nlex = (p + 1) * ((d > 1) ? (p + 1) : 1) * ((d > 2) ? (p + 1) : 1);
      MFEM_VERIFY(nlex == ND, "a tensor element of " << ND << " dofs");
      Array<int> dmap(ND);
      {
         const Array<int> &m = tb.GetDofMap();
         const bool h1seg = (typeid(fe) == typeid(H1_SegmentElement));
         for (int o = 0; o < ND; o++)
         {
            // H1_SegmentElement orders (0, p, 1, ..., p-1) explicitly in
            // CalcShape() rather than through a dof map.
            if (h1seg) { dmap[o] = (o == 0) ? 0 : ((o == p) ? 1 : o + 1); }
            else { dmap[o] = m.Size() ? m[o] : o; }
         }
      }
      const real_t *d_x1 = x1.Read();
      const int *d_m = dmap.Read();
      const bool g = (d_d != nullptr);
      mfem::forall(NP, [=] MFEM_HOST_DEVICE (int qs)
      {
         const int q = qs % nq, s = qs / nq;
         const real_t *X = d_x + d * qs;
         real_t ux[HDGShapeMaxP + 1], uy[HDGShapeMaxP + 1], uz[HDGShapeMaxP + 1];
         real_t vx[HDGShapeMaxP + 1], vy[HDGShapeMaxP + 1], vz[HDGShapeMaxP + 1];
         // The derivatives through Eval(y, u, d), whose u it forms as
         // `l * (1/(y - x_i)) * w_i`; CalcDShape() multiplies by THAT u. The
         // shapes through Eval(y, u), `l * w_i / (y - x_i)`, as CalcShape()
         // takes them: the two u agree only to round-off, so each table is
         // formed the way its host counterpart forms it.
         real_t tx[HDGShapeMaxP + 1], ty[HDGShapeMaxP + 1], tz[HDGShapeMaxP + 1];
         if (g)
         {
            HDGBary1D(pp, d_x1, X[0], tx, vx);
            if (d > 1) { HDGBary1D(pp, d_x1, X[1], ty, vy); }
            if (d > 2) { HDGBary1D(pp, d_x1, X[2], tz, vz); }
         }
         HDGBary1D(pp, d_x1, X[0], ux, nullptr);
         if (d > 1) { HDGBary1D(pp, d_x1, X[1], uy, nullptr); }
         if (d > 2) { HDGBary1D(pp, d_x1, X[2], uz, nullptr); }
         const int n1 = pp + 1, ny = (d > 1) ? n1 : 1, nz = (d > 2) ? n1 : 1;
         for (int o = 0, k = 0; k < nz; k++)
            for (int j = 0; j < ny; j++)
               for (int i = 0; i < n1; i++, o++)
               {
                  const int dof = d_m[o];
                  real_t v, g0 = 0., g1 = 0., g2 = 0.;
                  if (d == 1)
                  {
                     v = ux[i];
                     if (g) { g0 = vx[i]; }
                  }
                  else if (d == 2)
                  {
                     v = ux[i]*uy[j];
                     if (g)
                     {
                        g0 = vx[i]* ty[j];
                        g1 =  tx[i]*vy[j];
                     }
                  }
                  else
                  {
                     v = ux[i]*uy[j]*uz[k];
                     if (g)
                     {
                        g0 = vx[i]* ty[j]* tz[k];
                        g1 =  tx[i]*vy[j]* tz[k];
                        g2 =  tx[i]* ty[j]*vz[k];
                     }
                  }
                  if (d_s) { d_s[q + nq * (dof + nd * s)] = v; }
                  if (g)
                  {
                     d_d[q + nq * (dof + nd * (0 + d * s))] = g0;
                     if (d > 1) { d_d[q + nq * (dof + nd * (1 + d * s))] = g1; }
                     if (d > 2) { d_d[q + nq * (dof + nd * (2 + d * s))] = g2; }
                  }
               }
      });
      return;
   }

   // A simplex: T(o, k) = basis o at node k, factored once; then T s = u per
   // point, as Ti.Mult(u, shape) solves it.
   Vector nodes(dim * ND), T(ND * ND);
   Array<int> ipiv(ND);
   nodes.UseDevice(true);
   T.UseDevice(true);
   {
      const IntegrationRule &nr = fe.GetNodes();
      real_t *pn = nodes.HostWrite();
      for (int k = 0; k < ND; k++)
      {
         const IntegrationPoint &ip = nr.IntPoint(k);
         pn[dim * k] = ip.x;
         pn[1 + dim * k] = ip.y;
         if (dim > 2) { pn[2 + dim * k] = ip.z; }
      }
   }
   {
      const real_t *d_n = nodes.Read();
      real_t *d_T = T.Write();
      int *d_piv = ipiv.Write();
      mfem::forall(1, [=] MFEM_HOST_DEVICE (int)
      {
         for (int k = 0; k < nd; k++)
         {
            HDGSimplexBasis(pp, d, d_n + d * k, d_T + nd * k, nullptr, nd);
         }
         kernels::LUFactor(d_T, nd, d_piv);
      });
   }
   // Per-point scratch, contiguous per point: (ND) for the shapes and
   // (ND, dim) for the derivatives.
   Vector work(NP * ND * (1 + (dshape ? dim : 0)));
   work.UseDevice(true);
   const real_t *d_T = T.Read();
   const int *d_piv = ipiv.Read();
   real_t *d_w = work.Write();
   const int wstride = ND * (1 + (dshape ? dim : 0));
   mfem::forall(NP, [=] MFEM_HOST_DEVICE (int qs)
   {
      const int q = qs % nq, s = qs / nq;
      const real_t *X = d_x + d * qs;
      real_t *u = d_w + wstride * qs;
      real_t *du = d_d ? u + nd : nullptr;
      HDGSimplexBasis(pp, d, X, u, du, nd);
      if (d_s)
      {
         kernels::LSolve(d_T, nd, d_piv, u);
         kernels::USolve(d_T, nd, u);
         for (int i = 0; i < nd; i++) { d_s[q + nq * (i + nd * s)] = u[i]; }
      }
      if (d_d)
      {
         for (int c = 0; c < d; c++)
         {
            real_t *col = du + nd * c;
            kernels::LSolve(d_T, nd, d_piv, col);
            kernels::USolve(d_T, nd, col);
            for (int i = 0; i < nd; i++)
            { d_d[q + nq * (i + nd * (c + d * s))] = col[i]; }
         }
      }
   });
}


void HDGFaceSlotPoints(Geometry::Type egeom, const Array<int> &slots,
                       const IntegrationRule &face_ir, Vector &pts)
{
   const int dim = Geometry::Dimension[egeom];
   const int NS = slots.Size(), NQ = face_ir.GetNPoints();
   int nvf = 0;
   switch (egeom)
   {
      case Geometry::TRIANGLE: case Geometry::SQUARE: nvf = 2; break;
      case Geometry::TETRAHEDRON: nvf = 3; break;
      case Geometry::CUBE: nvf = 4; break;
      default: MFEM_ABORT("HDGFaceSlotPoints(): an element geometry with one "
                             "face geometry is required");
   }
   const int fdim = dim - 1;
   const Geometry::Type fgeom = (egeom == Geometry::CUBE) ? Geometry::SQUARE
                                : (dim == 3 ? Geometry::TRIANGLE
                                   : Geometry::SEGMENT);

   // The local point matrices, (dim, nvf, NS): configuration, read off the
   // reference vertices and the orientation tables as Mesh's
   // GetLocal*Transformation() reads them.
   Vector pm(dim * nvf * NS), fp(fdim * NQ);
   pm.UseDevice(true);
   fp.UseDevice(true);
   {
      real_t *ppm = pm.HostWrite();
      const IntegrationRule &EV = *Geometries.GetVertices(egeom);
      for (int s = 0; s < NS; s++)
      {
         const int lf = slots[s] / 64, ori = slots[s] % 64;
         real_t *P = ppm + dim * nvf * s;
         auto put = [&](int col, int v)
         {
            const IntegrationPoint &ip = EV.IntPoint(v);
            P[0 + dim * col] = ip.x;
            P[1 + dim * col] = ip.y;
            if (dim > 2) { P[2 + dim * col] = ip.z; }
         };
         switch (egeom)
         {
            case Geometry::TRIANGLE:
            {
               const int *tv = Geometry::Constants<Geometry::TRIANGLE>::Edges[lf];
               const int *so = Geometry::Constants<Geometry::SEGMENT>::Orient[ori];
               for (int j = 0; j < 2; j++) { put(so[j], tv[j]); }
               break;
            }
            case Geometry::SQUARE:
            {
               const int *qv = Geometry::Constants<Geometry::SQUARE>::Edges[lf];
               const int *so = Geometry::Constants<Geometry::SEGMENT>::Orient[ori];
               for (int j = 0; j < 2; j++) { put(so[j], qv[j]); }
               break;
            }
            case Geometry::TETRAHEDRON:
            {
               const int *tv =
                  Geometry::Constants<Geometry::TETRAHEDRON>::FaceVert[lf];
               const int *to = Geometry::Constants<Geometry::TRIANGLE>::Orient[ori];
               for (int j = 0; j < 3; j++) { put(j, tv[to[j]]); }
               break;
            }
            default:
            {
               const int *hv = Geometry::Constants<Geometry::CUBE>::FaceVert[lf];
               const int *qo = Geometry::Constants<Geometry::SQUARE>::Orient[ori];
               for (int j = 0; j < 4; j++) { put(j, hv[qo[j]]); }
               break;
            }
         }
      }
      real_t *pf = fp.HostWrite();
      for (int q = 0; q < NQ; q++)
      {
         const IntegrationPoint &ip = face_ir.IntPoint(q);
         pf[fdim * q] = ip.x;
         if (fdim > 1) { pf[1 + fdim * q] = ip.y; }
      }
   }

   pts.UseDevice(true);
   pts.SetSize(dim * NQ * NS);
   if (NQ * NS == 0) { return; }
   const real_t *d_pm = pm.Read(), *d_fp = fp.Read();
   real_t *d_p = pts.Write();
   const int nq = NQ, d = dim, nv = nvf, fd = fdim;
   const int fg = fgeom;
   mfem::forall(NQ * NS, [=] MFEM_HOST_DEVICE (int qs)
   {
      const int q = qs % nq, s = qs / nq;
      const real_t x = d_fp[fd * q], y = (fd > 1) ? d_fp[1 + fd * q] : 0.0;
      // The face's linear element (SegmentFE, TriangleFE, QuadrilateralFE),
      // CalcShape() expression for expression.
      real_t sh[4];
      if (fg == Geometry::SEGMENT) { sh[0] = 1. - x; sh[1] = x; }
      else if (fg == Geometry::TRIANGLE)
      { sh[0] = 1. - x - y; sh[1] = x; sh[2] = y; }
      else
      {
         sh[0] = (1. - x) * (1. - y);
         sh[1] = x * (1. - y);
         sh[2] = x * y;
         sh[3] = (1. - x) * y;
      }
      // kernels::Mult(): the first column times its shape, then the rest
      // added column by column.
      const real_t *P = d_pm + d * nv * s;
      real_t *out = d_p + d * qs;
      for (int c = 0; c < d; c++) { out[c] = sh[0] * P[c]; }
      for (int col = 1; col < nv; col++)
      {
         for (int c = 0; c < d; c++) { out[c] += sh[col] * P[c + d * col]; }
      }
   });
}

}
