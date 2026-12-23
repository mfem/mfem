#include "../bilininteg.hpp"
#include "../../general/forall.hpp"
#include "../../linalg/dtensor.hpp"
#include "../../linalg/kernels.hpp"
#include "bilininteg_diffusion_kernels.hpp"
#include "bilininteg_diffusion_mass_kernels.hpp"

#include <cmath>
#include <limits>
#include <typeinfo>

namespace mfem
{

namespace
{

void VerifyTensorRule(const IntegrationRule &ir, int dim, int quad1D)
{
   const int nq = ir.GetNPoints();
   MFEM_VERIFY(quad1D > 0 && nq / quad1D ==
               (dim == 2 ? quad1D : quad1D * quad1D) && nq % quad1D == 0,
               "DiffusionMassIntegrator PA requires a tensor quadrature grid.");
   for (int point = 0; point < nq; ++point)
   {
      const IntegrationPoint &ip = ir.IntPoint(point);
      MFEM_VERIFY(std::isfinite(ip.x) && std::isfinite(ip.weight),
                  "DiffusionMassIntegrator PA requires finite points and weights.");
      MFEM_VERIFY(ip.x == ir.IntPoint(point % quad1D).x &&
                  ip.y == ir.IntPoint(point / quad1D % quad1D).x &&
                  (dim == 2 || ip.z == ir.IntPoint(point / (quad1D * quad1D)).x),
                  "DiffusionMassIntegrator PA requires identical 1D abscissae "
                  "in each direction, with x varying fastest.");
   }
}

bool CanUseCachedJacobians(const Mesh &mesh, const IntegrationRule &ir,
                           int quad1D)
{
   const auto *nodes = mesh.GetNodalFESpace();
   if (!nodes || nodes->GetMesh() != &mesh || nodes->IsVariableOrder() ||
       nodes->GetVDim() != mesh.Dimension() || mesh.IsMixedMesh()) { return false; }
   const auto &collection = *nodes->FEColl();
   if (typeid(collection) != typeid(H1_FECollection)) { return false; }

   const auto &el = *nodes->GetTypicalFE();
   const int dim = mesh.Dimension(), ne = mesh.GetNE();
   const int max_size = std::numeric_limits<int>::max();
   const int interp_limit = DeviceDofQuadLimits::Get().MAX_INTERP_1D;
   return dynamic_cast<const NodalTensorFiniteElement*>(&el) &&
          el.GetOrder() < interp_limit && quad1D <= interp_limit &&
          ne <= max_size / dim / el.GetDof() &&
          ne <= max_size / dim / dim / ir.GetNPoints() &&
          &ir == &IntRules.Get(el.GetGeomType(), 2*quad1D-1);
}

template <int DIM>
real_t ComputeAdjugate(const real_t *jac, int element, real_t *adj)
{
   const ColumnMajorLayout2D<DIM,DIM> layout;
   const real_t det = TAdjDet<real_t>(layout, jac, layout, adj);
   MFEM_VERIFY(det > 0 && std::isfinite(det), "DiffusionMassIntegrator PA: "
               "invalid Jacobian determinant on element " << element);
   return det;
}

template <int DIM>
MFEM_HOST_DEVICE
void PackMetric(const real_t *adj, real_t scale, int nq, real_t *metric)
{
   const ColumnMajorLayout2D<DIM,DIM> layout;
   for (int row = 0, entry = 0; row < DIM; ++row)
   {
      for (int col = row; col < DIM; ++col, ++entry)
      {
         real_t product = 0.0;
         for (int axis = 0; axis < DIM; ++axis)
         {
            product += adj[layout.ind(row,axis)] * adj[layout.ind(col,axis)];
         }
         metric[entry*nq] = scale * product;
      }
   }
}

template <int DIM>
void PackDiffusionMassPoint(ElementTransformation &trans,
                            const IntegrationPoint &ip, Coefficient &diffusion,
                            Coefficient &mass, int nq, real_t *metric,
                            real_t &reaction)
{
   real_t adj[DIM*DIM];
   trans.SetIntPoint(&ip);
   const real_t det = ComputeAdjugate<DIM>(trans.Jacobian().Data(),
                                           trans.ElementNo, adj);
   PackMetric<DIM>(adj, ip.weight * diffusion.Eval(trans, ip) / det, nq, metric);
   reaction = ip.weight * det * mass.Eval(trans, ip);
}

const QuadratureFunction *CheckedQuadratureValues(const Coefficient &coeff,
                                                  const Mesh &mesh,
                                                  const IntegrationRule &ir)
{
   const auto *qc = dynamic_cast<const QuadratureFunctionCoefficient*>(&coeff);
   if (!qc) { return nullptr; }
   const auto &values = qc->GetQuadFunction();
   const auto *space = dynamic_cast<const QuadratureSpace*>(values.GetSpace());
   MFEM_VERIFY(space && space->GetMesh() == &mesh && values.GetVDim() == 1 &&
               space->GetSize() == mesh.GetNE() * ir.GetNPoints() &&
               values.Size() == space->GetSize() && &space->GetIntRule(0) == &ir,
               "DiffusionMassIntegrator PA requires a scalar quadrature function "
               "on this element mesh and the same integration rule.");
   for (int point = 0; point < ir.GetNPoints(); ++point)
   {
      MFEM_VERIFY(ir.IntPoint(point).index == point, "DiffusionMassIntegrator "
                  "PA quadrature functions require consecutive point indices.");
   }
   return typeid(coeff) == typeid(QuadratureFunctionCoefficient) &&
          typeid(*space) == typeid(QuadratureSpace) ? &values : nullptr;
}

struct SetupCoefficient
{
   Vector storage;
   const Vector *values;
   real_t constant = 0.0;
   real_t *samples = nullptr;

   SetupCoefficient(const Coefficient &coeff, const QuadratureFunction *qvalues,
                    int size) : values(qvalues)
   {
      if (qvalues) { return; }
      if (typeid(coeff) == typeid(ConstantCoefficient))
      {
         constant = static_cast<const ConstantCoefficient&>(coeff).constant;
      }
      else
      {
         storage.SetSize(size);
         samples = storage.HostWrite();
         values = &storage;
      }
   }
};

template <int DIM>
void DeviceDiffusionMassSetup(const IntegrationRule &ir, int ne,
                              const Vector &jacobians, const SetupCoefficient &diffusion,
                              const SetupCoefficient &mass, Vector &metric, Vector &reaction)
{
   const int nq = ir.GetNPoints();
   constexpr int entries = DIM*(DIM+1)/2;
   const auto weight = ir.GetWeights().Read();
   const auto jac = Reshape(jacobians.Read(), nq, DIM*DIM, ne);
   const auto diff = diffusion.values ? diffusion.values->Read() : nullptr;
   const auto react = mass.values ? mass.values->Read() : nullptr;
   const real_t diff_constant = diffusion.constant, mass_constant = mass.constant;
   constexpr real_t max_det = std::numeric_limits<real_t>::max();
   auto packed = Reshape(metric.Write(), nq, entries, ne);
   auto out = reaction.Write();
   Array<int> invalid(2);
   invalid = 0;
   auto status = invalid.ReadWrite();
   mfem::forall(ne*nq, [=] MFEM_HOST_DEVICE (int index)
   {
      const int element = index / nq, point = index % nq;
      real_t local[DIM*DIM], adj[DIM*DIM];
      for (int entry = 0; entry < DIM*DIM; ++entry)
      {
         local[entry] = jac(point, entry, element);
      }
      const ColumnMajorLayout2D<DIM,DIM> layout;
      const real_t det = TAdjDetHD<real_t>(layout, local, layout, adj);
      if (!(det > 0 && det <= max_det))
      {
         if (AtomicAdd(status[0], 1) == 0) { status[1] = index; }
         return;
      }
      const real_t point_weight = weight[point];
      PackMetric<DIM>(adj, point_weight * (diff ? diff[index] : diff_constant) / det, nq,
                      &packed(point, 0, element));
      out[index] = point_weight * det * (react ? react[index] : mass_constant);
   });
   const int *bad = invalid.HostRead();
   MFEM_VERIFY(!bad[0], "DiffusionMassIntegrator PA: invalid Jacobian determinant "
               "on element " << bad[1] / nq << " at quadrature point " << bad[1] % nq);
}

}

DiffusionMassIntegrator::DiffusionMassIntegrator(Coefficient &diffusion,
                                                 Coefficient &mass,
                                                 const IntegrationRule *ir)
   : BilinearFormIntegrator(ir), diffusion_coeff(diffusion), mass_coeff(mass)
{ }

void DiffusionMassIntegrator::AssembleElementMatrix(const FiniteElement &el,
                                                    ElementTransformation &trans,
                                                    DenseMatrix &elmat)
{
   MFEM_VERIFY(el.GetRangeType() == FiniteElement::SCALAR &&
               el.GetMapType() == FiniteElement::VALUE &&
               el.GetDerivType() == FiniteElement::GRAD,
               "DiffusionMassIntegrator requires scalar value-mapped elements "
               "with gradients.");
   const IntegrationRule *ir = GetIntegrationRule(el, trans);
   DiffusionIntegrator diffusion(diffusion_coeff, ir);
   MassIntegrator mass(mass_coeff, ir);
   DenseMatrix reaction;
   diffusion.AssembleElementMatrix(el, trans, elmat);
   mass.AssembleElementMatrix(el, trans, reaction);
   elmat += reaction;
}

void DiffusionMassIntegrator::AssemblePA(const FiniteElementSpace &fes)
{
   ne = -1;
   maps = nullptr;
   const bool use_device = Device::Allows(Backend::CUDA | Backend::HIP |
                                          Backend::DEBUG_DEVICE);
   MFEM_VERIFY(!Device::Allows(Backend::CEED_MASK | Backend::OCCA_MASK |
                               Backend::RAJA_MASK),
               "DiffusionMassIntegrator PA requires a native MFEM backend.");
   const MemoryType mt = pa_mt != MemoryType::DEFAULT ? pa_mt :
                         use_device ? Device::GetDeviceMemoryType() : Device::GetHostMemoryType();
   MFEM_VERIFY(IsHostMemory(mt) || (use_device && IsDeviceMemory(mt)),
               "DiffusionMassIntegrator PA: incompatible PA memory type.");
   if (use_device)
   {
      const MemoryType device_mt = IsDeviceMemory(mt) ? mt :
                                   MemoryManager::GetDualMemoryType(mt);
      const bool debug = Device::Allows(Backend::DEBUG_DEVICE);
      const bool native_gpu = Device::Allows(Backend::CUDA | Backend::HIP);
      MFEM_VERIFY((device_mt == MemoryType::DEVICE_DEBUG) == debug &&
                  !(debug && native_gpu),
                  "DiffusionMassIntegrator PA: cannot mix native GPU and debug memory.");
   }
   MFEM_VERIFY(!HasNURBSPatchIntRule() && !Patchwise(),
               "DiffusionMassIntegrator PA requires elementwise quadrature.");
   Mesh &mesh = *fes.GetMesh();
   dim = mesh.Dimension();
   MFEM_VERIFY((dim == 2 || dim == 3) && dim == mesh.SpaceDimension(),
               "DiffusionMassIntegrator PA requires full-dimensional quads or hexes.");
   MFEM_VERIFY(fes.GetVDim() == 1 && !fes.IsVariableOrder() &&
               fes.FEColl()->GetContType() == FiniteElementCollection::CONTINUOUS,
               "DiffusionMassIntegrator PA requires a uniform-order scalar H1 space.");
   const int elements = fes.GetNE();
   if (elements == 0)
   {
      ne = e_size = 0;
      diffusion_data.SetSize(0);
      mass_data.SetSize(0);
      return;
   }

   const FiniteElement &el = *fes.GetTypicalFE();
   MFEM_VERIFY(UsesTensorBasis(fes) && !el.HasAnisotropicOrders() &&
               el.GetGeomType() == TensorBasisElement::GetTensorProductGeometry(dim) &&
               el.GetRangeType() == FiniteElement::SCALAR &&
               el.GetMapType() == FiniteElement::VALUE &&
               el.GetDerivType() == FiniteElement::GRAD,
               "DiffusionMassIntegrator PA requires scalar H1 tensor quads or hexes.");
   IsoparametricTransformation trans;
   mesh.GetElementTransformation(0, &trans);
   const IntegrationRule &ir = *GetIntegrationRule(el, trans);
   const int nq = ir.GetNPoints();
   MFEM_VERIFY(nq > 0, "DiffusionMassIntegrator PA requires a nonempty quadrature rule.");
   const int entries = dim*(dim+1)/2;
   const int max_size = std::numeric_limits<int>::max();
   MFEM_VERIFY(elements <= max_size / entries / nq &&
               elements <= max_size / el.GetDof(),
               "DiffusionMassIntegrator PA exceeds MFEM vector size limits.");
   const int quad1D = static_cast<int>(std::pow(nq, 1.0 / dim) + 0.5);
   if (use_device)
   {
      constexpr int limit = internal::diffusion_mass::device_max_1d;
      MFEM_VERIFY(el.GetOrder() < limit && quad1D <= limit,
                  "DiffusionMassIntegrator device PA requires dofs1D and quad1D <= " << limit);
      MFEM_VERIFY(elements <= max_size / dim / dim / nq,
                  "DiffusionMassIntegrator device PA Jacobians exceed MFEM vector size limits.");
   }
   ir.HostRead();
   VerifyTensorRule(ir, dim, quad1D);
   maps = &el.GetDofToQuad(ir, DofToQuad::TENSOR);
   MFEM_VERIFY(maps->mode == DofToQuad::TENSOR && maps->nqpt == quad1D &&
               maps->ndof == el.GetOrder()+1 &&
               TensorBasisElement::Pow(maps->ndof, dim) == el.GetDof(),
               "DiffusionMassIntegrator PA requires a full isotropic tensor basis.");

   auto set_element = [&](int element)
   {
      if (element != 0) { mesh.GetElementTransformation(element, &trans); }
      MFEM_VERIFY(IntRule || GetIntegrationRule(el, trans) == &ir,
                  "DiffusionMassIntegrator PA needs one rule for all elements; "
                  "prescribe a common rule for mixed geometry orders.");
   };
   e_size = elements * el.GetDof();
   diffusion_data.SetSize(elements * nq * entries, mt);
   mass_data.SetSize(elements * nq, mt);
   if (use_device)
   {
      const auto *diff_q = CheckedQuadratureValues(diffusion_coeff, mesh, ir);
      const auto *mass_q = CheckedQuadratureValues(mass_coeff, mesh, ir);
      SetupCoefficient diffusion(diffusion_coeff, diff_q, elements*nq);
      SetupCoefficient mass(mass_coeff, mass_q, elements*nq);
      const bool cached = CanUseCachedJacobians(mesh, ir, maps->nqpt);
      const int sampled_elements = cached ? 0 : elements;
      Vector sampled_jac(sampled_elements*nq*dim*dim);
      auto jac = Reshape(sampled_jac.HostWrite(), nq, dim*dim, sampled_elements);
      const bool sample = !cached || diffusion.samples || mass.samples;
      if (sample || !IntRule)
      {
         for (int element = 0; element < elements; ++element)
         {
            set_element(element);
            if (!sample) { continue; }
            for (int point = 0; point < nq; ++point)
            {
               const auto &ip = ir.IntPoint(point);
               trans.SetIntPoint(&ip);
               if (!cached)
               {
                  const real_t *local = trans.Jacobian().Data();
                  for (int entry = 0; entry < dim*dim; ++entry)
                  {
                     jac(point, entry, element) = local[entry];
                  }
               }
               const int index = point + nq*element;
               if (diffusion.samples)
               {
                  diffusion.samples[index] = diffusion_coeff.Eval(trans, ip);
               }
               if (mass.samples) { mass.samples[index] = mass_coeff.Eval(trans, ip); }
            }
         }
      }
      const Vector &jacobians = cached ? mesh.GetGeometricFactors(
                                   ir, GeometricFactors::JACOBIANS, mt)->J : sampled_jac;
      const auto setup = dim == 2 ? DeviceDiffusionMassSetup<2> :
                         DeviceDiffusionMassSetup<3>;
      setup(ir, elements, jacobians, diffusion, mass, diffusion_data, mass_data);
      ne = elements;
      return;
   }
   if (typeid(diffusion_coeff) == typeid(ConstantCoefficient) &&
       typeid(mass_coeff) == typeid(ConstantCoefficient) &&
       CanUseCachedJacobians(mesh, ir, maps->nqpt))
   {
      const auto &geom = *mesh.GetGeometricFactors(ir, GeometricFactors::JACOBIANS, mt);
      internal::PAConstantDiffusionMassSetup(
         dim, maps->nqpt, elements, ir.GetWeights(), geom.J,
         static_cast<const ConstantCoefficient&>(diffusion_coeff).constant,
         static_cast<const ConstantCoefficient&>(mass_coeff).constant,
         diffusion_data, mass_data);
      ne = elements;
      return;
   }
   auto metric = Reshape(diffusion_data.HostWrite(), nq, entries, elements);
   auto reaction = Reshape(mass_data.HostWrite(), nq, elements);
   for (int element = 0; element < elements; ++element)
   {
      set_element(element);
      for (int point = 0; point < nq; ++point)
      {
         const auto pack = dim == 2 ? PackDiffusionMassPoint<2> :
                           PackDiffusionMassPoint<3>;
         pack(trans, ir.IntPoint(point), diffusion_coeff, mass_coeff, nq,
              &metric(point, 0, element), reaction(point, element));
      }
   }
   ne = elements;
}

void DiffusionMassIntegrator::AddMultPA(const Vector &x, Vector &y) const
{
   MFEM_VERIFY(ne >= 0, "Call DiffusionMassIntegrator::AssemblePA first.");
   MFEM_VERIFY(x.Size() == e_size && y.Size() == e_size,
               "DiffusionMassIntegrator PA requires scalar element vectors.");
   if (ne == 0) { return; }
   if (Device::Allows(Backend::DEVICE_MASK))
   {
      const auto apply = dim == 2 ? internal::diffusion_mass::DispatchDeviceApply<2> :
                         internal::diffusion_mass::DispatchDeviceApply<3>;
      apply(maps->ndof, maps->nqpt, ne, *maps, diffusion_data, mass_data, x, y);
      return;
   }
   internal::PADiffusionMassApply(dim, maps->ndof, maps->nqpt, ne, *maps,
                                  diffusion_data, mass_data, x, y);
}

void DiffusionMassIntegrator::AddMultTransposePA(const Vector &x, Vector &y) const
{
   AddMultPA(x, y);
}

void DiffusionMassIntegrator::AssembleDiagonalPA(Vector &diag)
{
   MFEM_VERIFY(ne >= 0, "Call DiffusionMassIntegrator::AssemblePA first.");
   MFEM_VERIFY(diag.Size() == e_size,
               "DiffusionMassIntegrator PA requires a scalar element diagonal.");
   if (ne == 0) { return; }

   const int dofs = maps->ndof, points = maps->nqpt;
   if (Device::Allows(Backend::DEVICE_MASK))
   {
      internal::PADiffusionMassDeviceDiagonal(dim, dofs, points, ne, *maps,
                                              diffusion_data, mass_data, diag);
      return;
   }
   const int nq = mass_data.Size() / ne, nd = e_size / ne;
   const int entries = dim*(dim+1)/2;
   const real_t *basis = maps->B.HostRead(), *grad = maps->G.HostRead();
   DenseMatrix products(dofs * points, 3);
   for (int idx = 0; idx < products.Height(); ++idx)
   {
      products(idx,0) = basis[idx] * basis[idx];
      products(idx,1) = basis[idx] * grad[idx];
      products(idx,2) = grad[idx] * grad[idx];
   }
   const real_t *metric = diffusion_data.HostRead();
   const real_t *reaction = mass_data.HostRead();
   real_t *diagonal = diag.HostReadWrite();
   Vector after_x(nq / points * dofs);
   Vector after_y(dim == 3 ? points * dofs * dofs : 0);
   for (int element = 0; element < ne; ++element)
   {
      auto add_term = [&](int row, int col, const real_t *data)
      {
         auto factor = [&](int axis)
         {
            return products.GetColumn((axis == row) + (axis == col));
         };
         kernels::MultAtB(points, nq / points, dofs, data, factor(0),
                          after_x.GetData());
         const real_t *last = after_x.GetData();
         if (dim == 3)
         {
            kernels::MultAtB(points, points * dofs, dofs, last, factor(1),
                             after_y.GetData());
            last = after_y.GetData();
         }
         kernels::AddMultAtB(points, nd / dofs, dofs, last, factor(dim-1),
                             diagonal + element*nd, real_t(row == col ? 1 : 2),
                             real_t(1));
      };
      add_term(-1, -1, reaction + nq*element);
      for (int row = 0, entry = 0; row < dim; ++row)
      {
         for (int col = row; col < dim; ++col, ++entry)
         {
            add_term(row, col, metric + nq*(entry + entries*element));
         }
      }
   }
}

} // namespace mfem
