#ifndef SEC73_PILOT_SYSTEM_HPP
#define SEC73_PILOT_SYSTEM_HPP

#include "sec73_pilot_roots.hpp"
#include "sec73_pmultigrid.hpp"

namespace sec73
{

struct PilotSystem
{
   std::unique_ptr<LoadRoot> root;
   hybrid::Sec73LevelCoefficients coefficients;
   mfem::ParBilinearForm form;
   mfem::Array<int> essential;
   mfem::OperatorPtr fine{mfem::Operator::ANY_TYPE};
   std::unique_ptr<hybrid::Sec73PMultigrid> cycle;
   double pc_setup_s;

   PilotSystem(mfem::ParFiniteElementSpace &space, int order, RootKind kind, std::uint64_t seed,
               const hybrid::Sec73CycleOptions &options, hybrid::Sec73CoarseComponents &components,
               DenseRoot::Factorization factor = mfem::internal::FactorCholeskyHost, int batch = 0) : form(&space)
   {
      const auto &rule = mfem::IntRules.Get(mfem::Geometry::CUBE, 2*order+1);
      if (kind == RootKind::ElementCholesky) { root = std::make_unique<DenseRoot>(space, rule, seed, factor, batch); }
      else if (kind == RootKind::ArchivedReference) { root = std::make_unique<ArchivedReferenceRoot>(space, rule, seed); }
      else
      {
         using Kernel = QuadratureRoot::Kernel;
         root = std::make_unique<QuadratureRoot>(space, rule, seed,
                    kind == RootKind::FusedQuadrature ? Kernel::FusedHex : Kernel::Staged);
      }
      form.SetAssemblyLevel(mfem::AssemblyLevel::PARTIAL);
      coefficients.AddTo(form, order, options.fused_pa);
      form.Assemble();
      form.FormSystemMatrix(essential, fine);
      const bool synchronize = mfem::Device::Allows(mfem::Backend::CUDA_MASK | mfem::Backend::HIP_MASK);
      if (synchronize) { MFEM_DEVICE_SYNC; }
      const double start = MPI_Wtime();
      cycle = std::make_unique<hybrid::Sec73PMultigrid>(form, *fine, options, components);
      if (synchronize) { MFEM_DEVICE_SYNC; }
      pc_setup_s = MPI_Wtime()-start;
   }
};

inline std::uint64_t PilotDraw(int order, bool dense, int slot)
{
   return (std::uint64_t{2} << 56) | (std::uint64_t(order) << 48) |
          (std::uint64_t(dense) << 40) | std::uint64_t(slot);
}

}
#endif
