#include "sec73_pmultigrid.hpp"
#include "sec73_level_scaling.hpp"

#include <array>
#include <stdexcept>
#include <vector>

namespace hybrid
{

std::vector<int> Sec73CycleOptions::LevelOrders(int order) const
{
   if (!Sec73SupportedOrder(order) || amg_order < 1 || amg_order > 3) { return {}; }
   if (levels.empty())
   {
      if (amg_order != 1) { return {}; }
      if (order == 1) { return {1}; }
      if (intermediate_level && order > 2) { return {order, order / 2, 1}; }
      return {order, 1};
   }
   if (levels.front() != order || levels.back() != amg_order || (amg_order > 1 && levels.size() < 2)) { return {}; }
   for (std::size_t index = 1; index < levels.size(); ++index)
   {
      if (levels[index] >= levels[index-1]) { return {}; }
   }
   return levels;
}

std::string Sec73CycleOptions::HierarchyName(int order) const
{
   std::string name;
   for (int level : LevelOrders(order))
   {
      if (!name.empty()) { name += '-'; }
      name += std::to_string(level);
   }
   return name;
}

std::unique_ptr<mfem::Solver> detail::MakeSec73Smoother(Sec73Smoother kind, int degree,
                                                       const mfem::Operator &op,
                                                       const Sec73LevelScaling &scaling,
                                                       const mfem::Array<int> &essential)
{
   const auto bound = scaling.upper_bound;
   using Fourth = mfem::Chebyshev4Smoother;
   switch (kind)
   {
      case Sec73Smoother::L1Jacobi:
         return std::make_unique<mfem::OperatorJacobiSmoother>(scaling.row_majorants, essential, 1.0);
      case Sec73Smoother::DampedJacobi:
         return std::make_unique<mfem::OperatorJacobiSmoother>(scaling.diagonal, essential, 1.0 / bound);
      case Sec73Smoother::First:
         return std::make_unique<mfem::OperatorChebyshevSmoother>(op, scaling.diagonal, essential, degree, bound);
      case Sec73Smoother::Fourth:
      case Sec73Smoother::OptimizedFourth:
         return std::make_unique<Fourth>(op, scaling.diagonal, essential, degree, bound,
                                         kind == Sec73Smoother::Fourth ? Fourth::FOURTH : Fourth::OPT_FOURTH);
   }
   throw std::invalid_argument("Unknown Section 7.3 smoother.");
}

void Sec73LevelCoefficients::AddTo(mfem::ParBilinearForm &form, int degree, bool fused_pa)
{
   const auto &rule = mfem::IntRules.Get(mfem::Geometry::CUBE, 2 * degree + 1);
   if (fused_pa)
   {
      form.AddDomainIntegrator(new mfem::DiffusionMassIntegrator(diffusion, reaction, &rule));
   }
   else
   {
      form.AddDomainIntegrator(new mfem::DiffusionIntegrator(&rule));
      form.AddDomainIntegrator(new mfem::MassIntegrator(reaction, &rule));
   }
}

namespace
{

std::unique_ptr<mfem::HypreBoomerAMG> MakeCoarseSolver(mfem::HypreParMatrix &matrix, int sweeps)
{
   auto amg = std::make_unique<mfem::HypreBoomerAMG>(matrix);
   const HYPRE_Solver handle = *amg;
   HYPRE_Int status = HYPRE_BoomerAMGSetPrintLevel(handle, 0);
   status |= HYPRE_BoomerAMGSetMinIter(handle, 1);
   status |= HYPRE_BoomerAMGSetMaxIter(handle, 1);
   status |= HYPRE_BoomerAMGSetTol(handle, 0.0);
   status |= HYPRE_BoomerAMGSetCycleType(handle, 1);
   status |= HYPRE_BoomerAMGSetFCycle(handle, 0);
   status |= HYPRE_BoomerAMGSetCoarsenType(handle, 10);
   status |= HYPRE_BoomerAMGSetAggNumLevels(handle, 0);
   status |= HYPRE_BoomerAMGSetRestriction(handle, 0);
   status |= HYPRE_BoomerAMGSetNonGalerkinTol(handle, 0.0);
   status |= HYPRE_BoomerAMGSetADropTol(handle, 0.0);
   status |= HYPRE_BoomerAMGSetSeqThreshold(handle, 0);
   status |= HYPRE_BoomerAMGSetRedundant(handle, 0);
#ifdef HYPRE_USING_DSUPERLU
   status |= HYPRE_BoomerAMGSetDSLUThreshold(handle, 0);
#endif
   status |= HYPRE_BoomerAMGSetRelaxOrder(handle, 0);
   status |= HYPRE_BoomerAMGSetRelaxWt(handle, 1.0);
   status |= HYPRE_BoomerAMGSetRelaxType(handle, 18);
   status |= HYPRE_BoomerAMGSetNumSweeps(handle, sweeps);
   status |= HYPRE_BoomerAMGSetCycleRelaxType(handle, 18, 3);
   status |= HYPRE_BoomerAMGSetCycleNumSweeps(handle, 4, 3);
   MFEM_VERIFY(!status, "Failed to configure the iterative BoomerAMG cycle.");

   amg->iterative_mode = false;
   mfem::Vector rhs(matrix.Height()), solution(matrix.Height());
   rhs = 0.0;
   solution = 0.0;
   amg->Setup(rhs, solution);
   const auto *data = reinterpret_cast<const hypre_ParAMGData *>(handle);
   const auto types = hypre_ParAMGDataGridRelaxType(data);
   const auto counts = hypre_ParAMGDataNumGridSweeps(data);
   int valid = hypre_ParAMGDataNumLevels(data) > 1 &&
               hypre_ParAMGDataMinIter(data) == 1 && hypre_ParAMGDataMaxIter(data) == 1 &&
               hypre_ParAMGDataTol(data) == 0 && hypre_ParAMGDataCycleType(data) == 1 &&
               !hypre_ParAMGDataFCycle(data) && hypre_ParAMGDataCoarsenType(data) == 10 &&
               !hypre_ParAMGDataAggNumLevels(data) && !hypre_ParAMGDataRestriction(data) &&
               !hypre_ParAMGDataNonGalerkinTol(data) && !hypre_ParAMGDataADropTol(data) &&
               !hypre_ParAMGDataRelaxOrder(data) && !hypre_ParAMGDataGridRelaxPoints(data) &&
               !hypre_ParAMGDataSeqThreshold(data) && !hypre_ParAMGDataRedundant(data) &&
               !hypre_ParAMGDataCoarseSolver(data) && !hypre_ParAMGDataGSSetup(data) &&
               !hypre_ParAMGDataAMat(data) && types && counts &&
               types[1] == 18 && types[2] == 18 && types[3] == 18 &&
               counts[1] == sweeps && counts[2] == sweeps && counts[3] == 4;
#ifdef HYPRE_USING_DSUPERLU
   valid &= !hypre_ParAMGDataDSLUThreshold(data) && !hypre_ParAMGDataDSLUSolver(data);
#endif
   MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, matrix.GetComm());
   if (!valid)
   {
      throw std::runtime_error("BoomerAMG setup did not retain the required multilevel iterative cycle.");
   }
   return amg;
}

struct AuxiliaryLevel
{
   mfem::H1_FECollection collection;
   mfem::ParFiniteElementSpace space;
   mfem::ParBilinearForm form;
   mfem::OperatorPtr op{mfem::Operator::ANY_TYPE};
   AuxiliaryLevel(mfem::ParMesh &mesh, int degree, Sec73LevelCoefficients &coefficients,
                  bool fused_pa, const mfem::Array<int> &essential)
      : collection(degree, 3, mfem::BasisType::GaussLobatto), space(&mesh, &collection), form(&space)
   {
      form.SetAssemblyLevel(mfem::AssemblyLevel::PARTIAL);
      coefficients.AddTo(form, degree, fused_pa);
      form.Assemble();
      form.FormSystemMatrix(essential, op);
   }
};

class BorrowedCycle : public mfem::Multigrid
{
public:
   bool HasWorkspace() const { return X.NumCols() >= 1; }
   void AddFinerLevel(mfem::Operator &op, mfem::Solver &smoother, mfem::Operator &transfer)
   {
      prolongations.Append(&transfer);
      ownedProlongations.Append(false);
      AddLevel(&op, &smoother, false, false);
   }
};

}

Sec73CoarseComponents::Sec73CoarseComponents(mfem::ParMesh &mesh, int degree, bool lump_mass)
   : collection(degree, 3, mfem::BasisType::GaussLobatto), space(&mesh, &collection)
{
   const auto &rule = mfem::IntRules.Get(mfem::Geometry::CUBE, 2 * degree + 1);
   auto assemble = [&](mfem::BilinearFormIntegrator *integrator)
   {
      mfem::ParBilinearForm form(&space);
      form.AddDomainIntegrator(integrator);
      form.Assemble(0);
      form.Finalize(0);
      return std::unique_ptr<mfem::HypreParMatrix>(form.ParallelAssemble());
   };
   stiffness = assemble(new mfem::DiffusionIntegrator(&rule));
   if (lump_mass)
   {
      mfem::ConstantCoefficient one(1.0);
      mfem::ParLinearForm weights(&space);
      weights.AddDomainIntegrator(new mfem::DomainLFIntegrator(one, &rule));
      weights.Assemble();
      lumped_mass.SetSize(space.GetTrueVSize());
      weights.ParallelAssemble(lumped_mass);
   }
   else { mass = assemble(new mfem::MassIntegrator(&rule)); }
}

std::unique_ptr<mfem::HypreParMatrix> Sec73CoarseComponents::ShiftedMatrix() const
{
   if (mass) { return std::unique_ptr<mfem::HypreParMatrix>(mfem::Add(1.0, *stiffness, 4.0, *mass)); }
   auto shifted = std::make_unique<mfem::HypreParMatrix>(*stiffness);
   const int rows = shifted->Height();
   const auto *offsets = mfem::HostRead(shifted->GetDiagMemoryI(), rows + 1);
   const auto *columns = mfem::HostRead(shifted->GetDiagMemoryJ(), offsets[rows]);
   auto *values = mfem::HostReadWrite(shifted->GetDiagMemoryData(), offsets[rows]);
   const auto *weights = lumped_mass.HostRead();
   for (int row = 0; row < rows; ++row)
   {
      MFEM_VERIFY(offsets[row] < offsets[row+1] && columns[offsets[row]] == row, "Missing leading coarse stiffness diagonal.");
      values[offsets[row]] += 4.0 * weights[row];
   }
   shifted->HypreRead();
   return shifted;
}

struct Sec73PMultigrid::Storage
{
   Sec73LevelCoefficients coefficients;
   mfem::Array<int> essential;
   std::unique_ptr<mfem::HypreParMatrix> coarse_matrix;
   std::unique_ptr<mfem::HypreBoomerAMG> coarse_solver;
   std::vector<std::unique_ptr<AuxiliaryLevel>> auxiliary;
   std::vector<std::unique_ptr<detail::Sec73LevelScaling>> scalings;
   std::vector<std::unique_ptr<mfem::Solver>> solvers;
   std::vector<std::unique_ptr<mfem::TrueTransferOperator>> transfers;
   BorrowedCycle cycle;
};

Sec73PMultigrid::~Sec73PMultigrid() = default;

Sec73PMultigrid::Sec73PMultigrid(mfem::ParBilinearForm &fine_form, mfem::Operator &fine_operator,
                                 const Sec73CycleOptions &options, Sec73CoarseComponents &components)
   : mfem::Solver(fine_operator.Height()), storage(std::make_unique<Storage>())
{
   auto &fine = *fine_form.ParFESpace();
   auto &mesh = *fine.GetParMesh();
   const auto *collection = dynamic_cast<const mfem::H1_FECollection *>(fine.FEColl());
   const int degree = fine.FEColl()->GetOrder();
   const auto levels = options.LevelOrders(degree);
   const std::array<int, 7> config{degree, static_cast<int>(options.smoother), options.polynomial_degree,
                                  options.smoothing_passes, options.amg_sweeps, options.fused_pa, static_cast<int>(levels.size())};
   auto common = config;
   MPI_Bcast(common.data(), common.size(), MPI_INT, 0, fine.GetComm());
   auto common_levels = levels;
   common_levels.resize(common.back());
   MPI_Bcast(common_levels.data(), common.back(), MPI_INT, 0, fine.GetComm());
   int valid = components.Space().GetParMesh() == &mesh && config == common && collection &&
               collection->GetBasisType() == mfem::BasisType::GaussLobatto &&
               mesh.Dimension() == 3 && fine.Conforming() && !fine.IsVariableOrder() && fine.GetVDim() == 1 &&
               !levels.empty() && levels == common_levels && components.Space().FEColl()->GetOrder() == levels.back() &&
               fine_form.GetAssemblyLevel() == mfem::AssemblyLevel::PARTIAL &&
               options.smoother >= Sec73Smoother::L1Jacobi && options.smoother <= Sec73Smoother::OptimizedFourth &&
               fine_operator.Height() == fine.GetTrueVSize() && fine_operator.Width() == fine.GetTrueVSize() &&
               (options.amg_sweeps == 1 || options.amg_sweeps == 2) &&
               (options.smoothing_passes == 1 || options.smoothing_passes == 2) &&
               (options.polynomial_degree == 2 || options.polynomial_degree == 4);
   for (int element = 0; element < mesh.GetNE(); ++element)
   {
      valid &= mesh.GetElementBaseGeometry(element) == mfem::Geometry::CUBE;
   }
   MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, fine.GetComm());
   if (!valid) { throw std::invalid_argument("Invalid Section 7.3 Neumann hex level or cycle options."); }
   auto &state = *storage;
   auto *previous = &components.Space();
   state.coarse_matrix = components.ShiftedMatrix();
   state.coarse_solver = MakeCoarseSolver(*state.coarse_matrix, options.amg_sweeps);
   state.cycle.AddLevel(degree == 1 ? &fine_operator : state.coarse_matrix.get(),
                        state.coarse_solver.get(), false, false);

   auto append = [&](mfem::ParBilinearForm &form, mfem::Operator &op)
   {
      auto *space = form.ParFESpace();
      state.transfers.push_back(std::make_unique<mfem::TrueTransferOperator>(*previous, *space));
      state.scalings.push_back(std::make_unique<detail::Sec73LevelScaling>(form, options.uniform_cell_row_bound));
      state.solvers.push_back(detail::MakeSec73Smoother(options.smoother, options.polynomial_degree,
                                                       op, *state.scalings.back(), state.essential));
      state.cycle.AddFinerLevel(op, *state.solvers.back(), *state.transfers.back());
      previous = space;
   };
   for (int index = static_cast<int>(levels.size()) - 2; index > 0; --index)
   {
      state.auxiliary.push_back(std::make_unique<AuxiliaryLevel>(mesh, levels[index], state.coefficients,
                                                                options.fused_pa, state.essential));
      auto &level = *state.auxiliary.back();
      append(level.form, *level.op);
   }
   if (degree > 1) { append(fine_form, fine_operator); }
   state.cycle.SetCycleType(mfem::Multigrid::CycleType::VCYCLE,
                            options.smoothing_passes, options.smoothing_passes);
}

void Sec73PMultigrid::SetOperator(const mfem::Operator &op)
{
   MFEM_VERIFY(&op == storage->cycle.GetOperatorAtFinestLevel(),
               "Rebuild the p-cycle for a different fine operator.");
}

void Sec73PMultigrid::Mult(const mfem::Vector &rhs, mfem::Vector &solution) const
{
   storage->cycle.Mult(rhs, solution);
}

int Sec73PMultigrid::NumLevels() const { return storage->cycle.NumLevels(); }

bool Sec73PMultigrid::HasCycleWorkspace() const { return storage->cycle.HasWorkspace(); }

const mfem::HypreBoomerAMG &Sec73PMultigrid::CoarseSolver() const { return *storage->coarse_solver; }

}
