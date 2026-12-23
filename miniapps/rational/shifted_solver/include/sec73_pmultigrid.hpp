#ifndef HYBRID_SEC73_PMULTIGRID_HPP
#define HYBRID_SEC73_PMULTIGRID_HPP

#include "mfem.hpp"

#include <memory>
#include <string>
#include <vector>

namespace hybrid
{

enum class Sec73Smoother { L1Jacobi, DampedJacobi, First, Fourth, OptimizedFourth };

inline bool Sec73SupportedOrder(int order)
{
   return order == 1 || order == 2 || order == 4 || order == 6 || order == 8;
}

struct Sec73CycleOptions
{
   Sec73Smoother smoother = Sec73Smoother::L1Jacobi;
   int polynomial_degree = 2;
   int smoothing_passes = 1;
   int amg_sweeps = 1;
   bool intermediate_level = true;
   bool fused_pa = false;
   std::vector<int> levels;
   int amg_order = 1;
   using UniformCellRowBound = void (*)(const mfem::ParBilinearForm &, mfem::Vector &);
   UniformCellRowBound uniform_cell_row_bound = nullptr;
   const char *PAName() const { return fused_pa ? "fused" : "separate"; }
   std::vector<int> LevelOrders(int order) const;
   std::string HierarchyName(int order) const;
   bool HasIntermediateLevel(int order) const { return LevelOrders(order).size() > 2; }
};

struct Sec73LevelCoefficients
{
   mfem::ConstantCoefficient diffusion{1.0}, reaction{4.0};
   void AddTo(mfem::ParBilinearForm &form, int degree, bool fused_pa);
};

class Sec73CoarseComponents
{
   mfem::H1_FECollection collection;
   mfem::ParFiniteElementSpace space;
   std::unique_ptr<mfem::HypreParMatrix> stiffness, mass;
   mfem::Vector lumped_mass;

public:
   Sec73CoarseComponents(mfem::ParMesh &mesh, int degree, bool lump_mass);
   mfem::ParFiniteElementSpace &Space() { return space; }
   const char *MassName() const { return mass ? "consistent" : "row-lumped"; }
   std::unique_ptr<mfem::HypreParMatrix> ShiftedMatrix() const;
};

class Sec73Q1Components : public Sec73CoarseComponents
{
public:
   explicit Sec73Q1Components(mfem::ParMesh &mesh, bool lump_mass = false)
      : Sec73CoarseComponents(mesh, 1, lump_mass) { }
};

class Sec73PMultigrid final : public mfem::Solver
{
public:
   Sec73PMultigrid(mfem::ParBilinearForm &fine_form, mfem::Operator &fine_operator,
                   const Sec73CycleOptions &options, Sec73CoarseComponents &components);
   ~Sec73PMultigrid() override;
   void SetOperator(const mfem::Operator &op) override;
   void Mult(const mfem::Vector &rhs, mfem::Vector &solution) const override;
   void MultTranspose(const mfem::Vector &rhs, mfem::Vector &solution) const override
   { Mult(rhs, solution); }
   int NumLevels() const;
   bool HasCycleWorkspace() const;
   const mfem::HypreBoomerAMG &CoarseSolver() const;

private:
   struct Storage;
   std::unique_ptr<Storage> storage;
};

}

#endif
