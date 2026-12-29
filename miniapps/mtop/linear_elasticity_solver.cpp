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

#include "linear_elasticity_solver.hpp"

#include <algorithm>

namespace mfem
{

namespace
{
void SetEssentialValues(Vector &vector, const Array<int> &dofs,
                        const Vector *prescribed)
{
   if (dofs.Size() == 0) { return; }
   const int *indices = dofs.Read();
   const real_t *boundary = prescribed ? prescribed->Read() : nullptr;
   real_t *data = vector.ReadWrite();
   mfem::forall(dofs.Size(), [=] MFEM_HOST_DEVICE(int index)
   {
      const int dof = indices[index];
      data[dof] = boundary ? boundary[dof] : 0.0;
   });
}

void ReorderVector(const Vector &input, Vector &output, int components,
                   Ordering::Type input_ordering)
{
   const int scalar_size = input.Size() / components;
   const bool by_nodes = input_ordering == Ordering::byNODES;
   const int block_size = by_nodes ? components : scalar_size;
   const int stride = by_nodes ? scalar_size : components;
   output.SetSize(input.Size());
   output.UseDevice(true);
   const real_t *input_data = input.Read();
   real_t *output_data = output.Write();
   mfem::forall(input.Size(), [=] MFEM_HOST_DEVICE(int index)
   {
      output_data[index] =
         input_data[(index % block_size) * stride + index / block_size];
   });
}

void SetAuxiliaryAMGOptions(HypreBoomerAMG &amg, ParFiniteElementSpace &space)
{
   const bool by_nodes = space.GetOrdering() == Ordering::byNODES;
   if (!by_nodes && !HypreUsingGPU())
   {
      amg.SetElasticityOptions(&space);
   }
   else
   {
      amg.SetSystemsOptions(space.GetVDim(), by_nodes);
   }
}

void AssembleLocalForm(ParBilinearForm &form, int skip_zeros = 1)
{
   internal::RunLocalWithCollectiveError(form.ParFESpace()->GetComm(),
                                         "Elasticity assembly",
                                         [&] { form.Assemble(skip_zeros); });
}

template <typename T>
void VerifyMatchingKeys(const ParFiniteElementSpace &space, const Array<T> &keys,
                        const char *description)
{
   if (space.GetNRanks() == 1) { return; }
   const MPI_Comm comm = space.GetComm();
   int count = keys.Size();
   MPI_Bcast(&count, 1, MPI_INT, 0, comm);
   Array<T> root_keys(count);
   if (count)
   {
      if (space.GetMyRank() == 0) { root_keys = keys; }
      MPI_Bcast(root_keys.GetData(), count, MPITypeMap<T>::mpi_type, 0, comm);
   }
   int mismatch = keys != root_keys;
   MPI_Allreduce(MPI_IN_PLACE, &mismatch, 1, MPI_INT, MPI_MAX, comm);
   MFEM_VERIFY(!mismatch, description << " must match on all ranks.");
}

class ElasticityLoadForm : public ParLinearForm
{
public:
   using ParLinearForm::ParLinearForm;

   void AddPointLoads(
      const std::multimap<int, std::shared_ptr<VectorDeltaCoefficient>> &points)
   {
      ParMesh &mesh = *ParFESpace()->GetParMesh();
      const int dim = mesh.SpaceDimension();
      DenseMatrix centers(dim, points.size());
      Array<double> keys;
      Vector center;
      bool valid_dimension = true;
      for (const auto &[attribute, force] : points)
      {
         force->GetDeltaCenter(center);
         keys.Append(attribute);
         keys.Append(center.Size());
         for (real_t coordinate : center) { keys.Append(coordinate); }
         if (center.Size() != dim) { valid_dimension = false; }
         else { centers.SetCol(domain_delta_integs.Size(), center); }
         AddDomainIntegrator(new VectorDomainLFIntegrator(*force));
      }
      VerifyMatchingKeys(*ParFESpace(), keys, "Point load attributes and centers");
      MFEM_VERIFY(valid_dimension, "Point load center has the wrong dimension.");
      if (points.empty()) { return; }

      mesh.FindPoints(centers, domain_delta_integs_elem_id, domain_delta_integs_ip);
      int index = 0;
      for (const auto &point : points)
      {
         int &element = domain_delta_integs_elem_id[index++];
         if (element >= 0 && mesh.GetAttribute(element) != point.first)
         {
            element = -1;
         }
      }
   }
};

Array<int> &LoadMarker(std::map<int, Array<int>> &markers,
                       const Array<int> &attributes, int id)
{
   auto [entry, inserted] = markers.try_emplace(id);
   Array<int> &marker = entry->second;
   if (inserted)
   {
      marker.SetSize(attributes.Size() ? attributes.Max() : 0);
      marker = 0;
      if (id <= marker.Size()) { marker[id - 1] = 1; }
   }
   return marker;
}

class ReusableElasticityIntegrator : public ElasticityIntegrator
{
public:
   using ElasticityIntegrator::ElasticityIntegrator;

   void SetCoefficients(Coefficient &lambda_coefficient,
                        Coefficient &mu_coefficient)
   {
      lambda = &lambda_coefficient;
      mu = &mu_coefficient;
   }
};

/// Apply a fixed auxiliary solver through a vector-ordering permutation.
class ReorderedFixedPreconditioner : public Solver
{
public:
   /// Take ownership of @a solver and define its input/output orderings.
   ReorderedFixedPreconditioner(std::unique_ptr<Solver> solver, int vdim,
                                Ordering::Type outer_ordering,
                                Ordering::Type inner_ordering)
      : Solver(solver->Height(), solver->Width()), solver_(std::move(solver)),
        vdim_(vdim), outer_ordering_(outer_ordering),
        inner_ordering_(inner_ordering)
   {
   }

   /// Ignore changes to the outer high-order operator.
   void SetOperator(const Operator &) override { }

   void SetPrintLevel(int print_level)
   {
      if (auto *amg = dynamic_cast<HypreBoomerAMG *>(solver_.get()))
      {
         amg->SetPrintLevel(print_level);
      }
   }

   /// Reorder, apply the auxiliary solver, and reorder the result back.
   void Mult(const Vector &x, Vector &y) const override
   {
      solver_->iterative_mode = iterative_mode;
      if (outer_ordering_ == inner_ordering_)
      {
         y.SetSize(Height());
         if (&x == &y)
         {
            inner_x_ = x;
            solver_->Mult(inner_x_, y);
         }
         else
         {
            solver_->Mult(x, y);
         }
         return;
      }

      ReorderVector(x, inner_x_, vdim_, outer_ordering_);
      inner_y_.SetSize(Height());
      solver_->Mult(inner_x_, inner_y_);
      ReorderVector(inner_y_, y, vdim_, inner_ordering_);
   }

   /// Apply the symmetric auxiliary preconditioner transpose.
   void MultTranspose(const Vector &x, Vector &y) const override
   {
      Mult(x, y);
   }

private:
   std::unique_ptr<Solver> solver_;
   int vdim_;
   Ordering::Type outer_ordering_;
   Ordering::Type inner_ordering_;
   mutable Vector inner_x_;
   mutable Vector inner_y_;
};
}

ParFiniteElementSpace &LinearElasticitySolver::CheckedFESpace(
   const std::shared_ptr<ParFiniteElementSpace> &fespace)
{
   MFEM_VERIFY(fespace != nullptr, "Finite element space pointer is null.");
   return *fespace;
}

LinearElasticitySolver::LinearElasticitySolver(
   ParFiniteElementSpace &fespace)
   : Solver(fespace.GetTrueVSize()), fespace_(fespace),
     lambda_(std::make_shared<ConstantCoefficient>(1.0)),
     mu_(std::make_shared<ConstantCoefficient>(1.0))
{
   ValidateSpace();
}

LinearElasticitySolver::LinearElasticitySolver(
   std::shared_ptr<ParFiniteElementSpace> fespace)
   : Solver(CheckedFESpace(fespace).GetTrueVSize()),
     fespace_owner_(fespace), fespace_(CheckedFESpace(fespace)),
     lambda_(std::make_shared<ConstantCoefficient>(1.0)),
     mu_(std::make_shared<ConstantCoefficient>(1.0))
{
   ValidateSpace();
}

void LinearElasticitySolver::ValidateSpace() const
{
   MFEM_VERIFY(!Device::Allows(Backend::CEED_MASK),
               "LinearElasticitySolver does not support CEED backends: "
               "its partial assembly kernels require element restriction.");
   MFEM_VERIFY(fespace_.GetParMesh() != nullptr,
               "LinearElasticitySolver requires a parallel FE space.");
   MFEM_VERIFY(fespace_.GetVDim() == fespace_.GetParMesh()->Dimension(),
               "Elasticity space vector dimension must equal mesh dimension.");
}

void LinearElasticitySolver::Update()
{
   ValidateSpace();
   ResetAssembly();
   fespace_.GetParMesh()->NodesUpdated();
   height = width = fespace_.GetTrueVSize();
   ess_tdofs_.SetSize(0);
   boundary_true_values_.SetSize(0);
   solve_rhs_.SetSize(0);
   previous_solution_.SetSize(0);
   has_previous_solution_ = false;
   assembly_time_ = 0.0;
   prec_assembly_time_ = 0.0;
   SetNeedsAssembly();
}

std::shared_ptr<Coefficient> LinearElasticitySolver::ShareCoefficient(
   Coefficient &coefficient, bool transfer_ownership)
{
   return transfer_ownership ? std::shared_ptr<Coefficient>(&coefficient) :
   std::shared_ptr<Coefficient>(&coefficient, [](Coefficient *) { });
}

std::shared_ptr<VectorCoefficient>
LinearElasticitySolver::ShareVectorCoefficient(
   VectorCoefficient &coefficient, bool transfer_ownership)
{
   return transfer_ownership ?
          std::shared_ptr<VectorCoefficient>(&coefficient) :
          std::shared_ptr<VectorCoefficient>(&coefficient,
   [](VectorCoefficient *) { });
}

void LinearElasticitySolver::ValidateVectorCoefficient(
   int id, VectorCoefficient &coefficient) const
{
   MFEM_VERIFY(id > 0, "Attribute ids are one-based and must be positive.");
   MFEM_VERIFY(coefficient.GetVDim() == fespace_.GetVDim(),
               "Vector coefficient dimension must match the FE vector dimension.");
}

void LinearElasticitySolver::SetLambda(real_t value)
{
   SetLambda(std::make_shared<ConstantCoefficient>(value));
}

void LinearElasticitySolver::SetLambda(Coefficient &coefficient,
                                       bool transfer_ownership)
{
   SetLambda(ShareCoefficient(coefficient, transfer_ownership));
}

void LinearElasticitySolver::SetLambda(
   std::shared_ptr<Coefficient> coefficient)
{
   MFEM_VERIFY(coefficient != nullptr, "Lambda coefficient is null.");
   lambda_ = coefficient;
   SetNeedsAssembly();
}

void LinearElasticitySolver::SetMu(real_t value)
{
   SetMu(std::make_shared<ConstantCoefficient>(value));
}

void LinearElasticitySolver::SetMu(Coefficient &coefficient,
                                   bool transfer_ownership)
{
   SetMu(ShareCoefficient(coefficient, transfer_ownership));
}

void LinearElasticitySolver::SetMu(std::shared_ptr<Coefficient> coefficient)
{
   MFEM_VERIFY(coefficient != nullptr, "Mu coefficient is null.");
   mu_ = coefficient;
   SetNeedsAssembly();
}

void LinearElasticitySolver::AddBoundaryID(int id)
{
   MFEM_VERIFY(id > 0, "Boundary ids are one-based and must be positive.");
   boundary_ids_.insert(id);
   SetNeedsAssembly();
}

void LinearElasticitySolver::AddDisplacementBC(int id, int component,
                                               real_t value)
{
   AddDisplacementBC(id, component,
                     std::make_shared<ConstantCoefficient>(value));
}

void LinearElasticitySolver::AddDisplacementBC(
   int id, int component, Coefficient &coefficient, bool transfer_ownership)
{
   AddDisplacementBC(id, component,
                     ShareCoefficient(coefficient, transfer_ownership));
}

void LinearElasticitySolver::AddDisplacementBC(
   int id, int component, std::shared_ptr<Coefficient> coefficient)
{
   MFEM_VERIFY(id > 0, "Boundary ids are one-based and must be positive.");
   MFEM_VERIFY(component >= 0 && component < fespace_.GetVDim(),
               "Displacement component is outside the FE vector dimension.");
   MFEM_VERIFY(coefficient != nullptr,
               "Displacement boundary coefficient is null.");
   displacement_bcs_[std::make_pair(id, component)] = coefficient;
   SetNeedsAssembly();
}

void LinearElasticitySolver::AddDisplacementBC(
   int id, VectorCoefficient &coefficient, bool transfer_ownership)
{
   AddDisplacementBC(id,
                     ShareVectorCoefficient(coefficient, transfer_ownership));
}

void LinearElasticitySolver::AddDisplacementBC(
   int id, std::shared_ptr<VectorCoefficient> coefficient)
{
   MFEM_VERIFY(coefficient != nullptr,
               "Displacement vector coefficient is null.");
   ValidateVectorCoefficient(id, *coefficient);
   vector_displacement_bcs_[id] = coefficient;
   SetNeedsAssembly();
}

void LinearElasticitySolver::AddVolumeLoad(
   int id, VectorCoefficient &coefficient, bool transfer_ownership)
{
   AddVolumeLoad(id, ShareVectorCoefficient(coefficient,
                                            transfer_ownership));
}

void LinearElasticitySolver::AddVolumeLoad(
   int id, std::shared_ptr<VectorCoefficient> coefficient)
{
   MFEM_VERIFY(coefficient != nullptr, "Volume load coefficient is null.");
   ValidateVectorCoefficient(id, *coefficient);
   if (auto point = std::dynamic_pointer_cast<VectorDeltaCoefficient>(coefficient))
   {
      point_loads_.emplace(id, std::move(point));
   }
   else { volume_loads_.emplace(id, std::move(coefficient)); }
}

void LinearElasticitySolver::AddBoundaryLoad(
   int id, VectorCoefficient &coefficient, bool transfer_ownership)
{
   AddBoundaryLoad(id, ShareVectorCoefficient(coefficient,
                                              transfer_ownership));
}

void LinearElasticitySolver::AddBoundaryLoad(
   int id, std::shared_ptr<VectorCoefficient> coefficient)
{
   MFEM_VERIFY(coefficient != nullptr, "Boundary load coefficient is null.");
   ValidateVectorCoefficient(id, *coefficient);
   MFEM_VERIFY(!dynamic_cast<VectorDeltaCoefficient *>(coefficient.get()),
               "Register point loads with AddVolumeLoad.");
   boundary_loads_.emplace(id, std::move(coefficient));
}

void LinearElasticitySolver::ClearLoads()
{
   volume_loads_.clear();
   boundary_loads_.clear();
   point_loads_.clear();
}

void LinearElasticitySolver::ClearBoundaryConditions()
{
   boundary_ids_.clear();
   displacement_bcs_.clear();
   vector_displacement_bcs_.clear();
   SetNeedsAssembly();
}

void LinearElasticitySolver::SetNeedsAssembly(bool needs_assembly) const
{
   needs_assembly_ = needs_assembly;
   needs_preconditioner_assembly_ = needs_assembly;
}

void LinearElasticitySolver::ClearAssembly() const
{
   ResetAssembly();
   lor_amg_blocks_.shrink_to_fit();
   lor_blocks_.shrink_to_fit();
   lor_forms_.shrink_to_fit();
   lor_block_offsets_.DeleteAll();
   ess_tdofs_.DeleteAll();
   boundary_true_values_.Destroy();
   solve_rhs_.Destroy();
   previous_solution_.Destroy();
   has_previous_solution_ = false;
   assembly_time_ = 0.0;
   prec_assembly_time_ = 0.0;
   SetNeedsAssembly();
}

void LinearElasticitySolver::SetRelTol(real_t value)
{
   MFEM_VERIFY(value >= 0.0, "Relative tolerance must be nonnegative.");
   rel_tol_ = value;
   if (cg_) { cg_->SetRelTol(value); }
}

void LinearElasticitySolver::SetAbsTol(real_t value)
{
   MFEM_VERIFY(value >= 0.0, "Absolute tolerance must be nonnegative.");
   abs_tol_ = value;
   if (cg_) { cg_->SetAbsTol(value); }
}

void LinearElasticitySolver::SetMaxIter(int value)
{
   MFEM_VERIFY(value > 0, "Maximum iteration count must be positive.");
   max_iter_ = value;
   if (cg_) { cg_->SetMaxIter(value); }
}

void LinearElasticitySolver::SetPrintLevel(int value)
{
   print_level_ = value;
   if (cg_) { cg_->SetPrintLevel(value); }
   const int amg_print_level = value > 1 ? 1 : 0;
   for (auto &amg : lor_amg_blocks_)
   {
      amg->SetPrintLevel(amg_print_level);
   }
   if (auto *reordered = dynamic_cast<ReorderedFixedPreconditioner *>(
                            preconditioner_.get()))
   {
      reordered->SetPrintLevel(amg_print_level);
   }
}

void LinearElasticitySolver::SetPreconditionerType(PreconditionerType type)
{
   if (preconditioner_type_ == type) { return; }
   preconditioner_type_ = type;
   needs_preconditioner_assembly_ = true;
}

void LinearElasticitySolver::SetMonolithicLOROrdering(Ordering::Type ordering)
{
   if (monolithic_lor_ordering_ == ordering) { return; }
   monolithic_lor_ordering_ = ordering;
   if (preconditioner_type_ == PreconditionerType::AMG ||
       preconditioner_type_ == PreconditionerType::LORMonolithicAMG)
   {
      needs_preconditioner_assembly_ = true;
   }
}

void LinearElasticitySolver::VerifyBoundaryKeys() const
{
   if (fespace_.GetNRanks() == 1) { return; }

   Array<int> keys;
   keys.Append(static_cast<int>(boundary_ids_.size()));
   keys.Append(static_cast<int>(displacement_bcs_.size()));
   for (int id : boundary_ids_) { keys.Append(id); }
   for (const auto &entry : displacement_bcs_)
   {
      keys.Append(entry.first.first);
      keys.Append(entry.first.second);
   }
   for (const auto &entry : vector_displacement_bcs_) { keys.Append(entry.first); }

   VerifyMatchingKeys(fespace_, keys, "Elasticity boundary keys");
}

void LinearElasticitySolver::BuildEssentialTrueDofs() const
{
   VerifyBoundaryKeys();
   ParMesh &mesh = *fespace_.GetParMesh();
   Array<int> marker(mesh.bdr_attributes.Size() ?
                     mesh.bdr_attributes.Max() : 0);
   marker = 0;
   for (const int id : boundary_ids_)
   {
      MFEM_VERIFY(id <= marker.Size(), "Boundary id is not present in mesh.");
      marker[id - 1] = 1;
   }
   fespace_.GetEssentialTrueDofs(marker, ess_tdofs_);

   for (const auto &entry : displacement_bcs_)
   {
      const int id = entry.first.first;
      const int component = entry.first.second;
      MFEM_VERIFY(id <= marker.Size(), "Boundary id is not present in mesh.");
      marker = 0;
      marker[id - 1] = 1;
      Array<int> component_tdofs;
      fespace_.GetEssentialTrueDofs(marker, component_tdofs, component);
      ess_tdofs_.Append(component_tdofs);
   }
   for (const auto &entry : vector_displacement_bcs_)
   {
      MFEM_VERIFY(entry.first <= marker.Size(),
                  "Boundary id is not present in mesh.");
      marker = 0;
      marker[entry.first - 1] = 1;
      Array<int> vector_tdofs;
      fespace_.GetEssentialTrueDofs(marker, vector_tdofs);
      ess_tdofs_.Append(vector_tdofs);
   }
   ess_tdofs_.Sort();
   ess_tdofs_.Unique();
}

void LinearElasticitySolver::BuildComponentBoundaryMarker(
   int component, Array<int> &marker) const
{
   ParMesh &mesh = *fespace_.GetParMesh();
   marker.SetSize(mesh.bdr_attributes.Size() ?
                  mesh.bdr_attributes.Max() : 0);
   marker = 0;
   for (const int id : boundary_ids_) { marker[id - 1] = 1; }
   for (const auto &entry : vector_displacement_bcs_)
   {
      marker[entry.first - 1] = 1;
   }
   for (const auto &entry : displacement_bcs_)
   {
      if (entry.first.second == component)
      {
         marker[entry.first.first - 1] = 1;
      }
   }
}

void LinearElasticitySolver::BuildLORDiagonalAMG() const
{
   MFEM_VERIFY(fespace_.GetOrdering() == Ordering::byNODES,
               "Diagonal LOR/AMG requires Ordering::byNODES.");
   const int dim = fespace_.GetVDim();
   if (!lor_disc_)
   {
      lor_ho_fespace_.reset(new ParFiniteElementSpace(
                              fespace_.GetParMesh(), fespace_.FEColl(), 1,
                              Ordering::byNODES));
      lor_disc_.reset(new ParLORDiscretization(*lor_ho_fespace_));
   }
   ParFiniteElementSpace &lor_space = lor_disc_->GetParFESpace();
   if (!lor_integrator_)
   {
      lor_integrator_.reset(new ReusableElasticityIntegrator(*lambda_, *mu_));
   }
   else
   {
      auto &integrator =
         static_cast<ReusableElasticityIntegrator &>(*lor_integrator_);
      integrator.SetCoefficients(*lambda_, *mu_);
   }

   lor_block_offsets_.SetSize(dim + 1);
   lor_block_offsets_[0] = 0;
   for (int component = 0; component < dim; ++component)
   {
      if (component == static_cast<int>(lor_forms_.size()))
      {
         lor_forms_.emplace_back(new ParBilinearForm(&lor_space));
         lor_forms_.back()->SetAssemblyLevel(AssemblyLevel::FULL);
         lor_forms_.back()->EnableSparseMatrixSorting(Device::IsEnabled());
         lor_forms_.back()->AddDomainIntegrator(
            new ElasticityComponentIntegrator(*lor_integrator_, component,
                                              component));
      }
      else
      {
         lor_forms_[component]->Update();
      }
      AssembleLocalForm(*lor_forms_[component]);

      Array<int> marker, block_ess_tdofs;
      BuildComponentBoundaryMarker(component, marker);
      lor_ho_fespace_->GetEssentialTrueDofs(marker, block_ess_tdofs);
      lor_blocks_.emplace_back(lor_forms_[component]->ParallelAssemble());
      lor_blocks_.back()->EliminateBC(block_ess_tdofs,
                                      Operator::DiagonalPolicy::DIAG_ONE);

      lor_amg_blocks_.emplace_back(new HypreBoomerAMG);
      lor_amg_blocks_.back()->SetStrengthThresh(0.25);
      lor_amg_blocks_.back()->SetRelaxType(16);
      lor_amg_blocks_.back()->SetPrintLevel(print_level_ > 1 ? 1 : 0);
      lor_amg_blocks_.back()->SetOperator(*lor_blocks_.back());
      lor_block_offsets_[component + 1] =
         lor_amg_blocks_.back()->Height();
   }
   lor_block_offsets_.PartialSum();
   MFEM_VERIFY(lor_block_offsets_.Last() == system_operator_->Height(),
               "LOR block sizes do not match the PA elasticity system.");

   std::unique_ptr<BlockDiagonalPreconditioner> block_prec(
      new BlockDiagonalPreconditioner(lor_block_offsets_));
   for (int component = 0; component < dim; ++component)
   {
      block_prec->SetDiagonalBlock(component,
                                   lor_amg_blocks_[component].get());
   }
   preconditioner_ = std::move(block_prec);
}

void LinearElasticitySolver::BuildAuxiliaryEssentialTrueDofs(
   ParFiniteElementSpace &space, Array<int> &ess_tdofs) const
{
   ParMesh &mesh = *space.GetParMesh();
   Array<int> marker(mesh.bdr_attributes.Size() ?
                     mesh.bdr_attributes.Max() : 0);
   marker = 0;
   for (const int id : boundary_ids_) { marker[id - 1] = 1; }
   for (const auto &entry : vector_displacement_bcs_)
   {
      marker[entry.first - 1] = 1;
   }
   space.GetEssentialTrueDofs(marker, ess_tdofs);
   for (const auto &entry : displacement_bcs_)
   {
      marker = 0;
      marker[entry.first.first - 1] = 1;
      Array<int> component_tdofs;
      space.GetEssentialTrueDofs(marker, component_tdofs,
                                 entry.first.second);
      ess_tdofs.Append(component_tdofs);
   }
   ess_tdofs.Sort();
   ess_tdofs.Unique();
}

void LinearElasticitySolver::BuildAMG() const
{
   amg_fespace_.reset(new ParFiniteElementSpace(
                         fespace_.GetParMesh(), fespace_.FEColl(), fespace_.GetVDim(),
                         monolithic_lor_ordering_));
   Array<int> auxiliary_ess_tdofs;
   BuildAuxiliaryEssentialTrueDofs(*amg_fespace_, auxiliary_ess_tdofs);

   amg_form_.reset(new ParBilinearForm(amg_fespace_.get()));
   amg_form_->AddDomainIntegrator(new ElasticityIntegrator(*lambda_, *mu_));
   AssembleLocalForm(*amg_form_);
   amg_form_->Finalize();
   amg_matrix_.reset(amg_form_->ParallelAssemble());
   amg_matrix_->EliminateBC(auxiliary_ess_tdofs,
                            Operator::DiagonalPolicy::DIAG_ONE);

   std::unique_ptr<HypreBoomerAMG> amg(new HypreBoomerAMG(*amg_matrix_));
   SetAuxiliaryAMGOptions(*amg, *amg_fespace_);
   amg->SetPrintLevel(print_level_ > 1 ? 1 : 0);
   preconditioner_.reset(new ReorderedFixedPreconditioner(
                            std::move(amg), fespace_.GetVDim(), fespace_.GetOrdering(),
                            monolithic_lor_ordering_));
}

void LinearElasticitySolver::BuildLORMonolithicAMG() const
{
   if (!lor_disc_ && monolithic_lor_ordering_ != fespace_.GetOrdering())
   {
      lor_ho_fespace_.reset(new ParFiniteElementSpace(
                              fespace_.GetParMesh(), fespace_.FEColl(), fespace_.GetVDim(),
                              monolithic_lor_ordering_));
   }
   ParFiniteElementSpace *high_order_space =
      lor_ho_fespace_ ? lor_ho_fespace_.get() : &fespace_;
   if (!lor_disc_)
   {
      lor_disc_.reset(new ParLORDiscretization(*high_order_space));
   }
   ParFiniteElementSpace &lor_space = lor_disc_->GetParFESpace();

   Array<int> lor_ess_tdofs;
   BuildAuxiliaryEssentialTrueDofs(*high_order_space, lor_ess_tdofs);

   if (!lor_monolithic_form_)
   {
      lor_monolithic_form_.reset(new ParBilinearForm(&lor_space));
      lor_monolithic_form_->AddDomainIntegrator(
         new ReusableElasticityIntegrator(*lambda_, *mu_));
   }
   else
   {
      lor_monolithic_form_->Update();
      auto *integrator = static_cast<ReusableElasticityIntegrator *>(
                           (*lor_monolithic_form_->GetDBFI())[0]);
      integrator->SetCoefficients(*lambda_, *mu_);
   }
   AssembleLocalForm(*lor_monolithic_form_, 0);
   lor_monolithic_form_->Finalize(0);
   lor_monolithic_matrix_.reset(lor_monolithic_form_->ParallelAssemble());
   lor_monolithic_matrix_->EliminateBC(
      lor_ess_tdofs, Operator::DiagonalPolicy::DIAG_ONE);

   std::unique_ptr<HypreBoomerAMG> amg(
      new HypreBoomerAMG(*lor_monolithic_matrix_));
   SetAuxiliaryAMGOptions(*amg, *high_order_space);
   amg->SetPrintLevel(print_level_ > 1 ? 1 : 0);
   preconditioner_.reset(new ReorderedFixedPreconditioner(
                            std::move(amg), fespace_.GetVDim(), fespace_.GetOrdering(),
                            monolithic_lor_ordering_));
}

bool LinearElasticitySolver::CanReuseLORStructure() const
{
   const bool diagonal =
      preconditioner_type_ == PreconditionerType::LORDiagonalAMG;
   const bool monolithic =
      preconditioner_type_ == PreconditionerType::LORMonolithicAMG;
   if (!lor_disc_ || (!diagonal && !monolithic)) { return false; }

   const ParMesh &mesh = *fespace_.GetParMesh();
   const ParFiniteElementSpace &lor_space = lor_disc_->GetParFESpace();
   return lor_mesh_sequence_ == mesh.GetSequence() &&
          lor_nodes_sequence_ == mesh.GetNodesSequence() &&
          lor_fespace_sequence_ == fespace_.GetSequence() &&
          lor_space.GetVDim() == (diagonal ? 1 : fespace_.GetVDim()) &&
          lor_space.GetOrdering() == (diagonal ? Ordering::byNODES :
                                      monolithic_lor_ordering_);
}

void LinearElasticitySolver::ResetPreconditioner(bool discard_lor) const
{
   cg_.reset();
   preconditioner_.reset();
   amg_matrix_.reset();
   amg_form_.reset();
   amg_fespace_.reset();
   lor_amg_blocks_.clear();
   lor_monolithic_matrix_.reset();
   lor_blocks_.clear();
   if (discard_lor)
   {
      lor_monolithic_form_.reset();
      lor_forms_.clear();
      lor_integrator_.reset();
      lor_disc_.reset();
      lor_ho_fespace_.reset();
      lor_mesh_sequence_ = -1;
      lor_nodes_sequence_ = -1;
      lor_fespace_sequence_ = -1;
   }
   lor_block_offsets_.SetSize(0);
}

void LinearElasticitySolver::ResetAssembly(bool discard_lor) const
{
   ResetPreconditioner(discard_lor);
   system_operator_.Clear();
   form_.reset();
}

void LinearElasticitySolver::BuildPreconditioner() const
{
   if (preconditioner_type_ == PreconditionerType::Jacobi)
   {
      preconditioner_.reset(
         new OperatorJacobiSmoother(*form_, ess_tdofs_));
   }
   else if (preconditioner_type_ == PreconditionerType::AMG)
   {
      BuildAMG();
   }
   else if (preconditioner_type_ == PreconditionerType::LORDiagonalAMG)
   {
      BuildLORDiagonalAMG();
   }
   else
   {
      BuildLORMonolithicAMG();
   }
}

void LinearElasticitySolver::ProjectBoundaryValues(
   ParGridFunction &solution) const
{
   ParMesh &mesh = *fespace_.GetParMesh();
   Array<int> marker(mesh.bdr_attributes.Size() ?
                     mesh.bdr_attributes.Max() : 0);
   for (const auto &entry : vector_displacement_bcs_)
   {
      marker = 0;
      marker[entry.first - 1] = 1;
      solution.ProjectBdrCoefficient(*entry.second, marker);
   }
   std::set<int> prescribed_attributes;
   for (const auto &entry : displacement_bcs_)
   {
      prescribed_attributes.insert(entry.first.first);
   }

   for (const int id : prescribed_attributes)
   {
      marker = 0;
      marker[id - 1] = 1;
      Array<Coefficient *> values(fespace_.GetVDim());
      values = nullptr;
      for (int component = 0; component < fespace_.GetVDim(); ++component)
      {
         const auto entry = displacement_bcs_.find(
                               std::make_pair(id, component));
         if (entry != displacement_bcs_.end())
         {
            values[component] = entry->second.get();
         }
      }
      solution.ProjectBdrCoefficient(values.GetData(), marker);
   }
}

void LinearElasticitySolver::BuildBoundaryTrueVector(Vector &values) const
{
   ParGridFunction boundary_values(&fespace_);
   boundary_values = 0.0;
   ProjectBoundaryValues(boundary_values);
   boundary_values.GetTrueDofs(values);
}

void LinearElasticitySolver::ZeroConstrainedDofs(Vector &vector) const
{
   SetEssentialValues(vector, ess_tdofs_, nullptr);
}

void LinearElasticitySolver::SetBoundaryValues(Vector &vector) const
{
   SetEssentialValues(vector, ess_tdofs_,
                      has_prescribed_displacement_ ? &boundary_true_values_ : nullptr);
}

void LinearElasticitySolver::Assemble() const
{
   const bool use_lor =
      preconditioner_type_ == PreconditionerType::LORDiagonalAMG ||
      preconditioner_type_ == PreconditionerType::LORMonolithicAMG;
   const bool sampled_lor_material = use_lor &&
      (dynamic_cast<const QuadratureFunctionCoefficient *>(lambda_.get()) ||
       dynamic_cast<const QuadratureFunctionCoefficient *>(mu_.get()));
   constexpr int num_flags = 5;
   const int local_updates[num_flags] =
   {
      needs_assembly_, needs_preconditioner_assembly_, !CanReuseLORStructure(),
      !displacement_bcs_.empty() || !vector_displacement_bcs_.empty(),
      sampled_lor_material
   };
   int global_updates[num_flags];
   MPI_Allreduce(local_updates, global_updates, num_flags, MPI_INT, MPI_MAX,
                 fespace_.GetComm());
   needs_assembly_ = global_updates[0] != 0;
   needs_preconditioner_assembly_ = global_updates[1] != 0;
   MFEM_VERIFY(!global_updates[4],
               "LOR/AMG cannot use QuadratureFunctionCoefficient for lambda or "
               "mu. Use Jacobi or supply materials evaluable on the refined mesh.");
   has_prescribed_displacement_ = global_updates[3] != 0;
   if (!NeedsAssembly()) { return; }

   if (needs_assembly_)
   {
      BuildEssentialTrueDofs();
      ResetAssembly(global_updates[2] != 0);

      StopWatch assembly_timer;
      assembly_timer.Start();
      form_.reset(new ParBilinearForm(&fespace_));
      form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
      form_->AddDomainIntegrator(new ElasticityIntegrator(*lambda_, *mu_));
      AssembleLocalForm(*form_);
      system_operator_.SetType(Operator::ANY_TYPE);
      form_->FormSystemMatrix(ess_tdofs_, system_operator_);
      assembly_timer.Stop();
      assembly_time_ = assembly_timer.RealTime();
   }
   else
   {
      ResetPreconditioner(global_updates[2] != 0);
   }

   StopWatch prec_timer;
   prec_timer.Start();
   BuildPreconditioner();
   if (lor_disc_)
   {
      lor_mesh_sequence_ = fespace_.GetParMesh()->GetSequence();
      lor_nodes_sequence_ = fespace_.GetParMesh()->GetNodesSequence();
      lor_fespace_sequence_ = fespace_.GetSequence();
   }
   prec_timer.Stop();
   prec_assembly_time_ = prec_timer.RealTime();
   cg_.reset(new CGSolver(fespace_.GetComm()));
   cg_->SetRelTol(rel_tol_);
   cg_->SetAbsTol(abs_tol_);
   cg_->SetMaxIter(max_iter_ > 0 ? max_iter_ :
                   std::max(200, 2*system_operator_->Height()));
   cg_->SetPrintLevel(print_level_);
   cg_->SetOperator(*system_operator_);
   cg_->SetPreconditioner(*preconditioner_);

   MFEM_ASSERT(system_operator_->Height() == Height() &&
               system_operator_->Width() == Width(),
               "Assembled elasticity operator size does not match the solver.");
   needs_assembly_ = false;
   needs_preconditioner_assembly_ = false;
}

void LinearElasticitySolver::Mult(const Vector &rhs, Vector &solution) const
{
   Assemble();
   MultAssembled(rhs, solution);
}

void LinearElasticitySolver::MultAssembled(const Vector &rhs,
                                           Vector &solution) const
{
   SolveForward(rhs, solution, iterative_mode);
}

void LinearElasticitySolver::SolveForward(const Vector &rhs,
                                          Vector &solution,
                                          bool use_initial_guess) const
{
   MFEM_VERIFY(cg_ != nullptr, "LinearElasticitySolver is not assembled.");
   MFEM_VERIFY(rhs.Size() == Width(), "RHS has incompatible size.");
   solve_rhs_.UseDevice(true);
   solve_rhs_ = rhs;
   if (has_prescribed_displacement_)
   {
      BuildBoundaryTrueVector(boundary_true_values_);
      ConstrainedOperator *constrained =
         dynamic_cast<ConstrainedOperator *>(system_operator_.Ptr());
      MFEM_VERIFY(constrained != nullptr,
                  "Elasticity system is not a constrained operator.");
      constrained->EliminateRHS(boundary_true_values_, solve_rhs_);
   }
   else
   {
      ZeroConstrainedDofs(solve_rhs_);
   }

   solution.SetSize(Height());
   solution.UseDevice(true);
   if (!use_initial_guess) { solution = 0.0; }
   const bool use_constrained_guess =
      use_initial_guess || has_prescribed_displacement_;
   if (use_constrained_guess) { SetBoundaryValues(solution); }
   RunCG(solution, use_constrained_guess, "forward");
   SetBoundaryValues(solution);
}

void LinearElasticitySolver::MultTranspose(const Vector &rhs,
                                           Vector &solution) const
{
   Assemble();
   MultTransposeAssembled(rhs, solution);
}

void LinearElasticitySolver::MultTransposeAssembled(
   const Vector &rhs, Vector &solution) const
{
   MFEM_VERIFY(cg_ != nullptr, "LinearElasticitySolver is not assembled.");
   MFEM_VERIFY(rhs.Size() == Height(), "Adjoint RHS has incompatible size.");
   solve_rhs_.UseDevice(true);
   solve_rhs_ = rhs;
   ZeroConstrainedDofs(solve_rhs_);
   solution.SetSize(Width());
   if (iterative_mode) { ZeroConstrainedDofs(solution); }
   RunCG(solution, iterative_mode, "adjoint");
   ZeroConstrainedDofs(solution);
}

void LinearElasticitySolver::RunCG(Vector &solution, bool use_initial_guess,
                                   const char *solve_name) const
{
   cg_->iterative_mode = use_initial_guess;
   cg_->Mult(solve_rhs_, solution);
   last_num_iterations_ = cg_->GetNumIterations();
   MFEM_VERIFY(cg_->GetConverged(),
               "Elasticity " << solve_name << " CG did not converge "
               "(iterations: " << last_num_iterations_ << ", final norm: "
               << cg_->GetFinalNorm() << ").");
}

void LinearElasticitySolver::Solve(ParGridFunction &solution) const
{
   Assemble();
   MFEM_VERIFY(solution.ParFESpace() == &fespace_,
               "Solution must use the solver finite element space.");

   const ParMesh &mesh = *fespace_.GetParMesh();
   std::map<int, Array<int>> domain_markers, boundary_markers;
   ElasticityLoadForm loads(&fespace_);
   for (const auto &[id, coefficient] : volume_loads_)
   {
      loads.AddDomainIntegrator(new VectorDomainLFIntegrator(*coefficient),
                                LoadMarker(domain_markers, mesh.attributes, id));
   }
   for (const auto &[id, coefficient] : boundary_loads_)
   {
      loads.AddBoundaryIntegrator(new VectorBoundaryLFIntegrator(*coefficient),
                                  LoadMarker(boundary_markers, mesh.bdr_attributes, id));
   }
   loads.AddPointLoads(point_loads_);
   internal::RunLocalWithCollectiveError(fespace_.GetComm(), "Elasticity assembly",
                                         [&] { loads.Assemble(); });
   Vector true_rhs(fespace_.GetTrueVSize());
   loads.ParallelAssemble(true_rhs);
   Vector candidate(previous_solution_);
   SolveForward(true_rhs, candidate, has_previous_solution_);
   solution.SetFromTrueDofs(candidate);
   previous_solution_.Swap(candidate);
   has_previous_solution_ = true;
}

void LinearElasticitySolver::SetOperator(const Operator &)
{
   MFEM_ABORT("LinearElasticitySolver always uses its internally assembled "
              "PA elasticity operator; it is not a drop-in Solver for an "
              "external operator.");
}

const Array<int> &LinearElasticitySolver::GetEssentialTrueDofs() const
{
   Assemble();
   return ess_tdofs_;
}

const Operator *LinearElasticitySolver::GetOperator() const
{
   Assemble();
   return system_operator_.Ptr();
}

const Solver *LinearElasticitySolver::GetPreconditioner() const
{
   Assemble();
   return preconditioner_.get();
}

} // namespace mfem
