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

#include "optimizationproblem.hpp"
#include "blockvector.hpp"
#include "blockmatrix.hpp"
#include "blockoperator.hpp"
#ifdef MFEM_USE_MPI
#include "../general/communication.hpp"
#endif
#include <utility>

namespace mfem
{

namespace
{
/** @brief Validate the input field mapping of @a response.

    @a field_ids must be unique, valid indices into @a field_sizes, with sizes
    matching the response's input blocks in the given order. */
void ValidateInputMapping(const ResponseFunction &response,
                          const Array<int> &field_ids,
                          const Array<int> &field_sizes)
{
   const Array<int> &input_sizes = response.InputSizes();
   MFEM_VERIFY(field_ids.Size() == input_sizes.Size(),
               "Number of input fields must match response input blocks.");

   Array<bool> used_fields(field_sizes.Size());
   used_fields = false;

   for (int block_id = 0; block_id < field_ids.Size(); block_id++)
   {
      const int field_id = field_ids[block_id];
      MFEM_VERIFY(field_id >= 0 && field_id < field_sizes.Size(),
                  "Field id " << field_id << " is out of range.");
      MFEM_VERIFY(!used_fields[field_id],
                  "Duplicate input field id " << field_id << ".");
      used_fields[field_id] = true;

      MFEM_VERIFY(input_sizes[block_id] == field_sizes[field_id],
                  "Response input block " << block_id << " expects size "
                  << input_sizes[block_id] << ", but field " << field_id
                  << " has size " << field_sizes[field_id] << ".");
   }
}

/** @brief Internal helper to share a copy of @a v or borrow @a v itself.

    @tparam T Copy-constructible type of the stored data.
    If @a copy is true, the returned pointer owns a copy; otherwise @a v must
    outlive the non-owning pointer and all its copies. */
template <typename T>
std::shared_ptr<const T> ShareOrCopy(const T &v, bool copy)
{
   if (copy) { return std::make_shared<const T>(v); }
   return std::shared_ptr<const T>(&v, [](const T *) {});
}

/** @brief Internal helper selecting blocks of @a X in the order of @a ids.

    Resize @a Xsub to ids.Size() blocks. If @a copy is true, copy the values;
    otherwise borrow read-only blocks, which must remain valid while referenced.
    All entries in @a ids must be valid block indices. */
void SubMultiVector(const MultiVector &X, const Array<int> &ids,
                    MultiVector &Xsub, bool copy)
{
   MFEM_VERIFY(ids.Size() == 0 || (ids.Min() >= 0 && ids.Max() < X.NumBlocks()),
               "Field index out of range.");
   Xsub.SetNumBlocks(ids.Size());
   for (int i=0; i<ids.Size(); i++)
   {
      int id = ids[i];
      if (copy) { Xsub[i] = X[id]; }
      else { Xsub.MakeRef(i, X[id]); }
   }
}

/** @brief Select mutable blocks of @a X in the order of valid block ids @a ids.

    Resize @a Xsub to ids.Size() blocks. If @a copy is true, copy the values;
    otherwise borrow writable blocks, which must remain valid during use. */
void SubMultiVector(MultiVector &X, const Array<int> &ids,
                    MultiVector &Xsub, bool copy)
{
   MFEM_VERIFY(ids.Size() == 0 || (ids.Min() >= 0 && ids.Max() < X.NumBlocks()),
               "Field index out of range.");
   Xsub.SetNumBlocks(ids.Size());
   for (int i=0; i<ids.Size(); i++)
   {
      int id = ids[i];
      if (copy) { Xsub[i] = X[id]; }
      else { Xsub.MakeRef(i, X[id]); }
   }
}

} // anonymous namespace

std::shared_ptr<Operator> ResponseFunction::Derivative() const
{
   MFEM_ABORT("Derivative not implemented for this response.");
}

real_t ResponseFunction::GlobalSum(real_t s) const
{
#ifdef MFEM_USE_MPI
   if (comm != MPI_COMM_NULL)
   {
      MPI_Allreduce(MPI_IN_PLACE, &s, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                    comm);
   }
#endif
   return s;
}

int OptimizationProblem::RegisterField(int size)
{
   finalized = false;
   field_sizes.Append(size);
   field_ess_dofs.push_back(std::make_shared<const Array<int>>());
   field_lower_bounds.push_back(nullptr);
   field_upper_bounds.push_back(nullptr);
   return field_sizes.Size() - 1;
}

int OptimizationProblem::RegisterField(int size, const Array<int> &ess_dofs,
                                       bool copy_ess)
{
   finalized = false;
   int id = RegisterField(0);
   UpdateFieldSize(id, size, ess_dofs, copy_ess);
   return id;
}

void OptimizationProblem::UpdateFieldSize(int field_id, int new_size)
{
   finalized = false;
   MFEM_VERIFY(field_id >= 0 && field_id < field_sizes.Size(),
               "Field index out of range.");
   MFEM_VERIFY(new_size >= 0, "Field size must be non-negative.");
   field_sizes[field_id] = new_size;
   field_ess_dofs[field_id] = std::make_shared<const Array<int>>();
   // bounds of the old size are no longer valid
   field_lower_bounds[field_id] = nullptr;
   field_upper_bounds[field_id] = nullptr;
}

void OptimizationProblem::UpdateFieldSize(int field_id, int new_size,
                                          const Array<int> &new_ess_dofs,
                                          bool copy_ess)
{
   finalized = false;
   const int n_ess = new_ess_dofs.Size();
   const int *ess = new_ess_dofs.HostRead();
#ifdef MFEM_DEBUG
   // SubOptimizationProblem relies on this to list the remaining dofs
   for (int i = 1; i < n_ess; i++)
   {
      MFEM_ASSERT(ess[i-1] < ess[i],
                  "Essential dofs must be sorted in ascending order and "
                  "unique.");
   }
#endif
   MFEM_VERIFY(n_ess == 0 || (ess[0] >= 0 && ess[n_ess-1] < new_size),
               "Essential dofs must be in the range [0, " << new_size << ").");
   UpdateFieldSize(field_id, new_size);
   field_ess_dofs[field_id] = ShareOrCopy(new_ess_dofs, copy_ess);
}

void OptimizationProblem::SetFieldBounds(int field_id,
                                         const Vector &lower_bound,
                                         const Vector &upper_bound,
                                         bool copy_bounds)
{
   finalized = false;
   MFEM_VERIFY(field_id >= 0 && field_id < field_sizes.Size(),
               "Field index out of range.");
   MFEM_VERIFY(lower_bound.Size() == field_sizes[field_id]
               && lower_bound.Size() == upper_bound.Size(),
               "Lower and upper bounds must have the same size as the field.");
   // Copy both inputs before replacing bounds that they may reference.
   auto new_lower = ShareOrCopy(lower_bound, copy_bounds);
   auto new_upper = ShareOrCopy(upper_bound, copy_bounds);
   field_lower_bounds[field_id] = std::move(new_lower);
   field_upper_bounds[field_id] = std::move(new_upper);
}

int OptimizationProblem::RegisterResponse(ResponseRole role,
                                          const Array<int> &field_ids,
                                          ResponseFunction *f,
                                          bool take_ownership)
{
   finalized = false;

   MFEM_VERIFY(f, "Response must not be null.");
   ValidateInputMapping(*f, field_ids, field_sizes);

   if (take_ownership) { funcs.emplace_back(f); }
   else { funcs.emplace_back(f, [](ResponseFunction *) {}); }
   func_input_ids.push_back(field_ids);
   funcs_roles.push_back(std::move(role));
   return (int)funcs.size() - 1;
}

void OptimizationProblem::ChangeRole(int func_id, ResponseRole role)
{
   finalized = false;
   MFEM_VERIFY(func_id >= 0 && func_id < (int)funcs_roles.size(),
               "Response index out of range.");
   funcs_roles[func_id] = std::move(role);
}

void OptimizationProblem::Finalize()
{
   if (finalized) { return; }
   const int n_funcs = static_cast<int>(funcs.size());
   obj_id = -1;
   num_eq = 0;
   int num_cons = 0;
   for (int i=0; i<n_funcs; i++)
   {
      const ResponseRole &role = funcs_roles[i];
      MFEM_VERIFY(funcs[i], "Response must not be null.");
      ValidateResponseInputs(i);
      if (role.IsObjective())
      {
         MFEM_VERIFY(obj_id == -1, "Multiple objectives are not supported.");
         obj_id = i;
      }
      if (role.IsEquality()) { num_eq++; }
      if (role.IsEquality() || role.IsInequality()) { num_cons++; }
   }

   constraints.SetSize(num_cons);
   constraint_ids.SetSize(num_cons);
   lower.SetSize(num_cons);
   upper.SetSize(num_cons);
   // filled on the host below
   real_t *lower_data = lower.HostWrite();
   real_t *upper_data = upper.HostWrite();
   // equalities first, then inequalities, each in registration order
   int id = 0;
   for (int pass=0; pass<2; pass++)
   {
      for (int i=0; i<n_funcs; i++)
      {
         const ResponseRole &role = funcs_roles[i];
         const bool use = pass == 0 ? role.IsEquality() : role.IsInequality();
         if (!use) { continue; }
         constraints[id] = funcs[i].get();
         constraint_ids[id] = i;
         lower_data[id] = role.GetLower();
         upper_data[id] = role.GetUpper();
         id++;
      }
   }

   finalized = true;
   version++;
}

const Vector &OptimizationProblem::GetConstraintsLowerBounds() const
{
   MFEM_VERIFY(finalized,
               "OptProblem must be finalized before getting lower bounds.");
   return lower;
}

const Vector &OptimizationProblem::GetConstraintsUpperBounds() const
{
   MFEM_VERIFY(finalized,
               "OptProblem must be finalized before getting upper bounds.");
   return upper;
}

void OptimizationProblem::ValidateResponseInputs(int func_id) const
{
   ValidateInputMapping(*funcs[func_id], func_input_ids[func_id],
                        field_sizes);
}

real_t OptimizationProblem::Eval(int i, const MultiVector &X) const
{
   MFEM_VERIFY(finalized,
               "OptProblem must be finalized before evaluating responses.");
   MFEM_VERIFY(i >= 0 && i < (int)funcs.size(),
               "Response index out of range.");
   MultiVector Xsub;
   SubMultiVector(X, func_input_ids[i], Xsub, false);
   return funcs[i]->Eval(Xsub);
}

void OptimizationProblem::EvalDerivative(int i, const MultiVector &X,
                                         MultiVector &dfdX) const
{
   MFEM_VERIFY(finalized,
               "OptProblem must be finalized before evaluating responses.");
   MFEM_VERIFY(i >= 0 && i < (int)funcs.size(),
               "Response index out of range.");
   const Array<int> &ids = func_input_ids[i];
   dfdX.SetNumBlocks(field_sizes.Size());
   for (int j = 0; j < field_sizes.Size(); j++)
   {
      dfdX[j].SetSize(field_sizes[j]);
      dfdX[j].UseDevice(true);
      if (ids.Find(j) == -1) { dfdX[j] = 0.0; }
   }
   MultiVector dfdXin;
   SubMultiVector(dfdX, ids, dfdXin, false);
   EvalDerivativeCompact(i, X, dfdXin);
}

void OptimizationProblem::EvalDerivativeCompact(int i, const MultiVector &X,
                                                MultiVector &dfdXin) const
{
   MultiVector Xin;
   SubMultiVector(X, func_input_ids[i], Xin, false);
   auto derivative = funcs[i]->Derivative();
   derivative->MultMV(Xin, dfdXin);
}

real_t OptimizationProblem::EvalObjective(const MultiVector &X) const
{
   MFEM_VERIFY(finalized,
               "OptProblem must be finalized before evaluating the objective.");
   MFEM_VERIFY(obj_id >= 0 && obj_id < (int)funcs.size(),
               "Objective response is not registered.");
   return Eval(obj_id, X);
}

void OptimizationProblem::EvalObjectiveDerivative(const MultiVector &X,
                                                  MultiVector &dfdX) const
{
   MFEM_VERIFY(finalized,
               "OptProblem must be finalized before evaluating the objective.");
   MFEM_VERIFY(obj_id >= 0 && obj_id < (int)funcs.size(),
               "Objective response is not registered.");
   EvalDerivative(obj_id, X, dfdX);
}

void OptimizationProblem::EvalConstraintJacobianTranspose(
   const MultiVector &X, DenseMatrix &JT, int start, int end) const
{
   if (end == -1) { end = constraints.Size(); }
   MFEM_VERIFY(finalized,
               "OptProblem must be finalized before evaluating constraints.");
   MFEM_VERIFY(start >= 0 && end <= constraints.Size() && start <= end,
               "Invalid range for constraints: [" << start << ", " << end
               << ").");
   const int total_size = field_sizes.Sum();
   const int num_constraints = end - start;
   JT.SetSize(total_size, num_constraints);
   Memory<real_t> &mem = JT.GetMemory();
   mem.UseDevice(true);
   // columns as device-safe aliases of jt's memory (GetColumnReference is
   // host only)
   Vector jt_flat, col;
   jt_flat.NewMemoryAndSize(mem, JT.TotalSize(), false);
   for (int i=start; i<end; i++)
   {
      const int cid = constraint_ids[i];
      col.MakeRef(jt_flat, (i - start)*total_size, total_size);
      MultiVector dcdX;
      dcdX.MakeRef(col, field_sizes);
      EvalDerivative(cid, X, dcdX);
      // propagate memory validity flags: blocks -> column -> JT
      for (int j = 0; j < dcdX.NumBlocks(); j++)
      { dcdX[j].SyncAliasMemory(col); }
      col.SyncAliasMemory(jt_flat);
   }
   mem.Sync(jt_flat.GetMemory());
}

const Array<const ResponseFunction*> &
OptimizationProblem::GetConstraints() const
{
   MFEM_VERIFY(finalized,
               "OptProblem must be finalized before getting constraints.");
   return constraints;
}

void OptimizationProblem::EvalConstraintDerivative(int i, const MultiVector &X,
                                                   MultiVector &dc_dX) const
{
   MFEM_VERIFY(finalized,
               "OptProblem must be finalized before evaluating constraints.");
   MFEM_VERIFY(i >= 0 && i < constraints.Size(),
               "Constraint index out of range.");
   EvalDerivative(constraint_ids[i], X, dc_dX);
}

SubOptimizationProblem OptimizationProblem::MakeSubProblem(
   const Array<int> &active_field_ids,
   const Array<int> &active_func_ids,
   const MultiVector *X, bool copy_X,
   bool remove_ess_dofs) const
{
   return SubOptimizationProblem(*this, active_field_ids, active_func_ids, X,
                                 copy_X,
                                 remove_ess_dofs);
}

SubOptimizationProblem::SubOptimizationProblem(
   const OptimizationProblem &parent, const Array<int> &active_field_ids,
   const Array<int> &active_func_ids, const MultiVector *X0_, bool copy_X,
   bool remove_ess_dofs_)
   : parent_field_ids(active_field_ids),
     parent_field_sizes(parent.field_sizes),
     parent_ess_dofs(parent.field_ess_dofs),
     remove_ess_dofs(remove_ess_dofs_)
{
   const int np = parent.field_sizes.Size();
   const int nf = static_cast<int>(parent.funcs.size());

   // X0: deep copy (MultiVector's copy would copy block pointers) or share
   if (X0_)
   {
      MFEM_VERIFY(X0_->NumBlocks() == np,
                  "X0 must have one block per parent field.");
      if (copy_X)
      {
         auto Xc = std::make_shared<MultiVector>(np);
         for (int p = 0; p < np; p++) { (*Xc)[p] = (*X0_)[p]; }
         X0 = Xc;
      }
      else { X0 = ShareOrCopy(*X0_, false); }
      for (int p = 0; p < np; p++)
      {
         MFEM_VERIFY((*X0)[p].Size() == parent_field_sizes[p],
                     "X0 block " << p << " has size " << (*X0)[p].Size()
                     << ", expected " << parent_field_sizes[p] << ".");
      }
   }

   // active fields
   sub_field_ids.SetSize(np);
   sub_field_ids = -1;
   free_dofs.resize(np);
   for (int s = 0; s < parent_field_ids.Size(); s++)
   {
      const int p = parent_field_ids[s];
      MFEM_VERIFY(p >= 0 && p < np,
                  "Active field id " << p << " out of range.");
      MFEM_VERIFY(sub_field_ids[p] == -1, "Duplicate active field id " << p);
      sub_field_ids[p] = s;

      const Array<int> &ess = *parent_ess_dofs[p];
      if (IsEssRemoved(p))
      {
         MFEM_VERIFY(X0, "X0 is required to supply values at the removed "
                     "essential dofs of field " << p << ".");
         // ess is sorted, see UpdateFieldSize()
         Array<int> &dofs = free_dofs[p];
         dofs.Reserve(parent_field_sizes[p] - ess.Size());
         const int *e = ess.HostRead();
         for (int j = 0, k = 0; j < parent_field_sizes[p]; j++)
         {
            if (k < ess.Size() && e[k] == j) { k++; }
            else { dofs.Append(j); }
         }
         dofs.UseDevice(true);
         RegisterField(dofs.Size());
         if (parent.field_lower_bounds[p])
         {
            Vector lb, ub;
            parent.field_lower_bounds[p]->GetSubVector(dofs, lb);
            parent.field_upper_bounds[p]->GetSubVector(dofs, ub);
            SetFieldBounds(s, lb, ub, true);
         }
      }
      else
      {
         RegisterField(parent_field_sizes[p]);
         field_ess_dofs[s] = parent_ess_dofs[p]; // shared
         field_lower_bounds[s] = parent.field_lower_bounds[p]; // shared
         field_upper_bounds[s] = parent.field_upper_bounds[p];
      }
   }
   xwork.resize(np);
   dwork.resize(np);

   // active responses: share responses, copy roles
   Array<bool> taken(nf);
   taken = false;
   for (int k = 0; k < active_func_ids.Size(); k++)
   {
      const int i = active_func_ids[k];
      MFEM_VERIFY(i >= 0 && i < nf, "Active response id " << i
                  << " out of range.");
      MFEM_VERIFY(!taken[i], "Duplicate active response id " << i);
      taken[i] = true;

      const Array<int> &pids = parent.func_input_ids[i];
      Array<int> sids;
      for (int p : pids)
      {
         if (sub_field_ids[p] >= 0) { sids.Append(sub_field_ids[p]); }
         else
         {
            MFEM_VERIFY(X0, "Response " << i << " depends on inactive field "
                        << p << "; X0 is required.");
         }
      }
      funcs.push_back(parent.funcs[i]);
      funcs_roles.push_back(parent.funcs_roles[i]);
      func_input_ids.push_back(sids);
      parent_input_ids.push_back(pids);
   }
   Finalize();
}

void SubOptimizationProblem::ValidateResponseInputs(int func_id) const
{
   ValidateInputMapping(*funcs[func_id], parent_input_ids[func_id],
                        parent_field_sizes);
}

void SubOptimizationProblem::BuildInput(int i, const MultiVector &X,
                                        MultiVector &Xin) const
{
   MFEM_VERIFY(X.NumBlocks() == field_sizes.Size(),
               "Input must have one block per subproblem field.");
   const Array<int> &pids = parent_input_ids[i];
   Xin.SetNumBlocks(pids.Size());
   for (int k = 0; k < pids.Size(); k++)
   {
      const int p = pids[k];
      const int s = sub_field_ids[p];
      if (s < 0) { Xin.MakeRef(k, (*X0)[p]); } // X0 checked in the constructor
      else if (IsEssRemoved(p))
      {
         xwork[p] = (*X0)[p]; // values at essential dofs
         xwork[p].SetSubVector(free_dofs[p], X[s]);
         Xin.MakeRef(k, std::as_const(xwork[p]));
      }
      else { Xin.MakeRef(k, X[s]); }
   }
}

real_t SubOptimizationProblem::Eval(int i, const MultiVector &X) const
{
   MFEM_VERIFY(finalized,
               "OptProblem must be finalized before evaluating responses.");
   MFEM_VERIFY(i >= 0 && i < (int)funcs.size(),
               "Response index out of range.");
   MultiVector Xin;
   BuildInput(i, X, Xin);
   return funcs[i]->Eval(Xin);
}

void SubOptimizationProblem::EvalDerivativeCompact(int i, const MultiVector &X,
                                                   MultiVector &dfdXin) const
{
   const Array<int> &pids = parent_input_ids[i];
   MultiVector Xin;
   BuildInput(i, X, Xin);

   // dfin points (not aliases) to the caller's block if the field is active
   // with all dofs kept, and to dwork[p] otherwise (inactive: discarded; ess
   // dofs removed: gathered below).
   const Array<int> &sids = func_input_ids[i];
   MultiVector dfin;
   dfin.SetNumBlocks(pids.Size());
   for (int k = 0; k < pids.Size(); k++)
   {
      const int p = pids[k];
      const int s = sub_field_ids[p];
      if (s >= 0 && !IsEssRemoved(p)) { dfin.MakeRef(k, dfdXin[sids.Find(s)]); }
      else
      {
         dwork[p].SetSize(parent_field_sizes[p]);
         dwork[p].UseDevice(true);
         dfin.MakeRef(k, dwork[p]);
      }
   }
   auto derivative = funcs[i]->Derivative();
   derivative->MultMV(Xin, dfin);

   for (int c = 0; c < sids.Size(); c++)
   {
      const int p = parent_field_ids[sids[c]];
      if (IsEssRemoved(p))
      { dwork[p].GetSubVector(free_dofs[p], dfdXin[c]); }
   }
}

namespace
{

/** @brief Affine map x -> A (x - y) - b on MultiVector blocks.

    A is a square block operator, with null blocks treated as zero. The linear
    term b and the shift y are optional. GetGradientMV() returns the linear
    part x -> A x. */
class AffineMVOperator : public Operator
{
   /// Block sizes of the input and the output.
   Array<int> sizes;
   /// Borrowed blocks of A; null for zero blocks.
   Array2D<const Operator*> blocks;
   /// Borrowed source of block coefficients; null means unit coefficients.
   const BlockOperator *block_operator = nullptr;
   /// Borrowed blocks of b; no blocks if there is no linear term.
   MultiVector b;
   /// Shared input shift y, or null.
   std::shared_ptr<const MultiVector> shift;
   /// Shifted input workspace.
   mutable MultiVector z;
   /// Linear part, or null if the map is linear.
   std::shared_ptr<Operator> linear;
public:
   /** @brief Construct from the blocks of A, deducing the block sizes.

       Each block row or column must have a non-null block. */
   explicit AffineMVOperator(Array2D<const Operator*> blocks_)
      : blocks(std::move(blocks_))
   {
      const int n = blocks.NumRows();
      MFEM_VERIFY(blocks.NumCols() == n, "A must be square.");
      sizes.SetSize(n);
      for (int i = 0; i < n; i++)
      {
         sizes[i] = -1;
         for (int j = 0; j < n && sizes[i] < 0; j++)
         {
            if (blocks(i, j)) { sizes[i] = blocks(i, j)->Height(); }
            else if (blocks(j, i)) { sizes[i] = blocks(j, i)->Width(); }
         }
         MFEM_VERIFY(sizes[i] >= 0, "Size of block " << i << " cannot be "
                     "deduced; give the sizes.");
      }
      height = width = sizes.Sum();
   }

   /// Construct from the block sizes and the blocks of A.
   AffineMVOperator(const Array<int> &sizes_,
                    Array2D<const Operator*> blocks_,
                    const BlockOperator *block_operator_ = nullptr)
      : Operator(sizes_.Sum()), sizes(sizes_), blocks(std::move(blocks_)),
        block_operator(block_operator_) { }

   /** @brief Set the linear term.

       @param[in] b_  Borrowed blocks with the input sizes. */
   void SetLinearTerm(const MultiVector &b_)
   {
      MFEM_VERIFY(b_.NumBlocks() == sizes.Size(),
                  "Linear term blocks must match the field sizes.");
      for (int i = 0; i < sizes.Size(); i++)
      {
         MFEM_VERIFY(b_[i].Size() == sizes[i],
                     "Linear term blocks must match the field sizes.");
      }
      b = b_;
      if (!linear)
      {
         linear = std::make_shared<AffineMVOperator>(sizes, blocks,
                                                     block_operator);
      }
   }

   /** @brief Set the input shift.

       @param[in] y  Shift with blocks of sizes InputSizes(), or null. */
   void SetShift(std::shared_ptr<const MultiVector> y)
   {
      shift = std::move(y);
      if (shift && !linear)
      {
         linear = std::make_shared<AffineMVOperator>(sizes, blocks,
                                                     block_operator);
      }
   }

   void MultMV(const MultiVector &X, MultiVector &Y) const override
   {
      const int n = sizes.Size();
      const MultiVector *in = &X;
      if (shift)
      {
         z.SetNumBlocks(n);
         for (int i = 0; i < n; i++)
         {
            z[i].SetSize(sizes[i]);
            subtract(X[i], (*shift)[i], z[i]);
         }
         in = &z;
      }
      Y.SetNumBlocks(n);
      for (int i = 0; i < n; i++)
      {
         Vector &y = Y[i];
         y.SetSize(sizes[i]);
         bool zero = true;
         for (int j = 0; j < n; j++)
         {
            const Operator *Aij = blocks(i, j);
            if (!Aij) { continue; }
            const real_t coef = block_operator ?
                                block_operator->GetBlockCoef(i, j) : 1.0;
            if (coef == 0.0) { continue; }
            if (zero)
            {
               Aij->Mult((*in)[j], y);
               if (coef != 1.0) { y *= coef; }
            }
            else { Aij->AddMult((*in)[j], y, coef); }
            zero = false;
         }
         if (zero) { y = 0.0; }
         if (b.NumBlocks() > 0) { y -= b[i]; }
      }
   }

   void Mult(const Vector &x, Vector &y) const override
   {
      y.SetSize(width);
      const MultiVector X(const_cast<Vector&>(x), sizes);
      MultiVector Y(y, sizes);
      MultMV(X, Y);
      for (int i = 0; i < Y.NumBlocks(); i++)
      {
         Y[i].SyncAliasMemory(y);
      }
   }

   Operator &GetGradientMV(const MultiVector &) const override
   {
      if (linear) { return *linear; }
      return const_cast<AffineMVOperator&>(*this);
   }

   Operator &GetGradient(const Vector &) const override
   {
      if (linear) { return *linear; }
      return const_cast<AffineMVOperator&>(*this);
   }
};

/// Return the block sizes of @a v.
Array<int> BlockSizes(const MultiVector &v)
{
   Array<int> sizes(v.NumBlocks());
   for (int i = 0; i < sizes.Size(); i++) { sizes[i] = v[i].Size(); }
   return sizes;
}

/// Zero map on MultiVector blocks.
class ZeroMVOperator : public Operator
{
   Array<int> sizes;
public:
   ZeroMVOperator(const Array<int> &sizes_) : sizes(sizes_)
   {
      MFEM_VERIFY(sizes.Size() > 0,
                  "ZeroMVOperator must have at least one block.");
      height = sizes.Sum();
      width = height;
   }
   void Mult(const Vector &, Vector &y) const override
   { y.SetSize(height); y = 0.0; }
   void MultMV(const MultiVector &, MultiVector &Y) const override
   {
      Y.SetNumBlocks(sizes.Size());
      for (int i = 0; i < sizes.Size(); i++)
      {
         Y[i].SetSize(sizes[i]);
         Y[i] = 0.0;
      }
   }
   Operator &GetGradient(const Vector &) const override
   { return const_cast<ZeroMVOperator&>(*this); }
   Operator &GetGradientMV(const MultiVector &) const override
   { return const_cast<ZeroMVOperator&>(*this); }
};

/// Constant map x -> b on MultiVector blocks; its gradient is zero.
class ConstantMVOperator : public Operator
{
   /// Borrowed blocks of b.
   MultiVector b;
   /// Zero gradient.
   std::shared_ptr<ZeroMVOperator> zero;
public:
   ConstantMVOperator(const MultiVector &b_)
   {
      height = 0;
      b.SetNumBlocks(b_.NumBlocks());
      for (int i = 0; i < b_.NumBlocks(); i++)
      {
         b.MakeRef(i, b_[i]);
         height += b_[i].Size();
      }
      width = height;
      zero = std::make_shared<ZeroMVOperator>(BlockSizes(b));
   }

   void MultMV(const MultiVector &, MultiVector &Y) const override
   {
      Y.SetNumBlocks(b.NumBlocks());
      for (int i = 0; i < b.NumBlocks(); i++)
      {
         Y[i] = b[i];
      }
   }

   void Mult(const Vector &, Vector &y) const override
   {
      y.SetSize(height);
      MultiVector Y(y, BlockSizes(b));
      MultMV(MultiVector(), Y);
      for (int i = 0; i < Y.NumBlocks(); i++)
      {
         Y[i].SyncAliasMemory(y);
      }
   }

   Operator &GetGradientMV(const MultiVector &) const override
   { return *zero; }

   Operator &GetGradient(const Vector &) const override
   { return *zero; }
};


} // anonymous namespace

LinearResponse::LinearResponse(const MultiVector &c_)
   : ResponseFunction(Array<int>())
{
   const int n = c_.NumBlocks();
   Array<int> sizes(n);
   c.SetNumBlocks(n);
   for (int i = 0; i < n; i++)
   {
      c.MakeRef(i, c_[i]);
      sizes[i] = c_[i].Size();
   }
   SetSizes(sizes);
   d = std::make_shared<ConstantMVOperator>(c);
}

LinearResponse::LinearResponse(const Vector &c_)
   : ResponseFunction(Array<int>({c_.Size()}))
{
   c.MakeRef(c_);
   d = std::make_shared<ConstantMVOperator>(c);
}

LinearResponse::LinearResponse(const BlockVector &c_)
   : ResponseFunction(Array<int>())
{
   const int n = c_.NumBlocks();
   Array<int> sizes(n);
   c.SetNumBlocks(n);
   for (int i = 0; i < n; i++)
   {
      c.MakeRef(i, c_.GetBlock(i));
      sizes[i] = c_.GetBlock(i).Size();
   }
   SetSizes(sizes);
   d = std::make_shared<ConstantMVOperator>(c);
}

#ifdef MFEM_USE_MPI
LinearResponse::LinearResponse(MPI_Comm comm_, const Vector &c_)
   : LinearResponse(c_) { SetComm(comm_); }

LinearResponse::LinearResponse(MPI_Comm comm_, const BlockVector &c_)
   : LinearResponse(c_) { SetComm(comm_); }

LinearResponse::LinearResponse(MPI_Comm comm_, const MultiVector &c_)
   : LinearResponse(c_) { SetComm(comm_); }
#endif

real_t LinearResponse::Eval(const MultiVector &x) const
{
   real_t s = 0.0;
   for (int i = 0; i < c.NumBlocks(); i++) { s += c[i]*x[i]; }
   return GlobalSum(s);
}

QuadraticResponse::QuadraticResponse(const Operator &A)
   : ResponseFunction(Array<int>({A.Height()}))
{
   Array2D<const Operator*> blocks(1, 1);
   blocks(0, 0) = &A;
   der = std::make_shared<AffineMVOperator>(blocks);
}

QuadraticResponse::QuadraticResponse(const Operator &A, const Vector &b_)
   : QuadraticResponse(A)
{
   b.MakeRef(b_);
   static_cast<AffineMVOperator&>(*der).SetLinearTerm(b);
}

QuadraticResponse::QuadraticResponse(const BlockMatrix &A)
   : ResponseFunction(Array<int>())
{
   const int n = A.NumRowBlocks();
   const Array<int> &offsets = A.RowOffsets();
   Array<int> sizes(n);
   Array2D<const Operator*> blocks(n, n);
   blocks = nullptr;
   for (int i = 0; i < n; i++)
   {
      sizes[i] = offsets[i+1] - offsets[i];
      for (int j = 0; j < n; j++)
      {
         if (!A.IsZeroBlock(i, j)) { blocks(i, j) = &A.GetBlock(i, j); }
      }
   }
   SetSizes(sizes);
   der = std::make_shared<AffineMVOperator>(sizes, blocks);
}

QuadraticResponse::QuadraticResponse(const BlockMatrix &A,
                                     const BlockVector &b_)
   : QuadraticResponse(A)
{
   b.SetNumBlocks(b_.NumBlocks());
   for (int i = 0; i < b.NumBlocks(); i++) { b.MakeRef(i, b_.GetBlock(i)); }
   static_cast<AffineMVOperator&>(*der).SetLinearTerm(b);
}

QuadraticResponse::QuadraticResponse(const BlockMatrix &A,
                                     const MultiVector &b_)
   : QuadraticResponse(A)
{
   b.SetNumBlocks(b_.NumBlocks());
   for (int i = 0; i < b.NumBlocks(); i++) { b.MakeRef(i, b_[i]); }
   static_cast<AffineMVOperator&>(*der).SetLinearTerm(b);
}

QuadraticResponse::QuadraticResponse(const BlockOperator &A)
   : ResponseFunction(Array<int>())
{
   const int n = A.NumRowBlocks();
   const Array<int> &offsets = A.RowOffsets();
   Array<int> sizes(n);
   Array2D<const Operator*> blocks(n, n);
   blocks = nullptr;
   for (int i = 0; i < n; i++)
   {
      sizes[i] = offsets[i+1] - offsets[i];
      for (int j = 0; j < n; j++)
      {
         if (!A.IsZeroBlock(i, j)) { blocks(i, j) = &A.GetBlock(i, j); }
      }
   }
   SetSizes(sizes);
   der = std::make_shared<AffineMVOperator>(sizes, std::move(blocks), &A);
}

QuadraticResponse::QuadraticResponse(const BlockOperator &A,
                                     const BlockVector &b_)
   : QuadraticResponse(A)
{
   b.SetNumBlocks(b_.NumBlocks());
   for (int i = 0; i < b.NumBlocks(); i++) { b.MakeRef(i, b_.GetBlock(i)); }
   static_cast<AffineMVOperator&>(*der).SetLinearTerm(b);
}

QuadraticResponse::QuadraticResponse(const BlockOperator &A,
                                     const MultiVector &b_)
   : QuadraticResponse(A)
{
   b.SetNumBlocks(b_.NumBlocks());
   for (int i = 0; i < b.NumBlocks(); i++) { b.MakeRef(i, b_[i]); }
   static_cast<AffineMVOperator&>(*der).SetLinearTerm(b);
}

#ifdef MFEM_USE_MPI
QuadraticResponse::QuadraticResponse(MPI_Comm comm_, const Operator &A)
   : QuadraticResponse(A) { SetComm(comm_); }

QuadraticResponse::QuadraticResponse(MPI_Comm comm_, const Operator &A,
                                     const Vector &b_)
   : QuadraticResponse(A, b_) { SetComm(comm_); }

QuadraticResponse::QuadraticResponse(MPI_Comm comm_, const BlockOperator &A)
   : QuadraticResponse(A) { SetComm(comm_); }

QuadraticResponse::QuadraticResponse(MPI_Comm comm_, const BlockOperator &A,
                                     const BlockVector &b_)
   : QuadraticResponse(A, b_) { SetComm(comm_); }

QuadraticResponse::QuadraticResponse(MPI_Comm comm_, const BlockOperator &A,
                                     const MultiVector &b_)
   : QuadraticResponse(A, b_) { SetComm(comm_); }
#endif

void QuadraticResponse::SetShift(std::shared_ptr<const MultiVector> y)
{
   if (y)
   {
      MFEM_VERIFY(BlockSizes(*y) == InputSizes(),
                  "Shift blocks must match the field sizes.");
   }
   auto shifted = std::make_shared<AffineMVOperator>(
                     static_cast<const AffineMVOperator&>(*der));
   shifted->SetShift(y);
   der = std::move(shifted);
   shift = std::move(y);
}

void QuadraticResponse::SetShift(const Vector &y)
{ SetShift(MultiVector(y)); }

void QuadraticResponse::SetShift(const BlockVector &y)
{
   MFEM_VERIFY(y.NumBlocks() == InputSizes().Size(),
               "Shift blocks must match the field sizes.");
   auto copy = std::make_shared<MultiVector>(InputSizes());
   for (int i = 0; i < y.NumBlocks(); i++) { (*copy)[i] = y.GetBlock(i); }
   SetShift(std::shared_ptr<const MultiVector>(std::move(copy)));
}

void QuadraticResponse::SetShift(const MultiVector &y)
{
   MFEM_VERIFY(BlockSizes(y) == InputSizes(),
               "Shift blocks must match the field sizes.");
   auto copy = std::make_shared<MultiVector>(InputSizes());
   for (int i = 0; i < y.NumBlocks(); i++) { (*copy)[i] = y[i]; }
   SetShift(std::shared_ptr<const MultiVector>(std::move(copy)));
}

real_t QuadraticResponse::Eval(const MultiVector &x) const
{
   const MultiVector *in = &x;
   if (shift)
   {
      z.SetNumBlocks(x.NumBlocks());
      for (int i = 0; i < x.NumBlocks(); i++)
      {
         z[i].SetSize(x[i].Size());
         z[i].UseDevice(true);
         subtract(x[i], (*shift)[i], z[i]);
      }
      in = &z;
   }
   der->GetGradientMV(*in).MultMV(*in, g);
   real_t s = 0.0;
   for (int i = 0; i < g.NumBlocks(); i++) { s += (*in)[i]*g[i]; }
   for (int i = 0; i < b.NumBlocks(); i++) { s -= 2.0*(b[i]*(*in)[i]); }
   return 0.5*GlobalSum(s);
}

} // namespace mfem
