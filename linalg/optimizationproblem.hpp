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

#ifndef MFEM_OPTIMIZATIONPROBLEM_HPP
#define MFEM_OPTIMIZATIONPROBLEM_HPP
#include "operator.hpp"
#include "densemat.hpp"
#include <memory>
#include <functional>

namespace mfem
{
/** @brief Scalar functional with input split into MultiVector blocks.

    Inputs must have the block sizes returned by InputSizes(). Derivative()
    supplies a gradient operator, rather than the usual Operator Jacobian.

    In parallel, the input blocks and the gradient blocks hold the true dofs
    owned by the calling rank, and Eval() must return the same globally
    reduced value on every rank. The functional does any communication this
    requires; OptimizationProblem holds no communicator. */
class Functional : public Operator
{
private:
   /// Sizes of the input blocks, in functional input order.
   Array<int> input_sizes;
public:
   /// Construct a functional with nonnegative block sizes @a input_sizes.
   Functional(Array<int> input_sizes)
      : Operator(1, input_sizes.Sum()), input_sizes(std::move(input_sizes)) {}
   /// Return the functional value at the input blocks @a x.
   virtual real_t Eval(const MultiVector &x) const = 0;

   /** @brief Return a shared handle to the gradient operator.

       Its MultMV() maps an input to its gradient, using InputSizes() for both
       input and output blocks. GetGradientMV() may supply the Hessian. The
       operator is not tied to a particular evaluation point. Ownership is
       implementation-dependent; borrowed operators and their dependencies
       must remain valid while the handle is used. The default aborts. */
   virtual std::shared_ptr<Operator> Derivative() const
   { MFEM_ABORT("Derivative not implemented for this functional."); }

   /// Evaluate at @a X, resizing @a Y to one block containing one value.
   void MultMV(const MultiVector &X, MultiVector &Y) const override final
   { Y.SetNumBlocks(1); Y[0].SetSize(1); Y[0].HostWrite()[0] = Eval(X); }

   /// Evaluate the concatenated input @a x, resizing @a y to one value.
   void Mult(const Vector &x, Vector &y) const override final
   {
      MFEM_VERIFY(x.Size() == Width(), "x must be of size " << Width());
      const MultiVector X(const_cast<Vector&>(x), input_sizes);
      y.SetSize(1); y.HostWrite()[0] = Eval(X);
   }
   /// Unsupported for any input; aborts. Use Derivative() instead.
   Operator &GetGradient(const Vector &) const override final
   {
      MFEM_ABORT("Functional does not support GetGradient. Use Derivative()");
   }
   /// Unsupported for any input; aborts. Use Derivative() instead.
   Operator &GetGradientMV(const MultiVector &) const override final
   {
      MFEM_ABORT("Functional does not support GetGradientMV. Use Derivative()");
   }
   /// Return a borrowed reference to the stored input block sizes.
   const Array<int> &InputSizes() const { return input_sizes; }

   /** @brief Replace the input block sizes with nonnegative @a new_sizes.

       Only the layout and Width() are updated. Derived classes must update
       any other size-dependent data, including derivative operators. */
   void SetSizes(Array<int> new_sizes)
   {
      input_sizes = std::move(new_sizes);
      width = input_sizes.Sum();
   }
};

/** @brief Adapt a linear Operator to single-block MultiVector inputs.

    MultMV() applies the wrapped operator to the only block; GetGradientMV()
    returns this operator, so that the result also supports MultMV(). This can represent the gradient x -> A x of
    a quadratic functional 1/2 x^T A x with symmetric A. */
class LinearMVOperator : public Operator
{
   /// Shared or non-owning handle to the wrapped linear operator.
   std::shared_ptr<Operator> op;
public:
   /// Wrap non-null @a op_ using its existing shared-pointer ownership policy.
   explicit LinearMVOperator(std::shared_ptr<Operator> op_)
      : Operator(op_ ? op_->Height() : 0, op_ ? op_->Width() : 0),
        op(std::move(op_))
   { MFEM_VERIFY(op, "Operator must not be null."); }
   /** @brief Wrap non-null @a op_, optionally taking ownership.

       If @a take_ownership is true, ownership is transferred; otherwise @a op_
       is borrowed and must outlive this wrapper and all its copies. */
   LinearMVOperator(Operator *op_, bool take_ownership = false)
      : Operator(op_ ? op_->Height() : 0, op_ ? op_->Width() : 0)
   {
      MFEM_VERIFY(op_, "Operator must not be null.");
      if (take_ownership) { op = std::shared_ptr<Operator>(op_); }
      else { op = std::shared_ptr<Operator>(op_, [](Operator*) {}); }
   }

   /// Apply the wrapped operator to @a x, writing to pre-sized @a y.
   void Mult(const Vector &x, Vector &y) const override { op->Mult(x, y); }

   /// Apply to the only block of @a X; resize @a Y to one Height()-sized block.
   void MultMV(const MultiVector &X, MultiVector &Y) const override
   {
      MFEM_VERIFY(X.NumBlocks() == 1,
                  "LinearMVOperator expects a single input block.");
      Y.SetNumBlocks(1);
      Y[0].SetSize(height);
      op->Mult(X[0], Y[0]);
   }

   /// Return a borrowed reference to the wrapped operator; ignore the input.
   Operator &GetGradient(const Vector &) const override { return *op; }
   /// Return this operator, which is its own derivative; ignore the input.
   Operator &GetGradientMV(const MultiVector &) const override
   { return const_cast<LinearMVOperator &>(*this); }
};

/** @brief Functional defined by a callable and an optional gradient operator.

    The gradient operator must be square with size Width() and implement
    MultMV() with the input block layout (see LinearMVOperator for single-block
    linear gradients). The callable is stored by value; data it captures by
    reference must remain valid for this functional and its copies. */
class FunctionalWrapper : public Functional
{
protected:
   /// Callable evaluating a scalar from the functional's input blocks.
   using EvalFunc = std::function<real_t(const MultiVector&)>;
   /// Stored value-evaluation callable.
   EvalFunc eval_func;
   /// Shared or borrowed gradient operator; null if no derivative is supplied.
   std::shared_ptr<Operator> df;
protected:
   /** @brief Initialize block sizes @a input_sizes and callable @a eval_func_.

       For derived classes installing a gradient later with SetDerivative(). */
   FunctionalWrapper(Array<int> input_sizes, EvalFunc eval_func_)
      : Functional(std::move(input_sizes)), eval_func(std::move(eval_func_))
   {
      for (auto s : InputSizes())
      { MFEM_VERIFY(s >= 0, "Input sizes must be non-negative."); }
   }

   /** @brief Set a non-null gradient operator of size Width() by Width().

       If @a own is true, ownership of @a derivative_op is transferred to this
       wrapper. Otherwise it is borrowed and must outlive this wrapper, its
       copies, and any handles returned by Derivative(). */
   void SetDerivative(Operator* derivative_op, bool own)
   {
      MFEM_VERIFY(derivative_op, "Derivative operator must not be null.");
      MFEM_VERIFY(derivative_op->Height() == derivative_op->Width(),
                  "Derivative operator must be square.");
      MFEM_VERIFY(derivative_op->Width() == Width(),
                  "Derivative operator size must match the total size of the "
                  "input fields.");
      if (own) { df = std::shared_ptr<Operator>(derivative_op); }
      else { df = std::shared_ptr<Operator>(derivative_op, [](Operator*) {}); }
   }
public:
   /** @brief Wrap @a eval_func_ with input block sizes @a input_sizes.

       @a derivative_op may be null for evaluation-only use. Otherwise it must
       satisfy SetDerivative()'s requirements. If @a take_ownership is true,
       ownership is transferred; otherwise the operator is borrowed and must
       outlive this wrapper, its copies, and returned derivative handles. */
   FunctionalWrapper(Array<int> input_sizes, EvalFunc eval_func_,
                     Operator *derivative_op, bool take_ownership = false)
      : FunctionalWrapper(std::move(input_sizes), std::move(eval_func_))
   {
      if (derivative_op) { SetDerivative(derivative_op, take_ownership); }
   }

   /// Evaluate the stored callable at @a x; abort if the callable is empty.
   real_t Eval(const MultiVector &x) const override
   {
      MFEM_VERIFY(eval_func, "Eval function must not be null.");
      return eval_func(x);
   }

   /// Return the stored gradient handle, preserving ownership; abort if null.
   std::shared_ptr<Operator> Derivative() const override
   {
      if (!df) { return Functional::Derivative(); }
      return df;
   }
};


/** @brief Role and scalar bounds of a functional in an OptimizationProblem.

    Use Objective(), Equality(), or Inequality() to construct a role. */
class FunctionalRole
{
public:
   /// Supported uses of a registered functional.
   enum Role
   {
      /// Objective to minimize.
      OBJ,
      /// Equality constraint.
      EQ,
      /// Inequality constraint.
      INEQ
   };
private:
   /// Kind of functional represented by this role.
   Role role;
   /// Lower constraint bound; equal to the target for an equality.
   real_t lower;
   /// Upper constraint bound; equal to the target for an equality.
   real_t upper;

   /// Internal constructor for @a role with bounds @a lower_ and @a upper_.
   FunctionalRole(Role role, real_t lower_, real_t upper_)
      : role(role), lower(lower_), upper(upper_) {}
public:
   /// Return an objective role, with no constraint bounds.
   static FunctionalRole Objective()
   { return FunctionalRole(Role::OBJ, -infinity(), infinity()); }

   /// Return an equality role with functional value equal to @a target.
   static FunctionalRole Equality(real_t target)
   { return FunctionalRole(Role::EQ, target, target); }

   /// Return an inequality role with inclusive bounds @a lower <= @a upper.
   static FunctionalRole Inequality(real_t lower, real_t upper)
   {
      MFEM_VERIFY(lower <= upper, "Inequality constraint lower bound "
                  << lower << " is greater than upper bound " << upper << ".");
      return FunctionalRole(Role::INEQ, lower, upper);
   }

   /// Return whether this is an objective role.
   bool IsObjective() const { return role == Role::OBJ; }

   /// Return whether this is an equality-constraint role.
   bool IsEquality() const { return role == Role::EQ; }
   /// Return the target value; requires an equality-constraint role.
   real_t GetTarget() const
   {
      MFEM_VERIFY(IsEquality(), "FunctionalRole is not an equality constraint.");
      return lower;
   }

   /// Return whether this is an inequality-constraint role.
   bool IsInequality() const { return role == Role::INEQ; }
   /// Return the lower bound (or equality target); invalid for an objective.
   real_t GetLower() const
   {
      MFEM_VERIFY(!IsObjective(), "Objective does not have lower bound.");
      return lower;
   }
   /// Return the upper bound (or equality target); invalid for an objective.
   real_t GetUpper() const
   {
      MFEM_VERIFY(!IsObjective(), "Objective does not have upper bound.");
      return upper;
   }
};


class SubOptimizationProblem;

/** @brief Optimization problem with block fields and scalar functionals.

    Register fields before their functionals, then call Finalize() before
    evaluation or objective/constraint queries. Registration, field updates,
    bound updates, and role changes require finalization again.

    Evaluation inputs have one block per field, matching GetFieldSizes().
    Essential dofs remain in these inputs; use MakeSubProblem() to remove them.
    At most one objective is allowed. Constraint indices list equalities before
    inequalities, preserving functional registration order within each group.
    Constraint evaluations return functional values, not bound residuals.

    Copies share functional and derivative handles, essential-dof arrays, and
    field bounds. Borrowed objects must outlive every problem or subproblem
    using them. References returned by accessors are borrowed.

    @see examples/hiop/ex9.cpp, examples/hiop/ex9p.cpp */
class OptimizationProblem
{
   /// Allow a subproblem to read the parent's field and functional data.
   friend class SubOptimizationProblem;
#ifdef MFEM_USE_HIOP
   /// Allow the HiOp adapter to access the problem metadata.
   friend class HiopOptimizationProblem;
#endif
protected:
   /// Version number, incremented each time Finalize() rebuilds the problem.
   int version = 0;
   /// Sizes of the registered fields, in registration order.
   Array<int> field_sizes;
   /// Shared or borrowed essential-dof arrays; non-null, empty if none.
   std::vector<std::shared_ptr<const Array<int>>> field_ess_dofs;

   /// Shared or non-owning handles to the registered functionals.
   std::vector<std::shared_ptr<Functional>> funcs;
   /// Field ids for each functional, in its input block order.
   std::vector<Array<int>> func_input_ids;
   /// Roles and constraint bounds of the registered functionals.
   std::vector<FunctionalRole> funcs_roles;

   /// Shared or borrowed dofwise lower bounds for each field; null if unset.
   std::vector<std::shared_ptr<const Vector>> field_lower_bounds;
   /// Shared or borrowed dofwise upper bounds for each field; null if unset.
   std::vector<std::shared_ptr<const Vector>> field_upper_bounds;

   /// Whether the derived objective and constraint data are up to date.
   bool finalized = false;
   /// Objective's functional id after finalization, or -1 if absent.
   int obj_id = -1;
   /// Borrowed constraint pointers in equality-first constraint order.
   Array<const Functional*> constraints;
   /// Functional ids corresponding to the entries of constraints.
   Array<int> constraint_ids;
   /// Lower and upper constraint bounds, equal to each other for equalities.
   Vector lower, upper;
   /// Number of equality constraints after finalization.
   int num_eq = 0;

   /// Cached gradient handles, obtained on first use after finalization.
   mutable std::vector<std::shared_ptr<Operator>> func_derivatives;

   /// Check functional @a func_id's field mapping against its input sizes.
   virtual void ValidateFunctionalInputs(int func_id) const;
   /// Evaluate functional @a i at the full field input @a X after Finalize().
   virtual real_t Eval(int i, const MultiVector &X) const;
   /** @brief Evaluate functional @a i's gradient at the full field input @a X.

       Internal evaluation after Finalize(). @a dfdXin must have one pre-sized,
       writable block per func_input_ids[i], in that order. */
   virtual void EvalDerivativeCompact(int i, const MultiVector &X,
                                      MultiVector &dfdXin) const;
   /** @brief Evaluate functional @a i's gradient at @a X over all fields.

       Resize @a dfdX to GetFieldSizes(), zero unused fields, and fill the other
       blocks with EvalDerivativeCompact(). Requires Finalize(). */
   void EvalDerivative(int i, const MultiVector &X, MultiVector &dfdX) const;

public:
   /// Construct an empty, unfinalized problem.
   OptimizationProblem() = default;
   /// Release shared data without deleting borrowed objects.
   virtual ~OptimizationProblem() = default;

   /// A subproblem copied into an OptimizationProblem would lose its reduction.
   OptimizationProblem(const SubOptimizationProblem &) = delete;
   /// A subproblem copied into an OptimizationProblem would lose its reduction.
   OptimizationProblem &operator=(const SubOptimizationProblem &) = delete;

   /** @brief Register a field of nonnegative @a size with no essential dofs.
       @return The new field id. */
   int RegisterField(int size);

   /** @brief Register a field of nonnegative @a size and return its field id.

       @a ess_dofs must be sorted, unique indices in [0, size). If @a copy_ess
       is true, the array is copied; otherwise it is borrowed and must outlive
       this problem and any copies or subproblems using it. */
   int RegisterField(int size, const Array<int> &ess_dofs, bool copy_ess=true);

   /// Return the stored field sizes in registration order.
   const Array<int> &GetFieldSizes() const
   {
      return field_sizes;
   }

   /** @brief Resize field @a field_id to nonnegative @a new_size.

       Essential dofs and bounds are cleared; references previously returned
       by GetEssDofs(), GetFieldLowerBounds() and GetFieldUpperBounds() for
       this field are invalidated. The caller must update any affected
       functionals separately before calling Finalize(). */
   void UpdateFieldSize(int field_id, int new_size);

   /** @brief Resize field @a field_id and replace its essential dofs.

       @a new_size must be nonnegative; @a new_ess_dofs must be sorted, unique
       indices in [0, new_size). Bounds are cleared, and references previously
       returned by GetEssDofs(), GetFieldLowerBounds() and GetFieldUpperBounds()
       for this field are invalidated, so @a new_ess_dofs must not be one of
       them. Update affected functionals separately before Finalize(). If
       @a copy_ess is true, copy the array; otherwise it must outlive this
       problem and all copies or subproblems using it. */
   void UpdateFieldSize(int field_id, int new_size,
                        const Array<int> &new_ess_dofs, bool copy_ess=true);

   /** @brief Set dofwise bounds @a lower and @a upper for field @a field_id.

       Both vectors must match the field size, with lower <= upper entrywise.
       If @a copy_bounds is true, the vectors are copied; otherwise they are
       borrowed and must outlive this problem and all copies or subproblems
       using them. */
   void SetFieldBounds(int field_id, const Vector &lower_bound,
                       const Vector &upper_bound,
                       bool copy_bounds=true);

   /// Return whether the valid field id @a field_id has dofwise bounds.
   bool HasFieldBounds(int field_id) const
   {
      return field_lower_bounds[field_id] != nullptr;
   }

   /// Return field @a field_id's lower bounds; requires HasFieldBounds().
   const Vector& GetFieldLowerBounds(int field_id) const
   {
      MFEM_VERIFY(field_id >= 0 && field_id < field_sizes.Size(),
                  "Field index out of range.");
      return *field_lower_bounds[field_id];
   }
   /// Return field @a field_id's upper bounds; requires HasFieldBounds().
   const Vector& GetFieldUpperBounds(int field_id) const
   {
      MFEM_VERIFY(field_id >= 0 && field_id < field_sizes.Size(),
                  "Field index out of range.");
      return *field_upper_bounds[field_id];
   }

   /// Return the stored essential-dof indices for @a field_id; empty if none.
   const Array<int> &GetEssDofs(int field_id) const
   {
      MFEM_VERIFY(field_id >= 0 && field_id < field_sizes.Size(),
                  "Field index out of range.");
      return *field_ess_dofs[field_id];
   }

   /** @brief Register non-null @a f with @a role and return its functional id.

       @a field_ids must be valid and unique. Their sizes must match
       f->InputSizes() in the given order. If @a take_ownership is true,
       ownership is transferred; otherwise @a f is borrowed and must outlive
       this problem and all copies or subproblems using it. */
   int RegisterFunctional(FunctionalRole role, const Array<int> &field_ids,
                          Functional *f, bool take_ownership=false);

   /// Change functional @a func_id to @a role; requires finalization again.
   void ChangeRole(int func_id, FunctionalRole role);
   /// Return handles in registration order with their existing ownership.
   std::vector<std::shared_ptr<Functional>> GetFunctionals() const { return funcs; }

   /** @brief Check registrations and prepare objective and constraint data.

       Supports at most one objective. Refreshes constraint ordering and clears
       cached derivatives after changes. No effect if already finalized. */
   virtual void Finalize();
   /// Return whether Finalize() has been called since the last setup change.
   bool IsFinalized() const { return finalized; }
   /** @brief Return the problem version, incremented each time Finalize()
       rebuilds the problem. */
   int GetVersion() const
   {
      MFEM_VERIFY(IsFinalized(),
                  "OptProblem must be finalized before checking version.");
      return version;
   }

   /// Return whether the finalized problem has an objective.
   bool HasObjective() const
   {
      MFEM_VERIFY(finalized,
                  "OptProblem must be finalized before checking for objective.");
      return obj_id >= 0;
   }

   /// Return the borrowed constraint array and pointers, equalities first.
   const Array<const Functional*> &GetConstraints() const;
   /// Return whether the finalized problem has any constraints.
   bool HasConstraints() const
   {
      MFEM_VERIFY(finalized,
                  "OptProblem must be finalized before checking for constraints.");
      return constraints.Size() > 0;
   }
   /// Return the stored lower bounds in constraint order, including equalities.
   const Vector &GetConstraintsLowerBounds() const;
   /// Return the stored upper bounds in constraint order, including equalities.
   const Vector &GetConstraintsUpperBounds() const;

   /// Return the total number of constraints after Finalize().
   int GetNumConstraints() const
   {
      MFEM_VERIFY(finalized, "OptProblem must be finalized before counting "
                  "constraints.");
      return constraints.Size();
   }
   /// Return the number of equality constraints after Finalize().
   int GetNumEqualities() const
   {
      MFEM_VERIFY(finalized, "OptProblem must be finalized before counting "
                  "constraints.");
      return num_eq;
   }

   /// Return the objective value at @a X; requires a registered objective.
   real_t EvalObjective(const MultiVector &X) const;
   /** @brief Fill @a dfdX with the objective gradient at @a X.

       Requires an objective. Resize @a dfdX to GetFieldSizes(), zeroing fields
       not used by the objective. */
   void EvalObjectiveDerivative(const MultiVector &X, MultiVector &dfdX) const;

   /** @brief Fill @a dc_dX with constraint @a i's gradient at @a X.

       Resize @a dc_dX to GetFieldSizes(), zeroing fields not used by the
       constraint. */
   void EvalConstraintDerivative(int i, const MultiVector &X,
                                 MultiVector &dc_dX) const;

   /** @brief Evaluate constraint gradients at @a X as columns of @a JT.

       Use constraint indices in [start, end); @a end = -1 selects all remaining
       constraints. Resize @a JT to GetFieldSizes().Sum() rows and end - start
       columns, with rows in concatenated field order. Requires Finalize(). */
   void EvalConstraintJacobianTranspose(const MultiVector &X,
                                        DenseMatrix &JT, int start=0, int end=-1) const;
   /// Resize @a JT and fill its columns with equality gradients at @a X.
   void EvalEqualityConstraintJacobianTranspose(const MultiVector &X,
                                                DenseMatrix &JT) const
   { EvalConstraintJacobianTranspose(X, JT, 0, num_eq); }
   /// Resize @a JT and fill its columns with inequality gradients at @a X.
   void EvalInequalityConstraintJacobianTranspose(const MultiVector &X,
                                                  DenseMatrix &JT) const
   { EvalConstraintJacobianTranspose(X, JT, num_eq, constraints.Size()); }

   /// Return constraint @a i's value at @a X; do not subtract its bounds.
   real_t EvalConstraint(int i, const MultiVector &X) const
   {
      MFEM_VERIFY(finalized,
                  "OptProblem must be finalized before evaluating constraints.");
      MFEM_VERIFY(i >= 0 && i < constraints.Size(),
                  "Constraint index out of range.");
      return Eval(constraint_ids[i], X);
   }

   /// Resize @a c and fill it with constraint values at @a X, equalities first.
   void EvalConstraints(const MultiVector &X, Vector &c) const
   {
      MFEM_VERIFY(finalized,
                  "OptProblem must be finalized before evaluating constraints.");
      c.SetSize(constraints.Size());
      real_t *c_data = c.HostWrite();
      for (int i=0; i<constraints.Size(); i++)
      { c_data[i] = EvalConstraint(i, X); }
   }

   /// Resize @a c and fill it with equality-constraint values at @a X.
   void EvalEqualityConstraints(const MultiVector &X, Vector &c) const
   {
      MFEM_VERIFY(finalized,
                  "OptProblem must be finalized before evaluating constraints.");
      c.SetSize(num_eq);
      real_t *c_data = c.HostWrite();
      for (int i=0; i<num_eq; i++)
      { c_data[i] = EvalConstraint(i, X); }
   }

   /// Resize @a c and fill it with inequality-constraint values at @a X.
   void EvalInequalityConstraints(const MultiVector &X, Vector &c) const
   {
      MFEM_VERIFY(finalized,
                  "OptProblem must be finalized before evaluating constraints.");
      c.SetSize(constraints.Size()-num_eq);
      real_t *c_data = c.HostWrite();
      for (int i=0; i<constraints.Size()-num_eq; i++)
      { c_data[i] = EvalConstraint(i+num_eq, X); }
   }

   /** @brief Return a finalized problem with selected fields and functionals.

       @a active_field_ids and @a active_func_ids list unique registration ids
       in the desired order. @a X supplies parent-field values for frozen inputs
       and, if @a remove_ess_dofs is true, removed essential dofs. Values are
       copied if @a copy_X is true; otherwise @a X and its blocks must outlive
       the returned problem and its copies. See SubOptimizationProblem for
       input requirements and current restrictions. */
   SubOptimizationProblem MakeSubProblem(
      const Array<int> &active_field_ids,
      const Array<int> &active_func_ids,
      const MultiVector *X=nullptr, bool copy_X=false,
      bool remove_ess_dofs=false) const;
};

/** @brief Reduction of an OptimizationProblem to selected fields/functionals.

    Functionals are shared; roles and field mappings are copied. The parent
    object is not referenced after construction, but any borrowed parent data
    must remain valid for the subproblem and its copies.

    Inputs contain only active fields. Inactive inputs are supplied from stored
    parent-field values, and their derivatives are discarded. When essential
    dofs are removed, their stored values are restored for evaluation; gradients
    and dofwise bounds contain only the remaining dofs.

    @note Do not add fields or functionals or resize fields after construction.
    Nested reductions with frozen fields or removed essential dofs are not
    supported. */
class SubOptimizationProblem : public OptimizationProblem
{
   /// Map each subproblem field id to its parent field id.
   Array<int> parent_field_ids;
   /// Map parent field ids to subproblem ids, or -1 for inactive fields.
   Array<int> sub_field_ids;
   /// Parent field sizes before any essential-dof removal.
   Array<int> parent_field_sizes;
   /// Shared or borrowed essential-dof arrays for the parent fields.
   std::vector<std::shared_ptr<const Array<int>>> parent_ess_dofs;
   /// Remaining dofs of each parent field with removed essential dofs.
   std::vector<Array<int>> free_dofs;
   /// Parent field ids in each selected functional's original input order.
   std::vector<Array<int>> parent_input_ids;
   /// Parent-field values, copied or borrowed; may be null if not needed.
   std::shared_ptr<const MultiVector> X0;
   /// Whether essential dofs are removed from active fields.
   bool remove_ess_dofs;

   /// Work vectors per parent field for reconstructed inputs and derivatives.
   mutable std::vector<Vector> xwork, dwork;

   /// Return whether essential dofs are removed from parent field @a p.
   bool IsEssRemoved(int p) const
   { return remove_ess_dofs && parent_ess_dofs[p]->Size() > 0; }
   /** @brief Reconstruct functional @a i's input from active fields @a X.

       Resize @a Xin to parent_input_ids[i].Size() blocks borrowing vectors from
       @a X, X0, or work storage. The source data and buffers must remain valid
       while these references are used. */
   void BuildInput(int i, const MultiVector &X, MultiVector &Xin) const;

protected:
   /// Check functional @a func_id's layout against its parent-field mapping.
   void ValidateFunctionalInputs(int func_id) const override;
   /// Evaluate functional @a i at @a X using the reconstructed parent input.
   real_t Eval(int i, const MultiVector &X) const override;
   /// Fill pre-sized @a dfdXin with functional @a i's gradient at @a X.
   void EvalDerivativeCompact(int i, const MultiVector &X,
                              MultiVector &dfdXin) const override;

public:
   /** @brief Construct a finalized reduction of @a parent.

       @a active_field_ids and @a active_func_ids contain unique parent
       registration ids, in the desired order. @a X0_ must match the parent's
       field layout; it is required if selected functionals use inactive fields
       or if @a remove_ess_dofs is true and active fields have essential dofs.
       When @a copy_X is true, the values are copied; otherwise @a X0_ and its
       blocks are borrowed and must outlive this object and its copies.
       Essential-dof removal supports either ownership mode. */
   SubOptimizationProblem(const OptimizationProblem &parent,
                          const Array<int> &active_field_ids,
                          const Array<int> &active_func_ids,
                          const MultiVector *X0_=nullptr, bool copy_X=false,
                          bool remove_ess_dofs=false);

   /// Return the parent field id of the valid subproblem field @a i.
   int ParentFieldId(int i) const { return parent_field_ids[i]; }
};
}

#endif
