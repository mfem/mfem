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
#ifdef MFEM_USE_MPI
#include <mpi.h>
#endif

namespace mfem
{

class BlockVector;
class BlockMatrix;
class BlockOperator;

/** @brief Scalar response function with input split into MultiVector blocks.

    Inputs must have the block sizes returned by InputSizes(). Derivative()
    supplies a gradient operator, rather than the usual Operator Jacobian.

    In parallel, the input blocks and the gradient blocks hold the true dofs
    owned by the calling rank, and Eval() must return the same globally
    reduced value on every rank. A response with a communicator (SetComm())
    sums its rank-local contributions with GlobalSum(); OptimizationProblem
    holds no communicator. */
class ResponseFunction
{
private:
   /// Sizes of the input blocks, in response input order.
   Array<int> input_sizes;
#ifdef MFEM_USE_MPI
   /// Communicator of GlobalSum(); MPI_COMM_NULL for a serial response.
   MPI_Comm comm = MPI_COMM_NULL;
#endif
protected:
   /** @brief Return the sum of the rank-local value @a s over the
       communicator, or @a s itself without one.

       Collective over the communicator. */
   real_t GlobalSum(real_t s) const;
public:
   /** @brief Construct a response function.

       @param[in] input_sizes  Nonnegative sizes of the input blocks. */
   ResponseFunction(Array<int> input_sizes)
      : input_sizes(std::move(input_sizes)) {}

#ifdef MFEM_USE_MPI
   /** @brief Construct a response summed over @a comm_.

       @param[in] comm_        Communicator of GlobalSum().
       @param[in] input_sizes  Nonnegative sizes of the input blocks. */
   ResponseFunction(MPI_Comm comm_, Array<int> input_sizes)
      : input_sizes(std::move(input_sizes)), comm(comm_) {}
#endif

   virtual ~ResponseFunction() = default;

   /** @brief Evaluate the response.

       @param[in] x  Input blocks with sizes InputSizes().
       @return The response value. */
   virtual real_t Eval(const MultiVector &x) const = 0;

   /** @brief Return a shared handle to the gradient operator.

       Its MultMV() maps an input to its gradient, using InputSizes() for both
       input and output blocks. GetGradientMV() may supply the Hessian. The
       operator is not tied to a particular evaluation point. Ownership is
       implementation-dependent; borrowed operators and their dependencies
       must remain valid while the handle is used. The default aborts.

       @return Shared handle to the gradient operator. */
   virtual std::shared_ptr<Operator> Derivative() const;

   /// Return a borrowed reference to the stored input block sizes.
   const Array<int> &InputSizes() const { return input_sizes; }

   /** @brief Replace the input block sizes.

       Only the layout is updated. Derived classes must update
       any other size-dependent data, including derivative operators.

       @param[in] new_sizes  Nonnegative sizes of the input blocks. */
   void SetSizes(Array<int> new_sizes) { input_sizes = std::move(new_sizes); }

#ifdef MFEM_USE_MPI
   /// Set the communicator of GlobalSum(); MPI_COMM_NULL for serial.
   void SetComm(MPI_Comm comm_) { comm = comm_; }
   /// Return the communicator of GlobalSum(), MPI_COMM_NULL if serial.
   MPI_Comm GetComm() const { return comm; }
#endif
};

/** @brief Adapt a linear Operator to single-block MultiVector inputs.

    MultMV() applies the wrapped operator to the only block; GetGradientMV()
    returns this operator, so that the result also supports MultMV(). This can
    represent the gradient x -> A x of a quadratic functional 1/2 x^T A x with
    symmetric A. */
class LinearMVOperator : public Operator
{
   /// Shared or non-owning handle to the wrapped linear operator.
   std::shared_ptr<Operator> op;
public:
   /** @brief Wrap an operator held by a shared pointer.

       @param[in] op_  Non-null operator; its ownership policy is kept. */
   explicit LinearMVOperator(std::shared_ptr<Operator> op_)
      : Operator(op_ ? op_->Height() : 0, op_ ? op_->Width() : 0),
        op(std::move(op_))
   { MFEM_VERIFY(op, "Operator must not be null."); }
   /** @brief Wrap an operator, optionally taking ownership.

       @param[in] op_             Non-null operator.
       @param[in] take_ownership  If true, ownership is transferred; otherwise
                                  @a op_ is borrowed and must outlive this
                                  wrapper and all its copies. */
   LinearMVOperator(Operator *op_, bool take_ownership = false)
      : Operator(op_ ? op_->Height() : 0, op_ ? op_->Width() : 0)
   {
      MFEM_VERIFY(op_, "Operator must not be null.");
      if (take_ownership) { op = std::shared_ptr<Operator>(op_); }
      else { op = std::shared_ptr<Operator>(op_, [](Operator*) {}); }
   }

   /** @brief Apply the wrapped operator.

       @param[in]  x  Input vector.
       @param[out] y  Pre-sized output vector. */
   void Mult(const Vector &x, Vector &y) const override { op->Mult(x, y); }

   /** @brief Apply the wrapped operator to a single-block input.

       @param[in]  X  Input with one block.
       @param[out] Y  Resized to one block of size Height(). */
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

/** @brief ResponseFunction defined by a callable and an optional gradient
    operator.

    The gradient operator must be square with the total input size and
    implement MultMV() with the input block layout (see LinearMVOperator for
    single-block linear gradients). The callable is stored by value; data it
    captures by reference must remain valid for this response and its
    copies. */
class ResponseFunctionWrapper : public ResponseFunction
{
protected:
   /// Callable evaluating a scalar from the response's input blocks.
   using EvalFunc = std::function<real_t(const MultiVector&)>;
   /// Stored value-evaluation callable.
   EvalFunc eval_func;
   /// Shared or borrowed gradient operator; null if no derivative is supplied.
   std::shared_ptr<Operator> df;
protected:
   /** @brief Construct a wrapper without a gradient operator.

       For derived classes installing a gradient later with SetDerivative().

       @param[in] input_sizes  Nonnegative sizes of the input blocks.
       @param[in] eval_func_   Callable evaluating the response. */
   ResponseFunctionWrapper(Array<int> input_sizes, EvalFunc eval_func_)
      : ResponseFunction(std::move(input_sizes)),
        eval_func(std::move(eval_func_))
   {
      for (auto s : InputSizes())
      { MFEM_VERIFY(s >= 0, "Input sizes must be non-negative."); }
   }

   /** @brief Set the gradient operator.

       @param[in] derivative_op  Non-null square operator whose size is the
                                 total input size.
       @param[in] own            If true, ownership of @a derivative_op is
                                 transferred to this wrapper. Otherwise it is
                                 borrowed and must outlive this wrapper, its
                                 copies, and any handles returned by
                                 Derivative(). */
   void SetDerivative(Operator* derivative_op, bool own)
   {
      MFEM_VERIFY(derivative_op, "Derivative operator must not be null.");
      MFEM_VERIFY(derivative_op->Height() == derivative_op->Width(),
                  "Derivative operator must be square.");
      MFEM_VERIFY(derivative_op->Width() == InputSizes().Sum(),
                  "Derivative operator size must match the total size of the "
                  "input fields.");
      if (own) { df = std::shared_ptr<Operator>(derivative_op); }
      else { df = std::shared_ptr<Operator>(derivative_op, [](Operator*) {}); }
   }
public:
   /** @brief Construct a wrapper from a callable and a gradient operator.

       @param[in] input_sizes     Nonnegative sizes of the input blocks.
       @param[in] eval_func_      Callable evaluating the response.
       @param[in] derivative_op   Gradient operator satisfying
                                  SetDerivative()'s requirements, or null for
                                  evaluation-only use.
       @param[in] take_ownership  If true, ownership of @a derivative_op is
                                  transferred; otherwise it is borrowed and
                                  must outlive this wrapper, its copies, and
                                  returned derivative handles. */
   ResponseFunctionWrapper(Array<int> input_sizes, EvalFunc eval_func_,
                           Operator *derivative_op, bool take_ownership = false)
      : ResponseFunctionWrapper(std::move(input_sizes), std::move(eval_func_))
   {
      if (derivative_op) { SetDerivative(derivative_op, take_ownership); }
   }

   /** @brief Evaluate the stored callable; abort if the callable is empty.

       @param[in] x  Input blocks with sizes InputSizes().
       @return The response value. */
   real_t Eval(const MultiVector &x) const override
   {
      MFEM_VERIFY(eval_func, "Eval function must not be null.");
      return eval_func(x);
   }

   /// Return the stored gradient handle, preserving ownership; abort if null.
   std::shared_ptr<Operator> Derivative() const override
   {
      if (!df) { return ResponseFunction::Derivative(); }
      return df;
   }
};


/** @brief Linear response c^T x.

    A Vector gives a single-field response; a BlockVector or MultiVector gives
    one field per block. The blocks of @a c are borrowed and must outlive this
    response, its copies, and its derivative handles.

    With a communicator, the blocks hold rank-local true dofs and Eval() sums
    over all ranks. */
class LinearResponse : public ResponseFunction
{
private:
   /// Borrowed blocks of the coefficient vector.
   MultiVector c;
   /// Gradient operator x -> c.
   std::shared_ptr<Operator> d;
public:
   /** @name Linear response c^T x.

       @a c is borrowed; a BlockVector or MultiVector gives one field per
       block. @a comm, if given, is used to reduce sums over the ranks. */
   ///@{
   explicit LinearResponse(const Vector &c)
      : LinearResponse(MultiVector(c)) { }
   explicit LinearResponse(const BlockVector &c);
   explicit LinearResponse(const MultiVector &c);
#ifdef MFEM_USE_MPI
   LinearResponse(MPI_Comm comm, const Vector &c)
      : LinearResponse(c) { SetComm(comm); }
   LinearResponse(MPI_Comm comm, const BlockVector &c)
      : LinearResponse(c) { SetComm(comm); }
   LinearResponse(MPI_Comm comm, const MultiVector &c)
      : LinearResponse(c) { SetComm(comm); }
#endif
   ///@}

   /** @brief Evaluate c^T x.

       @param[in] x  Input blocks with sizes InputSizes().
       @return The response value. */
   real_t Eval(const MultiVector &x) const override;

   /// Return the constant gradient operator; its GetGradientMV() is zero.
   std::shared_ptr<Operator> Derivative() const override { return d; }
};

/** @brief Quadratic response 1/2 z^T A z - b^T z, z = x - y, with symmetric A.

    A single operator gives a single-field response; a BlockMatrix or
    BlockOperator gives one field per block row, with square diagonal blocks.
    Any Operator may serve as A or as a block of A; only its Mult() is used.
    We do not check whether A is a matrix or whether it is symmetric.
    Without @a b, the linear term is zero. The shift y is zero unless set with
    SetShift(). @a A and the blocks of @a b are borrowed and must outlive this
    response, its copies, and its derivative handles.

    With a communicator, the blocks hold rank-local true dofs and Eval() sums
    over all ranks. */
class QuadraticResponse : public ResponseFunction
{
private:
   /// Borrowed blocks of the linear term; no blocks if it is zero.
   MultiVector b;
   /// Shared input shift y, or null for no shift.
   std::shared_ptr<const MultiVector> shift;
   /// Gradient operator x -> A (x - y) - b; its GetGradientMV() is A.
   std::shared_ptr<Operator> der;
   /// Shifted input and gradient workspaces for Eval().
   mutable MultiVector z, g;

   /** @brief Construct from row-major blocks of A, null for zero blocks.

       @param[in] sizes   Field sizes.
       @param[in] blocks  Borrowed blocks of A.
       @param[in] b       Blocks of the linear term, or no blocks. */
   QuadraticResponse(const Array<int> &sizes,
                     std::vector<const Operator*> blocks,
                     const MultiVector &b);
public:
   /** @name Quadratic response x^T A x / 2 - b^T x.

       @a A is borrowed; a BlockOperator or BlockMatrix gives one field per
       block row. @a b, if given, is the linear term, borrowed. @a comm, if
       given, is used to reduce sums over the ranks. */
   ///@{
   explicit QuadraticResponse(const Operator &A)
      : QuadraticResponse(Array<int>({A.Height()}), {&A}, MultiVector()) { }
   QuadraticResponse(const Operator &A, const Vector &b)
      : QuadraticResponse(Array<int>({A.Height()}), {&A}, MultiVector(b)) { }
   explicit QuadraticResponse(const BlockMatrix &A);
   QuadraticResponse(const BlockMatrix &A, const BlockVector &b);
   QuadraticResponse(const BlockMatrix &A, const MultiVector &b);
   explicit QuadraticResponse(const BlockOperator &A);
   QuadraticResponse(const BlockOperator &A, const BlockVector &b);
   QuadraticResponse(const BlockOperator &A, const MultiVector &b);
#ifdef MFEM_USE_MPI
   QuadraticResponse(MPI_Comm comm, const Operator &A)
      : QuadraticResponse(A) { SetComm(comm); }
   QuadraticResponse(MPI_Comm comm, const Operator &A, const Vector &b)
      : QuadraticResponse(A, b) { SetComm(comm); }
   QuadraticResponse(MPI_Comm comm, const BlockOperator &A)
      : QuadraticResponse(A) { SetComm(comm); }
   QuadraticResponse(MPI_Comm comm, const BlockOperator &A,
                     const BlockVector &b)
      : QuadraticResponse(A, b) { SetComm(comm); }
   QuadraticResponse(MPI_Comm comm, const BlockOperator &A,
                     const MultiVector &b)
      : QuadraticResponse(A, b) { SetComm(comm); }
#endif
   ///@}

   /** @brief Share the shift y, or remove it with null.

       The owner may update the values of @a y in place. Derivative handles
       obtained before this call keep the previous shift.

       @param[in] y  Shift with blocks of sizes InputSizes(), or null. */
   void SetShift(std::shared_ptr<const MultiVector> y);
   /// Copy the single-field shift @a y.
   void SetShift(const Vector &y);
   /// Copy the shift @a y, one field per block.
   void SetShift(const BlockVector &y);
   /// Copy the shift @a y, one field per block.
   void SetShift(const MultiVector &y);

   /** @brief Evaluate 1/2 z^T A z - b^T z with z = x - y.

       @param[in] x  Input blocks with sizes InputSizes().
       @return The response value. */
   real_t Eval(const MultiVector &x) const override;

   /// Return the gradient operator x -> A (x - y) - b.
   std::shared_ptr<Operator> Derivative() const override { return der; }
};


/** @brief Role and scalar bounds of a response in an OptimizationProblem.

    Use Objective(), Equality(), Inequality(), or Disabled() to construct a
    role. A disabled response stays registered but takes no part in the
    problem. */
class ResponseRole
{
public:
   /// Supported uses of a registered response.
   enum Role
   {
      OBJ,  ///< Objective to minimize.
      EQ,   ///< Equality constraint.
      INEQ, ///< Inequality constraint.
      NONE  ///< Registered but unused.
   };
private:
   /// Kind of response represented by this role.
   Role role;
   /// Lower constraint bound; equal to the target for an equality.
   real_t lower;
   /// Upper constraint bound; equal to the target for an equality.
   real_t upper;

   /** @brief Internal constructor.

       @param[in] role    Kind of response.
       @param[in] lower_  Lower bound.
       @param[in] upper_  Upper bound. */
   ResponseRole(Role role, real_t lower_, real_t upper_)
      : role(role), lower(lower_), upper(upper_) {}
public:
   /// Return an objective role, with no constraint bounds.
   static ResponseRole Objective()
   { return ResponseRole(Role::OBJ, -infinity(), infinity()); }

   /** @brief Return an equality role.

       @param[in] target  Required response value. */
   static ResponseRole Equality(real_t target)
   { return ResponseRole(Role::EQ, target, target); }

   /** @brief Return an inequality role.

       @param[in] lower  Inclusive lower bound.
       @param[in] upper  Inclusive upper bound, not smaller than @a lower. */
   static ResponseRole Inequality(real_t lower, real_t upper)
   {
      MFEM_VERIFY(lower <= upper, "Inequality constraint lower bound "
                  << lower << " is greater than upper bound " << upper << ".");
      return ResponseRole(Role::INEQ, lower, upper);
   }

   /// Return a role that excludes the response from the problem.
   static ResponseRole Disabled()
   { return ResponseRole(Role::NONE, -infinity(), infinity()); }

   /// Return whether this is an objective role.
   bool IsObjective() const { return role == Role::OBJ; }

   /// Return whether this is an equality-constraint role.
   bool IsEquality() const { return role == Role::EQ; }
   /// Return the target value; requires an equality-constraint role.
   real_t GetTarget() const
   {
      MFEM_VERIFY(IsEquality(), "ResponseRole is not an equality constraint.");
      return lower;
   }

   /// Return whether this is an inequality-constraint role.
   bool IsInequality() const { return role == Role::INEQ; }

   /// Return whether this is a disabled role.
   bool IsDisabled() const { return role == Role::NONE; }

   /// Return the lower bound (or equality target); requires a constraint role.
   real_t GetLower() const
   {
      MFEM_VERIFY(IsEquality() || IsInequality(),
                  "ResponseRole is not a constraint.");
      return lower;
   }
   /// Return the upper bound (or equality target); requires a constraint role.
   real_t GetUpper() const
   {
      MFEM_VERIFY(IsEquality() || IsInequality(),
                  "ResponseRole is not a constraint.");
      return upper;
   }
};


class SubOptimizationProblem;

/** @brief Optimization problem with block fields and scalar responses.

    Register fields before their responses, then call Finalize() before
    evaluation or objective/constraint queries. Registration, field updates,
    bound updates, and role changes require finalization again.

    Evaluation inputs have one block per field, matching GetFieldSizes().
    Essential dofs remain in these inputs; use MakeSubProblem() to remove them.
    At most one objective is allowed. Constraint indices list equalities before
    inequalities, preserving response registration order within each group.
    Disabled responses are neither objective nor constraints.
    Constraint evaluations return response values, not bound residuals.

    Copies share response and derivative handles, essential-dof arrays, and
    field bounds. Borrowed objects must outlive every problem or subproblem
    using them. References returned by accessors are borrowed.

    @see examples/hiop/ex9.cpp, examples/hiop/ex9p.cpp */
class OptimizationProblem
{
   /// Allow a subproblem to read the parent's field and response data.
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

   /// Shared or non-owning handles to the registered responses.
   std::vector<std::shared_ptr<ResponseFunction>> funcs;
   /// Field ids for each response, in its input block order.
   std::vector<Array<int>> func_input_ids;
   /// Roles and constraint bounds of the registered responses.
   std::vector<ResponseRole> funcs_roles;

   /// Shared or borrowed dofwise lower bounds for each field; null if unset.
   std::vector<std::shared_ptr<const Vector>> field_lower_bounds;
   /// Shared or borrowed dofwise upper bounds for each field; null if unset.
   std::vector<std::shared_ptr<const Vector>> field_upper_bounds;

   /// Whether the derived objective and constraint data are up to date.
   bool finalized = false;
   /// Objective's response id after finalization, or -1 if absent.
   int obj_id = -1;
   /// Borrowed constraint pointers in equality-first constraint order.
   Array<const ResponseFunction*> constraints;
   /// Response ids corresponding to the entries of constraints.
   Array<int> constraint_ids;
   /// Lower and upper constraint bounds, equal to each other for equalities.
   Vector lower, upper;
   /// Number of equality constraints after finalization.
   int num_eq = 0;

   /// Cached gradient handles, obtained on first use after finalization.
   mutable std::vector<std::shared_ptr<Operator>> func_derivatives;

   /** @brief Check a response's field mapping against its input sizes.

       @param[in] func_id  Response id. */
   virtual void ValidateResponseInputs(int func_id) const;
   /** @brief Evaluate a response after Finalize().

       @param[in] i  Response id.
       @param[in] X  Input with one block per field.
       @return The response value. */
   virtual real_t Eval(int i, const MultiVector &X) const;
   /** @brief Evaluate a response's gradient on the fields it uses.

       Internal evaluation after Finalize().

       @param[in]  i       Response id.
       @param[in]  X       Input with one block per field.
       @param[out] dfdXin  One pre-sized, writable block per
                           func_input_ids[i], in that order. */
   virtual void EvalDerivativeCompact(int i, const MultiVector &X,
                                      MultiVector &dfdXin) const;
   /** @brief Evaluate a response's gradient over all fields.

       Requires Finalize().

       @param[in]  i     Response id.
       @param[in]  X     Input with one block per field.
       @param[out] dfdX  Resized to GetFieldSizes(); unused fields are zero,
                         the other blocks are filled with
                         EvalDerivativeCompact(). */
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

   /** @brief Register a field with no essential dofs.

       @param[in] size  Nonnegative field size.
       @return The new field id. */
   int RegisterField(int size);

   /** @brief Register a field with essential dofs.

       @param[in] size      Nonnegative field size.
       @param[in] ess_dofs  Sorted, unique indices in [0, size).
       @param[in] copy_ess  If true, @a ess_dofs is copied; otherwise it is
                            borrowed and must outlive this problem and any
                            copies or subproblems using it.
       @return The new field id. */
   int RegisterField(int size, const Array<int> &ess_dofs, bool copy_ess=true);

   /// Return the stored field sizes in registration order.
   const Array<int> &GetFieldSizes() const
   {
      return field_sizes;
   }

   /** @brief Resize a field.

       Essential dofs and bounds are cleared; references previously returned
       by GetEssDofs(), GetFieldLowerBounds() and GetFieldUpperBounds() for
       this field are invalidated. The caller must update any affected
       responses separately before calling Finalize().

       @param[in] field_id  Field id.
       @param[in] new_size  Nonnegative field size. */
   void UpdateFieldSize(int field_id, int new_size);

   /** @brief Resize a field and replace its essential dofs.

       Bounds are cleared, and references previously returned by GetEssDofs(),
       GetFieldLowerBounds() and GetFieldUpperBounds() for this field are
       invalidated. Update affected responses separately before Finalize().

       @param[in] field_id      Field id.
       @param[in] new_size      Nonnegative field size.
       @param[in] new_ess_dofs  Sorted, unique indices in [0, new_size); it
                                must not be a reference returned by
                                GetEssDofs() for this field.
       @param[in] copy_ess      If true, @a new_ess_dofs is copied; otherwise
                                it must outlive this problem and all copies or
                                subproblems using it. */
   void UpdateFieldSize(int field_id, int new_size,
                        const Array<int> &new_ess_dofs, bool copy_ess=true);

   /** @brief Set dofwise bounds for a field.

       @param[in] field_id     Field id.
       @param[in] lower_bound  Lower bounds, of the field size.
       @param[in] upper_bound  Upper bounds, of the field size, with
                               lower_bound <= upper_bound entrywise.
       @param[in] copy_bounds  If true, the vectors are copied; otherwise they
                               are borrowed and must outlive this problem and
                               all copies or subproblems using them. */
   void SetFieldBounds(int field_id, const Vector &lower_bound,
                       const Vector &upper_bound,
                       bool copy_bounds=true);

   /** @brief Return whether a field has dofwise bounds.

       @param[in] field_id  Valid field id. */
   bool HasFieldBounds(int field_id) const
   {
      return field_lower_bounds[field_id] != nullptr;
   }

   /** @brief Return a field's lower bounds; requires HasFieldBounds().

       @param[in] field_id  Field id. */
   const Vector& GetFieldLowerBounds(int field_id) const
   {
      MFEM_VERIFY(field_id >= 0 && field_id < field_sizes.Size(),
                  "Field index out of range.");
      return *field_lower_bounds[field_id];
   }
   /** @brief Return a field's upper bounds; requires HasFieldBounds().

       @param[in] field_id  Field id. */
   const Vector& GetFieldUpperBounds(int field_id) const
   {
      MFEM_VERIFY(field_id >= 0 && field_id < field_sizes.Size(),
                  "Field index out of range.");
      return *field_upper_bounds[field_id];
   }

   /** @brief Return a field's essential-dof indices; empty if none.

       @param[in] field_id  Field id. */
   const Array<int> &GetEssDofs(int field_id) const
   {
      MFEM_VERIFY(field_id >= 0 && field_id < field_sizes.Size(),
                  "Field index out of range.");
      return *field_ess_dofs[field_id];
   }

   /** @brief Register a response.

       @param[in] role            Role of the response.
       @param[in] field_ids       Valid, unique field ids; their sizes must
                                  match f->InputSizes() in the given order.
       @param[in] f               Non-null response.
       @param[in] take_ownership  If true, ownership is transferred; otherwise
                                  @a f is borrowed and must outlive this
                                  problem and all copies or subproblems using
                                  it.
       @return The new response id. */
   int RegisterResponse(ResponseRole role, const Array<int> &field_ids,
                        ResponseFunction *f, bool take_ownership=false);

   /** @brief Change the role of a response; requires finalization again.

       @param[in] func_id  Response id.
       @param[in] role     New role. */
   void ChangeRole(int func_id, ResponseRole role);
   /// Return handles in registration order with their existing ownership.
   std::vector<std::shared_ptr<ResponseFunction>> GetResponses() const
   { return funcs; }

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
                  "OptProblem must be finalized before checking for "
                  "objective.");
      return obj_id >= 0;
   }

   /// Return the borrowed constraint array and pointers, equalities first.
   const Array<const ResponseFunction*> &GetConstraints() const;
   /// Return whether the finalized problem has any constraints.
   bool HasConstraints() const
   {
      MFEM_VERIFY(finalized,
                  "OptProblem must be finalized before checking for "
                  "constraints.");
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

   /** @brief Evaluate the objective; requires a registered objective.

       @param[in] X  Input with one block per field.
       @return The objective value. */
   real_t EvalObjective(const MultiVector &X) const;
   /** @brief Evaluate the objective gradient; requires an objective.

       @param[in]  X     Input with one block per field.
       @param[out] dfdX  Resized to GetFieldSizes(); fields not used by the
                         objective are zero. */
   void EvalObjectiveDerivative(const MultiVector &X, MultiVector &dfdX) const;

   /** @brief Evaluate the gradient of one constraint.

       @param[in]  i      Constraint index.
       @param[in]  X      Input with one block per field.
       @param[out] dc_dX  Resized to GetFieldSizes(); fields not used by the
                          constraint are zero. */
   void EvalConstraintDerivative(int i, const MultiVector &X,
                                 MultiVector &dc_dX) const;

   /** @brief Evaluate constraint gradients as the columns of a matrix.

       Requires Finalize().

       @param[in]  X      Input with one block per field.
       @param[out] JT     Resized to GetFieldSizes().Sum() rows and end - start
                          columns, with rows in concatenated field order.
       @param[in]  start  First constraint index.
       @param[in]  end    One past the last constraint index; -1 selects all
                          remaining constraints. */
   void EvalConstraintJacobianTranspose(const MultiVector &X, DenseMatrix &JT,
                                        int start=0, int end=-1) const;
   /** @brief Evaluate the equality-constraint gradients as matrix columns.

       @param[in]  X   Input with one block per field.
       @param[out] JT  Resized; one column per equality constraint. */
   void EvalEqualityConstraintJacobianTranspose(const MultiVector &X,
                                                DenseMatrix &JT) const
   { EvalConstraintJacobianTranspose(X, JT, 0, num_eq); }
   /** @brief Evaluate the inequality-constraint gradients as matrix columns.

       @param[in]  X   Input with one block per field.
       @param[out] JT  Resized; one column per inequality constraint. */
   void EvalInequalityConstraintJacobianTranspose(const MultiVector &X,
                                                  DenseMatrix &JT) const
   { EvalConstraintJacobianTranspose(X, JT, num_eq, constraints.Size()); }

   /** @brief Evaluate one constraint; its bounds are not subtracted.

       @param[in] i  Constraint index.
       @param[in] X  Input with one block per field.
       @return The constraint value. */
   real_t EvalConstraint(int i, const MultiVector &X) const
   {
      MFEM_VERIFY(finalized,
                  "OptProblem must be finalized before evaluating "
                  "constraints.");
      MFEM_VERIFY(i >= 0 && i < constraints.Size(),
                  "Constraint index out of range.");
      return Eval(constraint_ids[i], X);
   }

   /** @brief Evaluate all constraints, equalities first.

       @param[in]  X  Input with one block per field.
       @param[out] c  Resized to the number of constraints. */
   void EvalConstraints(const MultiVector &X, Vector &c) const
   {
      MFEM_VERIFY(finalized,
                  "OptProblem must be finalized before evaluating "
                  "constraints.");
      c.SetSize(constraints.Size());
      real_t *c_data = c.HostWrite();
      for (int i=0; i<constraints.Size(); i++)
      { c_data[i] = EvalConstraint(i, X); }
   }

   /** @brief Evaluate the equality constraints.

       @param[in]  X  Input with one block per field.
       @param[out] c  Resized to the number of equality constraints. */
   void EvalEqualityConstraints(const MultiVector &X, Vector &c) const
   {
      MFEM_VERIFY(finalized,
                  "OptProblem must be finalized before evaluating "
                  "constraints.");
      c.SetSize(num_eq);
      real_t *c_data = c.HostWrite();
      for (int i=0; i<num_eq; i++)
      { c_data[i] = EvalConstraint(i, X); }
   }

   /** @brief Evaluate the inequality constraints.

       @param[in]  X  Input with one block per field.
       @param[out] c  Resized to the number of inequality constraints. */
   void EvalInequalityConstraints(const MultiVector &X, Vector &c) const
   {
      MFEM_VERIFY(finalized,
                  "OptProblem must be finalized before evaluating "
                  "constraints.");
      c.SetSize(constraints.Size()-num_eq);
      real_t *c_data = c.HostWrite();
      for (int i=0; i<constraints.Size()-num_eq; i++)
      { c_data[i] = EvalConstraint(i+num_eq, X); }
   }

   /** @brief Return a finalized problem with selected fields and responses.

       See SubOptimizationProblem for input requirements and current
       restrictions.

       @param[in] active_field_ids  Unique field ids, in the desired order.
       @param[in] active_func_ids   Unique response ids, in the desired
                                    order.
       @param[in] X                 Parent-field values for frozen inputs and,
                                    if @a remove_ess_dofs is true, removed
                                    essential dofs.
       @param[in] copy_X            If true, the values are copied; otherwise
                                    @a X and its blocks must outlive the
                                    returned problem and its copies.
       @param[in] remove_ess_dofs   Whether essential dofs are removed from the
                                    active fields.
       @return The reduced problem. */
   SubOptimizationProblem MakeSubProblem(
      const Array<int> &active_field_ids,
      const Array<int> &active_func_ids,
      const MultiVector *X=nullptr, bool copy_X=false,
      bool remove_ess_dofs=false) const;
};

/** @brief Reduction of an OptimizationProblem to selected fields/responses.

    Responses are shared; roles and field mappings are copied. The parent
    object is not referenced after construction, but any borrowed parent data
    must remain valid for the subproblem and its copies.

    Inputs contain only active fields. Inactive inputs are supplied from stored
    parent-field values, and their derivatives are discarded. When essential
    dofs are removed, their stored values are restored for evaluation; gradients
    and dofwise bounds contain only the remaining dofs.

    @note Do not add fields or responses or resize fields after construction.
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
   /// Parent field ids in each selected response's original input order.
   std::vector<Array<int>> parent_input_ids;
   /// Parent-field values, copied or borrowed; may be null if not needed.
   std::shared_ptr<const MultiVector> X0;
   /// Whether essential dofs are removed from active fields.
   bool remove_ess_dofs;

   /// Work vectors per parent field for reconstructed inputs and derivatives.
   mutable std::vector<Vector> xwork, dwork;

   /** @brief Return whether essential dofs are removed from a parent field.

       @param[in] p  Parent field id. */
   bool IsEssRemoved(int p) const
   { return remove_ess_dofs && parent_ess_dofs[p]->Size() > 0; }
   /** @brief Reconstruct a response's input from the active fields.

       The source data and buffers must remain valid while the references in
       @a Xin are used.

       @param[in]  i    Response id.
       @param[in]  X    Input with one block per subproblem field.
       @param[out] Xin  Resized to parent_input_ids[i].Size() blocks borrowing
                        vectors from @a X, X0, or work storage. */
   void BuildInput(int i, const MultiVector &X, MultiVector &Xin) const;

protected:
   /** @brief Check a response's layout against its parent-field mapping.

       @param[in] func_id  Response id. */
   void ValidateResponseInputs(int func_id) const override;
   /** @brief Evaluate a response using the reconstructed parent input.

       @param[in] i  Response id.
       @param[in] X  Input with one block per subproblem field.
       @return The response value. */
   real_t Eval(int i, const MultiVector &X) const override;
   /** @brief Evaluate a response's gradient on the active fields it uses.

       @param[in]  i       Response id.
       @param[in]  X       Input with one block per subproblem field.
       @param[out] dfdXin  Pre-sized blocks, one per active input field. */
   void EvalDerivativeCompact(int i, const MultiVector &X,
                              MultiVector &dfdXin) const override;

public:
   /** @brief Construct a finalized reduction of @a parent.

       Essential-dof removal supports either ownership mode of @a X0_.

       @param[in] parent            Problem to reduce.
       @param[in] active_field_ids  Unique parent field ids, in the desired
                                    order.
       @param[in] active_func_ids   Unique parent response ids, in the
                                    desired order.
       @param[in] X0_               Values matching the parent's field layout;
                                    required if selected responses use
                                    inactive fields or if @a remove_ess_dofs is
                                    true and active fields have essential dofs.
       @param[in] copy_X            If true, the values are copied; otherwise
                                    @a X0_ and its blocks are borrowed and must
                                    outlive this object and its copies.
       @param[in] remove_ess_dofs   Whether essential dofs are removed from the
                                    active fields. */
   SubOptimizationProblem(const OptimizationProblem &parent,
                          const Array<int> &active_field_ids,
                          const Array<int> &active_func_ids,
                          const MultiVector *X0_=nullptr, bool copy_X=false,
                          bool remove_ess_dofs=false);

   /** @brief Return the parent field id of a subproblem field.

       @param[in] i  Valid subproblem field id. */
   int ParentFieldId(int i) const { return parent_field_ids[i]; }
};
}

#endif
