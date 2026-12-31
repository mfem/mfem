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

#ifndef MFEM_HYBRIDIZATION
#define MFEM_HYBRIDIZATION

#include "../config/config.hpp"
#include "fespace.hpp"
#include "bilininteg.hpp"
#include <functional>
#include <memory>

namespace mfem
{

/** @brief Abstract solver for one block of a Hybridization.

    The block operator A is the block matrix restricted to its free
    (non-essential) dofs, ordered as [internal; boundary], where the last
    num_boundary dofs are the "boundary" dofs: those coupled to the Lagrange
    multipliers by the constraint matrix C. With the 2x2 block structure
    @verbatim
       A = | A_ii A_ib |,      S = A_bb - A_bi A_ii^{-1} A_ib,
           | A_bi A_bb |
    @endverbatim
    the hybridization needs solves with A and with the Schur complement S. */
class HybridizationBlockSolver
{
protected:
   int size = 0;         ///< Size of A; set by SetOperator().
   int num_boundary = 0; ///< Number of boundary dofs; set by SetOperator().

public:
   virtual ~HybridizationBlockSolver() = default;

   /** @brief Set the block operator @a A, whose last @a num_boundary dofs are
       the boundary dofs.

       Implementations must set the members size and num_boundary. Unless an
       implementation says otherwise, @a A must stay valid while the solver
       is used. */
   virtual void SetOperator(const Operator &A, int num_boundary) = 0;

   /// Compute X <- A^{-1} X for a matrix X of size (size x r).
   virtual void Solve(DenseMatrix &X) const = 0;

   /** @brief Compute Xb <- S^{-1} Xb for a matrix Xb of size
       (num_boundary x r).

       Equivalently, Xb is replaced by the boundary rows of A^{-1} [0; Xb]:
       the boundary-to-boundary map of the block. This is all that forming
       or applying H needs, so a solver that can apply this map without
       touching the internal dofs (e.g. using Kronecker structure) should
       override it. The default implementation uses Solve(). */
   virtual void SolveSchur(DenseMatrix &Xb) const;

   /** @brief Compute the boundary part of A^{-1} x for a vector x of size
       size; the internal entries of the result are set to 0.

       The default implementation uses Solve(). */
   virtual void SolveBoundaryPart(Vector &x) const;

   /** @brief Compute Xb <- S Xb for a matrix Xb of size (num_boundary x r).

       Needed by the Dirichlet preconditioner of the hybridized system; see
       Hybridization::SetPreconditionerType(). Optional: implementations that
       provide it must also override SupportsMultSchur(). The default
       implementation aborts. */
   virtual void MultSchur(DenseMatrix &Xb) const;

   /// True if MultSchur() is implemented.
   virtual bool SupportsMultSchur() const { return false; }

   int Size() const { return size; }
   int NumBoundary() const { return num_boundary; }
};

/** @brief Dense block solver for a Hybridization, based on SchurLUFactors.

    The internal dofs are eliminated first, so SolveSchur(),
    SolveBoundaryPart() and MultSchur() only work with the Schur complement
    factors. */
class DenseSchurBlockSolver : public HybridizationBlockSolver
{
private:
   DenseMatrix LU;     ///< The factors; owned, or a view (FactorInPlace()).
   Array<int> ipiv;
   SchurLUFactors lu;

   void Factor();

public:
   /** @brief Copy @a A to a dense matrix and factor it.

       @a A is not referenced after this call. Any Operator is accepted; a
       DenseMatrix or SparseMatrix is converted directly, any other Operator
       column by column. */
   void SetOperator(const Operator &A, int num_boundary) override;

   /** @brief Factor @a A in place, without copying.

       @a A is overwritten by the factors and must stay valid while the solver
       is used. */
   void FactorInPlace(DenseMatrix &A, int num_boundary);

   void Solve(DenseMatrix &X) const override;
   void SolveSchur(DenseMatrix &Xb) const override;
   void SolveBoundaryPart(Vector &x) const override;
   void MultSchur(DenseMatrix &Xb) const override;
   bool SupportsMultSchur() const override { return true; }
};

/** @brief Block solver for a Hybridization that applies a general Solver,
    e.g. a sparse direct solver or a preconditioned iterative solver.

    SolveSchur() and SolveBoundaryPart() use the default implementations,
    i.e. full solves with A. MultSchur() is not supported, so this solver
    cannot be used with the Dirichlet preconditioner. */
class SolverBlockSolver : public HybridizationBlockSolver
{
private:
   std::unique_ptr<Solver> solver;

public:
   /// Use @a solver_ (ownership is taken) to solve with the block operator.
   explicit SolverBlockSolver(Solver *solver_) : solver(solver_) { }

   void SetOperator(const Operator &A, int num_boundary) override;
   void Solve(DenseMatrix &X) const override;
};

/** @brief Auxiliary class Hybridization, used to implement BilinearForm
    hybridization.

    Hybridization can be viewed as a technique for solving linear systems
    obtained through finite element assembly. The assembled matrix $ A $ can
    be written as:
        $$ A = P^T \hat{A} P, $$
    where $ P $ is the matrix mapping the conforming finite element space to
    the purely local finite element space without any inter-element constraints
    imposed, and $ \hat{A} $ is the block-diagonal matrix of all element
    matrices.

    We assume that:
    - $ \hat{A} $ is invertible,
    - $ P $ has a left inverse $ R $, such that $ R P = I $,
    - a constraint matrix $ C $ can be constructed, such that
      $ \operatorname{Ker}(C) = \operatorname{Im}(P) $.

    Under these conditions, the linear system $ A x = b $ can be solved
    using the following procedure:
    - solve for $ \lambda $ in the linear system:
          $$ (C \hat{A}^{-1} C^T) \lambda = C \hat{A}^{-1} R^T b $$
    - compute $ x = R \hat{A}^{-1} (R^T b - C^T \lambda) $

    Hybridization is advantageous when the matrix
    $ H = (C \hat{A}^{-1} C^T) $ of the hybridized system is either smaller
    than the original system, or is simpler to invert with a known method.

    Implementation notes:
    - The broken space is split into blocks, each a group of elements: by
      default one element per block; see SetBlocks(). Within a block the space
      is continuous, and $ C $ only acts on the faces between blocks.
    - $ \hat{A} $ is block diagonal, so $ H $ is assembled block by block as
      $ H_e = C_e \hat{A}_e^{-1} C_e^T $. With one element per block, each
      element matrix $ \hat{A}_e $ gets one dense LU factorization. For general
      blocks, the block operator can be any Operator, solved with a
      HybridizationBlockSolver; see SetBlockSolverFactory().
    - Essential dofs are removed: only the "free" block $ \hat{A}_f $ of each
      element matrix is stored and factored.
    - Only the "boundary" hat dofs (those with a nonzero column in $ C $)
      contribute to $ H $. With the "internal" dofs ordered first, the LU
      factors of $ \hat{A}_e $ (see SchurLUFactors) contain those of the Schur
      complement $ S_e $ on the boundary dofs, and
      $ H_e = C_{e,b} S_e^{-1} C_{e,b}^T $.

    Hybridization can also be viewed as a discretization method for imposing
    (weak) continuity constraints between neighboring elements. */
class Hybridization
{
public:
   /// Preconditioners for H; see SetPreconditionerType().
   enum class PreconditionerType { NONE, LUMPED, DIRICHLET };

   friend class HybridizationExtension;
protected:
   FiniteElementSpace &fes; ///< The finite element space.
   FiniteElementSpace &c_fes; ///< The constraint finite element space.
   /// Extension for device execution.
   std::unique_ptr<class HybridizationExtension> ext;
   /// The constraint integrator.
   std::unique_ptr<BilinearFormIntegrator> c_bfi;
   /// The constraint boundary face integrators
   std::vector<BilinearFormIntegrator*> boundary_constraint_integs;
   /// Boundary markers for constraint face integrators
   std::vector<Array<int>*> boundary_constraint_integs_marker;
   /// Indicates if the boundary_constraint_integs integrators are owned externally
   bool extern_bdr_constr_integs{false};

   /// The constraint matrix.
   std::unique_ptr<SparseMatrix> Ct;
   /// The Schur complement system for the Lagrange multiplier.
   std::unique_ptr<SparseMatrix> H;

   /// Element-to-block map; empty means one block per element.
   Array<int> el_to_block;
   /// The essential true dofs given to Init().
   Array<int> ess_tdofs;

   /// Offsets of the blocks in the broken ("hat") space.
   Array<int> hat_offsets;
   /// Marker for each hat dof: 1 - essential, 0 - internal, -1 - boundary.
   /// "Boundary" hat dofs are the free hat dofs with a nonzero row in Ct.
   Array<int> hat_dofs_marker;
   /// For each element, the (signed) hat dof of each element vdof, stored at
   /// el_hat[el_hat_offsets[el]...]. A negative value -1-h means hat dof h
   /// with a sign change. With one block per element, the hat basis is the
   /// element basis and the map is the identity; for general blocks, the hat
   /// basis uses the global orientation of the vdofs.
   Array<int> el_hat_offsets, el_hat;
   /// For general blocks: the (unsigned) global vdof of each hat dof.
   Array<int> hat_vdofs;

   /// Per-block data for the free (non-essential) hat dofs.
   struct BlockData
   {
      /// Block-local indices of the free hat dofs, ordered as
      /// [internal; boundary].
      Array<int> f_dofs;
      /// Number of "internal" dofs at the start of f_dofs.
      int num_internal = 0;
      /// The solver for the free block; set up in ComputeH().
      std::unique_ptr<HybridizationBlockSolver> solver;

      /// @name General blocks only
      ///@{
      /// Block matrix summed from element/block contributions, in the
      /// block-local hat numbering.
      std::unique_ptr<SparseMatrix> A_sum;
      /// Block operator set with SetBlockOperator(), its numbering (signed
      /// global vdofs), and optional ownership.
      const Operator *A_op = nullptr;
      Array<int> A_op_vdofs;
      std::unique_ptr<Operator> A_op_owned;
      /// Selection of the free dofs from the block operator's numbering, and
      /// the free block operator Pf^T A Pf, kept alive for the solver.
      std::unique_ptr<SparseMatrix> Pf;
      std::unique_ptr<Operator> A_f;
      ///@}

      /// @name Lumped preconditioner only
      ///@{
      /// The boundary-boundary block of the free block, and (if needed) the
      /// selection of the boundary dofs it is built with.
      std::unique_ptr<Operator> A_bb;
      std::unique_ptr<SparseMatrix> Pb;
      ///@}
   };
   std::vector<BlockData> blocks;
   /// With one block per element: the free block of each element matrix, in
   /// the order of BlockData::f_dofs. Overwritten in place by the factors in
   /// ComputeH().
   DenseMatrixBatch Af;
   /// Creates the solver of a general block; default: DenseSchurBlockSolver.
   std::function<HybridizationBlockSolver*(int)> block_solver_factory;

   /// If true, H is not assembled; see SetMatrixFreeH().
   bool matrix_free_h = false;
   /// The matrix-free H, set up in Finalize().
   std::unique_ptr<Operator> H_op;
   /// Multiplier dofs (in the reduced space) not coupled to any free hat dof;
   /// the matrix-free H acts as the identity on them, like the assembled H.
   Array<int> uncoupled_lambda;

   /// The preconditioner set up by Finalize(); see SetPreconditionerType().
   PreconditionerType prec_type = PreconditionerType::NONE;
   std::unique_ptr<Solver> prec;
   /// The connected components of the local part of K = C C^t (reduced
   /// space) and the inverses of the corresponding diagonal blocks of K.
   std::vector<Array<int>> prec_K_comps;
   std::vector<DenseMatrix> prec_K_inv;
   /// Multipliers with a zero row in K; the preconditioner is the identity
   /// on them.
   Array<int> prec_uncoupled;

#ifdef MFEM_USE_MPI
   std::unique_ptr<HypreParMatrix> pC, P_pc; // for parallel non-conforming meshes
   OperatorHandle pH;
#endif

   /// Construct the constraint matrix.
   void ConstructC();

   /// True if each element is its own block (the default).
   bool ElementBlocks() const { return el_to_block.Size() == 0; }

   /// Set up hat_offsets, el_hat_offsets, el_hat and hat_vdofs.
   void InitHatSpace();

   /// Set up BlockData (index lists and, for element blocks, Af).
   void InitBlockData();

   /// The signed hat dofs of the vdofs of element @a el.
   void GetElementHatDofs(int el, Array<int> &hat_dofs) const;

   /// Add (or with @a add false, for element blocks: set) the element matrix
   /// @a A of element @a el.
   void AddElementMatrix(int el, const DenseMatrix &A, bool add);

   /// Set up the solver of general block @a b.
   void SetupBlockSolver(int b);

   /// Set up the solvers of all blocks.
   void SetupBlockSolvers();

   /// Size of the reduced (multiplier) system.
   int ReducedSize() const;

   /// Compute u = Ct lambda, from the reduced space to the hat space.
   void MultCt(const Vector &lambda, Vector &u) const;

   /// Compute lambda = C u, from the hat space to the reduced space; with
   /// @a abs, use the absolute values of all entries.
   void MultC(const Vector &u, Vector &lambda, bool abs = false) const;

   /// Find uncoupled_lambda.
   void FindUncoupledMultipliers();

   /// True if Finalize() has set up H (assembled or matrix-free).
   bool HIsFinalized() const;

   /// Keep the boundary-boundary block of block @a b for the lumped
   /// preconditioner; call before its factorization.
   void SetupBoundaryBlock(int b);

   /// Set up the preconditioner.
   void SetupPreconditioner();

   /// y = K^{-1} x with the block inverses of the preconditioner.
   void PrecSolveK(const Vector &x, Vector &y) const;

   /// Construct the Schur complement system H = C Af^{-1} C^t.
   void ComputeH();

   /// @brief Compute bf = Af^{-1} ( Rf^t b - Cf^t lambda ), with the
   /// essential part of bf set to 0.
   ///
   /// If @a lambda is NULL, the Cf^t lambda term is omitted.
   /// If @a boundary_only is true, only the "boundary" part of bf is computed
   /// and the rest is set to 0; this is all that C bf needs.
   /// Input: size(b)      =   fes->GetConformingVSize()
   ///        size(lambda) = c_fes->GetConformingVSize()
   void MultAfInv(const Vector &b, const Vector *lambda, Vector &bf,
                  bool boundary_only) const;

public:
   /// Constructor.
   Hybridization(FiniteElementSpace *fespace, FiniteElementSpace *c_fespace);

   /// Destructor.
   ~Hybridization();

   /// Turns on device execution.
   void EnableDeviceExecution();

   /// @brief Set the integrator that will be used to construct the constraint
   /// matrix C.
   ///
   /// The Hybridization object assumes ownership of the integrator, i.e. it
   /// will delete the integrator when destroyed.
   void SetConstraintIntegrator(BilinearFormIntegrator *c_integ)
   { c_bfi.reset(c_integ); }

   /** Add the boundary face integrator that will be used to construct the
       constraint matrix C. The Hybridization object assumes ownership of the
       integrator, i.e. it will delete the integrator when destroyed. */
   void AddBdrConstraintIntegrator(BilinearFormIntegrator *c_integ)
   {
      boundary_constraint_integs.push_back(c_integ);
      boundary_constraint_integs_marker.push_back(nullptr);
   }
   void AddBdrConstraintIntegrator(BilinearFormIntegrator *c_integ,
                                   Array<int> &bdr_marker)
   {
      boundary_constraint_integs.push_back(c_integ);
      boundary_constraint_integs_marker.push_back(&bdr_marker);
   }

   /// Access all integrators added with AddBdrConstraintIntegrator().
   BilinearFormIntegrator& GetBdrConstraintIntegrator(int i)
   { return *boundary_constraint_integs[i]; }

   /// Access all boundary markers added with AddBdrConstraintIntegrator().
   /** If no marker was specified when the integrator was added, the
       corresponding pointer (to Array<int>) will be NULL. */
   Array<int>* GetBdrConstraintIntegratorMarker(int i)
   { return boundary_constraint_integs_marker[i]; }

   /// Indicate that boundary constraint integrators are not owned
   void UseExternalBdrConstraintIntegrators() { extern_bdr_constr_integs = true; }

   /** @brief Group the elements into blocks: element e belongs to block
       @a elem_to_block[e], with blocks numbered 0, 1, ..., without gaps.

       Within a block the space is continuous; the constraints only act on the
       faces between blocks. In parallel, the blocks are local to each rank.
       On nonconforming meshes, every nonconforming face must lie between two
       blocks (verified).
       If Init() was already called, e.g. by
       BilinearForm::EnableHybridization(), the object is initialized again.
       Not supported with device execution. */
   void SetBlocks(const Array<int> &elem_to_block);

   /// Number of blocks.
   int GetNumBlocks() const { return hat_offsets.Size() - 1; }

   /** @brief Return the (signed) global vdofs of block @a b, in the
       block-local numbering of the hat dofs. For general blocks only. */
   void GetBlockVDofs(int b, Array<int> &vdofs) const;

   /** @brief Set the factory that creates the solver of each general block.

       By default, a DenseSchurBlockSolver is used. For the default blocks
       (one per element), the dense solver is always used. */
   void SetBlockSolverFactory(
      std::function<HybridizationBlockSolver*(int block)> factory)
   { block_solver_factory = std::move(factory); }

   /** @brief Add the sparse block matrix @a A of general block @a b, given in
       the numbering @a vdofs (signed global vdofs). */
   void AssembleBlockMatrix(int b, const Array<int> &vdofs,
                            const SparseMatrix &A);

   /** @brief Set the operator of general block @a b, given in the numbering
       @a vdofs (signed global vdofs).

       If @a own is true, ownership of @a A is taken; otherwise @a A must stay
       valid until Reset() or destruction. Replaces any contribution from
       AssembleMatrix() and AssembleBlockMatrix() for this block. */
   void SetBlockOperator(int b, const Array<int> &vdofs, const Operator *A,
                         bool own = false);

   /// Prepare the Hybridization object for assembly.
   void Init(const Array<int> &ess_tdof_list);

   /// Assemble the element matrix A into the hybridized system matrix.
   void AssembleMatrix(int el, const DenseMatrix &A);

   /// Assemble all of the element matrices given in the form of a DenseTensor.
   void AssembleElementMatrices(const class DenseTensor &el_mats);

   /// Assemble the boundary element matrix A into the hybridized system matrix.
   void AssembleBdrMatrix(int bdr_el, const DenseMatrix &A);

   /** @brief Do not assemble H; apply it matrix-free instead.

       With this option, Finalize() only sets up the block solvers, and the
       reduced system is available as an Operator via GetOperator(); each
       application of H costs one boundary solve per block. This pays off for
       large blocks, where the dense block contributions to H are large; for
       small blocks, such as one element per block, the assembled H is
       cheaper to use and allows algebraic preconditioners. Call before
       Finalize() (or after Reset()). Not supported with device execution. */
   void SetMatrixFreeH(bool mf = true);

   /// True if H is applied matrix-free; see SetMatrixFreeH().
   bool MatrixFreeH() const { return matrix_free_h; }

   /** @brief Set up a FETI-type preconditioner for H in Finalize().

       With H = sum_b C_b S_b^{-1} C_b^t, where S_b is the Schur complement
       of block b on its boundary dofs, the preconditioner is

           P^{-1} = K^{-1} (C S~ C^t) K^{-1},   K = C C^t,

       where S~ is block diagonal with blocks
       - DIRICHLET: S~_b = S_b, applied with
         HybridizationBlockSolver::MultSchur() (no solves for
         DenseSchurBlockSolver, which applies S_b from its factors; the
         block solvers must support it);
       - LUMPED: S~_b = A_bb, the boundary-boundary block of the free block,
         copied before the factorization. Cheaper, but much weaker unless
         A_bb and S_b are close (e.g. mass-dominated problems); for H(div)
         problems it is often worse than no preconditioner.

       K couples only multipliers on the same face (more precisely, in the
       same connected component of the graph of K); its diagonal blocks are
       inverted with dense LU, and in parallel couplings between processors
       are dropped from K^{-1}.

       No multiplicity scaling is used; on faces where all multipliers see
       the same number of blocks (e.g. RT normal traces, whole patch faces),
       this is the same as multiplicity scaling. Both preconditioners only
       treat the local part of the condition number: the global low modes
       are not treated (no coarse space), so they do not help much with many
       small blocks, e.g. one element per block.

       Works with the assembled and the matrix-free H. Call before
       Finalize() (or after Reset()). Not supported with device execution. */
   void SetPreconditionerType(PreconditionerType type);

   /// Return the preconditioner set up with SetPreconditionerType().
   Solver &GetPreconditioner()
   {
      MFEM_VERIFY(prec, "no preconditioner is set up; call "
                  "SetPreconditionerType() before Finalize()");
      return *prec;
   }

   /// Compute y = P^{-1} x with the preconditioner.
   void MultPreconditioner(const Vector &x, Vector &y) const;

   /// Finalize the construction of the hybridized matrix.
   void Finalize();

   /// Return the serial hybridized matrix. Not available with
   /// SetMatrixFreeH().
   SparseMatrix &GetMatrix()
   {
      MFEM_VERIFY(H, "the hybridized matrix is not assembled");
      return *H;
   }

   /// @brief Return the hybridized system operator: the matrix-free H with
   /// SetMatrixFreeH(), otherwise the assembled (serial or parallel) matrix.
   const Operator &GetOperator() const;

   /// Compute y = H x, using the block solvers (matrix-free).
   void MultH(const Vector &x, Vector &y) const;

#ifdef MFEM_USE_MPI
   /// Return the parallel hybridized matrix.
   HypreParMatrix &GetParallelMatrix() { return *pH.Is<HypreParMatrix>(); }

   /// @brief Return the parallel hybridized matrix in the format specified by
   /// SetOperatorType(), or the matrix-free H with SetMatrixFreeH().
   void GetParallelMatrix(OperatorHandle &H_h) const
   {
      if (matrix_free_h) { H_h.Reset(H_op.get(), false); }
      else { H_h = pH; }
   }

   /// Set the operator type id for the parallel hybridized matrix/operator.
   void SetOperatorType(Operator::Type tid) { pH.SetType(tid); }
#endif

   /// @brief Perform the reduction of the given right-hand side @a b to a
   /// right-hand side vector @a b_r for the hybridized system.
   void ReduceRHS(const Vector &b, Vector &b_r) const;

   /// @brief Reconstruct the solution of the original system @a sol from
   /// solution of the hybridized system @a sol_r and the original right-hand
   /// side @a b.
   ///
   /// It is assumed that the vector sol has the correct essential boundary
   /// conditions.
   void ComputeSolution(const Vector &b, const Vector &sol_r,
                        Vector &sol) const;

   /// @brief Destroy the current hybridization matrix while preserving the
   /// computed constraint matrix and the set of essential true dofs.
   ///
   /// After Reset(), a new hybridized matrix can be assembled via
   /// AssembleMatrix() and Finalize(). The Mesh and FiniteElementSpace objects
   /// are assumed to be unmodified. If that is not the case, a new
   /// Hybridization object must be created.
   void Reset();
};

}

#endif
