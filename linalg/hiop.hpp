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

#ifndef MFEM_HIOP
#define MFEM_HIOP

#include "../config/config.hpp"

#ifdef MFEM_USE_HIOP
#include "../general/globals.hpp"
#include "optimizationproblem.hpp"
#include "solvers.hpp"

#ifdef MFEM_USE_MPI
#include "operator.hpp"
#endif

#include "hiopInterface.hpp"
#include "hiopNlpFormulation.hpp"

namespace mfem
{

/// Internal class - adapts the OptimizationProblem class to HiOp's interface.
class HiopOptimizationProblem : public hiop::hiopInterfaceDenseConstraints
{
private:

#ifdef MFEM_USE_MPI
   /// Communicator over which the variables are distributed.
   MPI_Comm comm;
#endif

   /// Borrowed problem; it must outlive this object.
   const OptimizationProblem &problem;
   /// Version of the problem at construction; see GetVersion().
   int version;

   /// Local number of variables and number of constraints.
   const hiop::size_type ntdofs_loc, m_total;
   /// Global number of variables.
   hiop::size_type ntdofs_glob;

   /// Borrowed initial guess, set by setStartingPoint().
   const Vector *x_start;

public:
   /** @brief Construct an adapter for a serial driver.

       @param[in] prob  Finalized problem; borrowed, it must outlive this
                        object. */
   HiopOptimizationProblem(const OptimizationProblem &prob)
      : problem(prob),
        version(prob.GetVersion()),
        ntdofs_loc(prob.GetFieldSizes().Sum()), m_total(prob.GetNumConstraints()),
        ntdofs_glob(ntdofs_loc),
        x_start(NULL)
   {
#ifdef MFEM_USE_MPI
      // Used when HiOp with MPI support is called by a serial driver.
      comm = MPI_COMM_WORLD;
#endif
   }

#ifdef MFEM_USE_MPI
   /** @brief Construct an adapter for variables distributed over @a comm_.

       @param[in] comm_  Communicator of the variables.
       @param[in] prob   Finalized problem; borrowed, it must outlive this
                         object. */
   HiopOptimizationProblem(const MPI_Comm& comm_,
                           const OptimizationProblem &prob)
      : comm(comm_),
        problem(prob),
        version(prob.GetVersion()),
        ntdofs_loc(prob.GetFieldSizes().Sum()), m_total(prob.GetNumConstraints()),
        ntdofs_glob(0),
        x_start(NULL)
   {
      MPI_Allreduce(&ntdofs_loc, &ntdofs_glob, 1, MPI_HIOP_SIZE_TYPE, MPI_SUM, comm);
   }
#endif

   /** @brief Set the initial guess returned by get_starting_point().

       @param[in] x0  Local entries of the initial guess; borrowed, it must
                      remain valid during the solve. */
   void setStartingPoint(const Vector &x0) { x_start = &x0; }

   /// Return the version of the problem at construction.
   int GetVersion() const { return version; }

   /** @brief Extraction of problem dimensions.

       @param[out] n  Global number of variables.
       @param[out] m  Number of constraints.
       @return true on success. */
   virtual bool get_prob_sizes(hiop::size_type& n, hiop::size_type& m);

   /** @brief Provide a primal starting point. This point is subject to
       adjustments internally in HiOp.

       @param[in]  n   Global number of variables.
       @param[out] x0  Local entries of the starting point.
       @return true on success. */
   virtual bool get_starting_point(const hiop::size_type &n, double *x0);

   using hiop::hiopInterfaceBase::get_starting_point;

   /** @brief Bounds on the variables.

       @param[in]  n     Global number of variables.
       @param[out] xlow  Local entries of the lower bounds; -1e20 for fields
                         without bounds.
       @param[out] xupp  Local entries of the upper bounds; 1e20 for fields
                         without bounds.
       @param[out] type  Nonlinearity type of each local variable.
       @return true on success. */
   virtual bool get_vars_info(const hiop::size_type &n, double *xlow, double* xupp,
                              NonlinearityType* type);

   /** @brief Bounds on the constraints.

       @param[in]  m     Number of constraints.
       @param[out] clow  Lower bounds; clow<=-1e20 means no lower bound.
       @param[out] cupp  Upper bounds; cupp>=1e20 means no upper bound.
       @param[out] type  Nonlinearity type of each constraint.
       @return true on success. */
   virtual bool get_cons_info(const hiop::size_type &m, double *clow, double *cupp,
                              NonlinearityType *type);

   /** @brief Objective function evaluation.

       Each rank returns the global objective value.

       @param[in]  n          Global number of variables.
       @param[in]  x          Local entries of the evaluation point.
       @param[in]  new_x      Whether x has been changed from the previous
                              call to f, grad_f, or Jac; not used.
       @param[out] obj_value  Global objective value.
       @return true on success. */
   virtual bool eval_f(const hiop::size_type &n, const double *x, bool new_x,
                       double& obj_value);

   /** @brief Gradient of the objective function (local chunk).

       @param[in]  n      Global number of variables.
       @param[in]  x      Local entries of the evaluation point.
       @param[in]  new_x  Whether x has been changed from the previous call to
                          f, grad_f, or Jac; not used.
       @param[out] gradf  Local entries of the gradient.
       @return true on success. */
   virtual bool eval_grad_f(const hiop::size_type &n, const double *x, bool new_x,
                            double *gradf);

   /** @brief Evaluates a subset of the constraints cons(x).

       The subset is of size num_cons and is described by indexes in the
       idx_cons array, i.e. cons[c] = C(x)[idx_cons[c]] where
       c = 0 .. num_cons-1.
       The methods may be called multiple times, each time for a subset of the
       constraints, for example, for the subset containing the equalities and
       for the subset containing the inequalities. However, each constraint
       will be inquired EXACTLY once. This is done for performance
       considerations, to avoid temporary holders and memory copying.

       When MPI enabled, every rank populates cons, since the constraints are
       not distributed.

       @param[in]  n         Global number of variables.
       @param[in]  m         Number of constraints.
       @param[in]  num_cons  Number of constraints to be evaluated.
       @param[in]  idx_cons  Indexes of the constraints to be evaluated (array
                             of size num_cons).
       @param[in]  x         Local entries of the point where the constraints
                             are to be evaluated.
       @param[in]  new_x     Whether x has been changed from the previous call
                             to f, grad_f, or Jac; not used.
       @param[out] cons      Array of size num_cons containing the value of the
                             constraints indicated by idx_cons.
       @return true on success. */
   virtual bool eval_cons(const hiop::size_type &n, const hiop::size_type &m,
                          const hiop::size_type &num_cons,
                          const hiop::index_type *idx_cons,
                          const double *x, bool new_x, double *cons);

   using hiop::hiopInterfaceBase::eval_cons;

   /** @brief Evaluates the Jacobian of the subset of constraints indicated by
       idx_cons.

       The idx_cons is assumed to be of size num_cons.
       Example: if cons[c] = C(x)[idx_cons[c]] where c = 0 .. num_cons-1, then
       one needs to do Jac[c][j] = d cons[c] / dx_j, j = 1 .. n_loc.

       When MPI enabled, each rank computes only the local columns of the
       Jacobian, that is the partials with respect to local variables.

       @param[in]  n         Global number of variables.
       @param[in]  m         Number of constraints.
       @param[in]  num_cons  Number of constraints to be evaluated.
       @param[in]  idx_cons  Indexes of the constraints to be evaluated (array
                             of size num_cons).
       @param[in]  x         Local entries of the evaluation point.
       @param[in]  new_x     Whether x has been changed from the previous call
                             to f, grad_f, or Jac; not used.
       @param[out] Jac       Jacobian of size num_cons x n_loc, stored in a
                             contiguous vector (offset by rows).
       @return true on success. */
   virtual bool eval_Jac_cons(const hiop::size_type &n,
                              const hiop::size_type &m,
                              const hiop::size_type &num_cons,
                              const hiop::index_type *idx_cons,
                              const double *x, bool new_x, double *Jac);

   using hiop::hiopInterfaceDenseConstraints::eval_Jac_cons;

   /** @brief Specifies column partitioning for distributed memory vectors.

       Process p owns vector entries with indices cols[p] to cols[p+1]-1,
       where p = 0 .. nranks-1.
       Example: for a vector x of 6 entries (globally) on 3 ranks, the uniform
       column partitioning is cols=[0,2,4,6].

       @param[in]  global_n  Global number of variables.
       @param[out] cols      Array of size nranks + 1 with the partitioning.
       @return true if the vectors are distributed, false in a serial build. */
   virtual bool get_vecdistrib_info(hiop::size_type global_n,
                                    hiop::index_type *cols);

   /** @brief Called by HiOp when the solve finishes; forwards to
       HiOpProblem::SolutionCallback() if the problem is a HiOpProblem.

       The parameters are described in HiOpProblem::SolutionCallback(). */
   virtual void solution_callback(hiop::hiopSolveStatus status,
                                  hiop::size_type n,
                                  const double *x,
                                  const double *z_L,
                                  const double *z_U,
                                  hiop::size_type m,
                                  const double *g,
                                  const double *lambda,
                                  double obj_value);

   /** @brief Called by HiOp at the end of each iteration; forwards to
       HiOpProblem::IterateCallback() if the problem is a HiOpProblem.

       The parameters are described in HiOpProblem::IterateCallback().
       @return false to stop the optimization. */
   virtual bool iterate_callback(int iter,
                                 double obj_value,
                                 double logbar_obj_value,
                                 int n,
                                 const double *x,
                                 const double *z_L,
                                 const double *z_U,
                                 int m_ineq,
                                 const double *s,
                                 int m,
                                 const double *g,
                                 const double *lambda,
                                 double inf_pr,
                                 double inf_du,
                                 double onenorm_pr_,
                                 double mu,
                                 double alpha_du,
                                 double alpha_pr,
                                 int ls_trials);

#ifdef MFEM_USE_MPI
   /** @brief Return the communicator of the variables.

       @param[out] comm_out  Communicator given at construction.
       @return true on success. */
   virtual bool get_MPI_comm(MPI_Comm &comm_out)
   {
      comm_out = comm;
      return true;
   }
#endif
};

/// Users can inherit this class to access to HiOp-specific functionality.
class HiOpProblem : public OptimizationProblem
{
public:
   /** @brief Called when HiOp finishes; see
       hiopInterfaceBase::solution_callback(...).

       @param[in] status     Status of the solution process.
       @param[in] n          Global number of variables.
       @param[in] x          Local entries of the primal variables.
       @param[in] z_L        Local entries of the dual variables for the lower
                             bounds.
       @param[in] z_U        Local entries of the dual variables for the upper
                             bounds.
       @param[in] m          Number of constraints.
       @param[in] g          Values of the constraints.
       @param[in] lambda     Dual variables for the constraints.
       @param[in] obj_value  Objective value. */
   virtual void SolutionCallback(hiop::hiopSolveStatus status,
                                 hiop::size_type n,
                                 const double *x,
                                 const double *z_L,
                                 const double *z_U,
                                 hiop::size_type m,
                                 const double *g,
                                 const double *lambda,
                                 double obj_value) const
   { }

   /** @brief Called at the end of each HiOp iteration; see
       hiopInterfaceBase::iterate_callback(...).

       @param[in] iter              Current iteration number.
       @param[in] obj_value         Objective value.
       @param[in] logbar_obj_value  Log barrier objective value.
       @param[in] n                 Global number of variables.
       @param[in] x                 Local entries of the primal variables.
       @param[in] z_L               Local entries of the dual variables for the
                                    lower bounds.
       @param[in] z_U               Local entries of the dual variables for the
                                    upper bounds.
       @param[in] m_ineq            Number of inequality constraints.
       @param[in] s                 Slacks of the inequality constraints.
       @param[in] m                 Number of constraints.
       @param[in] g                 Values of the constraints.
       @param[in] lambda            Dual variables for the constraints.
       @param[in] inf_pr            Infinity norm of the primal
                                    infeasibilities.
       @param[in] inf_du            Infinity norm of the dual infeasibilities.
       @param[in] onenorm_pr_       One norm of the primal infeasibilities.
       @param[in] mu                Log barrier parameter.
       @param[in] alpha_du          Dual step size.
       @param[in] alpha_pr          Primal step size.
       @param[in] ls_trials         Number of line search iterations.
       @return false to stop the optimization. */
   virtual bool IterateCallback(int iter,
                                double obj_value,
                                double logbar_obj_value,
                                int n,
                                const double *x,
                                const double *z_L,
                                const double *z_U,
                                int m_ineq,
                                const double *s,
                                int m,
                                const double *g,
                                const double *lambda,
                                double inf_pr,
                                double inf_du,
                                double onenorm_pr_,
                                double mu,
                                double alpha_du,
                                double alpha_pr,
                                int ls_trials) const
   { return true; }
};

/// Adapts the HiOp functionality to the MFEM OptimizationSolver interface.
class HiopNlpOptimizer : public OptimizationSolver
{
protected:
   /// Adapter of the problem set by SetOptimizationProblem().
   std::unique_ptr<HiopOptimizationProblem> hiop_problem;

#ifdef MFEM_USE_MPI
   /// Communicator over which the variables are distributed.
   MPI_Comm comm;
#endif

public:
   /// Construct a solver for a serial driver.
   HiopNlpOptimizer();
#ifdef MFEM_USE_MPI
   /** @brief Construct a solver for variables distributed over @a comm_.

       @param[in] comm_  Communicator of the variables. */
   HiopNlpOptimizer(MPI_Comm comm_);
#endif

   /** @brief Set the problem to solve.

       @param[in] prob  Finalized problem; borrowed, it must outlive the
                        solver. If it is modified and finalized again, it must
                        be set again before the next Mult(). */
   void SetOptimizationProblem(const OptimizationProblem &prob) override;

   /** @brief Solves the optimization problem with xt as initial guess.

       @param[in]  xt  Initial guess (local entries of all fields).
       @param[out] x   Solution, of the same size as @a xt. */
   void Mult(const Vector &xt, Vector &x) const override;
};

} // mfem namespace

#endif //MFEM_USE_HIOP
#endif //MFEM_HIOP guard
