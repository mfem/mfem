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

#include "../config/config.hpp"
#include "hiop.hpp"
#include <cstring>

#ifdef MFEM_USE_HIOP
#include <iostream>

#include "hiopAlgFilterIPM.hpp"

using namespace hiop;

namespace mfem
{

bool HiopOptimizationProblem::get_prob_sizes(size_type &n, size_type &m)
{
   n = ntdofs_glob;
   m = m_total;

   return true;
}

bool HiopOptimizationProblem::get_starting_point(const size_type &, double *x0)
{
   MFEM_ASSERT(x_start != NULL && ntdofs_loc == x_start->Size(),
               "Starting point is not set properly.");

   std::memcpy(x0, x_start->HostRead(), ntdofs_loc * sizeof(double));

   return true;
}

bool HiopOptimizationProblem::get_vars_info(const size_type &,
                                            double *xlow, double *xupp,
                                            NonlinearityType *type)
{
   const Array<int> &field_sizes = problem.GetFieldSizes();
   for (int field = 0, offset = 0; field < field_sizes.Size(); field++)
   {
      const real_t *lower = nullptr;
      const real_t *upper = nullptr;
      if (problem.HasFieldBounds(field))
      {
         lower = problem.GetFieldLowerBounds(field).HostRead();
         upper = problem.GetFieldUpperBounds(field).HostRead();
      }
      for (int dof = 0; dof < field_sizes[field]; dof++, offset++)
      {
         xlow[offset] = lower ? lower[dof] : -1e20;
         xupp[offset] = upper ? upper[dof] : 1e20;
         type[offset] = hiopNonlinear;
      }
   }

   return true;
}

bool HiopOptimizationProblem::get_cons_info(const size_type &m,
                                            double *clow, double *cupp,
                                            NonlinearityType *type)
{
   MFEM_ASSERT(m == m_total, "Global constraint size mismatch.");

   const real_t *lower = problem.GetConstraintsLowerBounds().HostRead();
   const real_t *upper = problem.GetConstraintsUpperBounds().HostRead();
   for (int constraint = 0; constraint < m_total; constraint++)
   {
      clow[constraint] = lower[constraint];
      cupp[constraint] = upper[constraint];
      type[constraint] = hiopNonlinear;
   }

   return true;
}

bool HiopOptimizationProblem::eval_f(const size_type &n, const double *values,
                                     bool, double &objective)
{
   MFEM_ASSERT(n == ntdofs_glob, "Global input mismatch.");

   Vector state(const_cast<double *>(values), ntdofs_loc);
   const MultiVector fields(state, problem.GetFieldSizes());
   objective = problem.EvalObjective(fields);

   return true;
}

bool HiopOptimizationProblem::eval_grad_f(const size_type &n,
                                          const double *values,
                                          bool, double *gradient)
{
   MFEM_ASSERT(n == ntdofs_glob, "Global input mismatch.");

   Vector state(const_cast<double *>(values), ntdofs_loc);
   const MultiVector fields(state, problem.GetFieldSizes());
   Vector gradient_values(gradient, ntdofs_loc);
   MultiVector derivative(gradient_values, problem.GetFieldSizes());
   problem.EvalObjectiveDerivative(fields, derivative);
   for (int field = 0; field < derivative.NumBlocks(); field++)
   {
      derivative[field].HostRead();
   }

   return true;
}

bool HiopOptimizationProblem::eval_cons(const size_type &n, const size_type &m,
                                        const size_type &num_constraints,
                                        const index_type *idx_cons,
                                        const double *x, bool,
                                        double *constraints)
{
   MFEM_ASSERT(n == ntdofs_glob, "Global input mismatch.");
   MFEM_ASSERT(m == m_total, "Constraint size mismatch.");
   MFEM_ASSERT(num_constraints <= m,
               "num_constraints should be at most m = " << m);

   if (num_constraints == 0) { return true; }

   Vector state(const_cast<double *>(x), ntdofs_loc);
   const MultiVector fields(state, problem.GetFieldSizes());
   for (int constraint = 0; constraint < num_constraints; constraint++)
   {
      constraints[constraint] =
         problem.EvalConstraint(idx_cons[constraint], fields);
   }

   return true;
}

bool HiopOptimizationProblem::eval_Jac_cons(const size_type &n,
                                            const size_type &m,
                                            const size_type &num_constraints,
                                            const index_type *idx_cons,
                                            const double *x, bool,
                                            double *jacobian)
{
   MFEM_ASSERT(n == ntdofs_glob, "Global input mismatch.");
   MFEM_ASSERT(m == m_total, "Constraint size mismatch.");
   MFEM_ASSERT(num_constraints <= m,
               "num_constraints should be at most m = " << m);

   if (num_constraints == 0) { return true; }

   Vector state(const_cast<double *>(x), ntdofs_loc);
   const MultiVector fields(state, problem.GetFieldSizes());
   Vector jacobian_values(jacobian, num_constraints * ntdofs_loc);
   for (int constraint = 0; constraint < num_constraints; constraint++)
   {
      Vector row(jacobian_values, constraint * ntdofs_loc, ntdofs_loc);
      MultiVector derivative(row, problem.GetFieldSizes());
      problem.EvalConstraintDerivative(idx_cons[constraint], fields,
                                       derivative);
      for (int field = 0; field < derivative.NumBlocks(); field++)
      {
         derivative[field].HostRead();
      }
   }

   return true;
}

bool HiopOptimizationProblem::get_vecdistrib_info(size_type global_n,
                                                  index_type *cols)
{
#ifdef MFEM_USE_MPI
   int nranks;
   MPI_Comm_size(comm, &nranks);

   size_type *sizes = new size_type[nranks];
   MPI_Allgather(&ntdofs_loc, 1, MPI_HIOP_SIZE_TYPE, sizes, 1,
                 MPI_HIOP_SIZE_TYPE, comm);
   cols[0] = 0;
   for (int r = 1; r <= nranks; r++)
   {
      cols[r] = sizes[r-1] + cols[r-1];
   }

   delete [] sizes;
   return true;
#else
   // Returning false means that Hiop runs in non-distributed mode.
   return false;
#endif
}

void HiopOptimizationProblem::solution_callback(hiop::hiopSolveStatus status,
                                                hiop::size_type n,
                                                const double *x,
                                                const double *z_L,
                                                const double *z_U,
                                                hiop::size_type m,
                                                const double *g,
                                                const double *lambda,
                                                double obj_value)
{
   auto hp = dynamic_cast<const HiOpProblem *>(&problem);
   if (!hp) { return; }
   hp->SolutionCallback(status, n, x, z_L, z_U, m, g, lambda, obj_value);
}

bool HiopOptimizationProblem::iterate_callback(int iter,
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
                                               int ls_trials)
{
   auto hp = dynamic_cast<const HiOpProblem *>(&problem);
   if (!hp) { return true; }
   return hp->IterateCallback(iter, obj_value, logbar_obj_value, n, x, z_L, z_U,
                              m_ineq, s, m, g, lambda, inf_pr, inf_du,
                              onenorm_pr_, mu, alpha_du, alpha_pr, ls_trials);
}

HiopNlpOptimizer::HiopNlpOptimizer() : OptimizationSolver()
{
#ifdef MFEM_USE_MPI
   // Set in case a serial driver uses a parallel MFEM build.
   comm = MPI_COMM_WORLD;
   int initialized, nret = MPI_Initialized(&initialized);
   MFEM_ASSERT(MPI_SUCCESS == nret, "Failure in calling MPI_Initialized!");
   if (!initialized)
   {
      nret = MPI_Init(NULL, NULL);
      MFEM_ASSERT(MPI_SUCCESS == nret, "Failure in calling MPI_Init!");
   }
#endif
}

#ifdef MFEM_USE_MPI
HiopNlpOptimizer::HiopNlpOptimizer(MPI_Comm comm_)
   : OptimizationSolver(comm_), comm(comm_) { }
#endif

void HiopNlpOptimizer::SetOptimizationProblem(const OptimizationProblem &prob)
{
   MFEM_VERIFY(prob.IsFinalized(), "OptimizationProblem must be finalized "
               "before being passed to HiOp.");
   height = width = prob.GetFieldSizes().Sum();

#ifdef MFEM_USE_MPI
   hiop_problem = std::make_unique<HiopOptimizationProblem>(comm, prob);
#else
   hiop_problem = std::make_unique<HiopOptimizationProblem>(prob);
#endif
   problem = &prob;
}

void HiopNlpOptimizer::Mult(const Vector &xt, Vector &x) const
{
   // validity check
   MFEM_VERIFY(problem != nullptr,
               "Unspecified OptimizationProblem that must be solved.");
   MFEM_VERIFY(problem->IsFinalized(), "OptimizationProblem must be finalized "
               "before being passed to HiOp.");
   MFEM_VERIFY(problem->GetVersion() == hiop_problem->GetVersion(),
               "OptimizationProblem has changed since being passed to HiOp. "
               "Call SetOptimizationProblem() again.");

   hiop_problem->setStartingPoint(xt);

   hiop::hiopNlpDenseConstraints hiopInstance(*hiop_problem);

   hiopInstance.options->SetNumericValue("rel_tolerance", rel_tol);
   hiopInstance.options->SetNumericValue("tolerance", abs_tol);
   hiopInstance.options->SetIntegerValue("max_iter", max_iter);

   hiopInstance.options->SetStringValue("fixed_var", "relax");
   hiopInstance.options->SetNumericValue("fixed_var_tolerance", 1e-20);
   hiopInstance.options->SetNumericValue("fixed_var_perturb", 1e-9);

   hiopInstance.options->SetNumericValue("mu0", 1e-1);

   // 0: no output; 3: not too much
   hiopInstance.options->SetIntegerValue("verbosity_level", print_level);

   // Use the IPM solver.
   hiop::hiopAlgFilterIPM solver(&hiopInstance);
   const hiop::hiopSolveStatus status = solver.run();
   final_norm = solver.getObjective();
   final_iter = solver.getNumIterations();

   if (status != hiop::Solve_Success && status != hiop::Solve_Success_RelTol)
   {
      converged = false;
      MFEM_WARNING("HIOP returned with a non-success status: " << status);
   }
   else { converged = true; }

   // Copy the final solution in x.
   solver.getSolution(x.HostWrite());
}

} // mfem namespace
#endif // MFEM_USE_HIOP
