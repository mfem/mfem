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
//
// Build with CMake using the samrai-advection-diffusion target with
// MFEM_USE_SAMRAI=ON (and MFEM_FETCH_TPLS=ON if SAMRAI is not already
// installed).
//
// Sample runs:
//
//   2D advection-diffusion equation using 3 levels of 2:1 refinement with the
//   coupling manager updating the MFEM mesh at each timestep:
//     mpirun -np 4 samrai-advection-diffusion
//
//   2D advection-diffusion equation using 3 levels of 2:1 refinement with the
//   coupling manager creating a new MFEM mesh at each timestep:
//     mpirun -np 4 samrai-advection-diffusion -new-mesh
//
//   2D advection-diffusion equation using 5 levels of 2:1 refinement with the
//   coupling manager updating the MFEM mesh at each timestep:
//     mpirun -np 4 samrai-advection-diffusion -i linadv_input_5levs.2d
//
//   2D advection-diffusion equation using 5 levels of 2:1 refinement with the
//   coupling manager creating a new MFEM mesh at each timestep:
//     mpirun -np 4 samrai-advection-diffusion -i linadv_input_5levs.2d -new-mesh
//
//   3D advection-diffusion equation using 3 levels of 2:1 refinement with the
//   coupling manager updating the MFEM mesh at each timestep:
//     mpirun -np 4 samrai-advection-diffusion -i linadv_input.3d
//
//   3D advection-diffusion equation using 3 levels of 2:1 refinement with the
//   coupling manager creating a new MFEM mesh at each timestep:
//     mpirun -np 4 samrai-advection-diffusion -i linadv_input.3d -new-mesh
//
//   2D advection-diffusion equation using 3 levels of 3:1 refinement with the
//   coupling manager creating a new MFEM mesh at each timestep:
//     mpirun -np 4 samrai-advection-diffusion -i linadv_input_3to1.2d -new-mesh
//
//   3D advection-diffusion equation using 3 levels of 3:1 refinement with the
//   coupling manager creating a new MFEM mesh at each timestep:
//     mpirun -np 4 samrai-advection-diffusion -i linadv_input_3to1.3d -new-mesh

#include "mfem.hpp"
#include <fstream>
#include <iostream>

#include "SAMRAICouplingManager.hpp"
#include "reconstruction.hpp"

// SAMRAI includes
#include "SAMRAI/SAMRAI_config.h"
#include "SAMRAI/appu/VisItDataWriter.h"
#include "SAMRAI/mesh/BergerRigoutsos.h"
#include "SAMRAI/geom/CartesianGridGeometry.h"
#include "SAMRAI/mesh/GriddingAlgorithm.h"
#include "SAMRAI/algs/HyperbolicLevelIntegrator.h"
#include "SAMRAI/mesh/CascadePartitioner.h"
#include "SAMRAI/hier/PatchHierarchy.h"
#include "SAMRAI/mesh/StandardTagAndInitialize.h"
#include "SAMRAI/algs/TimeRefinementIntegrator.h"
#include "SAMRAI/tbox/SAMRAIManager.h"
#include "SAMRAI/tbox/Database.h"
#include "SAMRAI/tbox/InputDatabase.h"
#include "SAMRAI/tbox/InputManager.h"
#include "SAMRAI/tbox/SAMRAI_MPI.h"
#include "samrai/LinAdv.h"

using namespace mfem;


/** After spatial discretization, the conduction model can be written as:
 *
 *     du/dt = M^{-1}(-Ku)
 *
 *  where u is the vector representing the temperature, M is the mass matrix,
 *  and K is the diffusion operator with scalar diffusivity \kappa
 *
 *  Class ConductionOperator represents the right-hand side of the above ODE.
 */
class ConductionOperator : public TimeDependentOperator
{
protected:
   Array<int> ess_tdof_list; // this list remains empty for pure Neumann b.c.

   std::unique_ptr<ParBilinearForm> M;
   std::unique_ptr<ParBilinearForm> K;

   HypreParMatrix Mmat, Kmat;
   std::unique_ptr<HypreParMatrix> Tmat; // T = M + dt K
   real_t current_dt;

   CGSolver M_solver; // Krylov solver for inverting the mass matrix M
   HypreSmoother M_prec;  // Preconditioner for the mass matrix M

   CGSolver T_solver; // Implicit solver for T = M + dt K
   HypreSmoother T_prec;  // Preconditioner for the implicit solver

   mutable Vector z; // auxiliary vector

public:
   ConductionOperator(ParFiniteElementSpace* fes, real_t kappa);

   /// Evaluate du/dt = -M^{-1} K u.
   void Mult(const Vector &u, Vector &du_dt) const override;
   /** Solve the Backward-Euler equation: k = f(u + dt*k, t), for the unknown k.
       This is the only requirement for high-order SDIRK implicit integration.*/
   void ImplicitSolve(const real_t dt, const Vector &u, Vector &k) override;
};

std::tuple<std::unique_ptr<ConductionOperator>,
    std::unique_ptr<ODESolver>>
    createConductionODESolver(ParFiniteElementSpace* fespace, const real_t kappa,
                              const int ode_solver_type, const bool solve_implicit_state)
{
   // Construct the conduction operator and select its implicit-solve convention.
   auto conduction = std::make_unique<ConductionOperator>(fespace, kappa);
   using ImplicitVariableType = ConductionOperator::ImplicitVariableType;
   ImplicitVariableType imp_var = solve_implicit_state ?
                                  ImplicitVariableType::STATE
                                  : ImplicitVariableType::SLOPE;

   // Select and initialize the MFEM time integrator.
   std::unique_ptr<ODESolver> solver = ODESolver::Select(ode_solver_type);
   solver->Init(*conduction);
   solver->SetImplicitVariableType(imp_var); // must come after ODESolver::Init

   return std::make_tuple(std::move(conduction), std::move(solver));
}



int main(int argc, char *argv[])
{
   Mpi::Init(argc, argv);
   Hypre::Init();

   const int precision = 8;
   std::cout.precision(precision);

   int ode_solver_type = 23;  // SDIRK33Solver
   real_t kappa = 1.0;

   bool visualization = true;
   int vis_steps = 5;
   bool solve_implicit_state = false;

   bool use_new_mesh = false;

   // Default SAMRAI input describes a two-dimensional advection problem.
   const char *samrai_input_file = "linadv_input.2d";

   // Parse command-line options.
   OptionsParser args(argc, argv);
   args.AddOption(&ode_solver_type, "-s", "--ode-solver",
                  ODESolver::Types.c_str());
   args.AddOption(&kappa, "-k", "--kappa",
                  "Diffusion coefficient.");
   args.AddOption(&solve_implicit_state, "-imp-state", "--implicit-state",
                  "-imp-slope", "--implicit-slope",
                  "Implicitly solve for stage state or slope.");
   args.AddOption(&visualization, "-vis", "--visualization", "-no-vis",
                  "--no-visualization",
                  "Enable or disable GLVis visualization.");
   args.AddOption(&vis_steps, "-vs", "--visualization-steps",
                  "Visualize every n-th timestep.");
   args.AddOption(&samrai_input_file, "-i", "--samrai-input",
                  "SAMRAI input file.");
   args.AddOption(&use_new_mesh, "-new-mesh", "--use-new-mesh",
                  "-updated-mesh", "--use-updated-mesh",
                  "Whether to use a new or updated MFEM mesh at each timestep");
   args.ParseCheck(std::cout);

   // Initialize SAMRAI with global communicator specified by MFEM
   SAMRAI::tbox::SAMRAI_MPI::init(mfem::GetGlobalMPI_Comm());
   SAMRAI::tbox::SAMRAIManager::initialize();
   SAMRAI::tbox::SAMRAIManager::startup();

   // Construct the SAMRAI hierarchy and advection integrator.

   // Read the selected SAMRAI input database.
   SAMRAI::tbox::InputManager::getManager()->parseInputFile(samrai_input_file);
   std::shared_ptr<SAMRAI::tbox::Database> input_db =
      SAMRAI::tbox::InputManager::getManager()->getInputDatabase();

   const SAMRAI::tbox::Dimension samrai_dim(
      static_cast<unsigned short>(input_db->getDatabase("Main")->getInteger("dim")));
   auto grid_geometry = std::make_shared<SAMRAI::geom::CartesianGridGeometry>(
                           samrai_dim, "CartesianGeometry", input_db->getDatabase("CartesianGeometry"));
   auto patch_hierarchy = std::make_shared<SAMRAI::hier::PatchHierarchy>(
                             "PatchHierarchy", grid_geometry, input_db->getDatabase("PatchHierarchy"));
   auto linadv_model = std::make_shared<LinAdv>("LinAdv", samrai_dim,
                                                input_db->getDatabase("LinAdv"), grid_geometry);
   auto hyp_level_integrator =
      std::make_shared<SAMRAI::algs::HyperbolicLevelIntegrator>(
         "HyperbolicLevelIntegrator", input_db->getDatabase("HyperbolicLevelIntegrator"),
         linadv_model.get(), true);
   auto error_detector = std::make_shared<SAMRAI::mesh::StandardTagAndInitialize>(
                            "StandardTagAndInitialize", hyp_level_integrator.get(),
                            input_db->getDatabase("StandardTagAndInitialize"));
   auto box_generator = std::make_shared<SAMRAI::mesh::BergerRigoutsos>(samrai_dim,
                                                                        input_db->getDatabase("BergerRigoutsos"));
   auto load_balancer = std::make_shared<SAMRAI::mesh::CascadePartitioner>
                        (samrai_dim,
                         "CascadePartitioner", input_db->getDatabase("LoadBalancer"));
   auto gridding_algorithm = std::make_shared<SAMRAI::mesh::GriddingAlgorithm>(
                                patch_hierarchy, "GriddingAlgorithm",
                                input_db->getDatabase("GriddingAlgorithm"), error_detector, box_generator,
                                load_balancer);
   auto samrai_time_integrator =
      std::make_unique<SAMRAI::algs::TimeRefinementIntegrator>(
         "TimeRefinementIntegrator", input_db->getDatabase("TimeRefinementIntegrator"),
         patch_hierarchy, hyp_level_integrator, gridding_algorithm);

   double dt = samrai_time_integrator->initializeHierarchy();
   const int samrai_position_id = linadv_model->getPositionId();
   const int samrai_state_id = linadv_model->getStateId();

   // Construct the MFEM representation of the SAMRAI hierarchy.

   // Create coupling manager with SAMRAI hierarchy
   SAMRAICouplingManager coupling_manager(
      samrai_time_integrator->getPatchHierarchy());

   // Create a field reconstructor for higher-order FE representations
   const real_t abs_tol = 0.0;
   const real_t rel_tol = 1e-8;
   Reconstructor reconstructor(abs_tol, rel_tol);

   // Transfer initial SAMRAI state (cell averages) to an MFEM grid function
   // (piecewise-constant representation)
   std::unique_ptr<ParGridFunction> uavg_gf;
   {
      std::vector<std::unique_ptr<ParGridFunction>> gfs =
                                                    coupling_manager.TransferToMFEM(samrai_position_id, {}, {samrai_state_id});
      uavg_gf = std::move(gfs[0]);
   }

   // Create an H1 MFEM grid function and obtain initial condition by
   // recontructing the higher-order finite element representation from the
   // cell average information (piecewise-constant representation)
   const int order = 1;
   H1_FECollection u_fecollection(order, coupling_manager.GetMesh().Dimension());
   std::unique_ptr<ParFiniteElementSpace> u_fespace =
      coupling_manager.CreateFESpace(&u_fecollection);
   auto u_gf = std::make_unique<ParGridFunction>(u_fespace.get());
   Vector u_dofs;
   if (Mpi::Root())
   {
      std::cout << "Number of initial MFEM temperature unknowns: "
                << u_fespace->GlobalTrueVSize() << std::endl;
   }
   reconstructor.Reconstruct(*uavg_gf, *u_gf, Reconstructor::UNCONSTRAINED_L2);

   // Set up the MFEM diffusion operator and time integrator.
   std::unique_ptr<ConductionOperator> conduction;
   std::unique_ptr<ODESolver> mfem_ode_solver;
   std::tie(conduction, mfem_ode_solver) =
      createConductionODESolver(u_fespace.get(), kappa, ode_solver_type,
                                solve_implicit_state);

   // Save the initial MFEM mesh and reconstructed temperature field.
   coupling_manager.GetMesh().Save("samrai-init.mesh", precision);
   u_gf->Save("samrai-init.gf", precision);
   if (Mpi::Root())
   {
      std::cout << "MFEM initial condition saved to: "
                << "samrai-init.mesh.*, samrai-init.gf.*" << std::endl;
   }


   // Optionally connect to GLVis and display the initial MFEM field.
   socketstream sout;
   if (visualization)
   {
      char vishost[] = "localhost";
      int  visport   = 19916;
      sout.open(vishost, visport);
      if (!sout)
      {
         if (Mpi::Root())
         {
            std::cout << "Unable to connect to GLVis server at "
                      << vishost << ':' << visport << std::endl;
            std::cout << "GLVis visualization disabled.\n";
         }
         visualization = false;
      }
      else
      {
         sout.precision(precision);
         sout << "parallel " << coupling_manager.GetMesh().GetNRanks() << " "
              << coupling_manager.GetMesh().GetMyRank() << "\n";
         sout << "solution\n" << coupling_manager.GetMesh() << *u_gf;
         sout << "pause\n";
         sout << std::flush;
         if (Mpi::Root())
         {
            std::cout << "GLVis visualization paused."
                      << " Press space (in the GLVis window) to resume it.\n";
         }
      }
   }

   // Advance the coupled SAMRAI advection and MFEM diffusion solutions.

   const double final_time = samrai_time_integrator->getEndTime();
   int ti = 1;
   bool last_step = false;
   double time = samrai_time_integrator->getIntegratorTime();
   while (time < final_time && samrai_time_integrator->stepsRemaining())
   {
      if (time + dt >=  final_time - 0.5*dt)
      {
         last_step = true;
      }

      // Advance advection and update the adaptive SAMRAI hierarchy.
      const double dt_new = samrai_time_integrator->advanceHierarchy(dt);

      // Rebuild or adapt the MFEM mesh, then transfer SAMRAI values.
      coupling_manager.SynchronizeMeshToHierarchy(use_new_mesh);
      u_fespace = coupling_manager.CreateFESpace(&u_fecollection);
      u_gf = std::make_unique<ParGridFunction>(u_fespace.get());
      {
         std::vector<std::unique_ptr<ParGridFunction>> gfs =
                                                       coupling_manager.TransferToMFEM(samrai_position_id, {}, {samrai_state_id});
         uavg_gf = std::move(gfs[0]);
      }
      reconstructor.Reconstruct(*uavg_gf, *u_gf, Reconstructor::UNCONSTRAINED_L2);
      std::tie(conduction, mfem_ode_solver) =
         createConductionODESolver(u_fespace.get(), kappa, ode_solver_type,
                                   solve_implicit_state);

      // Advance diffusion from the transfered field on the current MFEM mesh.
      u_gf->GetTrueDofs(u_dofs);
      mfem_ode_solver->Step(u_dofs, time, dt);
      u_gf->SetFromTrueDofs(u_dofs);

      // Transfer the updated MFEM field to SAMRAI cell averages.
      std::pair<int, ParGridFunction&> u_fields = {samrai_state_id, *u_gf};
      coupling_manager.TransferToSAMRAI({}, {u_fields});

      // Update covered coarser-level cells with data on finer cells.
      linadv_model->updateStateOnCoarserLevels(patch_hierarchy);

      if (last_step || (ti % vis_steps) == 0)
      {
         if (Mpi::Root())
            std::cout << "step " << ti << ", t = " << time
                      << ", MFEM unknowns: " << u_fespace->GlobalTrueVSize()
                      << std::endl;

         if (visualization)
         {
            sout << "parallel " << coupling_manager.GetMesh().GetNRanks() << " "
                 << coupling_manager.GetMesh().GetMyRank() << "\n";
            sout << "solution\n" << coupling_manager.GetMesh() << *u_gf << std::flush;
         }
      }

      ti++;
      dt = dt_new;

      if (last_step)
      {
         break;
      }
   }

   // Save the final MFEM mesh and temperature field.
   coupling_manager.GetMesh().Save("samrai-final.mesh", precision);
   u_gf->Save("samrai-final.gf", precision);
   if (Mpi::Root())
   {
      std::cout << "\nMFEM final solution saved to: "
                << "samrai-final.mesh.*, samrai-final.gf.*" << std::endl;
   }

   SAMRAI::tbox::SAMRAIManager::shutdown();
   SAMRAI::tbox::SAMRAIManager::finalize();
   SAMRAI::tbox::SAMRAI_MPI::finalize();

   return 0;
}

ConductionOperator::ConductionOperator(ParFiniteElementSpace *fespace,
                                       real_t kappa) : TimeDependentOperator(fespace->GetTrueVSize(), (real_t) 0.0),
   current_dt(0.0), M_solver(fespace->GetComm()), T_solver(fespace->GetComm()),
   z(height)
{
   const real_t rel_tol = 1e-8;

   M = std::make_unique<ParBilinearForm>(fespace);
   M->AddDomainIntegrator(new MassIntegrator());
   M->Assemble(0);
   M->FormSystemMatrix(ess_tdof_list, Mmat);

   M_solver.iterative_mode = false;
   M_solver.SetRelTol(rel_tol);
   M_solver.SetAbsTol(0.0);
   M_solver.SetMaxIter(30);
   M_solver.SetPrintLevel(0);
   M_prec.SetType(HypreSmoother::Jacobi);
   M_solver.SetPreconditioner(M_prec);
   M_solver.SetOperator(Mmat);

   K = std::make_unique<ParBilinearForm>(fespace);
   ConstantCoefficient kappa_coeff(kappa);
   K->AddDomainIntegrator(new DiffusionIntegrator(kappa_coeff));
   K->Assemble(0);
   K->FormSystemMatrix(ess_tdof_list, Kmat);

   T_solver.iterative_mode = false;
   T_solver.SetRelTol(rel_tol);
   T_solver.SetAbsTol(0.0);
   T_solver.SetMaxIter(1000);
   T_solver.SetPrintLevel(0);
   T_solver.SetPreconditioner(T_prec);
}

void ConductionOperator::Mult(const Vector &u, Vector &du_dt) const
{
   // Compute:
   //    du_dt = M^{-1}*-Ku
   // for du_dt, where K is linearized by using u from the previous timestep
   Kmat.Mult(u, z);
   z.Neg(); // z = -z
   M_solver.Mult(z, du_dt);
}

void ConductionOperator::ImplicitSolve(const real_t dt,
                                       const Vector &u, Vector &k)
{
   // Solve the equation:
   //    M*k = -K(u + dt*k) for k = du/dt, if solving for stage-slope
   // or
   //    M*k = -dt*K(k) + M*u for k = u_s, if solving for stage-state
   // where K is linearized by using u from the previous timestep, and
   // the stage-state and slope relation: du/dt = (u_s - u)/dt.
   Tmat = std::unique_ptr<HypreParMatrix>(Add(1.0, Mmat, dt, Kmat));
   T_solver.SetOperator(*Tmat);

   // Construct current right-hand side for stage state vs. slope solve
   if (ImplicitVarTypeIsState())
   {
      // k, on return, is the stage value u_s
      Mmat.Mult(u, z);
   }
   else
   {
      // k, on return, is the stage slope du/dt
      Kmat.Mult(u, z);
      z.Neg();
   }
   T_solver.Mult(z, k);
}
