//                 Parallel Anisotropic Refinement Miniapp
//
// Compile with: make p-aniso-refinement
//
// Sample runs: mpirun -np 4 p-aniso-refinement -rr 10 -no-vis
//              mpirun -np 4 p-aniso-refinement -rr 10 -no-vis -o 3 -t1 -t2 -t5 -t6 -t9
//
// Description: This miniapp demonstrates parallel anisotropic refinement of a
//              Cartesian hexahedral mesh. Each rank requests random refinement
//              directions on a current leaf. Promotion adds direction bits and
//              marks additional elements for refinement to resolve conflicts.
//              A parallel H1 discretization of -Delta u = 1 with homogeneous
//              Dirichlet conditions validates use of the resulting mesh.
//
//              Optional diagnostics check arbitrary true-vector continuity
//              (-t1), every prolongation column (-t2), Qp reproduction (-t5),
//              restriction/transpose identities (-t6), and an exact Qp diffusion
//              patch (-t9). All support positive finite element orders. The
//              patch uses its analytic nonzero source for orders greater than
//              one. Tests -t2 and -t5 can be expensive on large meshes; the
//              geometric overlap search is cached.
//
//              The independent continuity checker assumes Cartesian hex
//              geometry and gathers global mesh data. These are assumptions of
//              the optional diagnostics, not of the general refinement API.
//              Diagnostic helpers are defined in p-aniso-refinement.hpp.
//              Static condensation, partial assembly, and GLVis visualization
//              are also available. See ex1p for an introductory Poisson example.

#include "mfem.hpp"
#include "p-aniso-refinement.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>

using namespace std;
using namespace mfem;

int main(int argc, char *argv[])
{
   // 1. Initialize MPI and HYPRE.
   Mpi::Init();
   int num_procs = Mpi::WorldSize();
   int myid = Mpi::WorldRank();
   Hypre::Init();

   // 2. Parse command-line options.
   int nx = 2, ny = 2, nz = 2;
   int random_rounds = 20;
   int random_seed = 1;
   int serial_levels = 0;
   int order = 1;
   bool static_cond = false;
   bool pa = false;
   bool fa = false;
   const char *device_config = "cpu";
   bool visualization = true;
   bool algebraic_ceed = false;
   bool test1 = false, test2 = false, test5 = false;
   bool test6 = false, test9 = false;
#ifdef MFEM_USE_CUDSS
   bool cudss_solver = false;
#endif

   OptionsParser args(argc, argv);
   args.AddOption(&nx, "-nx", "--num-elements-x",
                  "Number of initial Cartesian elements in X.");
   args.AddOption(&ny, "-ny", "--num-elements-y",
                  "Number of initial Cartesian elements in Y.");
   args.AddOption(&nz, "-nz", "--num-elements-z",
                  "Number of initial Cartesian elements in Z.");
   args.AddOption(&random_rounds, "-rr", "--random-rounds",
                  "Random refinement rounds, one request per rank.");
   args.AddOption(&random_seed, "-rs", "--random-seed", "Random seed.");
   args.AddOption(&serial_levels, "-sr", "--serial-refinements",
                  "Initial serial uniform refinement levels.");
   args.AddOption(&order, "-o", "--order",
                  "Finite element order (polynomial degree) or -1 for"
                  " isoparametric space.");
   args.AddOption(&static_cond, "-sc", "--static-condensation", "-no-sc",
                  "--no-static-condensation", "Enable static condensation.");
   args.AddOption(&pa, "-pa", "--partial-assembly", "-no-pa",
                  "--no-partial-assembly", "Enable Partial Assembly.");
   args.AddOption(&fa, "-fa", "--full-assembly", "-no-fa",
                  "--no-full-assembly", "Enable Full Assembly.");
   args.AddOption(&device_config, "-d", "--device",
                  "Device configuration string, see Device::Configure().");
#ifdef MFEM_USE_CEED
   args.AddOption(&algebraic_ceed, "-a", "--algebraic",
                  "-no-a", "--no-algebraic",
                  "Use algebraic Ceed solver");
#endif
#ifdef MFEM_USE_CUDSS
   args.AddOption(&cudss_solver, "-cudss", "--cudss-solver", "-no-cudss",
                  "--no-cudss-solver", "Use the cuDSS Solver.");
#endif
   args.AddOption(&visualization, "-vis", "--visualization", "-no-vis",
                  "--no-visualization",
                  "Enable or disable GLVis visualization.");
   args.AddOption(&test1, "-t1", "--test-random-true-vectors",
                  "-no-t1", "--no-test-random-true-vectors",
                  "Check continuity of deterministic random true-DOF vectors.");
   args.AddOption(&test2, "-t2", "--test-prolongation-basis",
                  "-no-t2", "--no-test-prolongation-basis",
                  "Check every column of P for continuity; can be expensive.");
   args.AddOption(&test5, "-t5", "--test-qp-reproduction",
                  "-no-t5", "--no-test-qp-reproduction",
                  "Verify all tensor-product monomials through order p.");
   args.AddOption(&test6, "-t6", "--test-restriction-transpose",
                  "-no-t6", "--no-test-restriction-transpose",
                  "Check restriction, projection, ownership, and P^T identities.");
   args.AddOption(&test9, "-t9", "--test-exact-diffusion-patch",
                  "-no-t9", "--no-test-exact-diffusion-patch",
                  "Solve an exact Qp manufactured diffusion patch, including p > 1.");
   args.Parse();
   if (!args.Good())
   {
      if (myid == 0)
      {
         args.PrintUsage(cout);
      }
      return 1;
   }
   if (myid == 0)
   {
      args.PrintOptions(cout);
   }

   // 3. Enable hardware devices such as GPUs, and programming models such as
   //    CUDA, OCCA, RAJA and OpenMP based on command line options.
   Device device(device_config);
   if (myid == 0) { device.Print(); }

   // 4. Generate the same Cartesian hexahedral unit-cube mesh on all ranks.
   MFEM_VERIFY(nx > 0 && ny > 0 && nz > 0,
               "Cartesian element counts must be positive.");
   Mesh mesh = Mesh::MakeCartesian3D(nx, ny, nz, Element::HEXAHEDRON);
   int dim = mesh.Dimension();

   // 5. Promotion operates on an existing midpoint hexahedral NCMesh.
   MFEM_VERIFY(random_rounds >= 0 && serial_levels >= 0,
               "Refinement counts must be nonnegative.");
   mesh.EnsureNCMesh();
   for (int l = 0; l < serial_levels; l++) { mesh.UniformRefinement(); }

   // 6. Each rank requests a uniformly random current leaf and one of the
   // seven nonempty X/Y/Z masks. Promotion may add directions and neighbors.
   ParMesh pmesh(MPI_COMM_WORLD, mesh);
   mesh.Clear();
   std::mt19937 generator(static_cast<unsigned>(random_seed) + myid);
   std::uniform_int_distribution<int> types(Refinement::X, Refinement::XYZ);
   for (int round = 0; round < random_rounds; round++)
   {
      Array<Refinement> refs;
      if (pmesh.GetNE())
      {
         std::uniform_int_distribution<int> elements(0, pmesh.GetNE() - 1);
         const int element = elements(generator);
         refs.Append(Refinement(element, types(generator)));
      }
      MFEM_VERIFY(pmesh.PromoteAnisotropicRefinements(refs),
                  "Midpoint refinement promotion failed.");
      // nc_limit=0 avoids a subsequent, independently generated NC-limit batch.
      pmesh.GeneralRefinement(refs, 1, 0);
      const auto total = pmesh.GetGlobalNE();
      if (myid == 0)
      {
         cout << "Random refinement round " << round + 1
              << ": " << total << " elements" << endl;
      }
   }

   // 7. Define a parallel finite element space on the parallel mesh. Here we
   //    use continuous Lagrange finite elements of the specified order.
   //    - If order < 1, we instead use an isoparametric/isogeometric space.
   //    - If the mesh is simplicial and partial assembly is requested,
   //      we use the positive basis, which supports device execution.
   FiniteElementCollection *fec;
   auto basis_type = (pa && pmesh.IsSimplexMesh()) ?
                     BasisType::Positive : BasisType::GaussLobatto;
   if (order > 0)
   {
      fec = new H1_FECollection(order, dim, basis_type);
   }
   else if (pmesh.GetNodes())
   {
      fec = pmesh.GetNodes()->OwnFEC();
      if (myid == 0)
      {
         cout << "Using isoparametric FEs: " << fec->Name() << endl;
      }
   }
   else
   {
      fec = new H1_FECollection(order = 1, dim, basis_type);
   }
   ParFiniteElementSpace fespace(&pmesh, fec);
   HYPRE_BigInt size = fespace.GlobalTrueVSize();
   if (myid == 0)
   {
      cout << "Number of finite element unknowns: " << size << endl;
   }

   // Optional diagnostics use the final immutable mesh and scalar H1 space.
   // Construct the geometric overlap cache collectively only when requested.
   std::unique_ptr<H1ContinuityChecker> checker;
   if (test1 || test2 || test5 || test6 || test9)
   { checker.reset(new H1ContinuityChecker(fespace)); }
   if (test1)
   { RunArbitraryTrueVectorContinuityTest(fespace, *checker, random_seed); }
   if (test5)
   { RunTensorProductReproductionTest(fespace, *checker, order, dim); }
   if (test6)
   {
      RunRestrictionTransposeConsistencyTest(fespace, *checker,
                                             order, dim, random_seed);
   }

   // 8. Determine the list of true (i.e. parallel conforming) essential
   //    boundary dofs. In this miniapp, the boundary conditions are defined
   //    by marking all the external boundary attributes from the mesh as
   //    essential (Dirichlet) and converting them to a list of true dofs.
   Array<int> ess_tdof_list;
   if (pmesh.bdr_attributes.Size())
   {
      Array<int> ess_bdr(pmesh.bdr_attributes.Max());
      ess_bdr = 0;
      // Apply boundary conditions on all external boundaries:
      pmesh.MarkExternalBoundaries(ess_bdr);
      // Boundary conditions can also be applied based on named attributes:
      // pmesh.MarkNamedBoundaries(set_name, ess_bdr)

      fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);
   }

   // 9. Set up the parallel linear form b(.) which corresponds to the
   //    right-hand side of the FEM linear system, which in this case is
   //    (1,phi_i) where phi_i are the basis functions in fespace.
   ParLinearForm b(&fespace);
   ConstantCoefficient one(1.0);
   b.AddDomainIntegrator(new DomainLFIntegrator(one));
   b.Assemble();

   // 10. Define the solution vector x as a parallel finite element grid
   //     function corresponding to fespace. Initialize x with initial guess of
   //     zero, which satisfies the boundary conditions.
   ParGridFunction x(&fespace);
   x = 0.0;

   // 11. Set up the parallel bilinear form a(.,.) on the finite element space
   //     corresponding to the Laplacian operator -Delta, by adding the
   //     Diffusion domain integrator.
   ParBilinearForm a(&fespace);
   if (pa) { a.SetAssemblyLevel(AssemblyLevel::PARTIAL); }
   if (fa)
   {
      a.SetAssemblyLevel(AssemblyLevel::FULL);
      // Sort the matrix column indices when running on GPU or with OpenMP (i.e.
      // when Device::IsEnabled() returns true). This makes the results
      // bit-for-bit deterministic at the cost of somewhat longer run time.
      a.EnableSparseMatrixSorting(Device::IsEnabled());
   }
   a.AddDomainIntegrator(new DiffusionIntegrator(one));

   // 12. Assemble the parallel bilinear form and the corresponding linear
   //     system, applying any necessary transformations such as: parallel
   //     assembly, eliminating boundary conditions, applying conforming
   //     constraints for non-conforming AMR, static condensation, etc.
   if (static_cond) { a.EnableStaticCondensation(); }
   a.Assemble();

   OperatorPtr A;
   Vector B, X;
   a.FormLinearSystem(ess_tdof_list, x, b, A, X, B);

   // 13. Solve the linear system A X = B.
   //     * With full assembly, use the BoomerAMG preconditioner from hypre.
   //     * With partial assembly, use Jacobi smoothing, for now.
#ifdef MFEM_USE_CUDSS
   if (!pa && (Device::Allows(Backend::CUDA_MASK) && cudss_solver))
   {
      // Solve using a direct solver with cuDSS
      CuDSSSolver cudss_solver(MPI_COMM_WORLD);
      cudss_solver.SetMatrixSymType(
         CuDSSSolver::SYMMETRIC_POSITIVE_DEFINITE);
      cudss_solver.SetMatrixViewType(CuDSSSolver::UPPER);
      cudss_solver.SetOperator(*A);
      cudss_solver.Mult(B, X);
   }
   else
#endif
   {
      Solver *prec = NULL;
      if (pa)
      {
         if (UsesTensorBasis(fespace))
         {
            if (algebraic_ceed)
            {
               prec = new ceed::AlgebraicSolver(a, ess_tdof_list);
            }
            else
            {
               prec = new OperatorJacobiSmoother(a, ess_tdof_list);
            }
         }
      }
      else
      {
         prec = new HypreBoomerAMG;
      }
      CGSolver cg(MPI_COMM_WORLD);
      cg.SetRelTol(1e-12);
      cg.SetMaxIter(2000);
      cg.SetPrintLevel(1);
      if (prec)
      {
         cg.SetPreconditioner(*prec);
      }
      cg.SetOperator(*A);
      cg.Mult(B, X);
      delete prec;
   }

   // 14. Recover the parallel grid function corresponding to X. This is the
   //     local finite element solution on each processor.
   a.RecoverFEMSolution(X, b, x);

   if (test2) { RunProlongationBasisContinuityTest(fespace, *checker); }
   if (test9)
   {
      RunExactDiffusionPatchTest(fespace, ess_tdof_list, *checker,
                                 static_cond, order, dim);
   }

   // 15. Save the refined mesh and the solution in parallel. This output can
   //     be viewed later using GLVis: "glvis -np <np> -m mesh -g sol".
   {
      ostringstream mesh_name, sol_name;
      mesh_name << "mesh." << setfill('0') << setw(6) << myid;
      sol_name << "sol." << setfill('0') << setw(6) << myid;

      ofstream mesh_ofs(mesh_name.str().c_str());
      mesh_ofs.precision(8);
      pmesh.Print(mesh_ofs);

      ofstream sol_ofs(sol_name.str().c_str());
      sol_ofs.precision(8);
      x.Save(sol_ofs);
   }

   // 16. Send the solution by socket to a GLVis server.
   if (visualization)
   {
      char vishost[] = "localhost";
      int  visport   = 19916;
      socketstream sol_sock(vishost, visport);
      sol_sock << "parallel " << num_procs << " " << myid << "\n";
      sol_sock.precision(8);
      sol_sock << "solution\n" << pmesh << x << flush;
   }

   // 17. Free the used memory.
   checker.reset();
   if (order > 0) { delete fec; }

   MPI_Barrier(MPI_COMM_WORLD);

   return 0;
}
