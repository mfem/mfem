// Linear elasticity topology optimization: minimize compliance subject to a
// volume constraint.  Baseline for ElastMaxDisp: same mesh, load, material,
// filter, fixed solid region and volume measure, so the designs of the two
// drivers can be compared directly.
//
//    min_ρ   c(ρ~) = ∫ f · u dx
//    s.t.    (r_f^2 K + M) ρ~ = M_fc ρ                       (PDE filter)
//            ρ~ = 1 on Γ_s,   ρ~ = 0 on ∂Ω \ Γ_D
//            -div(E(ρ~) C0 : ε(u)) = f,   u = 0 on Γ_D       (cantilever)
//            V(ρ~) = ∫_{design} ρ~ dx / |design| ≤ V*
//            0 ≤ ρ ≤ 1
//
// Γ_s is the outline of the fixed solid elements under the load.  With ρ = 1
// inside, ρ~ = 1 on Γ_s makes ρ~ exactly 1 in the whole fixed solid.
//
// c = ∫ E(ρ~) ε(u):C0:ε(u) is self-adjoint:
//    dc/dρ~ = −∫ E'(ρ~) ε(u):C0:ε(u) ψ_i dx                  (no adjoint solve)
// MMA minimizes c / c_0 (c_0: initial design); the logged c is not normalized.
//
// Displacement measures, logged only (they do not enter the optimization):
//    maxU  = max |u| over all nodes,
//    maxUs = max |u| over the solid nodes, ρ~ >= 0.5,
//    maxUw = max ρ~^{p/2} |u| = sqrt(max w),  w = ρ~^p |u|^2 (p the SIMP
//            exponent), the quantity ElastMaxDisp bounds by u_max.
//
// To compare with ElastMaxDisp at equal material, pass its final volume as -vf.
//
// Sample run:  mpirun -np 8 ./ElastMinComp
//              mpirun -np 8 ./ElastMinComp -vf 0.35 -mi 300
//              mpirun -np 8 ./ElastMinComp -vf 0.35 -mi 300 -pv -pvi 20

#include "mfem.hpp"
#include "ElastStateConstraint.hpp"
#include "qoi.hpp"
#include "../../mma/MMA_MFEM.hpp"
#include "../../linear_elasticity_solver.hpp"
#include "../../diffusion_mass_solver.hpp"
#include <memory>
#include <fstream>
#include <sstream>

using namespace std;
using namespace mfem;

real_t DistToLoad(const Vector &x);
void bodyload(const Vector &x, Vector &f);
bool InSolidRegion(const Vector &x);

int main(int argc, char *argv[])
{
    Mpi::Init();
    int num_procs = Mpi::WorldSize();
    int myid = Mpi::WorldRank();
    Hypre::Init();

    // Timer
    double init_time = MPI_Wtime();

    // 1. Options.
    int    ref_levels   = 5;
    int    order        = 2;
    real_t r_f          = 0.03;       // min filter length
    real_t vol_fraction = 0.5;        // V*: max volume fraction; also the initial design
                                      // (mean, +/- 0.05 random perturbation)
    const int seed      = 0;          // random perturbation of the initial design
    int    max_it       = 200;
    real_t tol          = 1e-3;       // stopping tol on iteration error
    real_t move         = 0.1;        // MMA move limit

    bool visualization = false;
    bool paraview      = false;
    int  paraview_interval = 0;       // intermediate output interval; 0 disables it

    const real_t E_min    = 1e-6;     // SIMP void stiffness
    const real_t E_max    = 1.0;      // SIMP max stiffness
    const real_t exponent = 3.0;      // SIMP exponent
    const real_t nu       = 0.3;      // Poisson ratio

    OptionsParser args(argc, argv);
    args.AddOption(&ref_levels, "-r", "--refine", "uniform refinement levels");
    args.AddOption(&order, "-o", "--order", "finite element order");
    args.AddOption(&r_f, "-rf", "--r_fwidth", "min filter width");
    args.AddOption(&vol_fraction, "-vf", "--volume-fraction", "maximum volume fraction");
    args.AddOption(&max_it, "-mi", "--max-it", "max optimization iterations");
    args.AddOption(&tol, "-tol", "--tol", "stopping tol on max design change");
    args.AddOption(&move, "-mv", "--move", "MMA move limit");
    args.AddOption(&paraview, "-pv", "--paraview", "-no-pv", "--no-paraview",
                    "store solution in paraview");
    args.AddOption(&paraview_interval, "-pvi", "--paraview-interval",
                    "write ParaView fields every N optimization iterations; 0 disables intermediate output");
    args.AddOption(&visualization, "-vis", "--visualization",
                    "-no-vis", "--no-visualization", "enable GLVis visualization");
    args.Parse();
    if (!args.Good())
    {
        if (myid == 0) { args.PrintUsage(cout); }
        return 1;
    }
    if (myid == 0) { args.PrintOptions(cout); }
    MFEM_VERIFY(paraview_interval >= 0,
                "ParaView output interval must be nonnegative.");
    MFEM_VERIFY(vol_fraction > 0.0 && vol_fraction <= 1.0,
                "volume fraction must be in (0, 1].");

    // 2. Build the mesh: 3 x 1 cantilever, clamped at x = 0 (attribute 4),
    //    downward load on a small disk near the free end (see DistToLoad).
    Mesh mesh = Mesh::MakeCartesian2D(3, 1, Element::QUADRILATERAL, true, 3.0, 1.0);
    const int dim = mesh.Dimension();
    const int clamp_attr = 4;

    // 3. Refine the mesh and construct pmesh
    for (int l = 0; l < ref_levels; l++)
    {
        mesh.UniformRefinement();
    }

    // Element attributes: design_attr (1) everywhere except the elements
    // under the load, which get solid_attr (2) and are fixed solid (rho = 1).
    // Γ_s: the faces between the two get interior boundary elements with
    // attribute solid_bdr_attr, used as an essential boundary by the filter.
    const int design_attr = 1, solid_attr = 2;
    const int solid_bdr_attr = mesh.bdr_attributes.Max() + 1;
    int n_solid_bdr = 0;
    {
        Vector xc(dim);
        for (int e = 0; e < mesh.GetNE(); e++)
        {
            mesh.GetElementCenter(e, xc);
            mesh.SetAttribute(e, InSolidRegion(xc) ? solid_attr : design_attr);
        }
        for (int f = 0; f < mesh.GetNumFaces(); f++)
        {
            int e1, e2;
            mesh.GetFaceElements(f, &e1, &e2);
            if (e2 < 0 || mesh.GetAttribute(e1) == mesh.GetAttribute(e2)) { continue; }
            Array<int> v;
            mesh.GetFaceVertices(f, v);
            mesh.AddBdrSegment(v[0], v[1], solid_bdr_attr);
            n_solid_bdr++;
        }
        mesh.FinalizeTopology();
        mesh.Finalize();
        mesh.SetAttributes();
    }
    ParMesh pmesh(MPI_COMM_WORLD, mesh);
    mesh.Clear();

    // 4. Define finite element collections and spaces
    //    u: vector space;  w, |u|: scalar space on the same collection
    H1_FECollection state_fec(order, dim);
    H1_FECollection filter_fec(order, dim);
    L2_FECollection control_fec(order-1, dim, BasisType::GaussLobatto);

    ParFiniteElementSpace disp_fes(&pmesh, &state_fec, dim, Ordering::byNODES);
    ParFiniteElementSpace scalar_fes(&pmesh, &state_fec);
    ParFiniteElementSpace filter_fes(&pmesh, &filter_fec);
    ParFiniteElementSpace control_fes(&pmesh, &control_fec);

    // Printing all true dofs.
    HYPRE_BigInt disp_size   = disp_fes.GlobalTrueVSize();
    HYPRE_BigInt filter_size = filter_fes.GlobalTrueVSize();
    HYPRE_BigInt design_size = control_fes.GlobalTrueVSize();
    if (myid == 0)
    {
        cout << "\ndisplacement dofs = " << disp_size
             << ",  filter dofs = " << filter_size
             << ",  design dofs = " << design_size << endl;
    }

    // 5. Initialize all the grid functions and coefficients
    ParGridFunction rho(&control_fes);
    ParGridFunction rho_filter(&filter_fes);
    ParGridFunction u(&disp_fes);         // displacement
    ParGridFunction w(&scalar_fes);       // w = ρ~^p |u|^2 at the nodes (output only)
    ParGridFunction umag(&scalar_fes);    // |u| at the nodes (GLVis only)

    rho.Randomize(seed);
    rho -= 0.5;
    rho *= 0.1;
    rho += vol_fraction;
    for (int i = 0; i < rho.Size(); i++)  // stay inside the MMA box [0, 1]
    {
        rho(i) = std::min(std::max(rho(i), real_t(0)), real_t(1));
    }
    rho_filter = vol_fraction;
    u = 0.0;  w = 0.0;  umag = 0.0;

    ConstantCoefficient one_cf(1.0);
    GridFunctionCoefficient rho_cf(&rho);
    GridFunctionCoefficient rho_filter_cf(&rho_filter);

    // SIMP stiffness: E(rho~) = E_min + rho~^p (E_max - E_min)
    SIMPCoefficient simp_cf(&rho_filter, E_min, E_max, exponent);              // E(rho~)
    SIMPGradCoefficient simp_grad_cf(&rho_filter, E_min, E_max, exponent);     // E'(rho~)

    // 6. Construct the solvers.
    // 6a. Linear elasticity solver (clamp x = 0, all components).
    StrainCrossCoefficient psi0_cf(&u, &u, nu);               // ε(u):C0:ε(u)
    ConstantCoefficient lambda0_cf(psi0_cf.GetLambda0()), mu0_cf(psi0_cf.GetMu0());
    ProductCoefficient lambda_simp_cf(simp_cf, lambda0_cf);   // E(rho~) λ0
    ProductCoefficient mu_simp_cf(simp_cf, mu0_cf);           // E(rho~) μ0
    VectorFunctionCoefficient force(dim, bodyload);

    LinearElasticitySolver elast(disp_fes);
    for (int a = 0; a < pmesh.attributes.Size(); a++)
    {
        elast.AddVolumeLoad(pmesh.attributes[a], force);
    }
    elast.SetLambda(lambda_simp_cf);
    elast.SetMu(mu_simp_cf);
    elast.AddBoundaryID(clamp_attr);
    elast.SetPreconditionerType(LinearElasticitySolver::PreconditionerType::LORMonolithicAMG);
    elast.SetMonolithicLOROrdering(Ordering::byVDIM);
    elast.SetPrintLevel(0);
    elast.SetRelTol(1e-12);
    elast.SetAbsTol(1e-16);
    elast.SetMaxIter(4000);

    // c = ∫ E(rho~) ε(u):C0:ε(u) and dc/drho~ = −∫ E'(rho~) ε(u):C0:ε(u) ψ_i, both
    // integrated with the ElasticityIntegrator rule (2 * OrderGrad) so that they
    // are the energy and the derivative of the assembled K(rho~).  c is the sum of
    // its linear form against the H1 filter basis, whose functions sum to one.
    ProductCoefficient energy_cf(simp_cf, psi0_cf);             // E(rho~) psi0(u)
    ProductCoefficient denergy_cf(simp_grad_cf, psi0_cf);       // E'(rho~) psi0(u)
    ElementTransformation *T0 = disp_fes.GetElementTransformation(0);
    const IntegrationRule &sens_ir =
        IntRules.Get(T0->GetGeometryType(), 2 * T0->OrderGrad(disp_fes.GetTypicalFE()));

    auto eval_compliance = [&]()
    {
        ParLinearForm lf(&filter_fes);
        lf.AddDomainIntegrator(new DomainLFIntegrator(energy_cf, &sens_ir));
        lf.Assemble();
        std::unique_ptr<HypreParVector> lf_tv(lf.ParallelAssemble());
        real_t loc = lf_tv->Sum(), val;
        MPI_Allreduce(&loc, &val, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM, MPI_COMM_WORLD);
        return val;
    };
    auto compliance_grad = [&](Vector &dcdrho_tilde)
    {
        ParLinearForm lf(&filter_fes);
        lf.AddDomainIntegrator(new DomainLFIntegrator(denergy_cf, &sens_ir));
        lf.Assemble();
        std::unique_ptr<HypreParVector> lf_tv(lf.ParallelAssemble());
        dcdrho_tilde = *lf_tv;
        dcdrho_tilde.Neg();
    };

    // 6b. Min length scale filter solver:  rho~ = 0 on the non-clamped boundary
    //     and rho~ = 1 on Γ_s, applied as
    //         rho~ = F0 rho + rho~_g,
    //     F0: filter with zero data on both boundaries, rho~_g: solution for
    //     rho = 0 with the data above.  drho~/drho = F0, so MultTranspose is the
    //     exact transpose.  The nonzero data must not go through filter.Mult:
    //     DiffusionMassSolver::Mult sets the boundary values but does not move
    //     them to the interior right-hand side; DiffusionMassSolver::Solve does.
    PDEFilter filter(control_fes, filter_fes);
    filter.SetFilterRadius(r_f);
    DiffusionMassSolver &filter_solver = filter.GetSolver();
    auto add_zero_bdr = [&]()
    {
        for (int a = 1; a <= pmesh.bdr_attributes.Max(); a++)
        {
            if (a != clamp_attr && a != solid_bdr_attr) { filter_solver.AddBoundaryID(a); }
        }
    };
    Vector rho_filter_g(filter_fes.GetTrueVSize());
    rho_filter_g = 0.0;
    if (n_solid_bdr > 0)
    {
        ParGridFunction g(&filter_fes);
        add_zero_bdr();
        filter_solver.Boundary().Add(solid_bdr_attr, 1.0);
        filter_solver.Solve(g);
        g.GetTrueDofs(rho_filter_g);

        filter_solver.ClearBoundaryConditions();
        filter_solver.AddBoundaryID(solid_bdr_attr);
    }
    add_zero_bdr();
    filter.Assemble();

    auto apply_filter = [&](const Vector &x, Vector &y)
    {
        filter.Mult(x, y);
        y += rho_filter_g;
    };

    // 6c. Fixed-solid control dofs (as in ../topopt_maxlen/ElastTopOpt_3d.cpp):
    //     every control dof of a solid_attr element is pinned to rho = 1.  MMA
    //     needs a nonzero interval, so these get [1 − gap/2, 1 + gap/2] and are
    //     reset to exactly 1 after every update.
    Array<int> passive_tdofs;
    {
        ParGridFunction solid_mark(&control_fes);
        solid_mark = 0.0;
        Array<int> edofs;
        for (int e = 0; e < pmesh.GetNE(); e++)
        {
            if (pmesh.GetAttribute(e) != solid_attr) { continue; }
            control_fes.GetElementDofs(e, edofs);
            for (int k = 0; k < edofs.Size(); k++)
            {
                solid_mark(edofs[k] < 0 ? -1 - edofs[k] : edofs[k]) = 1.0;
            }
        }
        Vector solid_tv;
        solid_mark.GetTrueDofs(solid_tv);
        for (int t = 0; t < solid_tv.Size(); t++)
        {
            if (solid_tv(t) > 0.5) { passive_tdofs.Append(t); }
        }
    }
    {
        int loc = passive_tdofs.Size(), glob;
        MPI_Allreduce(&loc, &glob, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if (myid == 0) { cout << "fixed-solid control dofs = " << glob << endl; }
    }
    const real_t passive_bound_gap = 1e-4;
    auto pin_solid = [&](Vector &v) { for (int t : passive_tdofs) { v[t] = 1.0; } };

    // 7. Construct the quantity of interest objects
    // volume of rho~ over the design region only (the fixed solid neither
    // spends nor dilutes it), as in ElastMaxDisp:  V / V* − 1 ≤ 0,
    // V = ∫_{design} rho~ / |design|
    Array<int> design_marker(pmesh.attributes.Max());
    design_marker = 0;
    design_marker[design_attr - 1] = 1;
    VolumeResidual vol_qoi(MPI_COMM_WORLD, &filter_fes, &rho_filter_cf, &one_cf,
                           vol_fraction, &design_marker);

    // displacement measures (output only), computed by ElastMaxDisp's constraint
    // class.  Its slack α and bound u_max only enter G and its gradients, which
    // are not used here, so α = 0 and u_max = 1 are placeholders.
    ParGridFunction alpha_unused(&scalar_fes);
    alpha_unused = 0.0;
    MaxDispResidual disp_measure(u, alpha_unused, 1.0, &rho_filter, exponent);
    real_t maxU = 0.0, maxUs = 0.0, maxUw = 0.0;
    auto update_disp = [&]()
    {
        disp_measure.Update();
        maxU  = disp_measure.MaxDisp();
        maxUs = disp_measure.MaxSolidDisp();
        const Vector &w_tv = disp_measure.GetWeightedNorm2();
        w.SetFromTrueDofs(w_tv);
        real_t loc = w_tv.Size() > 0 ? w_tv.Max() : 0.0, glob;
        MPI_Allreduce(&loc, &glob, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX, MPI_COMM_WORLD);
        maxUw = std::sqrt(glob);
    };

    // 8. MMA optimizer and its per-iteration work vectors.
    const int n = control_fes.GetTrueVSize();
    const int num_con = 1;                          // constraint: volume

    Vector rho_tv(n), rho_old(n);
    Vector rho_filter_tv(filter_fes.GetTrueVSize());
    rho.GetTrueDofs(rho_tv);
    pin_solid(rho_tv);
    rho.SetFromTrueDofs(rho_tv);

    // reference compliance c_0 of the initial design
    apply_filter(rho_tv, rho_filter_tv);
    rho_filter.SetFromTrueDofs(rho_filter_tv);
    elast.SetNeedsAssembly();
    elast.Solve(u);
    const real_t c0 = eval_compliance();
    if (myid == 0) { cout << "initial design: compliance c_0 = " << c0 << endl; }

    Vector x_local(rho_tv);
    Vector a(num_con), c(num_con), d(num_con);
    a = 0.0; c = 1000.0; d = 0.0;
    mfem_mma::MMAOptimizerParallel mma(MPI_COMM_WORLD, n, num_con, x_local, a, c, d);

    Vector df0dx(n);                                // objective gradient  d(c/c_0)/drho
    Vector dc_tilde(filter_fes.GetTrueVSize());     // d(c/c_0)/drho~
    Vector fival(num_con);
    Vector dgdx(n);                                 // volume gradient  d(V/V*)/drho
    Vector dvol_tilde(filter_fes.GetTrueVSize());   // d(V/V*)/drho~
    Vector x_min(n), x_max(n);

    // 9. Visualizations
    // 9a. GLVis
    char vishost[] = "localhost";  int visport = 19916;
    socketstream sout_filter, sout_disp;

    // |u| at the nodes from the current displacement
    auto update_umag = [&]()
    {
        Vector u_tv, n2;
        u.GetTrueDofs(u_tv);
        NodalDispNorm2(u_tv, dim, n2);
        for (int j = 0; j < n2.Size(); j++) { n2[j] = std::sqrt(n2[j]); }
        umag.SetFromTrueDofs(n2);
    };

    if (visualization) {
        sout_filter.open(vishost, visport);
        sout_filter.precision(8);

        sout_filter << "parallel " << num_procs << " " << myid << "\n"
            << "solution\n" << pmesh << rho_filter
            << "window_title 'Filtered density rho~'\n"
            << "window_geometry 0 0 700 600\n"
            << "colorbar_numberformat '%.2f'\n"
            << "keys Rjlc\n" << flush;

        sout_disp.open(vishost, visport);
        sout_disp.precision(8);

        update_umag();
        sout_disp << "parallel " << num_procs << " " << myid << "\n"
            << "solution\n" << pmesh << umag
            << "window_title 'Displacement magnitude |u|'\n"
            << "window_geometry 710 0 700 600\n"
            << "colorbar_numberformat '%.2f'\n"
            << "keys Rjlc\n" << flush;
    }

    // 9b. Paraview
    std::ostringstream run_tag;
    run_tag << "elastmincomp_vf" << vol_fraction;
    ParaViewDataCollection paraview_dc(run_tag.str(), &pmesh);

    if (paraview) {
        paraview_dc.SetPrefixPath("ParaView");
        paraview_dc.SetLevelsOfDetail(order);
        paraview_dc.SetDataFormat(VTKFormat::BINARY);
        paraview_dc.SetHighOrderOutput(true);
        paraview_dc.RegisterField("rho", &rho);
        paraview_dc.RegisterField("rho_filter", &rho_filter);
        paraview_dc.RegisterField("displacement", &u);
        paraview_dc.RegisterField("w", &w);
    }

    // 9c. Initialization block runtime.
    double init_block_time = MPI_Wtime() - init_time;
    if (myid == 0)
    {
        mfem::out << "\nInitialization block runtime: " << fixed << setprecision(4)
                  << init_block_time << " s\n";
    }

    // 9d. CSV convergence log.
    std::ofstream csv;
    if (myid == 0)
    {
        csv.open("convergence_elastmincomp.csv");
        csv << "it,comp,volume,fival,maxU,maxUs,maxUw,iterErr,iter_time\n";
    }

    // 10. Optimization loop.
    real_t iterationError = 1.0;

    double opt_start_time = MPI_Wtime();

    int it = 1;

    for (; it <= max_it && iterationError > tol; it++)
    {
        double iter_start_time = MPI_Wtime() - opt_start_time;

        // (1) forward filter:  (r_f^2 K + M) ρ~ = M_fc ρ,  ρ~ = 1 on Γ_s
        rho.GetTrueDofs(rho_tv);
        pin_solid(rho_tv);
        apply_filter(rho_tv, rho_filter_tv);
        rho_filter.SetFromTrueDofs(rho_filter_tv);

        // (2) objective and gradient:
        //     forward:  K(ρ~) u = f,   u = 0 on Γ_D
        //     c       = ∫ E(ρ~) ε(u):C0:ε(u),   dc/drho~ = −∫ E'(ρ~) ε(u):C0:ε(u) ψ_i
        //     MMA objective c / c_0;  d(c/c_0)/drho = M_fc^T (r_f^2 K + M)^{-1} dc/drho~ / c_0
        double elast_runtime = MPI_Wtime();
        elast.SetNeedsAssembly();   // K(ρ~) changes every iteration
        elast.Solve(u);
        elast_runtime = MPI_Wtime() - elast_runtime;

        const real_t comp = eval_compliance();
        const real_t obj  = comp / c0;                       // MMA objective
        compliance_grad(dc_tilde);
        dc_tilde /= c0;
        filter.MultTranspose(dc_tilde, df0dx);

        // (3) volume constraint and gradient:  V / V* − 1 ≤ 0
        const real_t vol_ratio = vol_qoi.Eval();             // V / V*
        const real_t vol = vol_ratio * vol_fraction;         // volume fraction
        fival(0) = vol_ratio - 1.0;
        vol_qoi.GetGrad(dvol_tilde);
        filter.MultTranspose(dvol_tilde, dgdx);

        update_disp();              // maxU, maxUs, maxUw and the w field (output only)

        // intermediate ParaView output, written before the MMA update so that
        // rho, rho~, u, w all belong to the same (current) design
        if (paraview && paraview_interval > 0 && it % paraview_interval == 0)
        {
            paraview_dc.SetCycle(it);
            paraview_dc.SetTime(it);
            paraview_dc.Save();
        }

        // (4) box constraints:  rho ∈ [0,1]  (move limits)
        for (int i = 0; i < n; i++)
        {
            x_min[i] = std::max(real_t(0), rho_tv[i] - move);
            x_max[i] = std::min(real_t(1), rho_tv[i] + move);
        }
        for (int t : passive_tdofs)      // fixed solid: nonzero interval around 1
        {
            x_min[t] = 1.0 - 0.5 * passive_bound_gap;
            x_max[t] = 1.0 + 0.5 * passive_bound_gap;
        }

        // (5) MMA update
        x_local = rho_tv;
        rho_old = rho_tv;

        double mma_runtime = MPI_Wtime();
        mma.Update(x_local, df0dx, obj, fival, &dgdx, x_min, x_max);
        mma_runtime = MPI_Wtime() - mma_runtime;
        pin_solid(x_local);
        rho.SetFromTrueDofs(x_local);

        // measure iteration error
        ParGridFunction rho_old_gf(&control_fes);
        rho_old_gf.SetFromTrueDofs(rho_old);
        iterationError = rho_old_gf.ComputeL1Error(rho_cf);

        double iter_end_time = MPI_Wtime() - opt_start_time;
        double iter_runtime  = iter_end_time - iter_start_time;
        double elapsed_time  = MPI_Wtime() - init_time;   // includes the setup block

        if (myid == 0)
        {
            const int cw = 14;              // column width
            mfem::out << "\niteration " << it << '\n' << left
                    << setw(cw) << "comp"
                    << setw(cw) << "volume"
                    << setw(cw) << "fival"
                    << setw(cw) << "maxU"
                    << setw(cw) << "maxUs"
                    << setw(cw) << "maxUw"
                    << setw(cw) << "iterErr" << '\n'
                    << string(7*cw, '=') << '\n'
                    << scientific << setprecision(4) << setw(cw) << comp
                    << fixed      << setprecision(4) << setw(cw) << vol
                    << scientific << setprecision(3) << setw(cw) << fival(0)
                    << fixed      << setprecision(4) << setw(cw) << maxU
                    <<                                  setw(cw) << maxUs
                    <<                                  setw(cw) << maxUw
                    << scientific << setprecision(4) << setw(cw) << iterationError << "\n\n";

            // runtime outputs
            const int lw = 18;              // label width
            mfem::out << fixed << setprecision(2) << left
                    << setw(lw) << "elasticity solve" << right << setw(8) << elast_runtime << " s\n" << left
                    << setw(lw) << "MMA update"       << right << setw(8) << mma_runtime   << " s\n" << left
                    << setw(lw) << "iteration"        << right << setw(8) << iter_runtime  << " s\n" << left
                    << setw(lw) << "total elapsed"    << right << setw(8) << elapsed_time  << " s   "
                    << setprecision(0) << floor(elapsed_time/3600) << "h "
                    << fmod(floor(elapsed_time/60), 60) << "m" << endl;

            csv << it << ','
                << scientific << setprecision(8) << comp << ','
                << vol << ','
                << fival(0) << ','
                << maxU << ','
                << maxUs << ','
                << maxUw << ','
                << iterationError << ','
                << fixed << setprecision(4) << iter_runtime << '\n';
            csv.flush();
        }

        if (visualization)
        {
            update_umag();
            sout_filter << "parallel " << num_procs << " " << myid << "\n"
                << "solution\n" << pmesh << rho_filter << flush;

            sout_disp << "parallel " << num_procs << " " << myid << "\n"
                << "solution\n" << pmesh << umag << flush;
        }
    }

    double total_runtime = MPI_Wtime() - init_time;

    if (myid == 0)
    {
        csv.close();
        mfem::out << "\nfinished after " << (it - 1) << " iterations"
                  << "\ntotal runtime is " << fixed << setprecision(2) << total_runtime << " s\n";
    }

    // Post-process the final design. The last MMA update produced rho that was
    // never evaluated: refilter and re-solve so rho, rho~, u, w in the final
    // output all belong to the same design.
    {
        rho.GetTrueDofs(rho_tv);
        apply_filter(rho_tv, rho_filter_tv);
        rho_filter.SetFromTrueDofs(rho_filter_tv);

        elast.SetNeedsAssembly();
        elast.Solve(u);

        const real_t comp = eval_compliance();
        const real_t vol  = vol_qoi.Eval() * vol_fraction;
        update_disp();

        if (myid == 0)
        {
            mfem::out << "\nfinal design (after last MMA update)\n"
                      << "  comp   = " << scientific << setprecision(4) << comp << '\n'
                      << "  volume = " << fixed      << setprecision(4) << vol
                      << "  (V* = " << vol_fraction << ")\n"
                      << "  fival  = " << scientific << setprecision(3) << vol / vol_fraction - 1.0 << '\n'
                      << "  maxU   = " << fixed      << setprecision(4) << maxU  << '\n'
                      << "  maxUs  = " << maxUs << "  (solid nodes, rho~ >= 0.5)\n"
                      << "  maxUw  = " << maxUw << "  (max rho~^(p/2) |u|)" << endl;
        }

        if (paraview)
        {
            paraview_dc.SetCycle(it);
            paraview_dc.SetTime(it);
            paraview_dc.Save();
        }
    }

    return 0;
}

// Distance to the load center.
real_t DistToLoad(const Vector &x)
{
    const real_t xcenter = 2.9, ycenter = 0.5;
    const real_t dx = x[0] - xcenter, dy = x[1] - ycenter;
    return std::sqrt(dx*dx + dy*dy);
}

// Downward load on a disk of radius 0.05 around the load center.
void bodyload(const Vector &x, Vector &f)
{
    f = 0.0;
    if (DistToLoad(x) < 0.05) { f[x.Size()-1] = -1.0; }
}

// Fixed-solid region
bool InSolidRegion(const Vector &x)
{
    return DistToLoad(x) <= 0.075;
}
