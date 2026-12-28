// Linear elasticity topology optimization: minimize volume subject to a
// maximum-displacement constraint, enforced through a slack field α.
//
//    min_{ρ, α}   V(ρ~) = ∫ ρ~ dx / |Ω|
//    s.t.         (r_f^2 K + M) ρ~ = M_fc ρ                       (PDE filter)
//            ρ~ = 1 on Γ_s,   ρ~ = 0 on ∂Ω \ Γ_D
//                 -div(E(ρ~) C0 : ε(u)) = f,   u = 0 on Γ_D       (cantilever)
//                 G = 1/(2 u_max^4 |Ω|) ||w − α||^2 ≤ ε
//                 0 ≤ ρ ≤ 1,   0 ≤ α ≤ u_max^2
//
// Γ_s is the outline of the fixed solid elements under the load.  With ρ = 1
// inside, ρ~ = 1 on Γ_s makes ρ~ exactly 1 in the whole fixed solid.
//
// w_j = ρ~_j^p |u(x_j)|² is the density-weighted squared displacement at node
// x_j, weighted with the SIMP interpolation ρ~^p (p the SIMP exponent): the
// bound |u| ≤ u_max holds in solid and is lifted in void.
//
// Logged: maxU  = max |u| over all nodes,
//         maxUs = max |u| over the solid nodes, ρ~ >= 0.5.
//
// Sample run:  mpirun -np 8 ./ElastMaxDisp
//              mpirun -np 8 ./ElastMaxDisp -umax 2 -mi 300
//              mpirun -np 8 ./ElastMaxDisp -umax 2 -mi 300 -pv -pvi 20
//
// Reference for -umax: the fully solid cantilever's max|u| is a lower bound
// on any feasible -umax (the filter's ρ~ = 0 layer on the free edges makes
// the reachable minimum somewhat larger).  It depends on the load center in
// DistToLoad; recheck it after moving the load.  At -r 5, order 2:
//    center (2.9, 0.5): max|u| ≈ 0.83
//    center (2.9, 0.1): max|u| ≈ 0.83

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
    real_t u_max        = 2.0;        // max displacement
    real_t rho0         = 0.9;        // initial design (mean, +/- 0.05 random perturbation)
    const int seed      = 0;          // random perturbation of the initial design
    int    max_it       = 200;
    real_t tol          = 1e-3;       // stopping tol on iteration error
    real_t move         = 0.1;        // MMA move limit (α uses move * u_max^2)
    real_t epsilon      = 1e-2;       // w − α tolerance

    bool visualization = false;
    bool paraview      = false;
    int  paraview_interval = 0;       // intermediate output interval; 0 disables it

    const real_t E_min    = 1e-6;     // SIMP void stiffness
    const real_t E_max    = 1.0;      // SIMP max stiffness
    const real_t exponent = 3.0;      // SIMP exponent
    const real_t nu       = 0.3;      // Poisson ratio

    int    init_it   = 20;            // iterations before the first epsilon decay
    real_t decay     = 0.5;
    real_t eps_floor = 1e-8;
    int    decay_int = 50;

    OptionsParser args(argc, argv);
    args.AddOption(&ref_levels, "-r", "--refine", "uniform refinement levels");
    args.AddOption(&order, "-o", "--order", "finite element order");
    args.AddOption(&r_f, "-rf", "--r_fwidth", "min filter width");
    args.AddOption(&u_max, "-umax", "--u-max", "maximum allowed displacement");
    args.AddOption(&rho0, "-rho0", "--rho0", "initial design (mean)");
    args.AddOption(&epsilon, "-e", "--epsilon", "w - alpha tolerance (initial)");
    args.AddOption(&decay, "-d", "--decay", "decay rate of epsilon");
    args.AddOption(&decay_int, "-di", "--decay_int", "decay interval of epsilon");
    args.AddOption(&init_it, "-ii", "--init_it", "initial iterations before decay");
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
    //    u, z: vector space;  α, w: scalar space on the same collection
    H1_FECollection state_fec(order, dim);
    H1_FECollection filter_fec(order, dim);
    L2_FECollection control_fec(order-1, dim, BasisType::GaussLobatto);

    ParFiniteElementSpace disp_fes(&pmesh, &state_fec, dim, Ordering::byNODES);
    ParFiniteElementSpace slack_fes(&pmesh, &state_fec);
    ParFiniteElementSpace filter_fes(&pmesh, &filter_fec);
    ParFiniteElementSpace control_fes(&pmesh, &control_fec);

    // Printing all true dofs.
    HYPRE_BigInt disp_size   = disp_fes.GlobalTrueVSize();
    HYPRE_BigInt slack_size  = slack_fes.GlobalTrueVSize();
    HYPRE_BigInt filter_size = filter_fes.GlobalTrueVSize();
    HYPRE_BigInt design_size = control_fes.GlobalTrueVSize();
    if (myid == 0)
    {
        cout << "\ndisplacement dofs = " << disp_size
             << ",  alpha dofs = " << slack_size
             << ",  filter dofs = " << filter_size
             << ",  design dofs = " << design_size << endl;
    }

    // 5. Initialize all the grid functions and coefficients
    ParGridFunction rho(&control_fes);
    ParGridFunction rho_filter(&filter_fes);
    ParGridFunction u(&disp_fes);         // displacement
    ParGridFunction z(&disp_fes);         // adjoint
    ParGridFunction alpha(&slack_fes);    // slack for w
    ParGridFunction w(&slack_fes);        // w = ρ~^q |u|^2 at the nodes (output only)
    ParGridFunction umag(&slack_fes);     // |u| at the nodes (GLVis only)
    ParGridFunction res(&slack_fes);      // w − α, the integrand of G (output only)

    rho.Randomize(seed);
    rho -= 0.5;
    rho *= 0.1;
    rho += rho0;
    for (int i = 0; i < rho.Size(); i++)  // stay inside the MMA box [0, 1]
    {
        rho(i) = std::min(std::max(rho(i), real_t(0)), real_t(1));
    }
    rho_filter = rho0;
    u = 0.0;  z = 0.0;
    alpha = 0.0;                     // set to clip(w, 0, u_max^2) after the first solve
    w = 0.0;  res = 0.0;  umag = 0.0;

    ConstantCoefficient one_cf(1.0);
    GridFunctionCoefficient rho_cf(&rho);
    GridFunctionCoefficient rho_filter_cf(&rho_filter);

    // SIMP stiffness: E(rho~) = E_min + rho~^p (E_max - E_min)
    SIMPCoefficient simp_cf(&rho_filter, E_min, E_max, exponent);              // E(rho~)
    SIMPGradCoefficient simp_grad_cf(&rho_filter, E_min, E_max, exponent);     // E'(rho~)

    // 6. Construct the solvers.
    // 6a. Linear elasticity solver (clamp x = 0, all components).
    StrainCrossCoefficient uz_cf(&u, &z, nu);                 // ε(u):C0:ε(z)
    ConstantCoefficient lambda0_cf(uz_cf.GetLambda0()), mu0_cf(uz_cf.GetMu0());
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

    // dG/drho~ (adjoint part) = E'(rho~) ε(u):C0:ε(z), integrated with the
    // ElasticityIntegrator rule (2 * OrderGrad) so it is the exact derivative of
    // the assembled K(rho~)
    ProductCoefficient dGdrho_tilde_cf(simp_grad_cf, uz_cf);
    ElementTransformation *T0 = disp_fes.GetElementTransformation(0);
    const IntegrationRule &sens_ir =
        IntRules.Get(T0->GetGeometryType(), 2 * T0->OrderGrad(disp_fes.GetTypicalFE()));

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
    // spends nor dilutes it):  V = ∫_{design} rho~ / |design|
    Array<int> design_marker(pmesh.attributes.Max());
    design_marker = 0;
    design_marker[design_attr - 1] = 1;
    VolumeResidual vol_qoi(MPI_COMM_WORLD, &filter_fes, &rho_filter_cf, &one_cf, 1.0,
                           &design_marker);

    // max-displacement constraint residual:  1/(2 u_max^4 |Ω|) ||w − α||^2
    // weight w = ρ~^p |u|^2 with the SIMP exponent p
    MaxDispResidual disp_residual(u, alpha, u_max, &rho_filter, exponent);

    // 8. MMA optimizer and its per-iteration work vectors.
    const int n = control_fes.GetTrueVSize();
    const int m = slack_fes.GetTrueVSize();
    Array<int> toffsets(3); toffsets[0] = 0; toffsets[1] = n; toffsets[2] = m; toffsets.PartialSum();

    const int num_con = 1;                          // constraints: max displacement
    const real_t u_max2 = u_max * u_max;

    // 8a. stacked design  x = [ rho ; alpha ],   alpha = clip(w(rho0), 0, u_max^2)
    Vector rho_tv(n), rho_old(n), alpha_tv(m);
    Vector rho_filter_tv(filter_fes.GetTrueVSize());
    rho.GetTrueDofs(rho_tv);
    pin_solid(rho_tv);
    rho.SetFromTrueDofs(rho_tv);
    {
        apply_filter(rho_tv, rho_filter_tv);
        rho_filter.SetFromTrueDofs(rho_filter_tv);
        elast.SetNeedsAssembly();
        elast.Solve(u);
        disp_residual.Update();
        const Vector &w0 = disp_residual.GetWeightedNorm2();
        for (int i = 0; i < m; i++)
        {
            alpha_tv[i] = std::min(std::max(w0[i], real_t(0)), u_max2);
        }
        alpha.SetFromTrueDofs(alpha_tv);
    }

    BlockVector tx_local(toffsets);
    tx_local.GetBlock(0) = rho_tv;
    tx_local.GetBlock(1) = alpha_tv;

    Vector a(num_con), c(num_con), d(num_con);
    a = 0.0; c = 1000.0; d = 0.0;
    mfem_mma::MMAOptimizerParallel mma(MPI_COMM_WORLD, n+m, num_con, tx_local, a, c, d);

    // 8b. objective initialization
    BlockVector df0dx(toffsets);                    // objective gradient  df0/dx = [ dV/drho ; 0 ]
    Vector dvol_tilde(filter_fes.GetTrueVSize());   // dV/drho~

    // 8c. local constraints
    Vector fival(num_con);
    Vector dfidx[num_con];

    BlockVector dgdisp(toffsets);                   // displacement gradient  [ dG/drho ; dG/dalpha ]
    Vector dGdu(disp_fes.GetTrueVSize());           // dG/du  (adjoint rhs = -dG/du)
    Vector dGdrf(filter_fes.GetTrueVSize());        // direct term dG/drho~ through w
    Vector z_tv(disp_fes.GetTrueVSize());

    // 8d. mma upper and lower bounds
    BlockVector tx_min(toffsets), tx_max(toffsets);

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
    run_tag << "maxdisp_umax" << u_max;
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
        paraview_dc.RegisterField("alpha", &alpha);
        paraview_dc.RegisterField("res", &res);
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
        csv.open("convergence_maxdisp.csv");
        csv << "it,volume,res,maxU,maxUs,eps,iterErr,iter_time\n";
    }

    // 10. Optimization loop.
    real_t iterationError = 1.0;

    // Track next iteration for epsilon decay
    int next_epsilon_decay = init_it;

    double opt_start_time = MPI_Wtime();

    int it = 1;

    for (; (it <= init_it) || (it <= max_it && iterationError > tol); it++)
    {
        double iter_start_time = MPI_Wtime() - opt_start_time;

        // (1) forward filter:  (r_f^2 K + M) ρ~ = M_fc ρ,  ρ~ = 1 on Γ_s
        rho.GetTrueDofs(rho_tv);
        pin_solid(rho_tv);
        alpha.GetTrueDofs(alpha_tv);
        apply_filter(rho_tv, rho_filter_tv);
        rho_filter.SetFromTrueDofs(rho_filter_tv);

        // (2) objective and gradient:  volume, backward filter
        //       V       = ∫ ρ~ / |Ω|
        //       dV/drho = M_fc^T (r_f^2 K + M)^{-1} (1, φ_i) / |Ω|
        real_t vol = vol_qoi.Eval();
        vol_qoi.GetGrad(dvol_tilde);
        filter.MultTranspose(dvol_tilde, df0dx.GetBlock(0));
        df0dx.GetBlock(1) = 0.0;                        // V does not depend on alpha

        // (3) max-displacement constraint and gradient:
        //     elasticity forward, constraint value, elasticity backward, backward filter
        //     forward:   K(ρ~) u = f,                     u = 0 on Γ_D
        //     G = 1/(2s) ||w − α||^2 ≤ ε,   s = u_max^4 |Ω|,   g = M (w − α) / s
        //     adjoint:   K(ρ~) z = −dG/du,   z = 0 on Γ_D   (same K as the forward solve)
        //                dG/du_{k,j} = 2 ρ~_j^q u_{k,j} g_j
        //     dG/drho~  = ∫ E'(ρ~) ε(u):C0:ε(z) ψ_i  +  q ρ~_j^{q−1} |u(x_j)|^2 g_j
        //     dG/drho   = M_fc^T (r_f^2 K + M)^{-1} dG/drho~
        //     dG/dalpha = −g
        double elast_runtime = MPI_Wtime();
        elast.SetNeedsAssembly();   // K(ρ~) changes every iteration
        elast.Solve(u);
        elast_runtime = MPI_Wtime() - elast_runtime;

        disp_residual.Update();                           // u, α, ρ~ fixed until the MMA update
        real_t dres  = disp_residual.Eval();
        real_t maxU  = disp_residual.MaxDisp();           // max |u| over all nodes
        real_t maxUs = disp_residual.MaxSolidDisp();      // max |u| over nodes with ρ~ >= 0.5
        disp_residual.GetGrad(dGdu, dgdisp.GetBlock(1));

        Vector adj_rhs(dGdu);
        adj_rhs.Neg();
        double adj_runtime = MPI_Wtime();
        elast.MultTranspose(adj_rhs, z_tv);
        adj_runtime = MPI_Wtime() - adj_runtime;
        z.SetFromTrueDofs(z_tv);

        ParLinearForm sens_rhs(&filter_fes);
        sens_rhs.AddDomainIntegrator(new DomainLFIntegrator(dGdrho_tilde_cf, &sens_ir));
        sens_rhs.Assemble();
        std::unique_ptr<HypreParVector> sens_rhs_tv(sens_rhs.ParallelAssemble());
        disp_residual.GetGradRhoFilter(dGdrf);
        *sens_rhs_tv += dGdrf;
        filter.MultTranspose(*sens_rhs_tv, dgdisp.GetBlock(0));

        // normalize the constraint by the current epsilon:  G/ε − 1 ≤ 0
        // (a violation of size ε stays O(1) for MMA as ε decays)
        fival(0) = dres / epsilon - 1.0;                // update constraint value
        dgdisp /= epsilon;
        dfidx[0] = dgdisp;                              // update constraint gradient

        // intermediate ParaView output, written before the MMA update so that
        // rho, rho~, u, alpha, w, res all belong to the same (current) design
        if (paraview && paraview_interval > 0 && it % paraview_interval == 0)
        {
            w.SetFromTrueDofs(disp_residual.GetWeightedNorm2());
            res = w;  res -= alpha;     // G = 1/(2 u_max^4 |Ω|) ‖res‖²
            paraview_dc.SetCycle(it);
            paraview_dc.SetTime(it);
            paraview_dc.Save();
        }

        // (4) box constraints:  rho ∈ [0,1],  α ∈ [0, u_max^2]  (move limits)
        for (int i = 0; i < n; i++)
        {
            tx_min[i] = std::max(real_t(0), rho_tv[i] - move);
            tx_max[i] = std::min(real_t(1), rho_tv[i] + move);
        }
        for (int t : passive_tdofs)      // fixed solid: nonzero interval around 1
        {
            tx_min[t] = 1.0 - 0.5 * passive_bound_gap;
            tx_max[t] = 1.0 + 0.5 * passive_bound_gap;
        }
        for (int i = 0; i < m; i++)
        {
            tx_min[n+i] = std::max(real_t(0), alpha_tv[i] - move * u_max2);
            tx_max[n+i] = std::min(u_max2,    alpha_tv[i] + move * u_max2);
        }

        // (5) MMA update on the stacked design  x = [ ρ ; α ]
        tx_local.GetBlock(0) = rho_tv;
        tx_local.GetBlock(1) = alpha_tv;
        rho_old = rho_tv;

        // objective: volume fraction V = ∫ρ~/|Ω| ∈ [0,1], already O(1), unscaled
        double mma_runtime = MPI_Wtime();
        mma.Update(tx_local, df0dx, vol, fival, dfidx, tx_min, tx_max);
        mma_runtime = MPI_Wtime() - mma_runtime;
        pin_solid(tx_local.GetBlock(0));
        rho.SetFromTrueDofs(tx_local.GetBlock(0));
        alpha.SetFromTrueDofs(tx_local.GetBlock(1));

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
                    << setw(cw) << "volume"
                    << setw(cw) << "res"
                    << setw(cw) << "eps"
                    << setw(cw) << "fival"
                    << setw(cw) << "maxU"
                    << setw(cw) << "maxUs"
                    << setw(cw) << "iterErr" << '\n'
                    << string(7*cw, '=') << '\n'
                    << fixed      << setprecision(4) << setw(cw) << vol
                    << scientific << setprecision(3) << setw(cw) << dres
                    <<               setprecision(3) << setw(cw) << epsilon
                    <<               setprecision(3) << setw(cw) << fival(0)
                    << fixed      << setprecision(4) << setw(cw) << maxU
                    <<                                  setw(cw) << maxUs
                    << scientific << setprecision(4) << setw(cw) << iterationError << "\n\n";

            // runtime outputs
            const int lw = 18;              // label width
            mfem::out << fixed << setprecision(2) << left
                    << setw(lw) << "elasticity solve" << right << setw(8) << elast_runtime << " s\n" << left
                    << setw(lw) << "adjoint solve"    << right << setw(8) << adj_runtime   << " s\n" << left
                    << setw(lw) << "MMA update"       << right << setw(8) << mma_runtime   << " s\n" << left
                    << setw(lw) << "iteration"        << right << setw(8) << iter_runtime  << " s\n" << left
                    << setw(lw) << "total elapsed"    << right << setw(8) << elapsed_time  << " s   "
                    << setprecision(0) << floor(elapsed_time/3600) << "h "
                    << fmod(floor(elapsed_time/60), 60) << "m" << endl;

            csv << it << ','
                << scientific << setprecision(8) << vol << ','
                << dres << ','
                << maxU << ','
                << maxUs << ','
                << epsilon << ','
                << iterationError << ','
                << fixed << setprecision(4) << iter_runtime << '\n';
            csv.flush();
        }

        // (6) tighten the displacement tolerance
        // Epsilon decay: starts at init_it, then every decay_int iterations
        if (it == next_epsilon_decay)
        {
            epsilon = std::max(epsilon * decay, eps_floor);
            next_epsilon_decay += decay_int;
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

    // Post-process the final design. The last MMA update produced rho, alpha
    // that were never evaluated: refilter and re-solve so rho, rho~, u, alpha
    // in the final output all belong to the same design.
    {
        rho.GetTrueDofs(rho_tv);
        apply_filter(rho_tv, rho_filter_tv);
        rho_filter.SetFromTrueDofs(rho_filter_tv);

        elast.SetNeedsAssembly();
        elast.Solve(u);
        disp_residual.Update();

        const real_t vol   = vol_qoi.Eval();
        const real_t dres  = disp_residual.Eval();
        const real_t maxU  = disp_residual.MaxDisp();
        const real_t maxUs = disp_residual.MaxSolidDisp();

        if (myid == 0)
        {
            mfem::out << "\nfinal design (after last MMA update)\n"
                      << "  volume = " << fixed      << setprecision(4) << vol  << '\n'
                      << "  res    = " << scientific << setprecision(3) << dres << '\n'
                      << "  eps    = " << epsilon << '\n'
                      << "  fival  = " << dres / epsilon - 1.0 << '\n'
                      << "  maxU   = " << fixed      << setprecision(4) << maxU
                      << "  (u_max = " << u_max << ")\n"
                      << "  maxUs  = " << maxUs << "  (solid nodes, rho~ >= 0.5)" << endl;
        }

        if (paraview)
        {
            w.SetFromTrueDofs(disp_residual.GetWeightedNorm2());
            res = w;  res -= alpha;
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
