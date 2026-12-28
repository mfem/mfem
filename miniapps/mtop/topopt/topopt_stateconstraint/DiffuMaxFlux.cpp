// Heat conduction topology optimization: minimize volume subject to a
// maximum-flux constraint, enforced through a slack field.
//
//    min_{ρ, β}  V(ρ~) = ∫ ρ~ dx / |Ω|
//    s.t.        (r_f^2 K + M) ρ~ = M_fc ρ                  (PDE filter)
//                -div(k(ρ~) ∇T) = 0,   k ∇T·n = 1 on Γ_h,  T = 0 on Γ_c
//                G = 1/(2 q_max^4 |Ω_c|) ||w − β||^2_{L2(Ω_c)} ≤ ε
//                0 ≤ ρ ≤ 1,   0 ≤ β ≤ q_max^2
//
// The flux is measured by the temperature gradient, w = |∇T|^2, so G → 0
// gives |∇T| ≤ q_max in Ω_c.  w and β live on the points of a QuadratureSpace
// (|∇T|^2 is discontinuous across elements).
//
// Setup: Ω = (0,2)^2.  Γ_h (unit heat influx) is the middle of the top edge and Γ_c
// (T = 0) the middle of the bottom edge, each of length 0.5 centered at
// x = 1; the rest of ∂Ω is insulated.  |∇T| is singular at the four patch
// endpoints for every design, so the constraint is imposed on Ω_c = Ω minus
// the disks of radius 0.1 around them.  The filter has ρ~ = 0 on ∂Ω except on
// the two patches.  With -m the mesh of Ω is read from a file, e.g. the square
// with a hole; other boundaries (the hole) are insulated and have ρ~ = 0.
//
// Sample run:  mpirun -np 8 ./DiffuMaxFlux
//              mpirun -np 8 ./DiffuMaxFlux -m data/square_hole.msh -qmax 1.5
//              mpirun -np 8 ./DiffuMaxFlux -qmax 0.8 -vis

#include "mfem.hpp"
#include "DiffuStateConstraint.hpp"
#include "qoi.hpp"
#include "../../mma/MMA_MFEM.hpp"
#include "../../diffusion_mass_solver.hpp"
#include <memory>
#include <fstream>
#include <sstream>

using namespace std;
using namespace mfem;

int main(int argc, char *argv[])
{
    Mpi::Init();
    int num_procs = Mpi::WorldSize();
    int myid = Mpi::WorldRank();
    Hypre::Init();

    // Timer
    double init_time = MPI_Wtime();

    // 1. Options.
    const char *mesh_file = "";       // mesh of (0,2)^2; empty: 2 x 2 Cartesian mesh
    int    ref_levels   = -1;         // uniform refinements; -1: 5 (Cartesian), 0 (mesh file)
    int    order        = 2;
    real_t r_f          = 0.03;       // min filter length
    real_t q_max        = 1.0;        // bound on |∇T|
    real_t rho0         = 0.5;        // initial design (mean, +/- 0.05 random perturbation)
    const int seed      = 0;          // random perturbation of the initial design
    int    max_it       = 200;
    real_t tol          = 1e-3;       // stopping tol on iteration error
    real_t move         = 0.1;        // MMA move limit (β uses move * q_max^2)
    real_t epsilon      = 1e-2;       // w − β tolerance

    bool visualization = false;
    bool paraview      = false;
    int  paraview_interval = 0;       // intermediate output interval; 0 disables it

    const real_t k_min    = 1e-3;     // SIMP void conductivity
    const real_t k_max    = 1.0;      // SIMP max conductivity
    const real_t exponent = 3.0;      // SIMP exponent

    const real_t bc_len     = 0.5;    // length of the two patches
    const real_t end_radius = 0.1;    // radius excluded around the patch endpoints

    int    init_it   = 20;            // iterations before the first epsilon decay
    real_t decay     = 0.5;
    real_t eps_floor = 1e-8;
    int    decay_int = 50;

    OptionsParser args(argc, argv);
    args.AddOption(&mesh_file, "-m", "--mesh",
                    "mesh file for the square (0,2)^2; empty: built-in Cartesian mesh");
    args.AddOption(&ref_levels, "-r", "--refine",
                    "uniform refinement levels (-1: 5 for the Cartesian mesh, 0 for a mesh file)");
    args.AddOption(&order, "-o", "--order", "finite element order");
    args.AddOption(&r_f, "-rf", "--r_fwidth", "min filter width");
    args.AddOption(&q_max, "-qmax", "--q-max", "maximum allowed |grad T|");
    args.AddOption(&rho0, "-rho0", "--rho0", "initial design (mean)");
    args.AddOption(&epsilon, "-e", "--epsilon", "w - beta tolerance (initial)");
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
    const bool use_file = (mesh_file[0] != '\0');
    if (ref_levels < 0) { ref_levels = use_file ? 0 : 5; }
    if (myid == 0) { args.PrintOptions(cout); }
    MFEM_VERIFY(paraview_interval >= 0,
                "ParaView output interval must be nonnegative.");

    const real_t s_max = q_max * q_max;              // slack bound on |∇T|^2

    // 2. Read the mesh file, or build the 2 x 2 square.
    Mesh mesh = use_file
                ? Mesh::LoadFromFile(mesh_file, 1, 1)
                : Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL, true, 2.0, 2.0);
    const int dim = mesh.Dimension();

    // 3. Refine the mesh, mark the two patches, and construct pmesh.
    //    Hot patch Γ_h on the top edge, cold patch Γ_c on the bottom edge, both
    //    x ∈ [1 − bl/2, 1 + bl/2].
    for (int l = 0; l < ref_levels; l++)
    {
        mesh.UniformRefinement();
    }

    const int hot_attr  = mesh.bdr_attributes.Max() + 1;
    const int cold_attr = mesh.bdr_attributes.Max() + 2;
    const real_t pa = 1.0 - 0.5 * bc_len, pb = 1.0 + 0.5 * bc_len;   // patch x-range
    int n_hot = 0, n_cold = 0;
    // marked patch extents (the mesh may not resolve pa, pb exactly)
    real_t hot_x0 = 2.0, hot_x1 = 0.0, cold_x0 = 2.0, cold_x1 = 0.0;
    for (int i = 0; i < mesh.GetNBE(); i++)
    {
        Element *be = mesh.GetBdrElement(i);
        Array<int> v;
        be->GetVertices(v);
        const real_t *v0 = mesh.GetVertex(v[0]), *v1 = mesh.GetVertex(v[1]);

        const real_t y_avg = 0.5 * (v0[1] + v1[1]);
        const real_t x_min = std::min(v0[0], v1[0]);
        const real_t x_max = std::max(v0[0], v1[0]);
        if (x_min < pa - 1e-8 || x_max > pb + 1e-8) { continue; }
        if (std::abs(y_avg - 2.0) < 1e-8)
        {
            be->SetAttribute(hot_attr);
            n_hot++;
            hot_x0 = std::min(hot_x0, x_min);  hot_x1 = std::max(hot_x1, x_max);
        }
        else if (std::abs(y_avg) < 1e-8)
        {
            be->SetAttribute(cold_attr);
            n_cold++;
            cold_x0 = std::min(cold_x0, x_min);  cold_x1 = std::max(cold_x1, x_max);
        }
    }
    MFEM_VERIFY(n_hot > 0 && n_cold > 0,
                "hot / cold patches are not resolved by the mesh; increase -r");
    mesh.SetAttributes();

    // patch endpoints, where |∇T| is singular
    const real_t ends[4][2] = { {hot_x0, 2.0}, {hot_x1, 2.0},
                                {cold_x0, 0.0}, {cold_x1, 0.0} };

    ParMesh pmesh(MPI_COMM_WORLD, mesh);
    mesh.Clear();

    // 4. Define finite element collections and spaces
    H1_FECollection state_fec(order, dim);       // T, λ
    H1_FECollection filter_fec(order, dim);
    L2_FECollection control_fec(order-1, dim, BasisType::GaussLobatto);
    L2_FECollection grad_fec(order, dim);        // |∇T| for output only

    ParFiniteElementSpace state_fes(&pmesh, &state_fec);
    ParFiniteElementSpace filter_fes(&pmesh, &filter_fec);
    ParFiniteElementSpace control_fes(&pmesh, &control_fec);
    ParFiniteElementSpace grad_fes(&pmesh, &grad_fec);

    // constraint points: w = |∇T|^2 and its slack β live here
    QuadratureSpace qspace(&pmesh, 2 * order);

    // Printing all true dofs.
    HYPRE_BigInt state_size  = state_fes.GlobalTrueVSize();
    HYPRE_BigInt filter_size = filter_fes.GlobalTrueVSize();
    HYPRE_BigInt design_size = control_fes.GlobalTrueVSize();
    long long qslack_loc = qspace.GetSize(), qslack_size;
    MPI_Allreduce(&qslack_loc, &qslack_size, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (myid == 0)
    {
        cout << "\nstate dofs = " << state_size
             << ",  filter dofs = " << filter_size
             << ",  design dofs = " << design_size
             << ",  slack (quadrature points) = " << qslack_size << endl;
    }

    // 5. Initialize all the grid functions and coefficients
    ParGridFunction rho(&control_fes);
    ParGridFunction rho_filter(&filter_fes);
    ParGridFunction grad_norm(&grad_fes); // |∇T| (output only)
    QuadratureFunction beta(&qspace);     // slack for w = |∇T|^2
    QuadratureFunction qmask(&qspace);    // 1 in Ω_c, 0 near the patch endpoints

    rho.Randomize(seed);
    rho -= 0.5;
    rho *= 0.1;
    rho += rho0;
    rho_filter = rho0;
    grad_norm = 0.0;
    beta = 0.0;                      // set to clip(w, 0, q_max^2) after the first solve

    // Ω_c: quadrature points farther than end_radius from all patch endpoints
    {
        Vector x(dim);
        for (int e = 0; e < qspace.GetNE(); e++)
        {
            ElementTransformation *Tr = qspace.GetTransformation(e);
            const IntegrationRule &ir = qspace.GetIntRule(e);
            const int off = qspace.Offset(e);
            for (int i = 0; i < ir.GetNPoints(); i++)
            {
                Tr->Transform(ir.IntPoint(i), x);
                bool inside = true;
                for (int k = 0; k < 4; k++)
                {
                    if (std::hypot(x(0) - ends[k][0], x(1) - ends[k][1]) <= end_radius)
                    {
                        inside = false;
                    }
                }
                qmask(off + i) = inside ? 1.0 : 0.0;
            }
        }
    }

    ConstantCoefficient one_cf(1.0);
    ConstantCoefficient zero_cf(0.0);
    GridFunctionCoefficient rho_cf(&rho);
    GridFunctionCoefficient rho_filter_cf(&rho_filter);

    // SIMP conductivity: k(rho~) = k_min + rho~^p (k_max - k_min)
    SIMPCoefficient simp_cf(&rho_filter, k_min, k_max, exponent);                // k(rho~)
    SIMPGradCoefficient simp_grad_cf(&rho_filter, k_min, k_max, exponent);       // k'(rho~)

    // 6. Construct the solvers.
    // 6a. Heat diffusion solver (influx g = 1 on Γ_h, T = 0 on Γ_c, no source).
    ConstantCoefficient heat_source_cf(0.0);

    DiffusionSolver heat(state_fes, simp_cf);
    heat.SetEssentialBC(cold_attr, 0.0);
    heat.SetHeatSource(heat_source_cf);
    heat.SetBoundaryFlux(hot_attr, one_cf);     // -k ∇T·n = 1 on Γ_h (Q = |Γ_h|)

    ParGridFunction &T      = heat.GetTemperature();
    ParGridFunction &lambda = heat.GetAdjoint();

    // dG/drho~ = k'(rho~) gradT . gradλ,  integrated with the DiffusionIntegrator
    // rule so it is the exact derivative of the assembled K(rho~)
    GradTGradLambdaCoefficient gTgL_cf(&T, &lambda);
    ProductCoefficient dGdrho_tilde_cf(simp_grad_cf, gTgL_cf);
    const FiniteElement &state_fe = *state_fes.GetFE(0);
    const IntegrationRule &sens_ir = DiffusionIntegrator::GetRule(state_fe, state_fe);

    // |∇T| (output only)
    FluxNormCoefficient grad_norm_cf(&T, one_cf);

    // 6b. Min length scale filter solver
    PDEFilter filter(control_fes, filter_fes);
    filter.SetFilterRadius(r_f);
    DiffusionMassSolver &filter_solver = filter.GetSolver();
    for(int a = 1; a <= pmesh.bdr_attributes.Max(); a++){
        if (a != hot_attr && a != cold_attr) filter_solver.AddBoundaryID(a);
    }
    filter.Assemble();

    // 7. Construct the quantity of interest objects
    VolumeResidual vol_qoi(MPI_COMM_WORLD, &filter_fes, &rho_filter_cf, &one_cf, 1.0);

    // max-flux constraint residual:  1/(2 q_max^4 |Ω_c|) ||w − β||^2_{L2(Ω_c)}
    MaxFluxResidual flux_residual(T, beta, qmask, q_max);
    if (myid == 0)
    {
        cout << "hot patch x ∈ [" << hot_x0 << ", " << hot_x1 << "] (influx 1"
             << "),  cold patch x ∈ [" << cold_x0 << ", " << cold_x1 << "] (T = 0),  |Ω_c| = "
             << flux_residual.ConstrainedVolume() << endl;
    }

    // 8. MMA optimizer and its per-iteration work vectors.
    const int n  = control_fes.GetTrueVSize();
    const int mq = qspace.GetSize();                // local quadrature points
    Array<int> toffsets(3);
    toffsets[0] = 0; toffsets[1] = n; toffsets[2] = mq;
    toffsets.PartialSum();

    const int num_con = 1;                          // constraint: max flux

    // 8a. stacked design  x = [ rho ; beta ],   beta = clip(w(rho0), 0, q_max^2)
    Vector rho_tv(n), rho_old(n), beta_tv(mq);
    rho.GetTrueDofs(rho_tv);
    {
        Vector rho_filter_tv(filter_fes.GetTrueVSize());
        filter.Mult(rho_tv, rho_filter_tv);
        rho_filter.SetFromTrueDofs(rho_filter_tv);
        heat.Assemble();
        heat.FSolve();

        flux_residual.Eval();                       // computes w = |∇T|^2
        const Vector &w0 = flux_residual.FluxNorm2();
        for (int i = 0; i < mq; i++)
        {
            beta(i) = std::min(std::max(w0(i), real_t(0)), s_max);
        }
        const real_t maxq0 = flux_residual.MaxFluxNorm();
        if (myid == 0)
        {
            cout << "initial design: max |∇T| on Ω_c = " << maxq0
                 << "  (q_max = " << q_max << ")" << endl;
        }
    }

    BlockVector tx_local(toffsets);
    tx_local.GetBlock(0) = rho_tv;
    tx_local.GetBlock(1) = beta;

    Vector a(num_con), c(num_con), d(num_con);
    a = 0.0; c = 1000.0; d = 0.0;
    mfem_mma::MMAOptimizerParallel mma(MPI_COMM_WORLD, n+mq, num_con, tx_local, a, c, d);

    // 8b. objective initialization
    BlockVector df0dx(toffsets);                    // objective gradient  df0/dx = [ dV/drho ; 0 ]
    Vector dvol_tilde(filter_fes.GetTrueVSize());   // dV/drho~

    // 8c. constraint
    Vector fival(num_con);
    BlockVector dgflux(toffsets);                   // constraint gradient  [ dG/drho ; dG/dbeta ]
    Vector dGdT(state_fes.GetTrueVSize());          // dG/dT  (adjoint rhs = -dG/dT)

    // 8d. mma upper and lower bounds
    BlockVector tx_min(toffsets), tx_max(toffsets);

    // 9. Visualizations
    // 9a. GLVis
    char vishost[] = "localhost";  int visport = 19916;
    socketstream sout_filter, sout_temp, sout_grad;   // three 500 x 400 windows

    if (visualization) {
        grad_norm.ProjectCoefficient(grad_norm_cf);

        sout_filter.open(vishost, visport);
        sout_filter.precision(8);
        sout_filter << "parallel " << num_procs << " " << myid << "\n"
            << "solution\n" << pmesh << rho_filter
            << "window_title 'Filtered density rho~'\n"
            << "window_geometry 0 0 500 400\n"
            << "colorbar_numberformat '%.2f'\n"
            << "keys Rjlc\n" << flush;

        sout_temp.open(vishost, visport);
        sout_temp.precision(8);
        sout_temp << "parallel " << num_procs << " " << myid << "\n"
            << "solution\n" << pmesh << T
            << "window_title 'Temperature T'\n"
            << "window_geometry 510 0 500 400\n"
            << "colorbar_numberformat '%.2f'\n"
            << "keys Rjlc\n" << flush;

        sout_grad.open(vishost, visport);
        sout_grad.precision(8);
        sout_grad << "parallel " << num_procs << " " << myid << "\n"
            << "solution\n" << pmesh << grad_norm
            << "window_title 'Temperature gradient |grad T|'\n"
            << "window_geometry 1020 0 500 400\n"
            << "colorbar_numberformat '%.2f'\n"
            << "keys Rjlc\n" << flush;
    }

    // 9b. Paraview
    std::ostringstream run_tag;
    run_tag << "maxflux_qmax" << q_max;
    ParaViewDataCollection paraview_dc(run_tag.str(), &pmesh);

    if (paraview) {
        paraview_dc.SetPrefixPath("ParaView");
        paraview_dc.SetLevelsOfDetail(order);
        paraview_dc.SetDataFormat(VTKFormat::BINARY);
        paraview_dc.SetHighOrderOutput(true);
        paraview_dc.RegisterField("rho", &rho);
        paraview_dc.RegisterField("rho_filter", &rho_filter);
        paraview_dc.RegisterField("temperature", &T);
        paraview_dc.RegisterField("grad_norm", &grad_norm);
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
        csv.open("convergence_maxflux.csv");
        csv << "it,volume,res_flux,maxq,eps,iterErr,iter_time\n";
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

        // (1) forward filter:  (r_f^2 K + M) ρ~ = M_fc ρ
        rho.GetTrueDofs(rho_tv);
        beta_tv = beta;
        Vector rho_filter_tv(filter_fes.GetTrueVSize());
        filter.Mult(rho_tv, rho_filter_tv);
        rho_filter.SetFromTrueDofs(rho_filter_tv);

        // (2) objective and gradient:  volume, backward filter
        //       V       = ∫ ρ~ / |Ω|
        //       dV/drho = M_fc^T (r_f^2 K + M)^{-1} (1, φ_i) / |Ω|
        real_t vol = vol_qoi.Eval();
        vol_qoi.GetGrad(dvol_tilde);
        filter.MultTranspose(dvol_tilde, df0dx.GetBlock(0));
        df0dx.GetBlock(1) = 0.0;                        // V does not depend on beta

        // (3) max-flux constraint and gradient:
        //     forward:   K(ρ~) T = F_g,   T = 0 on Γ_c   (F_g: influx on Γ_h)
        //     G = 1/(2s) Σ_q m_q W_q (w_q − β_q)^2 ≤ ε,   w = |∇T|^2,
        //                                                s = q_max^4 |Ω_c|
        //     adjoint:   K(ρ~) λ = −dG/dT,   λ = 0 on Γ_c   (same K as the forward solve)
        //     dG/drho~ = ∫ k'(ρ~) ∇T·∇λ φ_i
        //     dG/drho  = M_fc^T (r_f^2 K + M)^{-1} dG/drho~
        //     dG/dbeta = −m W (w − β) / s
        double heat_runtime = MPI_Wtime();
        heat.Assemble();            // K(ρ~) changes every iteration
        heat.FSolve();
        heat_runtime = MPI_Wtime() - heat_runtime;

        const real_t fres = flux_residual.Eval();
        const real_t maxq = flux_residual.MaxFluxNorm();
        flux_residual.GetGrad(dGdT, dgflux.GetBlock(1));

        Vector adj_rhs(dGdT);
        adj_rhs.Neg();
        double adj_runtime = MPI_Wtime();
        heat.ASolve(adj_rhs);
        adj_runtime = MPI_Wtime() - adj_runtime;

        ParLinearForm sens_rhs(&filter_fes);
        sens_rhs.AddDomainIntegrator(new DomainLFIntegrator(dGdrho_tilde_cf, &sens_ir));
        sens_rhs.Assemble();
        std::unique_ptr<HypreParVector> sens_rhs_tv(sens_rhs.ParallelAssemble());
        filter.MultTranspose(*sens_rhs_tv, dgflux.GetBlock(0));

        // normalize the constraint by the current epsilon:  G/ε − 1 ≤ 0
        // (a violation of size ε stays O(1) for MMA as ε decays)
        fival(0) = fres / epsilon - 1.0;
        dgflux /= epsilon;

        // intermediate ParaView output, written before the MMA update so that
        // rho, rho~, T, |∇T| all belong to the same (current) design
        if (paraview && paraview_interval > 0 && it % paraview_interval == 0)
        {
            grad_norm.ProjectCoefficient(grad_norm_cf);
            paraview_dc.SetCycle(it);
            paraview_dc.SetTime(it);
            paraview_dc.Save();
        }

        // (4) box constraints:  rho ∈ [0,1],  β ∈ [0, q_max^2]  (move limits)
        for (int i = 0; i < n; i++)
        {
            tx_min[i] = std::max(real_t(0), rho_tv[i] - move);
            tx_max[i] = std::min(real_t(1), rho_tv[i] + move);
        }
        for (int i = 0; i < mq; i++)
        {
            tx_min[n+i] = std::max(real_t(0), beta_tv[i] - move * s_max);
            tx_max[n+i] = std::min(s_max,     beta_tv[i] + move * s_max);
        }

        // (5) MMA update on the stacked design  x = [ ρ ; β ]
        tx_local.GetBlock(0) = rho_tv;
        tx_local.GetBlock(1) = beta_tv;
        rho_old = rho_tv;

        // objective: volume fraction ∈ [0,1], already O(1), unscaled
        double mma_runtime = MPI_Wtime();
        mma.Update(tx_local, df0dx, vol, fival, &dgflux, tx_min, tx_max);
        mma_runtime = MPI_Wtime() - mma_runtime;
        rho.SetFromTrueDofs(tx_local.GetBlock(0));
        beta = tx_local.GetBlock(1);

        // measure iteration error
        ParGridFunction rho_old_gf(&control_fes);
        rho_old_gf.SetFromTrueDofs(rho_old);
        iterationError = rho_old_gf.ComputeL1Error(rho_cf);

        double iter_end_time = MPI_Wtime() - opt_start_time;
        double iter_runtime  = iter_end_time - iter_start_time;
        double elapsed_time  = MPI_Wtime() - init_time;   // includes the setup block

        if (myid == 0)
        {
            const int w = 14;               // column width
            mfem::out << "\niteration " << it << '\n' << left
                    << setw(w) << "volume"
                    << setw(w) << "res_flux"
                    << setw(w) << "eps"
                    << setw(w) << "fival"
                    << setw(w) << "maxq"
                    << setw(w) << "iterErr" << '\n'
                    << string(6*w, '=') << '\n'
                    << fixed      << setprecision(4) << setw(w) << vol
                    << scientific << setprecision(3) << setw(w) << fres
                    <<               setprecision(3) << setw(w) << epsilon
                    <<               setprecision(3) << setw(w) << fival(0)
                    << fixed      << setprecision(4) << setw(w) << maxq
                    << scientific << setprecision(4) << setw(w) << iterationError << "\n\n";

            // runtime outputs
            const int lw = 18;              // label width
            mfem::out << fixed << setprecision(2) << left
                    << setw(lw) << "heat solve"    << right << setw(8) << heat_runtime << " s\n" << left
                    << setw(lw) << "adjoint solve" << right << setw(8) << adj_runtime  << " s\n" << left
                    << setw(lw) << "MMA update"    << right << setw(8) << mma_runtime  << " s\n" << left
                    << setw(lw) << "iteration"     << right << setw(8) << iter_runtime << " s\n" << left
                    << setw(lw) << "total elapsed" << right << setw(8) << elapsed_time << " s   "
                    << setprecision(0) << floor(elapsed_time/3600) << "h "
                    << fmod(floor(elapsed_time/60), 60) << "m" << endl;

            csv << it << ','
                << scientific << setprecision(8) << vol << ','
                << fres << ','
                << maxq << ','
                << epsilon << ','
                << iterationError << ','
                << fixed << setprecision(4) << iter_runtime << '\n';
            csv.flush();
        }

        // (6) tighten the constraint tolerance
        // Epsilon decay: starts at init_it, then every decay_int iterations
        if (it == next_epsilon_decay)
        {
            epsilon = std::max(epsilon * decay, eps_floor);
            next_epsilon_decay += decay_int;
        }

        if (visualization)
        {
            grad_norm.ProjectCoefficient(grad_norm_cf);
            sout_filter << "parallel " << num_procs << " " << myid << "\n"
                << "solution\n" << pmesh << rho_filter << flush;
            sout_temp << "parallel " << num_procs << " " << myid << "\n"
                << "solution\n" << pmesh << T << flush;
            sout_grad << "parallel " << num_procs << " " << myid << "\n"
                << "solution\n" << pmesh << grad_norm << flush;
        }
    }

    double total_runtime = MPI_Wtime() - init_time;

    if (myid == 0)
    {
        csv.close();
        mfem::out << "\nfinished after " << (it - 1) << " iterations"
                  << "\ntotal runtime is " << fixed << setprecision(2) << total_runtime << " s\n";
    }

    // Post-process the final design. The last MMA update produced rho, beta
    // that were never evaluated: refilter and re-solve so rho, rho~, T, |∇T|
    // in the final output all belong to the same design.
    {
        rho.GetTrueDofs(rho_tv);
        Vector rho_filter_tv(filter_fes.GetTrueVSize());
        filter.Mult(rho_tv, rho_filter_tv);
        rho_filter.SetFromTrueDofs(rho_filter_tv);

        heat.Assemble();
        heat.FSolve();

        const real_t vol  = vol_qoi.Eval();
        const real_t fres = flux_residual.Eval();
        const real_t maxq = flux_residual.MaxFluxNorm();

        if (myid == 0)
        {
            mfem::out << "\nfinal design (after last MMA update)\n"
                      << "  volume     = " << fixed      << setprecision(4) << vol  << '\n'
                      << "  flux res   = " << scientific << setprecision(3) << fres << '\n'
                      << "  eps        = " << epsilon << '\n'
                      << "  flux fival = " << fres / epsilon - 1.0 << '\n'
                      << "  maxq       = " << fixed << setprecision(4) << maxq
                      << "  (q_max = " << q_max << ", max |∇T| on Ω_c)" << endl;
        }

        if (paraview)
        {
            grad_norm.ProjectCoefficient(grad_norm_cf);
            paraview_dc.SetCycle(it);
            paraview_dc.SetTime(it);
            paraview_dc.Save();
        }
    }

    return 0;
}
