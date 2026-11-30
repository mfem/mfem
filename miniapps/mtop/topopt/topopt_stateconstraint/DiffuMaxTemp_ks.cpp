// Heat conduction topology optimization: minimize volume subject to a
// maximum-temperature constraint, approximated by a Kreisselmeier–Steinhauser
// (KS) aggregate of T.
//
//    min_ρ   V(ρ~) = ∫ ρ~ dx / |Ω|
//    s.t.    (r_f^2 K + M) ρ~ = M_fc ρ                  (PDE filter)
//            -div(k(ρ~) grad T) = q,   T = 0 on Γ_s     (heat sink)
//            KS(T) = 1/β ln( 1/|Ω| ∫ exp(β T) dx ) ≤ T_max,   β = β̂ / T_max
//            0 ≤ ρ ≤ 1
//
// KS ≤ max T for every β (KS → max T as β → ∞), so KS ≤ T_max does not
// guarantee max T ≤ T_max: both are reported every iteration.
//
// β̂ continuation (as the p increase of DiffuMaxTemp_pnorm): β̂ is held for the
// first init_it iterations, then β̂ ← min(β̂ · beta_growth, beta_max) every
// beta_int iterations.  KS is nondecreasing in β̂, so each increase tightens it.
//
// Sample run:  mpirun -np 8 ./DiffuMaxTemp_ks
//              mpirun -np 8 ./DiffuMaxTemp_ks -beta 32 -tmax 12 -mi 300
//              mpirun -np 8 ./DiffuMaxTemp_ks -beta 4 -bmax 32 -bg 2 -bi 50 -ii 20

#include "mfem.hpp"
#include "DiffuTopOpt.hpp"
#include "../topopt_maxlen/qoi.hpp"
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
    int    ref_levels   = 5;          // >= 5 needed to resolve the heat sink
    int    order        = 2;
    real_t r_f          = 0.03;       // min filter length
    real_t T_max        = 20.0;       // max temperature
    real_t beta_hat     = 4.0;        // dimensionless KS parameter (initial), β = β̂ / T_max
    int    ks_ir_order  = 0;          // quadrature order for exp(βT); 0 = 4 * order, > 0 fixed
    real_t rho0         = 0.5;        // initial design (mean, +/- 0.05 random perturbation)
    const int seed      = 0;          // random perturbation of the initial design
    int    max_it       = 200;
    real_t tol          = 1e-3;       // stopping tol on iteration error
    real_t move         = 0.1;        // MMA move limit

    bool visualization = false;
    bool paraview      = false;
    int  paraview_interval = 0;       // intermediate output interval; 0 disables it

    // β̂ continuation
    int    init_it     = 20;          // iterations before the first β̂ increase
    real_t beta_growth = 2.0;         // β̂ ← β̂ · beta_growth
    real_t beta_max    = 32.0;        // cap on β̂
    int    beta_int    = 50;          // increase interval of β̂

    const real_t k_min    = 1e-3;     // SIMP void conductivity
    const real_t k_max    = 1.0;      // SIMP max conductivity
    const real_t exponent = 3.0;      // SIMP exponent

    OptionsParser args(argc, argv);
    args.AddOption(&ref_levels, "-r", "--refine", "uniform refinement levels");
    args.AddOption(&order, "-o", "--order", "finite element order");
    args.AddOption(&r_f, "-rf", "--r_fwidth", "min filter width");
    args.AddOption(&T_max, "-tmax", "--t-max", "maximum allowed temperature");
    args.AddOption(&beta_hat, "-beta", "--ks-beta",
                    "dimensionless KS parameter, initial (beta = beta_hat / T_max)");
    args.AddOption(&ks_ir_order, "-kq", "--ks-quad-order",
                    "quadrature order for the KS integral; 0 = 4 * order, > 0 = fixed");
    args.AddOption(&beta_growth, "-bg", "--beta-growth", "growth factor of beta_hat (1 disables continuation)");
    args.AddOption(&beta_max, "-bmax", "--beta-max", "maximum beta_hat");
    args.AddOption(&beta_int, "-bi", "--beta-int", "increase interval of beta_hat");
    args.AddOption(&init_it, "-ii", "--init_it", "initial iterations before the first beta_hat increase");
    args.AddOption(&rho0, "-rho0", "--rho0", "initial design (mean)");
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
    MFEM_VERIFY(beta_growth >= 1.0 && beta_max >= beta_hat && beta_int > 0,
                "beta continuation needs beta_growth >= 1, beta_max >= beta, beta_int > 0.");
    MFEM_VERIFY(paraview_interval >= 0,
                "ParaView output interval must be nonnegative.");

    // 2. Build the mesh: 2 x 2 square.
    //    Heat sink (T = 0) on the bottom edge, x ∈ [0.95, 1.05].
    Mesh mesh = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL, true, 2.0, 2.0);
    const int dim = mesh.Dimension();

    // 3. Refine the mesh, mark the heat sink, and construct pmesh
    for (int l = 0; l < ref_levels; l++)
    {
        mesh.UniformRefinement();
    }

    const int sink_attr = mesh.bdr_attributes.Max() + 1;
    int n_sink = 0;
    for (int i = 0; i < mesh.GetNBE(); i++)
    {
        Element *be = mesh.GetBdrElement(i);
        Array<int> v;
        be->GetVertices(v);
        const real_t *v0 = mesh.GetVertex(v[0]), *v1 = mesh.GetVertex(v[1]);

        const real_t y_avg = 0.5 * (v0[1] + v1[1]);
        const real_t x_min = std::min(v0[0], v1[0]);
        const real_t x_max = std::max(v0[0], v1[0]);
        if (std::abs(y_avg) < 1e-8 && x_min >= 0.95 - 1e-8 && x_max <= 1.05 + 1e-8)
        {
            be->SetAttribute(sink_attr);
            n_sink++;
        }
    }
    // without a resolved sink the problem is pure Neumann with q > 0: no solution
    MFEM_VERIFY(n_sink > 0, "heat sink is not resolved by the mesh; increase -r");
    mesh.SetAttributes();

    ParMesh pmesh(MPI_COMM_WORLD, mesh);
    mesh.Clear();

    // 4. Define finite element collections and spaces
    H1_FECollection state_fec(order, dim);       // T, λ
    H1_FECollection filter_fec(order, dim);
    L2_FECollection control_fec(order-1, dim, BasisType::GaussLobatto);

    ParFiniteElementSpace state_fes(&pmesh, &state_fec);
    ParFiniteElementSpace filter_fes(&pmesh, &filter_fec);
    ParFiniteElementSpace control_fes(&pmesh, &control_fec);

    // Printing all true dofs.
    HYPRE_BigInt state_size  = state_fes.GlobalTrueVSize();
    HYPRE_BigInt filter_size = filter_fes.GlobalTrueVSize();
    HYPRE_BigInt design_size = control_fes.GlobalTrueVSize();
    if (myid == 0)
    {
        cout << "\nstate (T) dofs = " << state_size
             << ",  filter dofs = " << filter_size
             << ",  design dofs = " << design_size << endl;
    }

    // 5. Initialize all the grid functions and coefficients
    ParGridFunction rho(&control_fes);
    ParGridFunction rho_filter(&filter_fes);

    rho.Randomize(seed);
    rho -= 0.5;
    rho *= 0.1;
    rho += rho0;
    rho_filter = rho0;

    ConstantCoefficient one_cf(1.0);
    GridFunctionCoefficient rho_cf(&rho);
    GridFunctionCoefficient rho_filter_cf(&rho_filter);

    // SIMP conductivity: k(rho~) = k_min + rho~^p (k_max - k_min)
    SIMPCoefficient simp_cf(&rho_filter, k_min, k_max, exponent);                // k(rho~)
    SIMPGradCoefficient simp_grad_cf(&rho_filter, k_min, k_max, exponent);       // k'(rho~)

    // 6. Construct the solvers.
    // 6a. Heat diffusion solver (T = 0 on the heat sink, uniform source q = 1).
    ConstantCoefficient heat_source_cf(1.0);

    DiffusionSolver heat(state_fes, simp_cf);
    heat.SetEssentialBC(sink_attr, 0.0);
    heat.SetHeatSource(heat_source_cf);

    ParGridFunction &T      = heat.GetTemperature();
    ParGridFunction &lambda = heat.GetAdjoint();

    // output-only constraint fields (ParaView), nodal on T's space:
    //   ks_weight = exp(β (T − KS)) = |Ω| × (density of dKS/dT),  mean 1 over Ω
    //   T_excess  = (T − T_max)_+
    ParGridFunction ks_weight(&state_fes), T_excess(&state_fes);
    ks_weight = 0.0;  T_excess = 0.0;
    auto update_constraint_fields = [&](real_t agg)
    {
        for (int i = 0; i < T.Size(); i++)
        {
            ks_weight(i) = std::exp(beta_hat / T_max * (T(i) - agg));   // current β̂
            T_excess(i)  = std::max(T(i) - T_max, real_t(0));
        }
    };

    // dKS/drho~ = k'(rho~) gradT . gradλ,  integrated with the DiffusionIntegrator
    // rule so it is the exact derivative of the assembled K(rho~)
    GradTGradLambdaCoefficient gTgL_cf(&T, &lambda);
    ProductCoefficient dKSdrho_tilde_cf(simp_grad_cf, gTgL_cf);
    const FiniteElement &state_fe = *state_fes.GetFE(0);
    const IntegrationRule &sens_ir = DiffusionIntegrator::GetRule(state_fe, state_fe);

    // 6b. Min length scale filter solver
    PDEFilter filter(control_fes, filter_fes);
    filter.SetFilterRadius(r_f);
    DiffusionMassSolver &filter_solver = filter.GetSolver();
    for(int a = 1; a <= pmesh.bdr_attributes.Max(); a++){
        if (a != sink_attr) filter_solver.AddBoundaryID(a);
    }
    filter.Assemble();

    // 7. Construct the quantity of interest objects
    // volume of rho~ relative to |Omega|  (vol_fraction = 1 so V* = |Omega|)
    VolumeResidual vol_qoi(MPI_COMM_WORLD, &filter_fes, &rho_filter_cf, &one_cf, 1.0);

    // temperature KS:  KS(T) = 1/β ln( 1/|Ω| ∫ exp(βT) ),  β = β̂ / T_max
    TemperatureKS temp_ks(T, beta_hat, T_max, ks_ir_order);
    if (myid == 0)
    {
        cout << "KS quadrature order = " << temp_ks.GetIntRuleOrder() << endl;
    }

    // 8. MMA optimizer and its per-iteration work vectors.
    const int n = control_fes.GetTrueVSize();
    const int m = state_fes.GetTrueVSize();
    const int num_con = 1;                          // constraints: max temperature

    Vector rho_tv(n), rho_old(n), T_tv(m);
    rho.GetTrueDofs(rho_tv);

    Vector a(num_con), c(num_con), d(num_con);
    a = 0.0; c = 1000.0; d = 0.0;
    mfem_mma::MMAOptimizerParallel mma(MPI_COMM_WORLD, n, num_con, rho_tv, a, c, d);

    // 8a. objective initialization
    Vector df0dx(n);                                // dV/drho
    Vector dvol_tilde(filter_fes.GetTrueVSize());   // dV/drho~

    // 8b. local constraints
    Vector fival(num_con);
    Vector dfidx[num_con];

    Vector dKSdrho(n);                              // dKS/drho
    Vector dKSdT(m);                                // dKS/dT  (adjoint rhs = -dKS/dT)

    // 8c. mma upper and lower bounds
    Vector tx_min(n), tx_max(n);

    // 9. Visualizations
    // 9a. GLVis
    char vishost[] = "localhost";  int visport = 19916;
    socketstream sout_filter, sout_temp;

    if (visualization) {
        sout_filter.open(vishost, visport);
        sout_filter.precision(8);

        sout_filter << "parallel " << num_procs << " " << myid << "\n"
            << "solution\n" << pmesh << rho_filter
            << "window_title 'Filtered density rho~'\n"
            << "window_geometry 0 0 800 600\n"
            << "colorbar_numberformat '%.2f'\n"
            << "keys Rjlc\n" << flush;

        sout_temp.open(vishost, visport);
        sout_temp.precision(8);

        sout_temp << "parallel " << num_procs << " " << myid << "\n"
            << "solution\n" << pmesh << T
            << "window_title 'Temperature T'\n"
            << "window_geometry 810 0 800 600\n"
            << "colorbar_numberformat '%.2f'\n"
            << "keys Rjlc\n" << flush;
    }

    // 9b. Paraview
    std::ostringstream run_tag;
    run_tag << "maxtemp_ks_beta" << beta_hat << "-" << beta_max << "_tmax" << T_max;
    ParaViewDataCollection paraview_dc(run_tag.str(), &pmesh);

    if (paraview) {
        paraview_dc.SetPrefixPath("ParaView");
        paraview_dc.SetLevelsOfDetail(order);
        paraview_dc.SetDataFormat(VTKFormat::BINARY);
        paraview_dc.SetHighOrderOutput(true);
        paraview_dc.RegisterField("rho", &rho);
        paraview_dc.RegisterField("rho_filter", &rho_filter);
        paraview_dc.RegisterField("temperature", &T);
        paraview_dc.RegisterField("ks_weight", &ks_weight);
        paraview_dc.RegisterField("T_excess", &T_excess);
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
        csv.open("convergence_ks.csv");
        csv << "it,volume,ks,maxT,fival,beta,iterErr,iter_time\n";
    }

    // 10. Optimization loop.
    real_t iterationError = 1.0;

    double opt_start_time = MPI_Wtime();

    // Track next iteration for the β̂ increase
    int next_beta_increase = init_it;

    int it = 1;
    for (; (it <= init_it) || (it <= max_it && iterationError > tol); it++)
    {
        double iter_start_time = MPI_Wtime() - opt_start_time;

        // (1) forward filter:  (r_f^2 K + M) ρ~ = M_fc ρ
        rho.GetTrueDofs(rho_tv);
        Vector rho_filter_tv(filter_fes.GetTrueVSize());
        filter.Mult(rho_tv, rho_filter_tv);
        rho_filter.SetFromTrueDofs(rho_filter_tv);

        // (2) objective and gradient:  volume, backward filter
        //       V       = ∫ ρ~ / |Ω|
        //       dV/drho = M_fc^T (r_f^2 K + M)^{-1} (1, φ_i) / |Ω|
        real_t vol = vol_qoi.Eval();
        vol_qoi.GetGrad(dvol_tilde);
        filter.MultTranspose(dvol_tilde, df0dx);

        // (3) max-temperature constraint and gradient:
        //     heat forward, constraint value, heat backward, backward filter
        //     forward:   K(ρ~) T = q,                     T = 0 on Γ_s
        //     KS = 1/β ln( 1/|Ω| ∫ exp(βT) ) ≤ T_max
        //     dKS/dT_i  = ∫ exp(βT) φ_i / ∫ exp(βT)
        //     adjoint:  K(ρ~) λ = −dKS/dT,   λ = 0 on Γ_s   (same K as the forward solve)
        //     dKS/drho~ = ∫ k'(ρ~) ∇T·∇λ φ_i
        //     dKS/drho  = M_fc^T (r_f^2 K + M)^{-1} dKS/drho~
        double heat_runtime = MPI_Wtime();
        heat.Assemble();            // K(ρ~) changes every iteration
        heat.FSolve();
        heat_runtime = MPI_Wtime() - heat_runtime;

        T.GetTrueDofs(T_tv);
        real_t maxT_loc = T_tv.Max(), maxT;
        MPI_Allreduce(&maxT_loc, &maxT, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX, MPI_COMM_WORLD);

        real_t ks = temp_ks.Eval();
        temp_ks.GetGrad(dKSdT);

        Vector adj_rhs(dKSdT);
        adj_rhs.Neg();
        double adj_runtime = MPI_Wtime();
        heat.ASolve(adj_rhs);
        adj_runtime = MPI_Wtime() - adj_runtime;

        ParLinearForm sens_rhs(&filter_fes);
        sens_rhs.AddDomainIntegrator(new DomainLFIntegrator(dKSdrho_tilde_cf, &sens_ir));
        sens_rhs.Assemble();
        std::unique_ptr<HypreParVector> sens_rhs_tv(sens_rhs.ParallelAssemble());
        filter.MultTranspose(*sens_rhs_tv, dKSdrho);

        // constraint normalized by T_max:  KS/T_max − 1 ≤ 0
        fival(0) = ks / T_max - 1.0;                    // update constraint value
        dKSdrho /= T_max;
        dfidx[0] = dKSdrho;                             // update constraint gradient

        // intermediate ParaView output, written before the MMA update so that
        // rho, rho~, T and the constraint fields all belong to the same (current) design
        if (paraview && paraview_interval > 0 && it % paraview_interval == 0)
        {
            update_constraint_fields(ks);
            paraview_dc.SetCycle(it);
            paraview_dc.SetTime(it);
            paraview_dc.Save();
        }

        // (4) box constraints:  rho ∈ [0,1]  (move limits)
        for (int i = 0; i < n; i++)
        {
            tx_min[i] = std::max(real_t(0), rho_tv[i] - move);
            tx_max[i] = std::min(real_t(1), rho_tv[i] + move);
        }

        // (5) MMA update on rho
        rho_old = rho_tv;

        // objective: volume fraction V = ∫ρ~/|Ω| ∈ [0,1], already O(1), unscaled
        double mma_runtime = MPI_Wtime();
        mma.Update(rho_tv, df0dx, vol, fival, dfidx, tx_min, tx_max);
        mma_runtime = MPI_Wtime() - mma_runtime;
        rho.SetFromTrueDofs(rho_tv);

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
                    << setw(w) << "KS"
                    << setw(w) << "maxT"
                    << setw(w) << "fival"
                    << setw(w) << "beta"
                    << setw(w) << "iterErr" << '\n'
                    << string(6*w, '=') << '\n'
                    << fixed      << setprecision(4) << setw(w) << vol
                    <<               setprecision(4) << setw(w) << ks
                    <<               setprecision(4) << setw(w) << maxT
                    << scientific << setprecision(3) << setw(w) << fival(0)
                    << fixed      << setprecision(1) << setw(w) << beta_hat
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
                << ks << ','
                << maxT << ','
                << fival(0) << ','
                << fixed << setprecision(2) << beta_hat << ','
                << scientific << setprecision(8) << iterationError << ','
                << fixed << setprecision(4) << iter_runtime << '\n';
            csv.flush();
        }

        // (6) sharpen the max-temperature approximation
        // β̂ increase: starts at init_it, then every beta_int iterations
        if (it == next_beta_increase)
        {
            beta_hat = std::min(beta_hat * beta_growth, beta_max);
            temp_ks.SetBeta(beta_hat);
            next_beta_increase += beta_int;
        }

        if (visualization)
        {
            sout_filter << "parallel " << num_procs << " " << myid << "\n"
                << "solution\n" << pmesh << rho_filter << flush;

            sout_temp << "parallel " << num_procs << " " << myid << "\n"
                << "solution\n" << pmesh << T << flush;
        }
    }

    double total_runtime = MPI_Wtime() - init_time;

    if (myid == 0)
    {
        csv.close();
        mfem::out << "\nfinished after " << (it - 1) << " iterations"
                  << "\ntotal runtime is " << fixed << setprecision(2) << total_runtime << " s\n";
    }

    // Post-process the final design. The last MMA update produced a rho that
    // was never evaluated: refilter and re-solve so rho, rho~, T in the final
    // output all belong to the same design.
    {
        rho.GetTrueDofs(rho_tv);
        Vector rho_filter_tv(filter_fes.GetTrueVSize());
        filter.Mult(rho_tv, rho_filter_tv);
        rho_filter.SetFromTrueDofs(rho_filter_tv);

        heat.Assemble();
        heat.FSolve();

        T.GetTrueDofs(T_tv);
        real_t maxT_loc = T_tv.Max(), maxT;
        MPI_Allreduce(&maxT_loc, &maxT, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX, MPI_COMM_WORLD);

        const real_t vol   = vol_qoi.Eval();
        const real_t ks    = temp_ks.Eval();

        if (myid == 0)
        {
            mfem::out << "\nfinal design (after last MMA update)\n"
                      << "  volume = " << fixed      << setprecision(4) << vol   << '\n'
                      << "  KS     = " <<                                 ks    << '\n'
                      << "  fival  = " << scientific << setprecision(3) << ks / T_max - 1.0 << '\n'
                      << "  maxT   = " << fixed      << setprecision(4) << maxT
                      << "  (T_max = " << T_max << ", beta_hat = " << beta_hat << ")" << endl;
        }

        if (paraview)
        {
            update_constraint_fields(ks);
            paraview_dc.SetCycle(it);
            paraview_dc.SetTime(it);
            paraview_dc.Save();
        }
    }

    return 0;
}
