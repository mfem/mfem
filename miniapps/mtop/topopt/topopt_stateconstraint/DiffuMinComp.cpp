// Heat conduction topology optimization with prescribed temperatures: minimize
// the thermal compliance (resistance) subject to a volume constraint.
//
//    min_ρ   C(ρ~) = ΔT^2 / ∫_Ω k(ρ~) |∇T|^2 dx
//    s.t.    (r_f^2 K + M) ρ~ = M_fc ρ                   (PDE filter)
//            -div(k(ρ~) ∇T) = 0,   T = 1 on Γ_h,  T = 0 on Γ_c
//            V(ρ~) = ∫ ρ~ dx / |Ω| ≤ V*
//            0 ≤ ρ ≤ 1
//
// With prescribed temperatures the thermal energy E = ∫ k(ρ~) |∇T|^2 equals
// ΔT times the heat flowing from Γ_h to Γ_c (test the heat equation with T),
// and is the minimum of ∫ k |∇S|^2 over all S with the same boundary values.
// The compliance C = ΔT^2 / E is the thermal resistance between the patches
// (ΔT = 1); minimizing it is the prescribed-temperature form of minimum
// compliance.  The energy property makes E self-adjoint:
//    dE/dρ~ = ∫ k'(ρ~) |∇T|^2 ψ_i dx  ≥ 0       (no adjoint solve)
//    dC/dρ~ = −(C / E) dE/dρ~
// MMA minimizes C / C_0 (C_0: initial design) so the objective starts at 1.
//
// Output per iteration: compliance C, volume fraction, volume fival
// (V / V* − 1), max |q| and max ρ~|q| (density-weighted, ρ~ clipped to [0,1]),
// with |q| = k(ρ~)|∇T| sampled at the nodes of the L2 output field, and the
// iteration error.
//
// Setup: Ω = (0,2)^2.  Γ_h (T = 1) is the middle of the top edge and Γ_c
// (T = 0) the middle of the bottom edge, each of length 0.5 centered at
// x = 1; the rest of ∂Ω is insulated.  The filter has ρ~ = 0 on ∂Ω except on
// the two patches.  A solid vertical strip of width w joining the patches has
// Q ≈ w / 2, i.e. V ≈ w / 2 as well, for w up to the patch length.
//
// |q| is singular at the four patch endpoints, so max |q| grows with mesh
// refinement there.
//
// Sample run:  mpirun -np 8 ./DiffuMinComp
//              mpirun -np 8 ./DiffuMinComp -vf 0.1 -vis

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
    int    ref_levels   = 5;          // uniform refinements of the 2 x 2 mesh
    int    order        = 2;
    real_t r_f          = 0.03;       // min filter length
    real_t vol_fraction = 0.2;        // V*: max volume fraction; also the initial design
    const int seed      = 0;          // random perturbation of the initial design
    int    max_it       = 200;
    real_t tol          = 1e-3;       // stopping tol on iteration error
    real_t move         = 0.1;        // MMA move limit

    bool visualization = false;
    bool paraview      = false;
    int  paraview_interval = 0;       // intermediate output interval; 0 disables it

    const real_t k_min    = 1e-3;     // SIMP void conductivity
    const real_t k_max    = 1.0;      // SIMP max conductivity
    const real_t exponent = 3.0;      // SIMP exponent

    const real_t T_hot  = 1.0;        // temperature on Γ_h (Γ_c has T = 0)
    const real_t bc_len = 0.5;        // length of the two patches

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

    // 2. Build the mesh: 2 x 2 square.
    Mesh mesh = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL, true, 2.0, 2.0);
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
        if (std::abs(y_avg - 2.0) < 1e-8)  { be->SetAttribute(hot_attr);  n_hot++; }
        else if (std::abs(y_avg) < 1e-8)   { be->SetAttribute(cold_attr); n_cold++; }
    }
    MFEM_VERIFY(n_hot > 0 && n_cold > 0,
                "hot / cold patches are not resolved by the mesh; increase -r");
    mesh.SetAttributes();

    ParMesh pmesh(MPI_COMM_WORLD, mesh);
    mesh.Clear();

    // 4. Define finite element collections and spaces
    H1_FECollection state_fec(order, dim);       // T
    H1_FECollection filter_fec(order, dim);
    L2_FECollection control_fec(order-1, dim, BasisType::GaussLobatto);
    L2_FECollection flux_fec(order, dim);        // |q| for output only

    ParFiniteElementSpace state_fes(&pmesh, &state_fec);
    ParFiniteElementSpace filter_fes(&pmesh, &filter_fec);
    ParFiniteElementSpace control_fes(&pmesh, &control_fec);
    ParFiniteElementSpace flux_fes(&pmesh, &flux_fec);

    // Printing all true dofs.
    HYPRE_BigInt state_size  = state_fes.GlobalTrueVSize();
    HYPRE_BigInt filter_size = filter_fes.GlobalTrueVSize();
    HYPRE_BigInt design_size = control_fes.GlobalTrueVSize();
    if (myid == 0)
    {
        cout << "\nstate dofs = " << state_size
             << ",  filter dofs = " << filter_size
             << ",  design dofs = " << design_size << endl;
    }

    // 5. Initialize all the grid functions and coefficients
    ParGridFunction rho(&control_fes);
    ParGridFunction rho_filter(&filter_fes);
    ParGridFunction flux_norm(&flux_fes); // |q| = k(ρ~)|∇T| (output only)
    flux_norm = 0.0;

    rho.Randomize(seed);
    rho -= 0.5;
    rho *= 0.1;
    rho += vol_fraction;
    rho_filter = vol_fraction;

    ConstantCoefficient one_cf(1.0);
    GridFunctionCoefficient rho_cf(&rho);
    GridFunctionCoefficient rho_filter_cf(&rho_filter);

    // SIMP conductivity: k(rho~) = k_min + rho~^p (k_max - k_min)
    SIMPCoefficient simp_cf(&rho_filter, k_min, k_max, exponent);                // k(rho~)
    SIMPGradCoefficient simp_grad_cf(&rho_filter, k_min, k_max, exponent);       // k'(rho~)

    // 6. Construct the solvers.
    // 6a. Heat diffusion solver (T = 1 on Γ_h, T = 0 on Γ_c, no source).
    ConstantCoefficient heat_source_cf(0.0);

    DiffusionSolver heat(state_fes, simp_cf);
    heat.SetEssentialBC(hot_attr, T_hot);
    heat.SetEssentialBC(cold_attr, 0.0);
    heat.SetHeatSource(heat_source_cf);

    ParGridFunction &T = heat.GetTemperature();

    // Q = ∫ k |∇T|^2 / T_hot^2 and dQ/drho~ = ∫ k' |∇T|^2 ψ_i / T_hot^2, both
    // integrated with the DiffusionIntegrator rule so that they are the exact
    // energy and derivative of the assembled K(rho~).  Q is the sum of its
    // linear form against the H1 filter basis, whose functions sum to one.
    GradTGradLambdaCoefficient gTgT_cf(&T, &T);                 // |∇T|^2
    ProductCoefficient energy_cf(simp_cf, gTgT_cf);             // k |∇T|^2
    ProductCoefficient denergy_cf(simp_grad_cf, gTgT_cf);       // k' |∇T|^2
    const FiniteElement &state_fe = *state_fes.GetFE(0);
    const IntegrationRule &sens_ir = DiffusionIntegrator::GetRule(state_fe, state_fe);

    auto heat_flow = [&](Vector *dQdrho_tilde)
    {
        ParLinearForm lf(&filter_fes);
        lf.AddDomainIntegrator(new DomainLFIntegrator(energy_cf, &sens_ir));
        lf.Assemble();
        std::unique_ptr<HypreParVector> lf_tv(lf.ParallelAssemble());
        real_t loc = lf_tv->Sum(), Q;
        MPI_Allreduce(&loc, &Q, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM, MPI_COMM_WORLD);
        if (dQdrho_tilde)
        {
            ParLinearForm dlf(&filter_fes);
            dlf.AddDomainIntegrator(new DomainLFIntegrator(denergy_cf, &sens_ir));
            dlf.Assemble();
            std::unique_ptr<HypreParVector> dlf_tv(dlf.ParallelAssemble());
            *dQdrho_tilde = *dlf_tv;
            *dQdrho_tilde /= T_hot * T_hot;
        }
        return Q / (T_hot * T_hot);
    };

    // |q| = k(ρ~)|∇T| and ρ~|q| sampled at the nodes of flux_fes; update_flux()
    // refreshes the |q| field and the global maxima of both
    FluxNormCoefficient flux_norm_cf(&T, simp_cf);
    TransformedCoefficient flux_w_cf(&rho_filter_cf, &flux_norm_cf,
        [](real_t r, real_t q) { return std::max(real_t(0), std::min(real_t(1), r)) * q; });
    ParGridFunction flux_w(&flux_fes);
    auto global_max = [&](const ParGridFunction &g)
    {
        real_t loc = g.Size() > 0 ? g.Max() : 0.0, glob;
        MPI_Allreduce(&loc, &glob, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX, MPI_COMM_WORLD);
        return glob;
    };
    real_t maxq = 0.0, maxq_w = 0.0;
    auto update_flux = [&]()
    {
        flux_norm.ProjectCoefficient(flux_norm_cf);
        flux_w.ProjectCoefficient(flux_w_cf);
        maxq   = global_max(flux_norm);
        maxq_w = global_max(flux_w);
    };

    // 6b. Min length scale filter solver
    PDEFilter filter(control_fes, filter_fes);
    filter.SetFilterRadius(r_f);
    DiffusionMassSolver &filter_solver = filter.GetSolver();
    for(int a = 1; a <= pmesh.bdr_attributes.Max(); a++){
        if (a != hot_attr && a != cold_attr) filter_solver.AddBoundaryID(a);
    }
    filter.Assemble();

    // 7. Construct the quantity of interest objects
    // volume constraint:  V / V* − 1 ≤ 0
    VolumeResidual vol_qoi(MPI_COMM_WORLD, &filter_fes, &rho_filter_cf, &one_cf,
                           vol_fraction);

    // 8. MMA optimizer and its per-iteration work vectors.
    const int n = control_fes.GetTrueVSize();
    const int num_con = 1;                          // constraint: volume

    Vector rho_tv(n), rho_old(n);
    rho.GetTrueDofs(rho_tv);

    // reference compliance C_0 of the initial design
    real_t C0;
    {
        Vector rho_filter_tv(filter_fes.GetTrueVSize());
        filter.Mult(rho_tv, rho_filter_tv);
        rho_filter.SetFromTrueDofs(rho_filter_tv);
        heat.Assemble();
        heat.FSolve();
        C0 = 1.0 / heat_flow(nullptr);
        if (myid == 0)
        {
            cout << "initial design: compliance C_0 = " << C0 << endl;
        }
    }

    Vector x_local(rho_tv);
    Vector a(num_con), c(num_con), d(num_con);
    a = 0.0; c = 1000.0; d = 0.0;
    mfem_mma::MMAOptimizerParallel mma(MPI_COMM_WORLD, n, num_con, x_local, a, c, d);

    Vector df0dx(n);                                // objective gradient  dR/drho
    Vector dQ_tilde(filter_fes.GetTrueVSize());     // dQ/drho~
    Vector fival(num_con);
    Vector dgdx(n);                                 // volume gradient  dV/drho
    Vector dvol_tilde(filter_fes.GetTrueVSize());   // dV/drho~
    Vector x_min(n), x_max(n);

    // 9. Visualizations
    // 9a. GLVis
    char vishost[] = "localhost";  int visport = 19916;
    socketstream sout_filter, sout_temp, sout_flux; // three 500 x 400 windows

    if (visualization) {
        update_flux();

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

        sout_flux.open(vishost, visport);
        sout_flux.precision(8);
        sout_flux << "parallel " << num_procs << " " << myid << "\n"
            << "solution\n" << pmesh << flux_norm
            << "window_title 'Heat flux |q|'\n"
            << "window_geometry 1020 0 500 400\n"
            << "colorbar_numberformat '%.2f'\n"
            << "keys Rjlc\n" << flush;
    }

    // 9b. Paraview
    std::ostringstream run_tag;
    run_tag << "mincomp_vf" << vol_fraction;
    ParaViewDataCollection paraview_dc(run_tag.str(), &pmesh);

    if (paraview) {
        paraview_dc.SetPrefixPath("ParaView");
        paraview_dc.SetLevelsOfDetail(order);
        paraview_dc.SetDataFormat(VTKFormat::BINARY);
        paraview_dc.SetHighOrderOutput(true);
        paraview_dc.RegisterField("rho", &rho);
        paraview_dc.RegisterField("rho_filter", &rho_filter);
        paraview_dc.RegisterField("temperature", &T);
        paraview_dc.RegisterField("flux_norm", &flux_norm);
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
        csv.open("convergence_mincomp.csv");
        csv << "it,comp,vol,fival,maxq,maxq_w,iterErr,iter_time\n";
    }

    // 10. Optimization loop.
    real_t iterationError = 1.0;
    double opt_start_time = MPI_Wtime();

    int it = 1;

    for (; it <= max_it && iterationError > tol; it++)
    {
        double iter_start_time = MPI_Wtime() - opt_start_time;

        // (1) forward filter:  (r_f^2 K + M) ρ~ = M_fc ρ
        rho.GetTrueDofs(rho_tv);
        Vector rho_filter_tv(filter_fes.GetTrueVSize());
        filter.Mult(rho_tv, rho_filter_tv);
        rho_filter.SetFromTrueDofs(rho_filter_tv);

        // (2) objective and gradient:
        //     forward:  K(ρ~) T = 0,   T = 1 on Γ_h,  T = 0 on Γ_c
        //     E       = ∫ k(ρ~) |∇T|^2,       dE/drho~ = ∫ k'(ρ~) |∇T|^2 ψ_i
        //     C       = 1 / E,                dC/drho~ = −(1 / E^2) dE/drho~
        //     MMA objective C / C_0;  d(C/C_0)/drho = M_fc^T (r_f^2 K + M)^{-1} dC/drho~ / C_0
        double heat_runtime = MPI_Wtime();
        heat.Assemble();            // K(ρ~) changes every iteration
        heat.FSolve();
        heat_runtime = MPI_Wtime() - heat_runtime;

        const real_t E = heat_flow(&dQ_tilde);
        const real_t comp = 1.0 / E;                         // compliance C
        const real_t obj  = comp / C0;                       // MMA objective
        dQ_tilde *= -1.0 / (E * E * C0);                     // d(C/C_0)/drho~
        filter.MultTranspose(dQ_tilde, df0dx);
        update_flux();                                       // |q| field, maxq, maxq_w

        // (3) volume constraint and gradient:  V / V* − 1 ≤ 0
        const real_t vol_ratio = vol_qoi.Eval();             // V / V*
        const real_t vol = vol_ratio * vol_fraction;         // volume fraction
        fival(0) = vol_ratio - 1.0;
        vol_qoi.GetGrad(dvol_tilde);
        filter.MultTranspose(dvol_tilde, dgdx);

        // intermediate ParaView output, written before the MMA update so that
        // rho, rho~, T all belong to the same (current) design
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

        // (5) MMA update
        x_local = rho_tv;
        rho_old = rho_tv;

        double mma_runtime = MPI_Wtime();
        mma.Update(x_local, df0dx, obj, fival, &dgdx, x_min, x_max);
        mma_runtime = MPI_Wtime() - mma_runtime;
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
            const int w = 14;               // column width
            mfem::out << "\niteration " << it << '\n' << left
                    << setw(w) << "comp"
                    << setw(w) << "vol"
                    << setw(w) << "fival"
                    << setw(w) << "maxq"
                    << setw(w) << "maxq(w)"
                    << setw(w) << "iterErr" << '\n'
                    << string(6*w, '=') << '\n'
                    << scientific << setprecision(4) << setw(w) << comp
                    << fixed      << setprecision(4) << setw(w) << vol
                    << scientific << setprecision(3) << setw(w) << fival(0)
                    << fixed      << setprecision(4) << setw(w) << maxq
                    <<               setprecision(4) << setw(w) << maxq_w
                    << scientific << setprecision(4) << setw(w) << iterationError << "\n\n";

            // runtime outputs
            const int lw = 18;              // label width
            mfem::out << fixed << setprecision(2) << left
                    << setw(lw) << "heat solve"    << right << setw(8) << heat_runtime << " s\n" << left
                    << setw(lw) << "MMA update"    << right << setw(8) << mma_runtime  << " s\n" << left
                    << setw(lw) << "iteration"     << right << setw(8) << iter_runtime << " s\n" << left
                    << setw(lw) << "total elapsed" << right << setw(8) << elapsed_time << " s   "
                    << setprecision(0) << floor(elapsed_time/3600) << "h "
                    << fmod(floor(elapsed_time/60), 60) << "m" << endl;

            csv << it << ','
                << scientific << setprecision(8) << comp << ','
                << vol << ','
                << fival(0) << ','
                << maxq << ','
                << maxq_w << ','
                << iterationError << ','
                << fixed << setprecision(4) << iter_runtime << '\n';
            csv.flush();
        }

        if (visualization)
        {
            sout_filter << "parallel " << num_procs << " " << myid << "\n"
                << "solution\n" << pmesh << rho_filter << flush;
            sout_temp << "parallel " << num_procs << " " << myid << "\n"
                << "solution\n" << pmesh << T << flush;
            sout_flux << "parallel " << num_procs << " " << myid << "\n"
                << "solution\n" << pmesh << flux_norm << flush;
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
    // never evaluated: refilter and re-solve so rho, rho~, T in the final
    // output all belong to the same design.
    {
        rho.GetTrueDofs(rho_tv);
        Vector rho_filter_tv(filter_fes.GetTrueVSize());
        filter.Mult(rho_tv, rho_filter_tv);
        rho_filter.SetFromTrueDofs(rho_filter_tv);

        heat.Assemble();
        heat.FSolve();

        const real_t comp = 1.0 / heat_flow(nullptr);
        const real_t vol  = vol_qoi.Eval() * vol_fraction;
        update_flux();

        if (myid == 0)
        {
            mfem::out << "\nfinal design (after last MMA update)\n"
                      << "  comp       = " << scientific << setprecision(4) << comp << '\n'
                      << "  vol        = " << fixed << setprecision(4) << vol
                      << "  (V* = " << vol_fraction << ")\n"
                      << "  fival      = " << scientific << setprecision(3) << vol / vol_fraction - 1.0 << '\n'
                      << "  maxq       = " << fixed << setprecision(4) << maxq
                      << "  (max |q| = k|∇T|)\n"
                      << "  maxq(w)    = " << maxq_w << "  (max ρ~|q|)" << endl;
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
