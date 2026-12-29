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
//            -----------------------------------------------------
//            Chladni Miniapp:  Sand figures on a vibrating plate
//            -----------------------------------------------------
//
// This miniapp shows the figures that sand forms on a plate with a free edge
// when the plate is shaken at a point, as in Ernst Chladni's experiments, and
// lets you hear the plate. The plate is approximated by a membrane with a free
// edge, the classical model of Chladni's square-plate figures:
//
//    u_tt + C u_t = c^2 Lap(u) + s(t) g(x),   du/dn = 0 on the boundary,
//
// where g is a small bump at the driver point -x, the damping C is stronger for
// higher modes, and c is set so that the lowest mode has the frequency -pitch.
// We use linear elements, a lumped mass matrix and explicit central
// differences. The sand is modelled by its density, which diffuses where the
// plate shakes, so that it collects along the nodal lines, and is slowly
// re-sprinkled so that new figures can form. By default the plate steps
// through the resonances that the driver excites, while -freq and -sweep shake
// it at a fixed or gliding frequency. See README.md for playing the sound in
// real time and for making a video with sound (in output/).
//
// Compile with: make chladni
//
// Sample runs:
//    chladni
//    chladni -freq 400
//    chladni -freq 150 -sweep 300 -t 10
//    chladni -freq 150 -sweep 600 -t 20
//    chladni -x '0 0'
//    chladni -m ../../../data/disc-nurbs.mesh -r 4
//    chladni -m ../../../data/disc-nurbs.mesh -r 4 -freq 379.8
//    chladni -m ../../../data/disc-nurbs.mesh -r 4 -freq 150 -sweep 400 -t 6
//    chladni -freq 400 -grains 30000
//
// Frequencies close to one of the printed mode frequencies, which depend on
// the mesh and on -r, give the clearest figures. Higher figures need a finer
// mesh (-r) and sharper resonances (larger -decay).

#include "mfem.hpp"
#include <algorithm>
#include <chrono>
#include <complex>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

using namespace std;
using namespace mfem;

int main(int argc, char *argv[])
{
   // 1. Parse command-line options.
   const char *mesh_file = "../../../data/inline-quad.mesh";
   int ref_levels = 3, num_grains = 0;
   real_t pitch = 100.0, duration = 0.0, decay = 0.5, frequency = 0.0;
   real_t sweep = 0.0, hold = 1.2;
   Vector driver({0.5, 0.5});
   bool visualization = true, sound = false, loop = true, video = false;

   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh", "Mesh file to use.");
   args.AddOption(&ref_levels, "-r", "--refine", "Number of refinements.");
   args.AddOption(&pitch, "-pitch", "--pitch",
                  "Frequency of the plate's lowest mode in Hz.");
   args.AddOption(&driver, "-x", "--driver", "Driver position relative to "
                  "the bounding box, '0.5 0.5' is the center.");
   args.AddOption(&decay, "-decay", "--decay",
                  "Decay time of the lowest mode in seconds.");
   args.AddOption(&frequency, "-freq", "--frequency",
                  "Shake the plate at this frequency in Hz.");
   args.AddOption(&sweep, "-sweep", "--sweep",
                  "Glide the -freq frequency linearly to this one in Hz.");
   args.AddOption(&hold, "-hold", "--hold-time",
                  "Without -freq: seconds spent on each resonance.");
   args.AddOption(&duration, "-t", "--duration", "Run time in seconds "
                  "(default: 4 for -freq, 10 for a sweep, otherwise once up "
                  "the resonances). In a -play-sound loop, only the time of "
                  "one sweep pass.");
   args.AddOption(&sound, "-play-sound", "--play-sound", "-no-play-sound",
                  "--no-play-sound", "Play in real time: write the sound as "
                  "raw 16-bit mono PCM to the standard output.");
   args.AddOption(&loop, "-loop", "--loop", "-no-loop", "--no-loop",
                  "With -play-sound, play in a loop until stopped.");
   args.AddOption(&video, "-video", "--video", "-no-video", "--no-video",
                  "Write the sound once (paced only with -play-sound) and "
                  "save GLVis frames in the directory output/, which must "
                  "exist.");
   args.AddOption(&num_grains, "-grains", "--grains", "Draw the sand as about "
                  "this many grains instead of a smooth density, e.g. 30000 "
                  "(10000 or fewer with -play-sound); planar meshes only.");
   args.AddOption(&visualization, "-vis", "--visualization", "-no-vis",
                  "--no-visualization",
                  "Enable or disable GLVis visualization.");
   args.Parse();
   if (!args.Good())
   {
      args.PrintUsage(cerr);
      return 1;
   }
   if (pitch <= 0.0 || decay <= 0.0 || hold <= 0.0 ||
       frequency < 0.0 || sweep < 0.0 || (sweep > 0.0 && frequency == 0.0) ||
       num_grains < 0 || (video && !visualization))
   {
      cerr << "-pitch, -decay and -hold must be positive, -freq, -sweep and "
           << "-grains not negative, -sweep needs -freq, and -video needs "
           << "GLVis.\n";
      return 1;
   }
   // Sample rate, number of computed modes, and GLVis frames every vis_steps
   // samples (fewer when playing or drawing grains, so that GLVis keeps up,
   // and 25 per second for -video). When playing, the sound goes to stdout
   // and all messages to stderr. A video is played once, paced to the wall
   // clock only with -play-sound.
   const int rate = 44100, num_modes = 30;
   const int vis_steps =
      rate / (video ? 25 : (sound || num_grains > 0) ? 10 : 100);
   if (sound || video) { mfem::out.SetStream(cerr); }
   args.PrintOptions(mfem::out);
   if (sound && num_grains > 10000)
   {
      mfem::out << "With -play-sound, more than 10000 grains may not keep "
                << "up.\n";
   }
   const bool paced = sound;
   if (video) { sound = true; loop = false; }
   if (sweep <= 0.0) { sweep = frequency; }

   // With -video, GLVis saves the images by their absolute path in output/,
   // or in its own directory if $PWD is unset or has blanks.
   string dir = getenv("PWD") ? getenv("PWD") + string("/output/") : "";
   if (video && (dir.empty() || dir.find_first_of(" \t\n") != string::npos))
   {
      mfem::out << "$PWD is unset or has blanks, so GLVis saves the images "
                << "in the directory where it was started.\n";
      dir = "";
   }
   else if (video && !ifstream(dir)) // opening a directory fails if missing
   {
      mfem::out << "No directory output: create it first, e.g. with "
                << "mkdir output.\n";
      return 1;
   }

   // 2. Read and refine the mesh, and define the H1 space.
   Mesh mesh(mesh_file);
   for (int l = 0; l < ref_levels; l++) { mesh.UniformRefinement(); }
   const bool nc = mesh.Nonconforming(); // hanging nodes are not constrained
   if (nc || (num_grains > 0 && (mesh.Dimension() != 2 ||
                                 mesh.SpaceDimension() != 2)))
   {
      mfem::out << (nc ? "The mesh must be conforming.\n"
                    : "-grains needs a planar 2D mesh.\n");
      return 1;
   }
   H1_FECollection fec(1, mesh.Dimension());
   FiniteElementSpace fes(&mesh, &fec);

   // 3. Assemble the lumped mass ml and the stiffness matrix K (with natural
   //    boundary conditions), and bound the largest eigenvalue of ml^{-1} K
   //    by Gershgorin's theorem.
   BilinearForm mf(&fes), kf(&fes);
   mf.AddDomainIntegrator(new LumpedIntegrator(new MassIntegrator));
   kf.AddDomainIntegrator(new DiffusionIntegrator);
   mf.Assemble();
   kf.Assemble();
   mf.Finalize();
   kf.Finalize();
   SparseMatrix &K = kf.SpMat();
   const int n = K.Height();
   Vector ml(n);
   mf.SpMat().GetRowSums(ml);
   real_t lam_max = 0.0;
   for (int i = 0; i < n; i++)
   {
      lam_max = max(lam_max, K.GetRowNorml1(i) / ml(i));
   }
   auto mdot = [&](const Vector &x, const Vector &y)
   {
      real_t s = 0.0;
      for (int i = 0; i < n; i++) { s += x(i) * ml(i) * y(i); }
      return s;
   };

   // 4. Snap the driver to the nearest vertex (dof). The forcing shape g is a
   //    smooth bump around it, with radius 5% of the bounding box diagonal,
   //    minus its mean, so that the constant mode is not excited.
   const int sdim = mesh.SpaceDimension();
   FiniteElementSpace xfes(&mesh, &fec, sdim, Ordering::byVDIM);
   GridFunction xyz(&xfes);
   auto identity = [](const Vector &x, Vector &y) { y = x; };
   VectorFunctionCoefficient id(sdim, identity);
   xyz.ProjectCoefficient(id);
   auto dof = [&](int i) { return Vector(xyz.GetData() + sdim * i, sdim); };
   Vector lo, hi, p(sdim), g(n);
   mesh.GetBoundingBox(lo, hi);
   for (int d = 0; d < sdim; d++)
   {
      p(d) = lo(d) + (d < driver.Size() ? driver(d) : 0.5) * (hi(d) - lo(d));
   }
   int i0 = 0;
   for (int i = 1; i < n; i++)
   {
      if (dof(i).DistanceTo(p) < dof(i0).DistanceTo(p)) { i0 = i; }
   }
   for (int i = 0; i < n; i++)
   {
      const real_t r = dof(i).DistanceTo(dof(i0)) / (0.05 * lo.DistanceTo(hi));
      g(i) = r < 1.0 ? pow(cos(M_PI_2 * r), 2) : 0.0;
   }
   const real_t g_int = ml * g;
   g -= g_int / ml.Sum();

   // 5. Compute the lowest eigenpairs of K x = lambda ml x by inverse
   //    iteration on a subspace orthogonal to the constant mode (lambda = 0),
   //    with extra vectors for faster convergence. In each iteration the
   //    subspace is orthonormalized in the ml-inner product and the Ritz
   //    vectors are found by diagonalizing H = X^T K X with Jacobi rotations.
   //    15 iterations converge the printed frequencies on the sample meshes.
   const int nv = num_modes + num_modes / 2 + 3;
   if (nv >= n)
   {
      mfem::out << "The mesh is too coarse, refine it with -r.\n";
      return 1;
   }
   vector<Vector> X(nv, Vector(n)), Y(nv, Vector(n));
   Vector lam(nv), Kx(n), b(n), c0(n);
   c0 = 1.0 / sqrt(ml.Sum()); // the normalized constant mode
   DenseMatrix H(nv), V(nv);
   vector<int> order(nv);
   auto rot = [](real_t &x, real_t &y, real_t c, real_t s)
   {
      const real_t x0 = x;
      x = c * x0 - s * y;
      y = s * x0 + c * y;
   };
   DSmoother jacobi(K);
   CGSolver cg;
   cg.SetOperator(K);
   cg.SetPreconditioner(jacobi);
   const real_t eps = numeric_limits<real_t>::epsilon();
   cg.SetRelTol(max(real_t(1e-6), 100 * eps));
   cg.SetMaxIter(10000);
   cg.iterative_mode = true;
   for (int j = 0; j < nv; j++) { X[j].Randomize(j + 1); }
   for (int it = 0; it < 15; it++)
   {
      for (int j = 0; it > 0 && j < nv; j++)
      {
         for (int i = 0; i < n; i++) { b(i) = ml(i) * X[j](i); }
         X[j] /= lam(j); // initial guess
         cg.Mult(b, X[j]);
      }
      for (int j = 0; j < nv; j++)
      {
         for (int pass = 0; pass < 2; pass++) // Gram-Schmidt, twice
         {
            X[j].Add(-mdot(c0, X[j]), c0);
            for (int k = 0; k < j; k++) { X[j].Add(-mdot(X[k], X[j]), X[k]); }
         }
         X[j] /= sqrt(mdot(X[j], X[j]));
      }
      for (int j = 0; j < nv; j++)
      {
         K.Mult(X[j], Kx);
         for (int i = 0; i < nv; i++) { H(i, j) = X[i] * Kx; }
      }
      V.Diag(1.0, nv);
      for (int jac = 0; jac < 20; jac++)
      {
         for (int i = 0; i < nv; i++)
         {
            for (int j = i + 1; j < nv; j++)
            {
               if (abs(H(i, j)) <= eps * (abs(H(i, i)) + abs(H(j, j))))
               {
                  continue;
               }
               const real_t th = (H(j, j) - H(i, i)) / (2.0 * H(i, j));
               const real_t t = (th < 0 ? -1 : 1) / (abs(th) + hypot(th, 1));
               const real_t c = 1.0 / hypot(t, 1), s = t * c;
               for (int m = 0; m < nv; m++)
               {
                  rot(H(m, i), H(m, j), c, s);
                  rot(V(m, i), V(m, j), c, s);
               }
               for (int m = 0; m < nv; m++) { rot(H(i, m), H(j, m), c, s); }
            }
         }
      }
      for (int j = 0; j < nv; j++) { order[j] = j; }
      sort(order.begin(), order.end(),
      [&](int j1, int j2) { return H(j1, j1) < H(j2, j2); });
      for (int j = 0; j < nv; j++)
      {
         Y[j] = 0.0;
         for (int k = 0; k < nv; k++) { Y[j].Add(V(k, order[j]), X[k]); }
         lam(j) = H(order[j], order[j]);
      }
      swap(X, Y);
   }
   const real_t lam1 = lam(0);
   mfem::out << "Number of unknowns: " << n << endl;
   if (!(lam1 > 1e-8 * lam_max)) // another zero eigenvalue, or NaN
   {
      mfem::out << "The mesh must be connected.\n";
      return 1;
   }

   // 6. Tune the wave speed to the pitch. The damping C = alpha + beta c^2 K
   //    gives mode w the decay rate (alpha + beta w^2)/2, with 30% of the
   //    damping of the lowest mode from the beta term. The time step (with
   //    nsub steps per sample) satisfies the stability condition of the
   //    highest mode, s (1 + 2 beta/dt) + 2 alpha dt < 4 with s = (dt w)^2.
   const real_t w1 = 2.0 * M_PI * pitch, c2 = w1 * w1 / lam1, b_part = 0.3;
   const real_t alpha = 2.0 * (1.0 - b_part) / decay;
   const real_t beta = 2.0 * b_part / (decay * w1 * w1);
   int nsub = 1;
   real_t dt = 1.0 / rate;
   while (dt * dt * c2 * lam_max * (1.0 + 2.0 * beta / dt) + 2.0 * alpha * dt
          > 0.9 * 4.0)
   {
      dt = 1.0 / (real_t(rate) * ++nsub);
   }
   mfem::out << "Wave speed c = " << sqrt(c2) << ", time steps per sample: "
             << nsub << endl;

   // 7. The predicted steady response at the driver to a unit sine of
   //    frequency fr, summed over the computed modes. Modes with (nearly)
   //    equal frequencies form one resonance, skipped if the driver is close
   //    to their nodal lines. Each is played with the amplitude 1/response.
   Vector coupling(num_modes);
   for (int j = 0; j < num_modes; j++)
   {
      coupling(j) = X[j](i0) * mdot(X[j], g);
   }
   auto response = [&](real_t fr)
   {
      const real_t om = 2.0 * M_PI * fr;
      complex<real_t> r = 0.0;
      for (int j = 0; j < num_modes; j++)
      {
         const real_t wj2 = c2 * lam(j);
         r += coupling(j) / complex<real_t>(wj2 - om * om,
                                            om * (alpha + beta * wj2));
      }
      return abs(r);
   };
   vector<real_t> res_f, res_a;
   real_t r_max = max(response(frequency), response(sweep));
   mfem::out << "Mode frequencies in Hz, in parentheses if the driver barely "
             << "excites them:";
   for (int j = 0, k, col = 0; j < num_modes; j = k, col++)
   {
      real_t cj = coupling(j);
      for (k = j + 1; k < num_modes && lam(k) < 1.01 * lam(j); k++)
      {
         cj += coupling(k);
      }
      const real_t fj = pitch * sqrt(lam(j) / lam1);
      const bool play = abs(cj) * ml.Sum() > 0.1 * g_int;
      ostringstream cell; // 8 values per line, right-aligned in 10 columns
      cell << (play ? "" : "(") << round(10 * fj) / 10 << (play ? "" : ")");
      mfem::out << (col % 8 ? "" : "\n") << setw(10) << cell.str();
      if (play)
      {
         res_f.push_back(fj);
         res_a.push_back(1.0 / response(fj));
      }
      if (fj > min(frequency, sweep) && fj < max(frequency, sweep))
      {
         r_max = max(r_max, response(fj));
      }
   }
   mfem::out << endl;
   const bool stepping = frequency <= 0.0;
   const int nr = res_f.size();
   if (stepping && nr == 0)
   {
      mfem::out << "The driver excites none of the modes, try another driver "
                << "position.\n";
      return 1;
   }
   if (duration <= 0.0)
   {
      duration = stepping ? nr * hold : (sweep != frequency) ? 10.0 : 4.0;
   }

   // 8. The input signal s = a sin(phase), where the frequency and amplitude
   //    at time t are fixed, follow a sweep going up and down in alternate
   //    passes, or step up and down the resonances with a glide of 30 ms
   //    between them. The phase is integrated from the frequency.
   auto resonance = [&](long q)
   {
      const long i = nr > 1 ? q % (2 * nr - 2) : 0;
      return i < nr ? i : 2 * nr - 2 - i;
   };
   double phase = 0.0;
   real_t freq = 0.0; // the current frequency, shown in the GLVis window
   auto signal = [&](double t, real_t step)
   {
      real_t amp = 1.0;
      if (stepping)
      {
         const long q = long(t / hold);
         const long i = resonance(q), i_old = resonance(max(q - 1, 0L));
         const real_t w = min(1.0, (t - q * hold) / 0.03);
         freq = res_f[i_old] + w * (res_f[i] - res_f[i_old]);
         amp = res_a[i_old] + w * (res_a[i] - res_a[i_old]);
      }
      else
      {
         const double s = fmod(t, 2.0 * duration) / duration;
         freq = frequency + (sweep - frequency) * (s < 1.0 ? s : 2.0 - s);
      }
      phase += freq * step;
      phase -= floor(phase);
      return amp * sin(2.0 * M_PI * phase);
   };

   // 9. The sand density, uniform at first. Its mobility is mu a, where
   //    a = max(avg/max(avg) - thresh, 0) + floor and avg is the running
   //    average of u^2 over t_avg seconds: the sand only moves where the
   //    plate shakes enough. The sand relaxes towards the uniform layer over
   //    t_sprinkle seconds. It is updated every few samples with the step
   //    dts, stable since dts mu (1 + floor) lam_max <= 0.9.
   const real_t thresh = 0.005, a_floor = 0.002, t_avg = 0.03, t_sprinkle = 2;
   const real_t mu = 0.2 * pow(lo.DistanceTo(hi), 2);
   const real_t dts_max = 0.9 / (mu * (1.0 + a_floor) * lam_max);
   const int sand_steps = max(1, int(dts_max * rate));
   const real_t dts = min(real_t(sand_steps) / rate, dts_max);
   Vector u(n), u_old(n), w(n), avg(n), flux(n);
   GridFunction sand(&fes);
   u = u_old = avg = 0.0;
   sand = 1.0;
   const real_t sand_total = ml * sand;

   // 10. Open a GLVis window for the sand, drawn as a field or, with -grains,
   //     as about num_grains small squares, sent as a mesh of one square per
   //     grain. Element e gets its share of the grains, rounded with a fixed
   //     random offset, at points taken in order from a fixed random sequence
   //     for e, each kept with probability sand/max(nodal sand of e). So a
   //     grain stays where it is from frame to frame, and the elements show
   //     more or fewer of their grains.
   const char vishost[] = "localhost";
   const int visport = 19916;
   socketstream sand_sock;
   const real_t h = 0.0015 * lo.DistanceTo(hi); // half the grain size
   L2_FECollection l2fec(0, 2);
   auto send_sand = [&]()
   {
      if (num_grains == 0)
      {
         sand_sock << "solution\n" << mesh << sand;
         return;
      }
      Mesh grains(2, 0, 0, 0, 2);
      Array<int> dofs;
      Vector x;
      for (int e = 0; e < mesh.GetNE(); e++)
      {
         fes.GetElementDofs(e, dofs);
         real_t s_sum = 0.0, s_max = 0.0;
         for (int i : dofs) { s_sum += sand(i); s_max = max(s_max, sand(i)); }
         const real_t part =
            mesh.GetElementVolume(e) * s_sum / dofs.Size() / sand_total;
         minstd_rand gen(e + 1);
         uniform_real_distribution<real_t> rnd(0.0, 1.0);
         int count = int(num_grains * part + rnd(gen));
         ElementTransformation &T = *mesh.GetElementTransformation(e);
         for (int k = 50 * count; count > 0 && k > 0; k--)
         {
            IntegrationPoint ip;
            ip.Set2(rnd(gen), rnd(gen));
            if (mesh.GetElementGeometry(e) == Geometry::TRIANGLE &&
                ip.x + ip.y > 1.0)
            {
               ip.Set2(1.0 - ip.x, 1.0 - ip.y);
            }
            if (rnd(gen) * s_max > sand.GetValue(e, ip)) { continue; }
            T.Transform(ip, x);
            const int v = grains.GetNV();
            for (int j = 0; j < 4; j++)
            {
               grains.AddVertex(x(0) + (j % 3 ? h : -h),
                                x(1) + (j / 2 ? h : -h));
            }
            grains.AddQuad(v, v + 1, v + 2, v + 3);
            count--;
         }
      }
      grains.FinalizeQuadMesh();
      FiniteElementSpace gfes(&grains, &l2fec);
      GridFunction ones(&gfes);
      ones = 1.0;
      sand_sock << "solution\n" << grains << ones;
   };
   if (visualization)
   {
      sand_sock.open(vishost, visport);
      if (!sand_sock)
      {
         mfem::out << "Unable to connect to GLVis server at " << vishost
                   << ':' << visport
                   << (video ? "." : ". GLVis visualization disabled.") << endl;
         if (video) { return 1; }
         visualization = false;
      }
      else
      {
         sand_sock.precision(num_grains ? 5 : 8);
         send_sand();
         sand_sock << "window_title 'Sand'\nwindow_geometry 0 0 500 450\nkeys "
                   << (num_grains ? "gRjl" : "Rjl") << "\nzoom 1.5\npalette 11"
                   << "\nvaluerange 0 " << (num_grains ? 1 : 4)
                   << "\nautoscale off\n" << flush;
      }
   }

   // 11. Time stepping, nsub steps per audio sample. With -play-sound, the
   //     displacement at the driver is written in blocks of 256 samples,
   //     scaled by 0.7/env where env is the largest |u| so far, at least the
   //     largest predicted steady response (so that it never clips and the
   //     gain never goes back up). The plate waits to stay at most 0.4 s
   //     ahead of the wall clock and warns when it falls behind. The run fades
   //     out and ends after k_end samples, or soon after GLVis is closed.
   const long num_samples = long(duration * rate);
   long k_end = (loop && sound) ? numeric_limits<long>::max() : num_samples;
   const auto start = chrono::steady_clock::now();
   real_t env = stepping ? 1.0 : r_max;
   double next_warn = 0.0;
   // Raw data pointers in the loops over all dofs (faster in debug builds).
   real_t *U = u.GetData(), *U0 = u_old.GetData(), *A = avg.GetData();
   const real_t *KX = Kx.GetData(), *ML = ml.GetData(), *G = g.GetData();
   for (long k = 0; k < k_end; k++)
   {
      for (int sub = 0; sub < nsub; sub++)
      {
         const real_t f = signal((k * nsub + sub) * double(dt), dt);
         add(1.0 + beta / dt, u, -beta / dt, u_old, w);
         K.Mult(w, Kx);
         for (int i = 0; i < n; i++)
         {
            const real_t du = U[i] - U0[i];
            U0[i] = U[i];
            U[i] += du - dt * (dt * (c2 * KX[i] / ML[i] - f * G[i])
                               + alpha * du);
         }
      }
      if (sound)
      {
         env = max(env, abs(u(i0)));
         const real_t fade = min(1.0, (k_end - 1.0 - k) / (0.05 * rate));
         const unsigned q = int(lround(0.7 * 32767 * fade * u(i0) / env));
         cout.put(char(q & 255)).put(char((q >> 8) & 255));
         if ((k + 1) % 256 == 0 || k + 1 == k_end)
         {
            // If the player quits, SIGPIPE ends the toy, unless it is ignored.
            if (!cout.flush()) { break; }
            chrono::duration<double> wall = chrono::steady_clock::now() - start;
            const double ahead = (k + 1.0) / rate - wall.count();
            if (ahead > 0.4 && paced)
            {
               this_thread::sleep_for(chrono::duration<double>(ahead - 0.4));
            }
            if (ahead < -0.5 && paced && wall.count() > next_warn)
            {
               mfem::out << "Warning: " << -ahead << " s behind real time. "
                         << "Try -no-vis (if GLVis is slow) or a smaller -r."
                         << endl;
               next_warn = wall.count() + 10.0;
            }
         }
      }

      // Update the running average of u^2 and the sand: sand -= dts (ml^{-1}
      // K (mu a sand) + (sand - 1)/t_sprinkle). Clip negative values
      // (possible with obtuse angles) and rescale to conserve the total sand.
      for (int i = 0; i < n; i++)
      {
         A[i] += (U[i] * U[i] - A[i]) / (t_avg * rate);
      }
      const real_t avg_max = (k + 1) % sand_steps ? 0.0 : avg.Normlinf();
      if (avg_max > 0.0)
      {
         for (int i = 0; i < n; i++)
         {
            const real_t a = max(avg(i) / avg_max - thresh, real_t(0.0));
            flux(i) = mu * (a + a_floor) * sand(i);
         }
         K.Mult(flux, b);
         for (int i = 0; i < n; i++)
         {
            sand(i) -= dts * (b(i) / ml(i) + (sand(i) - 1.0) / t_sprinkle);
            sand(i) = max(sand(i), real_t(0.0));
         }
         sand *= sand_total / (ml * sand);
      }
      if (visualization && (k + 1) % vis_steps == 0)
      {
         send_sand();
         sand_sock << "plot_caption '" << round(10 * freq) / 10 << " Hz'\n";
         if (video) // image j shows the sand at time j/25 s, j = 1, 2, ...
         {
            sand_sock << "screenshot " << dir << "chladni-"
                      << to_string(10000 + (k + 1) / vis_steps).substr(1)
                      << ".png\n";
         }
         sand_sock << flush;
         if (!sand_sock.good())
         {
            visualization = false; // GLVis was closed: stop when playing
            if (sound) { k_end = min(k_end, k + 1 + rate / 20); }
         }
      }
   }

   // 12. Write the mesh and the final sand. View them with:
   //     glvis -m chladni.mesh -g chladni.gf
   mesh.Save("chladni.mesh");
   sand.Save("chladni.gf");
   return 0;
}
