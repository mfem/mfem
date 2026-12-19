#include "mfem.hpp"
#include "reconstruction.hpp"

using namespace mfem;

int main(int argc, char* argv[])
{
  Mpi::Init(argc, argv);
  Hypre::Init();
  mfem::out.precision(8);

  int reconstruction_order = 3;
  bool smooth_profile = true;
  int refinement = 0;
  bool schur_complement = true;

  // Parse command-line options.
  OptionsParser args(argc, argv);
  args.AddOption(&reconstruction_order, "-o", "--order",
    "Finite element space order for reconstruction.");
  args.AddOption(&smooth_profile, "-s", "--smooth", "-ns", "--nonsmooth",
    "Use smooth (or nonsmooth) profile.");
  args.AddOption(&refinement, "-r", "--refinement",
    "Number of uniform refinements to apply to 10x10 mesh.");
  args.AddOption(&schur_complement, "-sc", "--schur-complement", "-m",
    "--monolithic",
    "Use Schur complement solver for constrained H1 reconstruction.");
  args.ParseCheck();

  std::function<real_t(const Vector&)> u;
  if (smooth_profile)
  {
    u = [](const Vector &x)
      {
        return std::sin(2.0*M_PI*x(0))*std::sin(2.0*M_PI*x(1));
      };
  }
  else
  {
    u = [](const Vector &x)
      {
        Vector r({x(0)-0.5, x(1)-0.5});
        return r.Norml2() < 0.25 ? 1.0 : 0.0;
      };
  }
  FunctionCoefficient u_coefficient(u);

  // Create the mesh.
  ParMesh mesh;
  {
    Mesh serial_mesh = Mesh::MakeCartesian2D(10, 10, Element::QUADRILATERAL);
    mesh = ParMesh(MPI_COMM_WORLD, serial_mesh);
  }
  for(unsigned i=0; i < refinement; i++)
  {
    mesh.UniformRefinement();
  }

  // attempt to create visualization streams
  std::array<socketstream, 4> streams;
  {
    const char vishost[] = "localhost";
    const int visport = 19916;
    for (socketstream &stream : streams)
    {
      stream.open(vishost, visport);
      MPI_Barrier(MPI_COMM_WORLD);
    }
  }

  // Interpolation
  H1_FECollection fecollection_interpolation(reconstruction_order, mesh.Dimension());
  ParFiniteElementSpace fespace_interpolation(&mesh, &fecollection_interpolation);
  ParGridFunction u_interpolation(&fespace_interpolation);
  u_interpolation.ProjectCoefficient(u_coefficient);
  if (streams[0].is_open())
  {
    streams[0].precision(8);
    streams[0] << "parallel " << mesh.GetNRanks() << " " << mesh.GetMyRank()
               << "\n";
    streams[0] << "solution\n" << mesh << u_interpolation
               << "window_title 'Interpolation'\n" << std::flush;
  }
  {
    const real_t error = u_interpolation.ComputeL2Error(u_coefficient);
    if (Mpi::Root())
    {
      mfem::out << "Interpolation Error: " << error << std::endl;
    }
  }

  // Element averages
  L2_FECollection fecollection_average(0, mesh.Dimension());
  ParFiniteElementSpace fespace_average(&mesh, &fecollection_average);
  ParGridFunction u_average(&fespace_average);
  u_average.ProjectCoefficientElementL2(u_coefficient);
  if (streams[1].is_open())
  {
    streams[1].precision(8);
    streams[1] << "parallel " << mesh.GetNRanks() << " " << mesh.GetMyRank()
               << "\n";
    streams[1] << "solution\n" << mesh << u_average
               << "window_title 'Element Averages'\n" << std::flush;
  }
  {
    const real_t error = u_average.ComputeL2Error(u_coefficient);
    if (Mpi::Root())
    {
      mfem::out << "Averages (no reconstruction) L2 Error: " << error
                << std::endl;
    }
  }

  // Reconstruction
  H1_FECollection fecollection_reconstruction(reconstruction_order, mesh.Dimension());
  ParFiniteElementSpace fespace_reconstruction(&mesh, &fecollection_reconstruction);
  ParGridFunction u_reconstruction(&fespace_reconstruction);
  Reconstructor reconstructor;
  ParGridFunction error_average(&fespace_average);

  // unconstrained L2
  reconstructor.Reconstruct(u_average, u_reconstruction,
    Reconstructor::UNCONSTRAINED_L2);
  if (streams[2].is_open())
  {
    streams[2].precision(8);
    streams[2] << "parallel " << mesh.GetNRanks() << " " << mesh.GetMyRank()
               << "\n";
    streams[2] << "solution\n" << mesh << u_reconstruction
              << "window_title 'Unconstrained L2 Reconstruction'\n" << std::flush;
  }
  {
    const real_t l2_error = u_reconstruction.ComputeL2Error(u_coefficient);
    u_reconstruction.GetElementAverages(error_average);
    error_average -= u_average;
    const real_t local_max_avg_error = error_average.Normlinf();
    real_t global_max_avg_error;
    MPI_Reduce(&local_max_avg_error, &global_max_avg_error, 1,
      MPITypeMap<real_t>::mpi_type, MPI_MAX, 0, mesh.GetComm());
    if (Mpi::Root())
    {
      mfem::out << "Unconstrained L2 Reconstruction L2 Error: " << l2_error
                << std::endl;
      mfem::out << "Unconstrained L2 Reconstruction Max Element Average Error: "
                << global_max_avg_error << std::endl;
    }
  }

  // constrained H1
  reconstructor.Reconstruct(u_average, u_reconstruction,
    schur_complement ? Reconstructor::CONSTRAINED_H1_SCHUR_COMPLEMENT :
                       Reconstructor::CONSTRAINED_H1_MONOLITHIC);
  if (streams[3].is_open())
  {
    streams[3].precision(8);
    streams[3] << "parallel " << mesh.GetNRanks() << " " << mesh.GetMyRank()
               << "\n";
    streams[3] << "solution\n" << mesh << u_reconstruction
               << "window_title 'Constrained H1 Reconstruction'\n" << std::flush;
  }
  {
    const real_t l2_error = u_reconstruction.ComputeL2Error(u_coefficient);
    u_reconstruction.GetElementAverages(error_average);
    error_average -= u_average;
    const real_t local_max_avg_error = error_average.Normlinf();
    real_t global_max_avg_error;
    MPI_Reduce(&local_max_avg_error, &global_max_avg_error, 1,
      MPITypeMap<real_t>::mpi_type, MPI_MAX, 0, mesh.GetComm());
    if (Mpi::Root())
    {
      mfem::out << "Constrained H1 Reconstruction L2 Error: " << l2_error
                << std::endl;
      mfem::out << "Constrained H1 Reconstruction Max Element Average Error: "
                << global_max_avg_error << std::endl;
    }
  }

  Mpi::Finalize();
  return 0;
}
