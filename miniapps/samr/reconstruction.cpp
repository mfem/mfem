#include "mfem.hpp"
#include "reconstruction.hpp"

using namespace mfem;

int main(int argc, char* argv[])
{
  Mpi::Init(argc, argv);
  Hypre::Init();

  int reconstruction_order = 3;
  bool smooth_profile = true;
  int refinement = 0;

  // Parse command-line options.
  OptionsParser args(argc, argv);
  args.AddOption(&reconstruction_order, "-o", "--order",
    "Finite element space order for reconstruction.");
  args.AddOption(&smooth_profile, "-s", "--smooth", "-ns", "--nonsmooth",
    "Use smooth (or nonsmooth) profile.");
  args.AddOption(&refinement, "-r", "--refinement",
    "Number of uniform refinements to apply to 10x10 mesh.");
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

  socketstream stream_interpolation, stream_average, stream_reconstruction;
  {
    const char vishost[] = "localhost";
    const int visport = 19916;
    stream_average.open(vishost, visport);
    stream_reconstruction.open(vishost, visport);
    stream_interpolation.open(vishost, visport);
  }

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

  // Interpolation
  H1_FECollection fecollection_interpolation(reconstruction_order, mesh.Dimension());
  ParFiniteElementSpace fespace_interpolation(&mesh, &fecollection_interpolation);
  ParGridFunction u_interpolation(&fespace_interpolation);
  u_interpolation.ProjectCoefficient(u_coefficient);
  if (stream_interpolation.is_open())
  {
    stream_interpolation.precision(8);
    stream_interpolation << "solution\n" << mesh << u_interpolation
                         << "window_title 'Interpolation'\n" << std::flush;
  }

  // Element averages
  L2_FECollection fecollection_average(0, mesh.Dimension());
  ParFiniteElementSpace fespace_average(&mesh, &fecollection_average);
  ParGridFunction u_average(&fespace_average);
  u_average.ProjectCoefficientElementL2(u_coefficient);
  if (stream_average.is_open())
  {
    stream_average.precision(8);
    stream_average << "solution\n" << mesh << u_average
                   << "window_title 'Element Averages'\n" << std::flush;
  }

  // Reconstruction
  H1_FECollection fecollection_reconstruction(reconstruction_order, mesh.Dimension());
  ParFiniteElementSpace fespace_reconstruction(&mesh, &fecollection_reconstruction);
  ParGridFunction u_reconstruction(&fespace_reconstruction);
  Reconstructor reconstructor(mesh.GetComm());
  reconstructor.Reconstruct(u_average, u_reconstruction, Reconstructor::UNCONSTRAINED);
  if (stream_reconstruction.is_open())
  {
    stream_reconstruction.precision(8);
    stream_reconstruction << "solution\n" << mesh << u_reconstruction
                          << "window_title 'Reconstruction'\n" << std::flush;
  }

  mfem::out << "Interpolation Error: "
            << u_interpolation.ComputeL2Error(u_coefficient) << std::endl;
  mfem::out << "Reconstruction Error: "
            << u_reconstruction.ComputeL2Error(u_coefficient) << std::endl;

  Mpi::Finalize();
  return 0;
}
