#include "mfem.hpp"
#include "general/forall.hpp"
#include "unit_tests.hpp"

using namespace mfem;

TEST_CASE("Quadrature limits after late GPU configuration", "[TensorDetLimits]")
{
   REQUIRE_FALSE(Device::IsConfigured());
   const auto &host_limits = DeviceDofQuadLimits::Get();
   REQUIRE(host_limits.MAX_Q1D == internal::DofQuadLimits_CPU::MAX_Q1D);

   Device device("gpu");
#ifdef MFEM_USE_HIP
   using GpuLimits = internal::DofQuadLimits_HIP;
#else
   using GpuLimits = internal::DofQuadLimits_CUDA;
#endif
   const auto &gpu_limits = DeviceDofQuadLimits::Get();
   REQUIRE(gpu_limits.MAX_Q1D == GpuLimits::MAX_Q1D);
   REQUIRE(gpu_limits.MAX_DET_1D == GpuLimits::MAX_DET_1D);
   REQUIRE(host_limits.MAX_Q1D == internal::DofQuadLimits_CPU::MAX_Q1D);

   Mesh mesh = Mesh::MakeCartesian2D(2, 1, Element::QUADRILATERAL);
   mesh.SetCurvature(2);
   mesh.Transform([](const Vector &position, Vector &mapped)
   {
      mapped(0) = position(0)*(1.0 + 0.2*position(1));
      mapped(1) = position(1) + 0.1*position(0);
   });
   constexpr int q1d = GpuLimits::MAX_Q1D + 1;
   const auto &rule = IntRules.Get(Geometry::SQUARE, 2*q1d - 2);
   REQUIRE(rule.Size() == q1d*q1d);
   const auto *geom = mesh.GetGeometricFactors(rule, GeometricFactors::DETERMINANTS);
   const auto det = Reshape(geom->detJ.HostRead(), rule.Size(), mesh.GetNE());
   for (int elem = 0; elem < mesh.GetNE(); ++elem)
   {
      auto &trans = *mesh.GetElementTransformation(elem);
      for (int point = 0; point < rule.Size(); ++point)
      {
         trans.SetIntPoint(&rule[point]);
         REQUIRE(det(point, elem) == MFEM_Approx(trans.Weight()));
      }
   }
}
