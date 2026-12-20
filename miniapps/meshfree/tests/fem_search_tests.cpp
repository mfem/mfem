#include "meshfree_tests.hpp"
#include "../common/fem_point_search.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <ostream>

namespace mfem
{
namespace meshfree
{
namespace
{

bool CheckLoad(const H1PointSources &sources, const PointNeighborSearch &search,
               const GridFunction &source_field, const VolumeQuadratureQueries &queries,
               QuadratureSpace &quad, FiniteElementSpace &load_space, const Array<int> &ordinals,
               real_t interface, real_t left_tag, real_t right_tag, Vector &load, std::ostream &out)
{
   SupportOptions nearest;
   nearest.count = 1;
   PointNeighborWorkspace workspace;
   PointNeighborBatch batch;
   queries.FindBatch(sources, search, ordinals, nearest, workspace, batch);
   QuadratureFunction tags(quad);
   real_t *values = tags.HostWrite();
   std::fill_n(values, tags.Size(), std::numeric_limits<real_t>::quiet_NaN());
   const real_t *coefficients = source_field.HostRead();
   const int *requested = ordinals.HostRead();
   for (int slot = 0; slot < batch.Size(); ++slot)
   {
      if (batch.NeighborCount(slot) != 1) { out << "Missing nearest node\n"; return false; }
      const int dof = sources.ScalarDof(batch.source_indices.HostRead()[batch.NeighborOffset(slot)]);
      values[requested[slot]] = coefficients[source_field.FESpace()->DofToVDof(dof, 1)];
   }

   QuadratureFunctionCoefficient sampled(tags);
   LinearForm actual(&load_space);
   actual.AddDomainIntegrator(new QuadratureLFIntegrator(sampled));
   actual.Assemble();
   int left = 0, right = 0, ties = 0;
   FunctionCoefficient analytic([&](const Vector &position)
   {
      if (position[0] == interface) { ++ties; }
      if (position[0] < interface) { ++left; return left_tag; }
      ++right;
      return right_tag;
   });
   LinearForm reference(&load_space);
   reference.AddDomainIntegrator(new DomainLFIntegrator(analytic, &quad.GetElementIntRule(0)));
   reference.Assemble();
   load = actual;
   actual -= reference;
   const real_t tolerance = 128 * std::numeric_limits<real_t>::epsilon() * reference.Normlinf();
   if (!left || !right || ties || actual.CheckFinite() || !(actual.Normlinf() <= tolerance))
   {
      out << "Load mismatch at x=" << interface << ": error=" << actual.Normlinf()
          << ", samples left/right/tied=" << left << '/' << right << '/' << ties << '\n';
      return false;
   }
   return true;
}

bool BoundedQuadraturePages(const H1PointSources &sources, const PointNeighborSearch &search,
                            const VolumeQuadratureQueries &queries, int last_ordinal)
{
   const Array<int> ordinals({last_ordinal, 0, last_ordinal, last_ordinal, 0});
   SupportOptions nearest;
   nearest.count = 1;
   PointNeighborWorkspace workspace;
   PointNeighborBatch expected, page;
   queries.FindBatch(search, ordinals, nearest, workspace, expected);
   auto matches = [&](int start)
   {
      if (page.Size() != 2) { return false; }
      for (int local = 0; local < page.Size(); ++local)
      {
         const int slot = start + local;
         if (page.NeighborCount(local) != 1 || expected.NeighborCount(slot) != 1 ||
             page.source_indices.HostRead()[page.NeighborOffset(local)] !=
             expected.source_indices.HostRead()[expected.NeighborOffset(slot)]) { return false; }
      }
      return true;
   };

   PointNeighborLimits limits;
   limits.output_bytes = 2 * (sizeof(SupportFailure) + 2 * sizeof(int));
   const auto prefix = queries.FindBatchBounded(search, ordinals, nearest, limits, workspace, page,
                                                1, PointBatchMode::Prefix);
   if (!prefix.Ok() || prefix.next_slot != 3 || !matches(1)) { return false; }
   const auto rejected = queries.FindBatchBounded(sources, search, ordinals, nearest, limits, workspace, page);
   if (rejected.capacity != PointBatchCapacity::OutputLimit || !matches(1)) { return false; }
   const auto tail = queries.FindBatchBounded(sources, search, ordinals, nearest, limits, workspace, page,
                                              prefix.next_slot);
   return tail.Ok() && tail.next_slot == ordinals.Size() && matches(prefix.next_slot);
}

bool LoadAndReuse(bool reverse_sources, std::ostream &out)
{
   Mesh segment(1, 2, 1, 0, 2);
   segment.AddVertex(0, 0);
   segment.AddVertex(1, 0);
   segment.AddSegment(reverse_sources ? 1 : 0, reverse_sources ? 0 : 1);
   segment.FinalizeMesh(0, false);
   H1_FECollection linear(1, 1);
   FiniteElementSpace source_space(&segment, &linear, 2,
                                   reverse_sources ? Ordering::byVDIM : Ordering::byNODES);
   H1PointSources sources(source_space, 17);
   auto points = sources.Snapshot();
   auto order = PointSourceOrder::Build(points, 0);
   auto search = PointNeighborSearch::CreateOrdered(points, order, 0);
   if (points->Size() != 2 || sources.ScalarDof(0) != int(reverse_sources) ||
       order->SourceIndices()[0] != int(reverse_sources))
   { out << "Unexpected source-local, scalar DOF or sorted order\n"; return false; }

   Mesh mesh = Mesh::MakeCartesian2D(3, 2, Element::QUADRILATERAL);
   mesh.SetCurvature(2, false, 2, reverse_sources ? Ordering::byVDIM : Ordering::byNODES);
   mesh.Transform([](const Vector &position, Vector &moved)
   {
      moved[0] = position[0] + real_t(0.62) * position[1] * (1 - position[1]);
      moved[1] = position[1];
   });
   H1_FECollection quadratic(2, 2);
   FiniteElementSpace load_space(&mesh, &quadratic);
   QuadratureSpace quad(mesh, IntRules.Get(Geometry::SQUARE, 7));
   quad.Offsets(QSpaceOffsetStorage::COMPRESSED).Read();
   VolumeQuadratureQueries queries(quad);
   if (!BoundedQuadraturePages(sources, *search, queries, quad.GetSize() - 1))
   { out << "Bounded quadrature page mismatch\n"; return false; }
   Array<int> ordinals(quad.GetSize() + 1);
   for (int element = 0; element < quad.GetNE(); ++element)
   {
      for (int iq = 0; iq < quad.GetElementIntRule(element).Size(); ++iq)
      {
         const int ordinal = quad.Offset(element) + iq;
         ordinals[ordinal] = ordinal;
      }
   }
   ordinals.Last() = 0;

   GridFunction field(&source_space);
   auto set_tags = [&](real_t left, real_t right)
   {
      real_t *coefficients = field.HostWrite();
      std::fill_n(coefficients, field.Size(), real_t(-91));
      coefficients[source_space.DofToVDof(0, 1)] = left;
      coefficients[source_space.DofToVDof(1, 1)] = right;
   };
   set_tags(2, 5);
   Vector load;
   if (!CheckLoad(sources, *search, field, queries, quad, load_space, ordinals,
                  real_t(0.5), 2, 5, load, out)) { return false; }
   int *slots = ordinals.HostReadWrite();
   std::reverse(slots, slots + ordinals.Size());
   ordinals.Read();
   set_tags(-3, 7);
   if (!CheckLoad(sources, *search, field, queries, quad, load_space, ordinals,
                  real_t(0.5), -3, 7, load, out)) { return false; }

   mesh.Transform([](const Vector &position, Vector &moved)
   { moved[0] = position[0] + real_t(0.07); moved[1] = position[1]; });
   if (queries.IsCurrent() || !sources.IsCurrent()) { out << "Wrong query invalidation\n"; return false; }
   VolumeQuadratureQueries refreshed(quad);
   if (!CheckLoad(sources, *search, field, refreshed, quad, load_space, ordinals,
                  real_t(0.5), -3, 7, load, out)) { return false; }
   if (search->SourceOrder() != order || !order->Matches(*sources.Snapshot(), 0))
   { out << "Query refresh did not retain the original source order\n"; return false; }

   segment.GetVertex(1)[0] = real_t(0.6);
   segment.NodesUpdated();
   if (sources.IsCurrent() || !refreshed.IsCurrent()) { out << "Wrong source invalidation\n"; return false; }
   H1PointSources updated(source_space, 17);
   auto moved = updated.Snapshot();
   if (order->Matches(*moved, 0)) { out << "Old order matches moved sources\n"; return false; }
   auto moved_order = PointSourceOrder::Build(moved, 0);
   auto moved_search = PointNeighborSearch::CreateOrdered(moved, moved_order, 0);
   Vector moved_load;
   if (!CheckLoad(updated, *moved_search, field, refreshed, quad, load_space, ordinals,
                  real_t(0.3), -3, 7, moved_load, out)) { return false; }
   moved_load -= load;
   if (moved_load.Normlinf() < real_t(1e-3))
   { out << "Moving a source did not change the assembled load\n"; return false; }
   return true;
}

bool CoordinateLayouts()
{
   Array<std::uint64_t> ids({5, 4, 3});
   Vector interleaved({0, 1, 5, 3, 5, 0, 7, 0, 2});
   auto points = std::make_shared<const PointSet>(19, 3, ids, interleaved);
   auto tree = PointNeighborSearch::Create(points, PointNeighborSearch::Method::KDTree);
   Vector blocked({0, 3, 7, 1, 5, 0, 5, 0, 2});
   DenseMatrix columns(3, 3);
   std::copy_n(interleaved.HostRead(), interleaved.Size(), columns.HostWrite());
   Array<int> slots({2, 0, 1, 2});
   SupportOptions nearest;
   nearest.count = 1;
   PointNeighborWorkspace workspace;
   PointNeighborBatch batch;
   const PointQueryView views[] = {PointQueryView(blocked, 3, Ordering::byNODES),
                                   PointQueryView(interleaved, 3, Ordering::byVDIM), PointQueryView(columns)};
   blocked.Read(); interleaved.Read(); columns.Read();
   for (const auto &view : views)
   {
      tree->FindBatch(view, slots, nearest, workspace, batch);
      for (int slot = 0; slot < slots.Size(); ++slot)
      {
         if (batch.NeighborCount(slot) != 1 || batch.source_indices.HostRead()[batch.NeighborOffset(slot)] != slots[slot])
         { return false; }
      }
   }
   return true;
}

bool SharedH1Nodes(Mesh &mesh, int order, int expected_nodes)
{
   H1_FECollection collection(order, 2);
   FiniteElementSpace space(&mesh, &collection);
   H1PointSources nodes(space, 42);
   auto points = nodes.Snapshot();
   if (points->Size() != expected_nodes || points->Size() != space.GetNDofs()) { return false; }
   FunctionCoefficient sample([](const Vector &position) { return position[0] + 2 * position[1]; });
   GridFunction field(&space);
   field.ProjectCoefficient(sample);
   for (int local = 0; local < points->Size(); ++local)
   {
      const real_t *position = points->Coordinates() + 2 * local;
      if (std::abs(field.HostRead()[nodes.ScalarDof(local)] - (position[0] + 2 * position[1])) >
          32 * std::numeric_limits<real_t>::epsilon()) { return false; }
   }
   return true;
}

bool CurvatureRemoval()
{
   Mesh mesh = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
   mesh.SetCurvature(2);
   mesh.Transform([](const Vector &position, Vector &moved)
   {
      moved[0] = position[0] + real_t(0.8) * position[1] * (1 - position[1]);
      moved[1] = position[1];
   });
   H1_FECollection quadratic(2, 2);
   FiniteElementSpace space(&mesh, &quadratic);
   QuadratureSpace quad(&mesh, 1);
   const real_t tolerance = 32 * std::numeric_limits<real_t>::epsilon();
   auto center_node = [&](const H1PointSources &sources, const VolumeQuadratureQueries &queries)
   {
      SupportOptions ball;
      ball.kind = SupportKind::Ball;
      ball.radius = tolerance;
      auto search = PointNeighborSearch::Create(sources.Snapshot());
      PointNeighborWorkspace workspace;
      PointNeighborBatch batch;
      queries.FindBatch(sources, *search, Array<int>({0}), ball, workspace, batch);
      return batch.NeighborCount(0) == 1 ? batch.source_indices.HostRead()[batch.NeighborOffset(0)] : -1;
   };

   H1PointSources sources(space, 42);
   VolumeQuadratureQueries queries(quad);
   if (!sources.IsCurrent() || !queries.IsCurrent()) { return false; }
   auto curved = sources.Snapshot();
   const int old_center = center_node(sources, queries);

   mesh.SetCurvature(0);
   if (sources.IsCurrent() || queries.IsCurrent()) { return false; }
   H1PointSources rebuilt(space, 42);
   VolumeQuadratureQueries refreshed(quad);
   if (!rebuilt.IsCurrent() || !refreshed.IsCurrent()) { return false; }
   const int new_center = center_node(rebuilt, refreshed);
   return old_center >= 0 && new_center >= 0 &&
          std::abs(curved->Coordinates()[2 * old_center] - real_t(0.7)) <= tolerance &&
          std::abs(rebuilt.Snapshot()->Coordinates()[2 * new_center] - real_t(0.5)) <= tolerance;
}

}

int RunFemSearchTests(std::ostream &out)
{
   if (!CoordinateLayouts()) { out << "Coordinate layout mismatch\n"; return 1; }
   Mesh quads = Mesh::MakeCartesian2D(2, 1, Element::QUADRILATERAL);
   if (!SharedH1Nodes(quads, 2, 15)) { out << "Shared H1 node mapping mismatch\n"; return 1; }
   quads.SetCurvature(2, true);
   Mesh triangles = Mesh::MakeCartesian2D(3, 3, Element::TRIANGLE);
   triangles.SetCurvature(2, true);
   if (!SharedH1Nodes(quads, 2, 15) || !SharedH1Nodes(triangles, 3, 100))
   { out << "Shared H1 node mapping mismatch\n"; return 1; }
   if (!CurvatureRemoval()) { out << "Curvature removal left incorrect FEM search geometry\n"; return 1; }
   if (!LoadAndReuse(false, out) || !LoadAndReuse(true, out)) { return 1; }
   out << "FEM neighbor search passed: curved quadrature loads, numbering, reuse and invalidation.\n";
   return 0;
}

}
}
