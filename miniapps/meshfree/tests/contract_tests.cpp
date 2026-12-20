#include "meshfree_tests.hpp"
#include "../common/point_set.hpp"
#include "../common/point_search.hpp"
#include "../common/fem_point_search.hpp"
#include "../common/collocation.hpp"
#include "../common/local_rbf.hpp"
#include <csignal>
#include <cstdlib>
#include <limits>

namespace mfem
{
namespace meshfree
{

int RunContractTest(const std::string &name)
{
   set_error_action(MFEM_ERROR_ABORT);
   std::signal(SIGABRT, [](int) { std::_Exit(86); });
   const std::uint64_t large = (std::uint64_t(1) << 53) + 1;
   Array<std::uint64_t> ids({large, large + 1});
   Vector coordinates({real_t(0), real_t(0), real_t(1), real_t(0)});
   auto points = std::make_shared<const PointSet>(7, 2, ids, coordinates);
   Array<std::uint64_t> counts({1, 2});
   Table layouts = MakeLayoutTable({{0}, {1, 2}});
   Array<int> point_layouts({0, 1});
   Array<DofDescriptor> descriptors(std::initializer_list<DofDescriptor>
                                   {{7, 0, 11}, {7, 0, 22}, {7, 1, 22}});
   Array<DofDescriptor> layout(
      std::initializer_list<DofDescriptor>{{7, 0, 11}});
   Array<int> offsets({0, 2, 2});
   Array<int> columns({0, 1});
   SupportOptions options;
   options.count = 1;

#if defined(MFEM_USE_LAPACK) && defined(MFEM_USE_DOUBLE)
   const auto value = StencilFunctional::Value();
   const auto scalar_space = [](std::shared_ptr<const PointSet> sources)
   { return PointSpace(std::move(sources), std::make_shared<LocalRBFApproximation>(1)); };
   if (name == "stencil_points") { scalar_space(nullptr); }
   else if (name == "stencil_spacing") { LocalRBFApproximation{0}; }
   else if (name == "stencil_search_null") { LocalRBFApproximation{nullptr, 1}; }
   else if (name == "stencil_search_sources")
   {
      auto search = PointNeighborSearch::Create(points);
      PointSpace(std::make_shared<const PointSet>(*points),
                 std::make_shared<LocalRBFApproximation>(search, 1)).CreateEvaluator({value});
   }
   else if (name == "stencil_batch_source")
   {
      class BadBatch : public PointNeighborSearch
      {
      public:
         explicit BadBatch(std::shared_ptr<const PointSet> sources) : PointNeighborSearch(std::move(sources)) { }
         void FindBatch(const PointSet &queries, const Array<int> &indices, const SupportOptions &options,
                        PointNeighborWorkspace &workspace, PointNeighborBatch &result) const override
         {
            PointNeighborSearch::FindBatch(queries, indices, options, workspace, result);
            result.source_indices.HostReadWrite()[0] = Sources()->Size();
         }
         void Visit(Query &query) const override
         { for (int index = 0; index < Sources()->Size(); ++index) { query.Consider(index); } }
      };
      const auto search = std::make_shared<BadBatch>(points);
      PointSpace space(points, std::make_shared<LocalRBFApproximation>(search, 1));
      space.CreateEvaluator({value})->ComputeWeights(*points, 0);
   }
   else if (name == "stencil_empty") { scalar_space(points).CreateEvaluator({}); }
   else if (name == "stencil_axis")
   {
      scalar_space(points).CreateEvaluator({StencilFunctional::SecondDerivative(0, 2)});
   }
   else if (name == "stencil_index")
   {
      scalar_space(points).CreateEvaluator({value})->ComputeWeights(*points, points->Size());
   }
   else if (name == "stencil_identity")
   {
      coordinates[0] += 1;
      PointSet moved(7, 2, ids, coordinates);
      scalar_space(points).CreateEvaluator({value})->ComputeWeights(moved, 0);
   }
   else if (name == "collocation_query_index")
   {
      const Array<int> row_points({points->Size()});
      AssembleCollocationMatrices(scalar_space(points), *points, row_points,
                                  {value}, mfem::out);
   }
   else
#endif
   if (name == "bounded_neighbor_cursor" || name == "bounded_neighbor_changed_traversal" ||
       name == "graph_fill_grows" || name == "graph_fill_shrinks")
   {
      class ChangingTraversal : public PointNeighborSearch
      {
      public:
         ChangingTraversal(std::shared_ptr<const PointSet> sources, bool shrink)
            : PointNeighborSearch(std::move(sources)), shrink(shrink) { }
      private:
         const bool shrink;
         mutable int visits = 0;
         void Visit(Query &query) const override
         {
            query.Consider(0);
            if ((++visits > 1) != shrink) { query.Consider(1); }
         }
      } search(points, name == "graph_fill_shrinks");
      options.kind = SupportKind::Ball;
      options.radius = 2;
      if (name == "graph_fill_grows" || name == "graph_fill_shrinks")
      {
         auto query = std::make_shared<const PointSet>(8, 2, Array<std::uint64_t>({0}), Vector({0.0, 0.0}));
         SupportGraph::Build(query, search, options);
      }
      else
      {
         PointNeighborWorkspace workspace;
         PointNeighborBatch batch;
         search.FindBatchBounded(PointQueryView(*points), Array<int>({0}), options, {}, workspace, batch,
                                 name == "bounded_neighbor_cursor" ? 2 : 0);
      }
   }
   else if (name == "fem_non_nodal")
   {
      Mesh mesh = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
      H1Pos_FECollection collection(2, 2);
      FiniteElementSpace space(&mesh, &collection);
      H1PointSources sources(space, 1);
   }
   else if (name == "fem_periodic_source" || name == "fem_periodic_source_scaled")
   {
      Mesh mesh(MFEM_SOURCE_DIR "/data/periodic-square.mesh");
      if (name == "fem_periodic_source_scaled")
      {
         const real_t epsilon = std::numeric_limits<real_t>::epsilon();
         *mesh.GetNodes() *= epsilon * epsilon;
         *mesh.GetNodes() += epsilon / 8;
         mesh.NodesUpdated();
      }
      H1_FECollection collection(1, 2);
      FiniteElementSpace space(&mesh, &collection);
      H1PointSources sources(space, 1);
   }
   else if (name == "fem_stale_source" || name == "fem_source_renumber" || name == "fem_stale_queries" ||
            name == "fem_source_mismatch" || name == "fem_coordinate_self")
   {
      Mesh mesh = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
      Mesh query_mesh(mesh);
      H1_FECollection collection(1, 2);
      FiniteElementSpace space(&mesh, &collection);
      H1PointSources sources(space, 1);
      const auto search = PointNeighborSearch::Create(name == "fem_source_mismatch" ? points : sources.Snapshot());
      QuadratureSpace quad(&query_mesh, 3);
      VolumeQuadratureQueries queries(quad);
      if (name == "fem_stale_source")
      {
         mesh.GetVertex(0)[0] += real_t(0.1);
         mesh.NodesUpdated();
      }
      if (name == "fem_stale_queries") { query_mesh.UniformRefinement(); }
      if (name == "fem_source_renumber")
      {
         sources.Invalidate();
         space.ReorderElementToDofTable();
      }
      if (name == "fem_coordinate_self") { options.self = SelfPolicy::Exclude; }
      PointNeighborWorkspace workspace;
      PointNeighborBatch batch;
      queries.FindBatch(sources, *search, Array<int>({0}), options, workspace, batch);
   }
   else if (name == "space_approximation") { PointSpace(points, nullptr); }
   else if (name == "dirichlet_free_duplicate" || name == "dirichlet_free_range")
   {
      SparseMatrix rows(2);
      rows.Finalize();
      columns[1] = name == "dirichlet_free_duplicate" ? 0 : 2;
      Vector prescribed(2), rhs(2);
      ReduceDirichletSystem(rows, columns, prescribed, rhs);
   }
   else if (name == "cloud_dimension") { GenerateUnitBallCloud(7, 1, 4); }
   else if (name == "cloud_zero_spacing" || name == "cloud_negative_spacing")
   {
      GenerateUnitBallCloud(7, 2, name == "cloud_zero_spacing" ? 0 : -1);
   }
   else if (name == "cloud_grid_overflow" || name == "cloud_boundary_overflow")
   {
      GenerateUnitBallCloud(7, 2, name == "cloud_grid_overflow" ?
                            std::numeric_limits<int>::max() : 16384);
   }
   else if (name == "point_dimension" || name == "point_high_dimension")
   {
      PointSet(7, name == "point_dimension" ? 1 : 4, ids, coordinates);
   }
   else if (name == "point_coordinates")
   {
      PointSet(7, 2, ids, Vector(3));
   }
   else if (name == "point_attributes")
   {
      Array<int> attributes({1});
      PointSet(7, 2, ids, coordinates, &attributes);
   }
   else if (name == "point_duplicate")
   {
      ids[1] = large;
      PointSet(7, 2, ids, coordinates);
   }
   else if (name == "point_nan" || name == "point_inf")
   {
      coordinates[2] = name == "point_nan" ?
                       std::numeric_limits<real_t>::quiet_NaN() :
                       std::numeric_limits<real_t>::infinity();
      PointSet(7, 2, ids, coordinates);
   }
   else if (name == "space_points")
   {
      PointDofLayout({}, descriptors, layouts, point_layouts, 71);
   }
   else if (name == "space_point_layouts")
   {
      PointDofLayout(points, descriptors, layouts, Array<int>(), 71);
   }
   else if (name == "space_empty_catalog")
   {
      PointDofLayout(points, Array<DofDescriptor>(), layouts, point_layouts, 71);
   }
   else if (name == "space_component")
   {
      descriptors[1].component = -1;
      PointDofLayout(points, descriptors, layouts, point_layouts, 71);
   }
   else if (name == "space_catalog_duplicate")
   {
      descriptors[2] = descriptors[1];
      PointDofLayout(points, descriptors, layouts, point_layouts, 71);
   }
   else if (name == "space_coefficient_indices_size")
   {
      Array<int> coefficient_indices({0});
      PointDofLayout(points, descriptors, layouts, point_layouts, 71, &coefficient_indices);
   }
   else if (name == "space_coefficient_indices_duplicate" ||
            name == "space_coefficient_indices_range" ||
            name == "space_coefficient_indices_negative")
   {
      Array<int> coefficient_indices({0, 1, 2});
      coefficient_indices[2] = name == "space_coefficient_indices_duplicate" ? 0 :
                     (name == "space_coefficient_indices_range" ? 3 : -1);
      PointDofLayout(points, descriptors, layouts, point_layouts, 71, &coefficient_indices);
   }
   else if (name == "space_layout_negative" || name == "space_layout_range")
   {
      point_layouts[1] = name == "space_layout_negative" ? -1 : 2;
      PointDofLayout(points, descriptors, layouts, point_layouts, 71);
   }
   else if (name == "space_layout_descriptor_negative" ||
            name == "space_layout_descriptor_range")
   {
      layouts.GetRow(1)[0] =
         name == "space_layout_descriptor_negative" ? -1 : 3;
      PointDofLayout(points, descriptors, layouts, point_layouts, 71);
   }
   else if (name == "space_layout_repeated")
   {
      layouts.GetRow(1)[1] = layouts.GetRow(1)[0];
      PointDofLayout(points, descriptors, layouts, point_layouts, 71);
   }
   else if (name == "space_unused_layout_descriptor" ||
            name == "space_unused_layout_repeated")
   {
      layouts = name == "space_unused_layout_descriptor" ?
                MakeLayoutTable({{0}, {1, 2}, {-1}}) :
                MakeLayoutTable({{0}, {1, 2}, {0, 0}});
      PointDofLayout(points, descriptors, layouts, point_layouts, 71);
   }
   else if (name == "space_unused_catalog_component")
   {
      descriptors.Append(DofDescriptor{8, -1, 0});
      PointDofLayout(points, descriptors, layouts, point_layouts, 71);
   }
   else if (name == "space_unused_catalog_duplicate")
   {
      const DofDescriptor duplicate = descriptors[0];
      descriptors.Append(duplicate);
      PointDofLayout(points, descriptors, layouts, point_layouts, 71);
   }
   else if (name == "space_empty_points_layout_descriptor")
   {
      points = std::make_shared<const PointSet>(
                  7, 2, Array<std::uint64_t>(), Vector());
      layouts.GetRow(1)[0] = -1;
      PointDofLayout(points, descriptors, layouts, Array<int>(), 71);
   }
   else if (name == "space_no_layouts")
   {
      PointDofLayout(points, descriptors, MakeLayoutTable({}), point_layouts, 71);
   }
   else if (name == "space_catalog_key_negative" ||
            name == "space_catalog_key_range")
   {
      PointDofLayout space(points, descriptors, layouts, point_layouts, 71);
      space.Key(name == "space_catalog_key_negative" ? -1 : space.NumDofs());
   }
   else if (name == "space_catalog_descriptor_negative" ||
            name == "space_catalog_descriptor_range")
   {
      PointDofLayout space(points, descriptors, layouts, point_layouts, 71);
      space.Descriptor(name == "space_catalog_descriptor_negative" ? -1 :
                        space.NumDofs());
   }
   else if (name == "space_table_uninitialized")
   {
      PointDofLayout(points, descriptors, Table(), point_layouts);
   }
   else if (name == "space_table_start" || name == "space_table_end")
   {
      layouts.HostWriteI()[name == "space_table_start" ? 0 : 2] = 1;
      PointDofLayout(points, descriptors, layouts, point_layouts);
   }
   else if (name == "space_table_negative" || name == "space_table_range")
   {
      layouts.HostWriteI()[1] = name == "space_table_negative" ? -1 : 4;
      PointDofLayout(points, descriptors, layouts, point_layouts);
   }
   else if (name == "space_table_decreasing")
   {
      layouts = MakeLayoutTable({{0}, {1}, {2}});
      layouts.HostWriteI()[1] = 2;
      layouts.HostWriteI()[2] = 1;
      PointDofLayout(points, descriptors, layouts, point_layouts);
   }
   else if (name == "space_vector_points")
   {
      PointDofLayout(std::shared_ptr<const PointSet>{});
   }
   else if (name == "space_vector_zero" || name == "space_vector_negative")
   {
      PointDofLayout(points, name == "space_vector_zero" ? 0 : -1);
   }
   else if (name == "space_vector_overflow")
   {
      PointDofLayout(points, std::numeric_limits<int>::max());
   }
   else if (name == "space_vector_coefficient_indices_size")
   {
      Array<int> coefficient_indices({0});
      PointDofLayout(points, 3, 71, &coefficient_indices);
   }
   else if (name == "space_vector_coefficient_indices_duplicate")
   {
      Array<int> coefficient_indices({0, 1, 2, 3, 4, 0});
      PointDofLayout(points, 3, 71, &coefficient_indices);
   }
   else if (name == "space_total_overflow")
   {
      const int layout_size = 50000;
      const int num_points = std::numeric_limits<int>::max() / layout_size + 1;
      ids.SetSize(num_points);
      coordinates.SetSize(2 * num_points);
      coordinates = real_t(0);
      point_layouts.SetSize(num_points);
      point_layouts = 0;
      for (int point = 0; point < num_points; ++point) { ids[point] = point; }
      descriptors.SetSize(layout_size);
      layouts.SetDims(1, layout_size);
      for (int entry = 0; entry < layout_size; ++entry)
      {
         descriptors[entry] = {7, 0, static_cast<std::uint64_t>(entry)};
         layouts.GetRow(0)[entry] = entry;
      }
      points = std::make_shared<const PointSet>(7, 2, ids, coordinates);
      PointDofLayout(points, descriptors, layouts, point_layouts, 71);
   }
   else if (name == "space_uniform_points")
   {
      PointDofLayout({}, layout, 71);
   }
   else if (name == "space_uniform_component" ||
            name == "space_uniform_empty_component")
   {
      layout[0].component = -1;
      if (name == "space_uniform_empty_component")
      {
         points = std::make_shared<const PointSet>(
                     7, 2, Array<std::uint64_t>(), Vector());
      }
      PointDofLayout(points, layout, 71);
   }
   else if (name == "space_uniform_duplicate" ||
            name == "space_uniform_empty_duplicate")
   {
      if (name == "space_uniform_empty_duplicate")
      {
         points = std::make_shared<const PointSet>(
                     7, 2, Array<std::uint64_t>(), Vector());
      }
      PointDofLayout(points, Array<DofDescriptor>(
                    std::initializer_list<DofDescriptor>
                    {{7, 0, 11}, {7, 0, 11}}), 71);
   }
   else if (name == "space_uniform_coefficient_indices_size")
   {
      Array<int> coefficient_indices({0});
      PointDofLayout(points, layout, 71, &coefficient_indices);
   }
   else if (name == "space_uniform_coefficient_indices_duplicate" ||
            name == "space_uniform_coefficient_indices_range" ||
            name == "space_uniform_coefficient_indices_negative")
   {
      Array<int> coefficient_indices({0, 1});
      coefficient_indices[1] = name == "space_uniform_coefficient_indices_duplicate" ? 0 :
                     (name == "space_uniform_coefficient_indices_range" ? 2 : -1);
      PointDofLayout(points, layout, 71, &coefficient_indices);
   }
   else if (name == "space_key_negative" || name == "space_key_range")
   {
      PointDofLayout space(points, layout, 71);
      space.Key(name == "space_key_negative" ? -1 : space.NumDofs());
   }
   else if (name == "space_descriptor_negative" ||
            name == "space_descriptor_range")
   {
      PointDofLayout space(points, layout, 71);
      space.Descriptor(name == "space_descriptor_negative" ? -1 :
                        space.NumDofs());
   }
   else if (name == "dof_uniform_count_overflow")
   {
      PointDofLayout::CountDofs(1, std::numeric_limits<std::uint64_t>::max());
   }
   else if (name == "dof_uniform_storage_overflow")
   {
      PointDofLayout::CountDofs(2, std::numeric_limits<int>::max());
   }
   else if (name == "dof_uniform_points_negative")
   {
      PointDofLayout::CountDofs(-1, 1);
   }
   else if (name == "dof_uniform_offset_overflow")
   {
      PointDofLayout::CountDofs(std::numeric_limits<int>::max(), 0);
   }
   else if (name == "dof_prefix_overflow" || name == "dof_count_overflow")
   {
      counts[0] = name == "dof_prefix_overflow" ?
                  std::numeric_limits<int>::max() :
                  std::numeric_limits<std::uint64_t>::max();
      counts[1] = 1;
      PointDofLayout::CountDofs(counts);
   }
   else if (name == "graph_query")
   {
      SupportGraph::Build({}, points, options);
   }
   else if (name == "search_null") { PointNeighborSearch::Create(nullptr); }
   else if (name == "morton-order-null") { MortonSourceOrder::Build(nullptr); }
   else if (name == "morton-tree-null") { PointNeighborSearch::CreateMortonLBVH(nullptr); }
   else if (name == "morton-grid-null") { PointNeighborSearch::CreateMortonGrid(nullptr, 1); }
   else if (name == "morton-depth-negative" || name == "morton-depth-large")
   {
      PointNeighborSearch::CreateMortonGrid(MortonSourceOrder::Build(points), name == "morton-depth-negative" ? -1 : 22);
   }
   else if (name == "grid-width-zero" || name == "grid-width-negative" ||
            name == "grid-width-infinite" || name == "grid-width-nan")
   {
      const real_t width = name == "grid-width-zero" ? 0 : name == "grid-width-negative" ? -1 :
                           name == "grid-width-infinite" ? std::numeric_limits<real_t>::infinity() :
                           std::numeric_limits<real_t>::quiet_NaN();
      PointNeighborSearch::CreateGrid(points, width);
   }
   else if (name == "search_method")
   {
      PointNeighborSearch::Create(points, static_cast<PointNeighborSearch::Method>(-1));
   }
   else if (name == "search-device-on-cpu" || name == "search-debug-on-cpu" ||
            name == "search-tiled-kdtree" || name == "search-tiled-morton" || name == "search-unknown-backend")
   {
      using Method = PointNeighborSearch::Method;
      using Backend = PointNeighborSearch::Backend;
      const auto method = name == "search-tiled-kdtree" ? Method::KDTree :
                          name == "search-tiled-morton" ? Method::MortonLBVH : Method::BruteForce;
      const auto backend = name == "search-unknown-backend" ? static_cast<Backend>(-1) :
                           name == "search-debug-on-cpu" ? Backend::Debug : Backend::Device;
      PointNeighborSearch::Create(points, method, backend);
   }
   else if (name == "search_query_index")
   {
      PointNeighborSearch::Create(points)->Find(*points, points->Size(), options);
   }
   else if (name == "order_axis") { PointSourceOrder::Build(points, points->Dimension()); }
   else if (name == "order_bind_snapshot" || name == "order_bind_axis")
   {
      const auto order = PointSourceOrder::Build(points, 0);
      if (name == "order_bind_snapshot") { points = std::make_shared<const PointSet>(*points); }
      PointNeighborSearch::CreateOrdered(points, order, name == "order_bind_axis" ? 1 : 0);
   }
   else if (name == "search_batch_storage_overflow")
   {
      const int count = 1 << 15;
      Array<std::uint64_t> source_ids(count);
      for (int index = 0; index < count; ++index) { source_ids[index] = index; }
      Vector sites(2*count);
      sites = 0.0;
      const auto sources = std::make_shared<const PointSet>(8, 2, source_ids, sites);
      Array<int> indices(2*count);
      indices = 0;
      PointNeighborWorkspace workspace;
      PointNeighborBatch result;
      options.count = count;
      PointNeighborSearch::Create(sources)->FindBatch(*points, indices, options, workspace, result);
   }
   else if (name == "graph_source")
   {
      SupportGraph(points, {}, offsets, columns);
   }
   else if (name == "graph_dimension")
   {
      auto other = std::make_shared<const PointSet>(
                      8, 3, Array<std::uint64_t>(), Vector());
      SupportGraph::Build(points, other, options);
   }
   else if (name == "csr_length")
   {
      SupportGraph(points, points, Array<int>({0}), columns);
   }
   else if (name == "csr_endpoints")
   {
      offsets[0] = 1;
      SupportGraph(points, points, offsets, columns);
   }
   else if (name == "csr_monotone")
   {
      offsets[1] = -1;
      SupportGraph(points, points, offsets, columns);
   }
   else if (name == "csr_column" || name == "csr_negative")
   {
      columns[1] = name == "csr_column" ? 2 : -1;
      SupportGraph(points, points, offsets, columns);
   }
   else if (name == "csr_duplicate")
   {
      columns[1] = 0;
      SupportGraph(points, points, offsets, columns);
   }
   else if (name == "search_kind")
   {
      options.kind = static_cast<SupportKind>(99);
      SupportGraph::Build(points, points, options);
   }
   else if (name == "search_self")
   {
      options.self = static_cast<SelfPolicy>(99);
      SupportGraph::Build(points, points, options);
   }
   else if (name == "search_boundary" || name == "search_box_boundary")
   {
      options.kind = name == "search_box_boundary" ?
                     SupportKind::Box : SupportKind::Nearest;
      options.boundary = static_cast<RadiusBoundary>(99);
      SupportGraph::Build(points, points, options);
   }
   else if (name == "search_radius_negative" || name == "search_radius_nan" ||
            name == "search_radius_inf" ||
            name == "search_box_radius_negative" ||
            name == "search_box_radius_nan" ||
            name == "search_box_radius_inf")
   {
      options.kind = name.find("search_box_") == 0 ?
                     SupportKind::Box : SupportKind::Ball;
      options.radius = name.find("negative") != std::string::npos ? real_t(-1) :
                       (name.find("nan") != std::string::npos ?
                        std::numeric_limits<real_t>::quiet_NaN() :
                        std::numeric_limits<real_t>::infinity());
      SupportGraph::Build(points, points, options);
   }
   else if (name == "search_box_empty_radius")
   {
      points = std::make_shared<const PointSet>(7, 2,
                Array<std::uint64_t>(), Vector());
      options.kind = SupportKind::Box;
      options.radius = -1;
      SupportGraph::Build(points, points, options);
   }
   else if (name == "search_self_zero")
   {
      options.self = SelfPolicy::Require;
      options.count = 0;
      SupportGraph::Build(points, points, options);
   }
   else if (name == "search_identity" || name == "search_box_identity")
   {
      coordinates[0] = 2;
      auto moved = std::make_shared<const PointSet>(7, 2, ids, coordinates);
      options.kind = name == "search_box_identity" ?
                     SupportKind::Box : SupportKind::Nearest;
      options.self = SelfPolicy::Require;
      SupportGraph::Build(points, moved, options);
   }
   else if (name == "search_count_overflow" ||
            name == "search_storage_overflow")
   {
      options.count = name == "search_count_overflow" ?
                      std::numeric_limits<std::uint64_t>::max() :
                      std::numeric_limits<int>::max();
      SupportGraph::Build(points, points, options);
   }
   else
   {
      mfem::err << "Unknown contract test: " << name << '\n';
      return 2;
   }
   return 0;
}

}
}
