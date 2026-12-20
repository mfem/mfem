#include "fem_point_search.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace mfem
{
namespace meshfree
{
namespace
{

int CheckedDimension(const Mesh &mesh, int count)
{
   const int dimension = mesh.SpaceDimension();
   MFEM_VERIFY(dimension == 2 || dimension == 3, "FEM point search requires physical dimension two or three.");
   MFEM_VERIFY(count >= 0 && count <= std::numeric_limits<int>::max() / dimension,
               "FEM point coordinate storage exceeds int capacity.");
   return dimension;
}

void VerifySourceSnapshot(const H1PointSources &sources, const PointNeighborSearch &search)
{
   MFEM_VERIFY(sources.Snapshot() == search.Sources(), "H1 point source/search snapshot mismatch.");
}

struct RelativeImage
{
   long double offset = 0, scale = 0;

   RelativeImage() = default;
   RelativeImage(const DenseMatrix &control_points, const Vector &shape, int axis, real_t origin)
   {
      for (int node = 0; node < shape.Size(); ++node)
      {
         const long double delta = static_cast<long double>(control_points(axis, node)) - origin;
         offset += delta * shape[node];
         scale = std::max(scale, std::abs(delta));
      }
   }

   bool AgreesWith(const RelativeImage &other) const
   {
      constexpr real_t roundoff = 32 * std::numeric_limits<real_t>::epsilon();
      return std::isfinite(offset) && std::isfinite(other.offset) &&
             std::abs(offset - other.offset) <= roundoff * std::max(scale, other.scale);
   }
};

}

H1PointSources::H1PointSources(const FiniteElementSpace &space, std::uint64_t point_namespace)
   : space(space), mesh(*space.GetMesh()), mesh_sequence(mesh.GetSequence()),
     nodes_sequence(mesh.GetNodesSequence()), space_sequence(space.GetSequence()),
     had_nodes(mesh.GetNodes() != nullptr)
{
   MFEM_VERIFY(space.Conforming() && space.FEColl()->GetContType() == FiniteElementCollection::CONTINUOUS,
               "Point sources require a conforming nodal H1 space.");
   const int count = space.GetNDofs(), dimension = CheckedDimension(mesh, count);
   const auto *geometry = mesh.GetNodalFESpace();
   const bool check_images = geometry && geometry->FEColl()->GetContType() != FiniteElementCollection::CONTINUOUS;
   Vector coordinates(count * dimension);
   Vector position(dimension), shape;
   std::vector<RelativeImage> first_images(check_images ? coordinates.Size() : 0);
   Array<std::uint64_t> ids(count);
   Array<int> source_for_dof(count);
   source_for_dof = -1;
   Array<int> dofs;
   DofTransformation dof_transform;
   IsoparametricTransformation transform;
   int next_source = 0;
   real_t *data = coordinates.HostWrite();
   for (int element = 0; element < space.GetNE(); ++element)
   {
      const auto *fe = dynamic_cast<const NodalFiniteElement *>(space.GetFE(element));
      MFEM_VERIFY(fe && fe->GetMapType() == FiniteElement::VALUE,
                  "Point sources require a conforming nodal H1 space.");
      space.GetElementDofs(element, dofs, dof_transform);
      const IntegrationRule &nodes = fe->GetNodes();
      MFEM_VERIFY(dof_transform.IsIdentity() && dofs.Size() == nodes.GetNPoints(),
                  "H1 element nodes do not match scalar point DOFs.");
      mesh.GetElementTransformation(element, &transform);
      if (check_images) { shape.SetSize(transform.GetFE()->GetDof()); }
      const int *element_dofs = dofs.HostRead();
      for (int node = 0; node < dofs.Size(); ++node)
      {
         const int dof = element_dofs[node];
         MFEM_VERIFY(dof >= 0 && dof < count, "Invalid scalar H1 point DOF.");
         int &source = source_for_dof[dof];
         const bool first = source < 0;
         if (!first && !check_images) { continue; }
         if (check_images) { transform.GetFE()->CalcShape(nodes.IntPoint(node), shape); }
         if (first)
         {
            if (check_images) { transform.GetPointMat().Mult(shape, position); }
            else { transform.Transform(nodes.IntPoint(node), position); }
            source = next_source++;
            ids[source] = dof;
            std::copy_n(position.HostRead(), dimension, data + source * dimension);
         }
         if (check_images)
         {
            for (int axis = 0; axis < dimension; ++axis)
            {
               const int index = source * dimension + axis;
               const RelativeImage image(transform.GetPointMat(), shape, axis, data[index]);
               if (first) { first_images[index] = image; }
               else
               {
                  MFEM_VERIFY(image.AgreesWith(first_images[index]),
                              "H1 scalar DOF " << dof << " has multiple physical positions; "
                              "periodic images are not supported by H1PointSources.");
               }
            }
         }
      }
   }
   MFEM_VERIFY(next_source == count, "Not all scalar H1 DOFs have a physical node.");
   points = std::make_shared<const PointSet>(point_namespace, dimension, ids, coordinates);
}

bool H1PointSources::IsCurrent() const
{
   return points && had_nodes == (mesh.GetNodes() != nullptr) && space.GetMesh() == &mesh &&
          mesh_sequence == mesh.GetSequence() && nodes_sequence == mesh.GetNodesSequence() &&
          space_sequence == space.GetSequence();
}

std::shared_ptr<const PointSet> H1PointSources::Snapshot() const
{
   MFEM_VERIFY(IsCurrent(), "Stale H1 point sources; rebuild the snapshot and search.");
   return points;
}

int H1PointSources::ScalarDof(int source_index) const
{
   MFEM_VERIFY(IsCurrent(), "Stale H1 point sources; rebuild the snapshot and search.");
   MFEM_VERIFY(source_index >= 0 && source_index < points->Size(), "H1 source index is out of range.");
   return static_cast<int>(points->Ids()[source_index]);
}

VolumeQuadratureQueries::VolumeQuadratureQueries(QuadratureSpace &space)
   : space(space), mesh_sequence(space.GetMesh()->GetSequence()),
     nodes_sequence(space.GetMesh()->GetNodesSequence()), had_nodes(space.GetMesh()->GetNodes() != nullptr),
     positions(space, CheckedDimension(*space.GetMesh(), space.GetSize()))
{
   MFEM_VERIFY(space.QuadratureSpaceBase::GetNE() == space.GetMesh()->GetNE(),
               "Stale volume quadrature space; recreate it after topology changes.");
   space.Offsets(QSpaceOffsetStorage::COMPRESSED).HostRead();
   PositionVectorCoefficient(positions.GetVDim()).Project(positions);
}

bool VolumeQuadratureQueries::IsCurrent() const
{
   const Mesh &mesh = *space.GetMesh();
   return had_nodes == (mesh.GetNodes() != nullptr) && mesh_sequence == mesh.GetSequence() &&
          nodes_sequence == mesh.GetNodesSequence();
}

PointQueryView VolumeQuadratureQueries::CheckedView() const
{
   MFEM_VERIFY(IsCurrent(), "Stale volume quadrature queries; refresh query coordinates.");
   return PointQueryView(positions, positions.GetVDim(), Ordering::byVDIM);
}

void VolumeQuadratureQueries::FindBatch(const PointNeighborSearch &search, const Array<int> &ordinals,
                                       const SupportOptions &options, PointNeighborWorkspace &workspace,
                                       PointNeighborBatch &result) const
{
   search.FindBatch(CheckedView(), ordinals, options, workspace, result);
}

void VolumeQuadratureQueries::FindBatch(const H1PointSources &sources, const PointNeighborSearch &search,
                                       const Array<int> &ordinals, const SupportOptions &options,
                                       PointNeighborWorkspace &workspace, PointNeighborBatch &result) const
{
   VerifySourceSnapshot(sources, search);
   FindBatch(search, ordinals, options, workspace, result);
}

PointBatchStatus VolumeQuadratureQueries::FindBatchBounded(
   const PointNeighborSearch &search, const Array<int> &ordinals, const SupportOptions &options,
   const PointNeighborLimits &limits, PointNeighborWorkspace &workspace, PointNeighborBatch &result,
   int first_slot, PointBatchMode mode) const
{
   return search.FindBatchBounded(CheckedView(), ordinals, options, limits, workspace, result, first_slot, mode);
}

PointBatchStatus VolumeQuadratureQueries::FindBatchBounded(
   const H1PointSources &sources, const PointNeighborSearch &search, const Array<int> &ordinals,
   const SupportOptions &options, const PointNeighborLimits &limits, PointNeighborWorkspace &workspace,
   PointNeighborBatch &result, int first_slot, PointBatchMode mode) const
{
   VerifySourceSnapshot(sources, search);
   return FindBatchBounded(search, ordinals, options, limits, workspace, result, first_slot, mode);
}

}
}
