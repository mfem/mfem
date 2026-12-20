#include "point_space.hpp"
#include <algorithm>
#include <limits>
#include <numeric>
#include <tuple>
#include <vector>

namespace mfem
{
namespace meshfree
{
namespace
{

bool DescriptorLess(const DofDescriptor &left, const DofDescriptor &right)
{
   return std::tie(left.field, left.component, left.basis) <
          std::tie(right.field, right.component, right.basis);
}

Array<DofDescriptor> MakeVectorLayout(
   const std::shared_ptr<const PointSet> &points, int vdim)
{
   MFEM_VERIFY(points, "A point set is required.");
   MFEM_VERIFY(vdim > 0, "Vector dimension must be positive.");
   PointDofLayout::CountDofs(points->Size(), vdim);
   Array<DofDescriptor> layout(vdim);
   for (int component = 0; component < vdim; ++component)
   {
      layout[component] = {0, component, 0};
   }
   return layout;
}

}

bool DofKey::operator==(const DofKey &other) const
{
   return space_id == other.space_id && owner == other.owner &&
          basis.field == other.basis.field &&
          basis.component == other.basis.component &&
          basis.basis == other.basis.basis;
}

bool DofKey::operator<(const DofKey &other) const
{
   return std::tie(space_id, owner, basis.field, basis.component,
                   basis.basis) <
          std::tie(other.space_id, other.owner, other.basis.field,
                   other.basis.component, other.basis.basis);
}

int PointDofLayout::CountDofs(const Array<std::uint64_t> &counts)
{
   const std::uint64_t limit = std::numeric_limits<int>::max();
   MFEM_VERIFY(counts.Size() < std::numeric_limits<int>::max(),
               "DOF offset array exceeds int capacity.");
   std::uint64_t total = 0;
   const auto *input_counts = counts.HostRead();
   for (int point = 0; point < counts.Size(); ++point)
   {
      MFEM_VERIFY(input_counts[point] <= limit - total,
                  "DOF prefix sum exceeds int capacity at point " << point);
      total += input_counts[point];
   }
   return static_cast<int>(total);
}

int PointDofLayout::CountDofs(int num_points, std::uint64_t dofs_per_point)
{
   const std::uint64_t limit = std::numeric_limits<int>::max();
   MFEM_VERIFY(num_points >= 0, "Point count must be nonnegative.");
   MFEM_VERIFY(num_points < std::numeric_limits<int>::max(),
               "DOF offset array exceeds int capacity.");
   MFEM_VERIFY(dofs_per_point <= limit &&
               (num_points == 0 || dofs_per_point <= limit / num_points),
               "Uniform DOF storage exceeds int capacity.");
   return static_cast<int>(num_points * dofs_per_point);
}

PointDofLayout::PointDofLayout(
   std::shared_ptr<const PointSet> point_set, int vdim,
   std::uint64_t space_id, const Array<int> *coefficient_permutation)
   : PointDofLayout(point_set, MakeVectorLayout(point_set, vdim), space_id,
                    coefficient_permutation)
{ }

PointDofLayout::PointDofLayout(
   std::shared_ptr<const PointSet> point_set,
   const Array<DofDescriptor> &layout, std::uint64_t space_id,
   const Array<int> *coefficient_permutation)
   : space_id(space_id), points(std::move(point_set)), uniform(true)
{
   MFEM_VERIFY(points, "A point set is required.");
   const int total = CountDofs(points->Size(), layout.Size());
   descriptors = layout;
   InitializeCatalog();
   layout_offsets = Array<int>({0, layout.Size()});
   layout_descriptors.SetSize(layout.Size());
   for (int entry = 0; entry < layout.Size(); ++entry)
   {
      layout_descriptors[entry] = entry;
   }
   InitializeLayouts();
   offsets.SetSize(points->Size() + 1);
   for (int point = 0; point <= points->Size(); ++point)
   {
      offsets[point] = point * layout.Size();
   }
   InitializeCoefficientIndices(total, coefficient_permutation);
}

PointDofLayout::PointDofLayout(
   std::shared_ptr<const PointSet> point_set,
   const Array<DofDescriptor> &catalog, const Table &layouts,
   const Array<int> &point_layouts, std::uint64_t space_id,
   const Array<int> *coefficient_permutation)
   : space_id(space_id), points(std::move(point_set)), uniform(false)
{
   MFEM_VERIFY(points, "A point set is required.");
   MFEM_VERIFY(point_layouts.Size() == points->Size(),
               "Each point requires a layout index.");
   const int limit = std::numeric_limits<int>::max();
   MFEM_VERIFY(points->Size() < limit,
               "DOF offset array exceeds int capacity.");
   MFEM_VERIFY(layouts.Size() >= 0, "Layout table must be initialized.");
   MFEM_VERIFY(layouts.Size() < limit,
               "Layout offset array exceeds int capacity.");
   MFEM_VERIFY(layouts.GetIMemory().Capacity() >= layouts.Size() + 1,
               "Layout table requires one offset per row plus one.");
   const int *input_offsets = layouts.HostReadI();
   const int entries = layouts.Size_of_connections();
   MFEM_VERIFY(input_offsets[0] == 0 &&
               input_offsets[layouts.Size()] == entries,
               "Layout table endpoint offsets are invalid.");
   for (int layout = 0; layout < layouts.Size(); ++layout)
   {
      MFEM_VERIFY(input_offsets[layout] >= 0 &&
                  input_offsets[layout] <= input_offsets[layout + 1] &&
                  input_offsets[layout + 1] <= entries,
                  "Layout table offsets must be monotone and bounded.");
   }
   descriptors = catalog;
   InitializeCatalog();
   layout_offsets.SetSize(layouts.Size() + 1);
   std::copy_n(input_offsets, layout_offsets.Size(), layout_offsets.HostWrite());
   layout_descriptors.SetSize(entries);
   if (entries > 0)
   {
      std::copy_n(layouts.HostReadJ(), entries, layout_descriptors.HostWrite());
   }
   InitializeLayouts();
   this->point_layouts = point_layouts;
   offsets.SetSize(points->Size() + 1);
   offsets[0] = 0;
   const int *selected_layouts = this->point_layouts.HostRead();
   const int *layout_starts = layout_offsets.HostRead();
   int total = 0;
   for (int point = 0; point < points->Size(); ++point)
   {
      const int layout = selected_layouts[point];
      const PointKey owner = points->Key(point);
      MFEM_VERIFY(layout >= 0 && layout < NumLayouts(),
                  "Invalid layout index at point " << owner.point_namespace
                  << ':' << owner.id);
      const int count = layout_starts[layout + 1] - layout_starts[layout];
      MFEM_VERIFY(count <= limit - total,
                  "DOF prefix sum exceeds int capacity at point " << point);
      total += count;
      offsets[point + 1] = total;
   }
   InitializeCoefficientIndices(total, coefficient_permutation);
}

PointDofLayout::PointDofLayout(const PointDofLayout &other)
   : space_id(other.space_id), points(other.points), uniform(other.uniform),
     offsets(other.offsets), descriptors(other.descriptors.Size()),
     layout_offsets(other.layout_offsets), layout_descriptors(other.layout_descriptors),
     layout_order(other.layout_order), point_layouts(other.point_layouts),
     coefficient_indices(other.coefficient_indices)
{
   if (descriptors.Size())
   {
      std::copy_n(other.descriptors.HostRead(), descriptors.Size(), descriptors.HostWrite());
   }
}

void PointDofLayout::InitializeCatalog()
{
   const auto *stored_descriptors = descriptors.HostRead();
   std::vector<int> order(descriptors.Size());
   for (int entry = 0; entry < descriptors.Size(); ++entry)
   {
      MFEM_VERIFY(stored_descriptors[entry].component >= 0,
                  "DOF components must be nonnegative at descriptor index "
                  << entry);
      order[entry] = entry;
   }
   std::sort(order.begin(), order.end(),
             [stored_descriptors](int left, int right)
   {
      return DescriptorLess(stored_descriptors[left],
                            stored_descriptors[right]);
   });
   for (int entry = 1; entry < descriptors.Size(); ++entry)
   {
      MFEM_VERIFY(DescriptorLess(stored_descriptors[order[entry - 1]],
                                 stored_descriptors[order[entry]]),
                  "Duplicate descriptor in DOF catalog at index "
                  << order[entry]);
   }
}

void PointDofLayout::InitializeLayouts()
{
   const auto *stored_descriptors = descriptors.HostRead();
   const int *layout_starts = layout_offsets.HostRead();
   const int *indices = layout_descriptors.HostRead();
   layout_order.SetSize(layout_descriptors.Size());
   int *order = layout_order.HostWrite();
   for (int layout = 0; layout < NumLayouts(); ++layout)
   {
      const int begin = layout_starts[layout];
      const int end = layout_starts[layout + 1];
      for (int entry = begin; entry < end; ++entry)
      {
         MFEM_VERIFY(indices[entry] >= 0 && indices[entry] < descriptors.Size(),
                     "Invalid descriptor index in layout " << layout);
         order[entry] = entry;
      }
      if (end - begin < 2) { continue; }
      std::sort(order + begin, order + end,
                [stored_descriptors, indices](int left, int right)
      {
         return DescriptorLess(stored_descriptors[indices[left]],
                               stored_descriptors[indices[right]]);
      });
      for (int entry = begin + 1; entry < end; ++entry)
      {
         MFEM_VERIFY(indices[order[entry - 1]] != indices[order[entry]],
                     "Repeated descriptor in layout " << layout);
      }
   }
}

void PointDofLayout::InitializeCoefficientIndices(int total,
                                                  const Array<int> *permutation)
{
   MFEM_VERIFY(!permutation || permutation->Size() == total,
               "Coefficient index count does not match number of DOFs.");
   const int *indices = permutation ? permutation->HostRead() : nullptr;
   std::vector<bool> seen(indices ? total : 0, false);
   coefficient_indices.SetSize(total);
   for (int local = 0; local < total; ++local)
   {
      const int index = indices ? indices[local] : local;
      if (indices)
      {
         MFEM_VERIFY(index >= 0 && index < total && !seen[index],
                     "Coefficient indices must form a permutation; local index "
                     << local);
         seen[index] = true;
      }
      coefficient_indices[local] = index;
   }
}

int PointDofLayout::PointForDof(int local) const
{
   MFEM_VERIFY(local >= 0 && local < NumDofs(),
               "Local DOF index is out of range.");
   if (uniform) { return local / descriptors.Size(); }
   const int *point_offsets = offsets.HostRead();
   return static_cast<int>(std::upper_bound(point_offsets,
                                            point_offsets + offsets.Size(),
                                            local) - point_offsets) - 1;
}

int PointDofLayout::DescriptorForDof(int point, int local) const
{
   const int layout = uniform ? 0 : point_layouts.HostRead()[point];
   const int entry = layout_offsets.HostRead()[layout] +
                     (local - offsets.HostRead()[point]);
   return layout_descriptors.HostRead()[entry];
}

const DofDescriptor &PointDofLayout::Descriptor(int local) const
{
   const int point = PointForDof(local);
   return descriptors.HostRead()[DescriptorForDof(point, local)];
}

DofKey PointDofLayout::Key(int local) const
{
   const int point = PointForDof(local);
   return {space_id, points->Key(point),
           descriptors.HostRead()[DescriptorForDof(point, local)]};
}

int PointDofLayout::FindLocal(const DofKey &key) const
{
   if (key.space_id != space_id) { return -1; }
   const int point = points->FindLocal(key.owner);
   if (point < 0) { return -1; }
   const int *point_offsets = offsets.HostRead();
   const int layout = uniform ? 0 : point_layouts.HostRead()[point];
   const int *layout_starts = layout_offsets.HostRead();
   const int begin = layout_starts[layout];
   const int end = layout_starts[layout + 1];
   if (begin == end) { return -1; }
   const int *order = layout_order.HostRead();
   const int *indices = layout_descriptors.HostRead();
   const auto *stored_descriptors = descriptors.HostRead();
   const int *found = std::lower_bound(
                        order + begin, order + end, key.basis,
                        [stored_descriptors, indices](
                           int entry, const DofDescriptor &descriptor)
   {
      return DescriptorLess(stored_descriptors[indices[entry]], descriptor);
   });
   if (found == order + end ||
       DescriptorLess(key.basis, stored_descriptors[indices[*found]]))
   {
      return -1;
   }
   return point_offsets[point] + (*found - begin);
}

PointSpace::PointSpace(std::shared_ptr<const PointSet> points,
                       std::shared_ptr<const PointApproximation> family,
                       int vdim, std::uint64_t space_id,
                       const Array<int> *coefficient_permutation)
   : layout(std::move(points), vdim, space_id, coefficient_permutation),
     approximation(std::move(family)), vdim(vdim)
{
   MFEM_VERIFY(approximation, "PointSpace requires an approximation family.");
}

int PointSpace::GetCoefficientIndex(int point, int component) const
{
   MFEM_VERIFY(point >= 0 && point < Points()->Size(),
               "Basis source point is out of range.");
   MFEM_VERIFY(component >= 0 && component < vdim,
               "PointSpace component is out of range.");
   const int local = Ordering::Map<Ordering::byVDIM>(Points()->Size(), GetVDim(),
                                                     point, component);
   return layout.CoefficientIndices()[local];
}

std::unique_ptr<PointBasisEvaluator> PointSpace::CreateEvaluator(
   const std::vector<StencilFunctional> &functionals) const
{
   MFEM_VERIFY(!functionals.empty(), "Request at least one stencil functional.");
   for (const auto &functional : functionals)
   { functional.VerifyDimension(Points()->Dimension()); }
   auto evaluator = approximation->CreateEvaluator(Points(), functionals);
   MFEM_VERIFY(evaluator, "The approximation family returned no evaluator.");
   return evaluator;
}

bool PointBasisEvaluator::ApplyBatch(const PointSet &, const Array<int> &,
                                    FieldView, int, std::ostream &errors) const
{
   errors << "This approximation does not support weight-free field evaluation.\n";
   return false;
}

bool PointSpace::Evaluate(const PointSet &queries,
                          const std::vector<StencilFunctional> &functionals,
                          const Vector &coefficients, Vector &values,
                          std::ostream &errors, int batch_size) const
{
   return EvaluateQueries(queries, nullptr, functionals, coefficients, values, errors, batch_size);
}

bool PointSpace::Evaluate(const PointSet &queries, const Array<int> &indices,
                          const std::vector<StencilFunctional> &functionals,
                          const Vector &coefficients, Vector &values,
                          std::ostream &errors, int batch_size) const
{
   return EvaluateQueries(queries, &indices, functionals, coefficients, values, errors, batch_size);
}

bool PointSpace::EvaluateQueries(const PointSet &queries, const Array<int> *indices,
                                 const std::vector<StencilFunctional> &functionals,
                                 const Vector &coefficients, Vector &values,
                                 std::ostream &errors, int batch_size) const
{
   MFEM_VERIFY(batch_size > 0, "Field evaluation batch size must be positive.");
   MFEM_VERIFY(queries.Dimension() == Points()->Dimension(), "Query and source dimensions differ.");
   MFEM_VERIFY(coefficients.Size() == NumDofs() && &coefficients != &values,
               "Field evaluation requires the space's coefficients and a separate output.");
   const int limit = std::numeric_limits<int>::max();
   MFEM_VERIFY(!functionals.empty() && functionals.size() <= std::size_t(limit/vdim),
               "Invalid field evaluation dimensions.");
   const int stride = int(functionals.size())*vdim;
   const int num_queries = indices ? indices->Size() : queries.Size();
   MFEM_VERIFY(num_queries <= limit/stride, "Field evaluation output exceeds int capacity.");
   auto evaluator = CreateEvaluator(functionals);
   values.SetSize(num_queries*stride);
   if (!num_queries) { return true; }
   const int *order = indices ? indices->HostRead() : nullptr;
   const int *permutation = layout.CoefficientIndices(true);
   const real_t *input = coefficients.Read();
   real_t *output = values.Write();
   Array<int> batch;
   for (int first = 0; first < num_queries; )
   {
      const int count = std::min(batch_size, num_queries-first);
      batch.SetSize(count);
      int *requested = batch.HostWrite();
      if (order)
      {
         std::copy_n(order+first, count, requested);
         for (int query : batch)
         { MFEM_VERIFY(query >= 0 && query < queries.Size(), "Field query index is out of range."); }
      }
      else { std::iota(requested, requested+count, first); }
      if (!evaluator->ApplyBatch(queries, batch, {vdim, permutation, input, output+first*stride},
                                 first, errors))
      {
         values.SetSize(0);
         return false;
      }
      first += count;
   }
   return true;
}

std::shared_ptr<const PointBasis> PointSpace::Tabulate(
   const PointSet &queries, const Array<int> &indices,
   const std::vector<StencilFunctional> &functionals, std::ostream &errors,
   int batch_size) const
{
   const int limit = std::numeric_limits<int>::max();
   MFEM_VERIFY(batch_size > 0, "Basis batch size must be positive.");
   MFEM_VERIFY(queries.Dimension() == Points()->Dimension(),
               "Query and source dimensions differ.");
   MFEM_VERIFY(indices.Size() < limit && functionals.size() <= std::size_t(limit),
               "Point basis dimensions exceed int capacity.");
   std::unique_ptr<PointBasisEvaluator> evaluator = CreateEvaluator(functionals);
   std::shared_ptr<PointBasis> basis(new PointBasis);
   basis->sources = Points();
   basis->family = approximation;
   basis->functionals = functionals;
   basis->query_keys.SetSize(indices.Size());
   basis->weights.resize(functionals.size());
   basis->offsets.SetSize(indices.Size()+1);
   basis->offsets[0] = 0;
   Array<int> seen(Points()->Size());
   seen = -1;
   const int *order = indices.HostRead();
   for (int first = 0; first < indices.Size(); )
   {
      const int count = std::min(batch_size, indices.Size()-first);
      Array<int> batch(count);
      std::copy_n(order+first, count, batch.HostWrite());
      for (int query : batch)
      {
         MFEM_VERIFY(query >= 0 && query < queries.Size(), "Basis query index is out of range.");
      }
      std::vector<PointBasisWeights> stencils = evaluator->ComputeWeights(queries, batch);
      MFEM_VERIFY(stencils.size() == std::size_t(count), "Basis evaluator returned the wrong batch size.");
      for (int local = 0; local < count; ++local)
      {
         const PointBasisWeights &stencil = stencils[local];
         MFEM_VERIFY(stencil.query == queries.Key(order[first + local]) &&
                     stencil.source_namespace == Points()->PointNamespace(),
                     "Basis evaluation returned inconsistent point identities.");
         if (!stencil.Accepted())
         {
            MFEM_VERIFY(!stencil.failure.empty() && stencil.weights.TotalSize() == 0,
                        "Rejected basis queries require a reason and no weights.");
            errors << "Rejected basis query " << first+local << " at point "
                   << stencil.query.point_namespace << ':' << stencil.query.id << ": " << stencil.failure << '\n';
            return nullptr;
         }
         basis->query_keys[first+local] = stencil.query;
         const int size = stencil.source_indices.Size();
         MFEM_VERIFY(stencil.failure.empty() && stencil.weights.Height() == size &&
                     stencil.weights.Width() == basis->NumFunctionals(),
                     "Basis weights do not match the requested functionals and support.");
         MFEM_VERIFY(size <= limit-basis->indices.Size(), "Too many basis entries.");
         const int *sources = stencil.source_indices.HostRead();
         const real_t *values = stencil.weights.HostRead();
         for (int support_slot = 0; support_slot < size; ++support_slot)
         {
            const int source = sources[support_slot];
            MFEM_VERIFY(source >= 0 && source < seen.Size() && seen[source] != first+local,
                        "Invalid or repeated basis source.");
            seen[source] = first+local;
         }
         basis->indices.Append(sources, size);
         basis->offsets[first+local+1] = basis->indices.Size();
         for (int functional_index = 0; functional_index < basis->NumFunctionals(); ++functional_index)
         {
            basis->weights[functional_index].Append(values+functional_index*size, size);
         }
      }
      first += count;
   }
   return basis;
}

PointBasis::View PointBasis::Read(int functional_index, bool on_device) const
{
   MFEM_VERIFY(functional_index >= 0 && functional_index < NumFunctionals(),
               "Invalid basis functional.");
   return {offsets.Read(on_device), indices.Read(on_device), weights[functional_index].Read(on_device)};
}

PointBasisOperator::PointBasisOperator(const PointSpace &trial,
                                       std::shared_ptr<const PointBasis> table, int functional_index)
   : Operator(0, trial.NumDofs()), space(trial), basis(std::move(table)),
     functional_index(functional_index)
{
   MFEM_VERIFY(basis && basis->sources == space.Points() &&
               basis->family.get() == &space.GetApproximation(), "Basis and trial space differ.");
   MFEM_VERIFY(functional_index >= 0 && functional_index < basis->NumFunctionals(),
               "Invalid basis functional.");
   MFEM_VERIFY(basis->NumQueries() <= std::numeric_limits<int>::max()/space.GetVDim(),
               "Too many basis output entries.");
   height = basis->NumQueries()*space.GetVDim();
}

void PointBasisOperator::Mult(const Vector &input, Vector &output) const
{
   MFEM_VERIFY(input.Size() == Width() && output.Size() == Height(), "Invalid basis vector size.");
   const int vdim = space.GetVDim();
   const PointBasis::View table = basis->Read(functional_index);
   const int *indices = space.GetDofLayout().CoefficientIndices(true);
   const real_t *values = input.Read();
   real_t *result = output.Write();
   mfem::forall(height, [=] MFEM_HOST_DEVICE (int query_component)
   {
      real_t sum = 0;
      const int query_slot = query_component/vdim, component = query_component%vdim;
      for (int entry = table.offsets[query_slot]; entry < table.offsets[query_slot+1]; ++entry)
      {
         const int local = table.source_indices[entry]*vdim+component;
         sum += table.weights[entry]*values[indices[local]];
      }
      result[query_component] = sum;
   });
}

void PointBasisOperator::MultTranspose(const Vector &input, Vector &output) const
{
   MFEM_VERIFY(input.Size() == Height() && output.Size() == Width(), "Invalid transpose basis vector size.");
   const int vdim = space.GetVDim();
   const PointBasis::View table = basis->Read(functional_index);
   const int *indices = space.GetDofLayout().CoefficientIndices(true);
   const real_t *values = input.Read();
   real_t *result = output.Write();
   mfem::forall(width, [=] MFEM_HOST_DEVICE (int index) { result[index] = 0; });
   mfem::forall(height, [=] MFEM_HOST_DEVICE (int query_component)
   {
      const int query_slot = query_component/vdim, component = query_component%vdim;
      for (int entry = table.offsets[query_slot]; entry < table.offsets[query_slot+1]; ++entry)
      {
         const int local = table.source_indices[entry]*vdim+component;
         AtomicAdd(result[indices[local]], table.weights[entry]*values[query_component]);
      }
   });
}

std::unique_ptr<SparseMatrix> PointBasisOperator::Assemble() const
{
   const int vdim = space.GetVDim();
   MFEM_VERIFY(height < std::numeric_limits<int>::max() &&
               basis->indices.Size() <= std::numeric_limits<int>::max()/vdim,
               "Too many assembled basis entries.");
   std::unique_ptr<SparseMatrix> matrix = std::make_unique<SparseMatrix>(height, width);
   const PointBasis::View table = basis->Read(functional_index, false);
   Array<int> coefficient_indices;
   Vector values;
   for (int query_component = 0; query_component < height; ++query_component)
   {
      const int query_slot = query_component/vdim, component = query_component%vdim;
      const int start = table.offsets[query_slot], size = table.offsets[query_slot+1]-start;
      coefficient_indices.SetSize(size);
      values.SetSize(size);
      for (int entry = 0; entry < size; ++entry)
      {
         const int source = table.source_indices[start+entry];
         coefficient_indices[entry] = space.GetCoefficientIndex(source, component);
         values[entry] = table.weights[start+entry];
      }
      matrix->SetRow(query_component, coefficient_indices, values);
   }
   matrix->Finalize();
   return matrix;
}

}
}
