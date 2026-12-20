#ifndef MFEM_MESHFREE_POINT_SPACE_HPP
#define MFEM_MESHFREE_POINT_SPACE_HPP

#include "point_set.hpp"
#include <memory>
#include <string>
#include <vector>

namespace mfem
{
namespace meshfree
{

/// Supplied local basis identity; basis is stable, not a position in an array.
struct DofDescriptor
{
   std::uint64_t field;
   int component;
   std::uint64_t basis;
};

/// Persistent DOF identity, distinct from local DOF and coefficient indices.
struct DofKey
{
   std::uint64_t space_id;
   PointKey owner;
   DofDescriptor basis;

   /// Compare all persistent identity fields.
   bool operator==(const DofKey &other) const;
   /// Lexicographic identity order for lookup, not an algebraic numbering rule.
   bool operator<(const DofKey &other) const;
};

/** Immutable uniform or variable DOF layout sharing its point set.
    The catalog describes each kind of DOF once. A layout lists, in order,
    the catalog indices for the DOFs at a point. Multiple points can use the
    same layout without sharing coefficients.

    For example, if the catalog lists x-velocity, y-velocity, and temperature,
    layout `[0, 1]` selects the two velocity components; `[0, 1, 2]` also
    selects temperature. If 100 points use `[0, 1]`, the layout is stored
    once, but those points have 200 distinct coefficients.

    This class supplies no basis evaluation, constraints, patches or MPI maps. */
class PointDofLayout
{
public:
   /** Sum counts without allocating DOF storage.
       MFEM_VERIFY enforces representable sums and offset-array length. */
   static int CountDofs(const Array<std::uint64_t> &counts);

   /** Count uniform DOFs without allocating storage.
       MFEM_VERIFY enforces nonnegative point count, representable products,
       layout size, and offset-array length. */
   static int CountDofs(int num_points, std::uint64_t dofs_per_point);

   /** Construct a scalar or vector coefficient layout with vdim components per point.
       vdim must be positive. Descriptors are {field=0, component, basis=0},
       stored once per component. Local DOFs are point-major (components
       contiguous at each point). The default space_id is zero; use distinct
       IDs when otherwise identical DOFs belong to different spaces.
       Points are shared. The optional permutation maps each local DOF to its
       coefficient index in [0,total); the default is the identity map. */
   explicit PointDofLayout(std::shared_ptr<const PointSet> point_set, int vdim = 1,
                       std::uint64_t space_id = 0,
                       const Array<int> *coefficient_permutation = nullptr);

   /** Apply one shared layout to every point, stored only once.
       The point set must be nonnull. Layout order determines the local DOF
       order at each point. Components must be nonnegative and descriptors
       unique, including when the point set is empty. Optional coefficient
       indices must permute [0,total); default numbering is identity.
       An empty layout gives zero DOFs at every point. Inputs are copied and
       MFEM_VERIFY enforces contracts and representable storage sizes. */
   PointDofLayout(std::shared_ptr<const PointSet> point_set,
              const Array<DofDescriptor> &layout,
              std::uint64_t space_id = 0,
              const Array<int> *coefficient_permutation = nullptr);

   /** Assign reusable catalog-based layouts to points.
       Catalog descriptors must be unique with nonnegative components. Each
       row of layouts is an ordered list of catalog indices without repetitions.
       The Table must be initialized, including for zero rows; its row order
       is preserved, not sorted. Points are shared; all layout data is copied.
       Each point selects one layout through point_layouts; counts are inferred.
       Empty layouts and unused catalog/layout entries are valid and validated.
       Catalog and layout indices are storage references, not DOF identities.
       MFEM_VERIFY enforces valid indices, representable storage, and optional
       coefficient permutations of [0,total). */
   PointDofLayout(std::shared_ptr<const PointSet> point_set,
              const Array<DofDescriptor> &catalog,
              const Table &layouts,
              const Array<int> &point_layouts,
              std::uint64_t space_id = 0,
              const Array<int> *coefficient_permutation = nullptr);

   /// Copy construction is allowed; existing objects cannot be replaced.
   PointDofLayout(const PointDofLayout &other);
   PointDofLayout &operator=(const PointDofLayout &) = delete;

   /// Shared point owner; different trial and test spaces need not share it.
   const std::shared_ptr<const PointSet> &Points() const { return points; }
   /// Number of scalar/component DOF entries in this layout.
   int NumDofs() const { return coefficient_indices.Size(); }
   /// Number of stored catalog descriptors, including unused entries.
   int NumDescriptors() const { return descriptors.Size(); }
   /// Number of defined reusable layouts, including unused layouts.
   int NumLayouts() const { return layout_offsets.Size() - 1; }
   /// Read-only per-point offsets of length Points()->Size()+1.
   const int *DofOffsets() const { return offsets.HostRead(); }
   /** Read-only descriptor; MFEM_VERIFY requires 0 <= local < NumDofs().
       Every use of a catalog entry refers to the same stored descriptor.
       The reference remains valid for this object's lifetime. */
   const DofDescriptor &Descriptor(int local) const;
   /** Construct a persistent key without storing per-DOF key arrays.
       MFEM_VERIFY requires 0 <= local < NumDofs(). */
   DofKey Key(int local) const;
   /// Read-only map: CoefficientIndices()[local_dof] indexes the coefficient vector.
   const int *CoefficientIndices(bool on_device = false) const
   { return coefficient_indices.Read(on_device); }
   /// Local DOF index of a persistent key, or -1 if absent.
   int FindLocal(const DofKey &key) const;

private:
   void InitializeCatalog();
   void InitializeLayouts();
   void InitializeCoefficientIndices(int total, const Array<int> *permutation);
   int PointForDof(int local) const;
   int DescriptorForDof(int point, int local) const;

   std::uint64_t space_id;
   std::shared_ptr<const PointSet> points;
   bool uniform;
   Array<int> offsets;
   Array<DofDescriptor> descriptors;
   Array<int> layout_offsets;
   Array<int> layout_descriptors;
   Array<int> layout_order;
   Array<int> point_layouts;
   Array<int> coefficient_indices;
};

/** A scalar physical differential functional evaluated at a query point.
    Axes are zero-based. SecondDerivative(i,j) includes mixed derivatives;
    Laplacian() denotes the positive trace of the Hessian. */
class StencilFunctional
{
public:
   enum class Kind { Value, First, Second, Laplacian };
   static StencilFunctional Value() { return {Kind::Value}; }
   static StencilFunctional FirstDerivative(int axis)
   { return {Kind::First, axis}; }
   static StencilFunctional SecondDerivative(int first, int second)
   { return {Kind::Second, first, second}; }
   static StencilFunctional Laplacian() { return {Kind::Laplacian}; }

   int Order() const { return kind == Kind::Value ? 0 : kind == Kind::First ? 1 : 2; }
   Kind GetKind() const { return kind; }
   int FirstAxis() const { return first; }
   int SecondAxis() const { return second; }
   void VerifyDimension(int dim) const
   {
      MFEM_VERIFY(first >= 0 && first < dim && second >= 0 && second < dim,
                  "Stencil derivative axis is out of range.");
   }

private:
   StencilFunctional(Kind kind, int first = 0, int second = 0)
      : kind(kind), first(first), second(second) { }
   Kind kind;
   int first, second;
};

/** Source indices and physical basis weights for one query point.
    On success, weights(support_slot, functional_index) multiplies the coefficient
    at source_indices[support_slot] for the corresponding requested functional.
    Functional indices follow the caller's request order.
    Indices address source points, not entries in the coefficient vector.
    Keep weights paired with indices when reordering. On failure both are
    empty and failure contains the reason; on success failure is empty. */
struct PointBasisWeights
{
   PointKey query{};
   std::uint64_t source_namespace = 0;
   Array<int> source_indices;
   DenseMatrix weights;
   std::string failure;
   bool Accepted() const { return source_indices.Size() != 0; }
};

/** Local basis evaluation for one source layout and ordered functional batch.
    The evaluator retains everything needed to outlive its creating space.
    An accepted result pairs distinct source points with physical basis weights. */
class PointBasisEvaluator
{
public:
   /** Non-owning input and output for one direct field evaluation batch.
       PointSpace::Evaluate supplies this view to ApplyBatch. Its pointers are
       for the active MFEM backend (host on CPU, device-accessible on GPU).
       Copying the view does not copy the arrays. Do not retain it after the
       batch or free its storage. The view contains no stencil weights. */
   struct FieldView
   {
      /// Number of field components per source point (1 for a scalar in any spatial dimension).
      int vdim;
      /// Maps `source_point * vdim + component` to an index in coefficients;
      /// source_point is a local source index, not a persistent point ID.
      const int *coefficient_indices;
      /// Read-only field data in the caller's coefficient order. Gather as
      /// `coefficients[coefficient_indices[source_point * vdim + component]]`.
      const real_t *coefficients;
      /// Writable results at `values[(query_slot * num_functionals + functional_index) * vdim + component]`.
      /// query_slot starts at zero for this batch; functional_index follows request order.
      real_t *values;
   };

   virtual ~PointBasisEvaluator() = default;
   /// Compute one batch. Return one result per index, in the caller's order.
   virtual std::vector<PointBasisWeights> ComputeWeights(
      const PointSet &queries, const Array<int> &query_indices) const = 0;

   PointBasisWeights ComputeWeights(const PointSet &queries, int query_index) const
   {
      std::vector<PointBasisWeights> batch = ComputeWeights(queries, Array<int>({query_index}));
      MFEM_VERIFY(batch.size() == 1, "Basis evaluator returned the wrong batch size.");
      return std::move(batch.front());
   }

protected:
   friend class PointSpace;
   /// Optional direct evaluation; never fall back to computing weights.
   /// first_slot is the batch offset for diagnostics, not for indexing values.
   virtual bool ApplyBatch(const PointSet &queries, const Array<int> &indices,
                           FieldView field, int first_slot, std::ostream &errors) const;
};

/** Meshfree analogue of the approximation family supplied to an MFEM space.
    Keep the family's definition fixed while a space uses it.
    The current interface describes one scalar basis coefficient per source
    point, independently replicated for each field component by PointSpace. */
class PointApproximation
{
public:
   virtual ~PointApproximation() = default;
   /// True if value weights at admissible source nodes have the Kronecker property.
   virtual bool IsInterpolatory() const = 0;

private:
   friend class PointSpace;
   /// PointSpace supplies a nonnull source set and a validated functional batch.
   virtual std::unique_ptr<PointBasisEvaluator> CreateEvaluator(
      std::shared_ptr<const PointSet> sources,
      const std::vector<StencilFunctional> &functionals) const = 0;
};

/** Scalar basis tables B_q and the source-point supports for their gathers E_q.
    Built by PointSpace::Tabulate. No coefficient indices, quadrature weights,
    PDE coefficients or boundary conditions are baked into the tables. */
class PointBasis
{
public:
   PointBasis(const PointBasis &) = default;
   PointBasis &operator=(const PointBasis &) = delete;

   /** Borrowed ragged table for one functional. Entries for query q are in
       [offsets[q], offsets[q+1]); weights and source indices are paired. */
   struct View
   {
      const int *offsets, *source_indices;
      const real_t *weights;
   };
   View Read(int functional_index, bool on_device = true) const;
   int NumQueries() const { return offsets.Size()-1; }
   int NumFunctionals() const { return static_cast<int>(weights.size()); }
   PointKey QueryKey(int slot) const
   {
      MFEM_VERIFY(slot >= 0 && slot < NumQueries(), "Invalid basis query slot.");
      return query_keys[slot];
   }
   const StencilFunctional &Functional(int functional_index) const
   {
      MFEM_VERIFY(functional_index >= 0 && functional_index < NumFunctionals(),
                  "Invalid basis functional.");
      return functionals[functional_index];
   }

private:
   friend class PointSpace;
   friend class PointBasisOperator;
   PointBasis() = default;
   std::shared_ptr<const PointSet> sources;
   std::shared_ptr<const PointApproximation> family;
   Array<PointKey> query_keys;
   std::vector<StencilFunctional> functionals;
   Array<int> offsets, indices;
   std::vector<Array<real_t>> weights;
};

/** Bind a scalar approximation family to points and a DOF map, as in MFEM's
    FiniteElementSpace(mesh, fec, vdim) with a scalar finite element. Each
    basis function is replicated independently for each of vdim components;
    vdim need not equal the spatial dimension. These are not intrinsic vector
    bases such as ND or RT. Field coefficients are stored outside the space. */
class PointSpace
{
public:
   /** Share the geometry and family; copy any supplied coefficient permutation.
       Use distinct space IDs when otherwise identical DOFs must have distinct
       persistent identities. Neither the points nor the family may be null. */
   PointSpace(std::shared_ptr<const PointSet> points,
              std::shared_ptr<const PointApproximation> approximation,
              int vdim = 1, std::uint64_t space_id = 0,
              const Array<int> *coefficient_permutation = nullptr);
   PointSpace(const PointSpace &) = default;
   PointSpace &operator=(const PointSpace &) = delete;

   /// Source layout used by every evaluator from this space.
   const std::shared_ptr<const PointSet> &Points() const { return layout.Points(); }
   /// Approximation family, analogous to FiniteElementSpace::FEColl().
   const PointApproximation &GetApproximation() const { return *approximation; }
   /// Numbering and persistent identities, independent of basis evaluation.
   const PointDofLayout &GetDofLayout() const { return layout; }
   /// Number of components using the same scalar basis.
   int GetVDim() const { return vdim; }
   /// Total number of coefficients across all field components.
   int NumDofs() const { return layout.NumDofs(); }
   /// Index in the coefficient vector for this source point and field component.
   int GetCoefficientIndex(int point, int component = 0) const;

   /** Bind the family's local scalar basis to this space's source layout.
       Reuse the evaluator at multiple queries. Column f of each accepted
       result contains the physical basis weights for functionals[f]; use
       GetCoefficientIndex to gather the coefficients of a field component. */
   std::unique_ptr<PointBasisEvaluator> CreateEvaluator(
      const std::vector<StencilFunctional> &functionals) const;

   /** Evaluate the field and/or physical derivatives at every query point, in
       point-set order. No support graph or stencil weights are constructed.
       Size values to (queries.Size(), functionals.size(), vdim), with component
       varying fastest. Functionals may repeat. Input and output storage must
       not overlap. On numerical failure or unsupported direct evaluation,
       clear values, write a diagnostic and return false. */
   bool Evaluate(const PointSet &queries,
                 const std::vector<StencilFunctional> &functionals,
                 const Vector &coefficients, Vector &values, std::ostream &errors = mfem::err,
                 int batch_size = 32) const;

   /** Evaluate only the listed query points, in the supplied order. Indices may
       repeat; an empty list requests no points. The output has indices.Size()
       query entries; layout and failure handling match the all-points overload. */
   bool Evaluate(const PointSet &queries, const Array<int> &indices,
                 const std::vector<StencilFunctional> &functionals,
                 const Vector &coefficients, Vector &values, std::ostream &errors = mfem::err,
                 int batch_size = 32) const;

   /** Tabulate reusable physical basis weights, without assembling a form.
       Batch size bounds setup workspace, not the support or query order.
       On numerical rejection, report the query to errors and return null. */
   std::shared_ptr<const PointBasis> Tabulate(
      const PointSet &queries, const Array<int> &indices,
      const std::vector<StencilFunctional> &functionals,
      std::ostream &errors, int batch_size = 32) const;

private:
   bool EvaluateQueries(const PointSet &queries, const Array<int> *indices,
                        const std::vector<StencilFunctional> &functionals,
                        const Vector &coefficients, Vector &values,
                        std::ostream &errors, int batch_size) const;
   PointDofLayout layout;
   std::shared_ptr<const PointApproximation> approximation;
   int vdim;
};

/** Apply one functional (B E) or scatter its transpose (E^T B^T).
    Output index = query slot * vdim + component. Input uses trial coefficient
    order. Inputs and outputs must be pre-sized and nonoverlapping. The space
    must outlive the operator; the basis is shared across operators. */
class PointBasisOperator final : public Operator
{
public:
   PointBasisOperator(const PointSpace &space,
                      std::shared_ptr<const PointBasis> basis, int functional_index);
   MemoryClass GetMemoryClass() const override { return Device::GetMemoryClass(); }
   void Mult(const Vector &input, Vector &output) const override;
   void MultTranspose(const Vector &input, Vector &output) const override;
   std::unique_ptr<SparseMatrix> Assemble() const;

private:
   const PointSpace &space;
   std::shared_ptr<const PointBasis> basis;
   int functional_index;
};

}
}
#endif
