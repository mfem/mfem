#ifndef BILINEARINTEGS_DECL_HPP
#define BILINEARINTEGS_DECL_HPP

#include "bilinearintegs_pa.hpp"

namespace mfem {

/// Element- and partial-assembly integrator for a compile-time bilinear-form
/// descriptor, implementing MFEM's BilinearFormIntegrator API. T must implement
///
///   PreparedQData PrepareQData(const FiniteElementSpace &trial_space,
///                              const FiniteElementSpace &test_space,
///                              const IntegrationRule &, bool use_device);
///
/// PreparedQData must be trivially copyable and provide
///
///   MFEM_HOST_DEVICE void AssembleQData(int element, int quadrature_point,
///                                       BlfQDataMatrix<...> qdata) const;
///
/// PrepareQData is the host-side setup stage for coefficient projection and
/// requested GeometricFactors.  AssembleQData completely fills the
/// TestComponents by TrialComponents view with the coefficient and geometry
/// pullback, but not IntegrationPoint::weight.  It is invoked inside the EA
/// CPU/GPU kernel.  Integrators should request only the geometric factors they
/// use, and should use CoefficientVector with COMPRESSED storage when possible.
/// @tparam T Operation supplying BlfIntegratorTraits metadata and the device
/// quadrature setup contract above. Single-element host methods additionally
/// require AssembleQDataHost(); no ownership of T is transferred.
/// All basis operators are evaluated in reference space, including for
/// embedded elements with rectangular Jacobians.
///
/// Tensor-product scalar value/gradient (including Cartesian component fields)
/// and vector H(curl)/H(div) value/differential elements are detected
/// automatically for batched EA/PA and assembled with
/// dimension-by-dimension sum factorization when their 1D sizes do not exceed
/// the optional runtime BlfTensorProductLimits. A zero maximum is unbounded and
/// therefore still selects sum factorization. The runtime workspace size
/// determines whether that kernel uses shared or global device memory.
/// BlfTensorProductMode::Force selects tensor kernels even above explicit maxima;
/// PA uses registered fixed-size kernels when available and runtime sizes
/// otherwise. Non-tensor and over-limit Auto cases use the generic full-basis
/// path. Single-element host assembly uses full reference shapes regardless of
/// the tensor selection mode.
///
/// The optional legacy single-element entry points additionally require
/// AssembleQDataHost(ElementTransformation &, const IntegrationPoint &,
/// DenseMatrix &).
/// Partial assembly for bilinear forms described by
/// BlfIntegratorTraits. Scalar value/gradient and H(curl)/H(div) value or
/// differential operators, including mixed scalar/vector forms, use sum
/// factorization on complete tensor-product spaces; all other forms use full
/// multidimensional reference-basis tables. On GPU tensor-product spaces, the
/// order-one H(curl) curl-curl and H(div) div-div self forms use a cached full
/// basis when it fits the small-basis limit, since this avoids synchronization
/// between their separable derivative terms. Both paths store only quadrature
/// data.
/// Component H1/L2 vector fields also use sum factorization on compatible tensor
/// spaces. Component curl/divergence use reference-gradient channels combined
/// through quadrature data. L2 differential operations are broken elementwise
/// operations, without face contributions.
/// Mixed operations always stage separate trial/test basis tables, including
/// when given the same space. Non-mixed operations require the same space and
/// share tensor maps; evaluated full bases also need matching field operations.
/// Registered kernels derive workspace and batching extents at compile time;
/// runtime-sized kernels use the same constexpr extent helpers.
/// PA always selects the smaller preferred representation at compile time for
/// each Cartesian space dimension; no runtime representation policy exists.
/// T and the rule must outlive this integrator; reassemble PA after geometry
/// or coefficient changes. EA calls and integration-rule changes do not
/// invalidate the assembled PA cache. SetIntRule selects the rule for the
/// next element, EA, or PA assembly. Assembly requires an explicit rule;
/// clearing the rule does not prevent application of previously assembled PA.
template <class T>
class DomainBilinearFormIntegrator : public internal::BilinearFormPAIntegrator<
    internal::CanonicalBlfTraits<internal::BlfIntegratorTraits<T>>,
    internal::PreferredPAStorage<T>>
#if ENABLE_DOMAIN_LOR
                                  , public mfem::BatchedLORIntegrator
#endif
{
public:
  using blf_traits = internal::BlfIntegratorTraits<T>;
  using kernel_traits = internal::CanonicalBlfTraits<blf_traits>;
  using PACore = internal::BilinearFormPAIntegrator<kernel_traits, internal::PreferredPAStorage<T>>;
  using PACore::multiplier;
  using PACore::qdata_;

  static_assert(internal::BlfQDataAssembler<T>,
                "T must provide PrepareQData(...) returning a trivially "
                "copyable object with MFEM_HOST_DEVICE AssembleQData(...)");

#if ENABLE_DOMAIN_LOR
  BatchedLORIntegratorInfo GetBatchedLORIntegratorInfo() const override {
    if constexpr (requires { integrator_.GetBatchedLORIntegratorInfo(); }) {
      auto info = integrator_.GetBatchedLORIntegratorInfo();
      info.scale *= multiplier;
      return info;
    } else {
      return {};
    }
  }
#endif

private:
  using PACore::IntRule;
  using PACore::pa_mt;
  using Kernel = typename PACore::Kernel;
  using PACore::elements_;
  using PACore::trial_dofs_;
  using PACore::test_dofs_;
  using PACore::quadrature_points_;
  using PACore::same_space_;
  using PACore::tensor_uses_full_basis_;
  using PACore::kernel_;
  using PACore::space_dimensions_;
  using PACore::trial_maps_;
  using PACore::test_maps_;
  using PACore::trial_open_maps_;
  using PACore::test_open_maps_;
  using PACore::trial_basis_;
  using PACore::test_basis_;
  using PACore::workspace_;
  using PACore::WithPALayout;
  using PACore::UsesComponentMajorQData;
  using PACore::is_hcurl_curl_curl;
  using PACore::is_hdiv_div_div;

  using TrialBasis =
      internal::BlfReferenceBasis<blf_traits::TrialBasisOperator, blf_traits::trial_type,
                        blf_traits::TrialComponents, blf_traits::TrialVDim>;
  using TestBasis =
      internal::BlfReferenceBasis<blf_traits::TestBasisOperator, blf_traits::test_type,
                        blf_traits::TestComponents, blf_traits::TestVDim>;

  T &integrator_;
  BlfTensorProductMode tensor_product_mode_;
  BlfTensorProductLimits tensor_product_limits_;

  const mfem::IntegrationRule &AssemblyRule() const {
    MFEM_VERIFY(IntRule, "domain assembly requires an integration rule");
    return *IntRule;
  }

  /// @param fe Finite element whose reference dimension and map are checked.
  /// @param expected_map Required MFEM map on this side of the form.
  /// @param which Trial/test label included in MFEM_VERIFY diagnostics.
  static void VerifyElement(const mfem::FiniteElement &fe,
                            mfem::FiniteElement::MapType expected_map,
                            const char *which) {
    MFEM_VERIFY(fe.GetDim() == blf_traits::Dims,
                which << " finite element has the wrong reference dimension");
    MFEM_VERIFY(fe.GetMapType() == expected_map,
                which << " finite element has the wrong MapType");
  }

  /// @param trial_fe Trial finite element.
  /// @param test_fe Test finite element.
  /// @param rule Common quadrature rule.
  /// @return Tensor compatibility for both reference field layouts.
  static bool SupportsTensorProduct(const mfem::FiniteElement &trial_fe,
                                    const mfem::FiniteElement &test_fe,
                                    const mfem::IntegrationRule &rule) {
    return internal::SupportsTensorProduct<
        blf_traits::Dims,
        internal::ReferenceFieldOperator(blf_traits::trial_operator,
            blf_traits::trial_type, blf_traits::TrialVDim,
            blf_traits::TrialOutOfPlane), blf_traits::trial_type,
        internal::ReferenceFieldOperator(blf_traits::test_operator,
            blf_traits::test_type, blf_traits::TestVDim,
            blf_traits::TestOutOfPlane), blf_traits::test_type>(trial_fe, test_fe,
                                                          rule);
  }

  /// @param trial_fe Trial tensor finite element.
  /// @param test_fe Test tensor finite element.
  /// @param integration_rule Compatible tensor quadrature rule.
  /// @param limits Auto-mode bounds to check against closed-basis sizes.
  static bool
  WithinTensorOptimizationLimits(const mfem::FiniteElement &trial_fe,
                                 const mfem::FiniteElement &test_fe,
                                 const mfem::IntegrationRule &integration_rule,
                                 const BlfTensorProductLimits &limits) {
    const auto &trial_map =
        trial_fe.GetDofToQuad(integration_rule, mfem::DofToQuad::TENSOR);
    const auto &test_map =
        test_fe.GetDofToQuad(integration_rule, mfem::DofToQuad::TENSOR);
    return limits.Contains(trial_map.ndof, test_map.ndof, trial_map.nqpt);
  }

  /// @param trial_map Trial closed-basis tensor map.
  /// @param test_map Test closed-basis tensor map.
  /// @return Whether the configured Auto-mode limits admit these sizes.
  bool WithinTensorOptimizationLimits(const mfem::DofToQuad &trial_map,
                                      const mfem::DofToQuad &test_map) const {
    return tensor_product_limits_.Contains(trial_map.ndof, test_map.ndof,
                                           trial_map.nqpt);
  }

  static constexpr bool UsesOperatorTensorEA = blf_traits::HasComponentFields ||
      internal::IsVectorTensorMap(blf_traits::trial_type) ||
      internal::IsVectorTensorMap(blf_traits::test_type);
  static constexpr bool UsesScalarMassTensorEA = !UsesOperatorTensorEA &&
      blf_traits::TrialComponents == 1 && blf_traits::TestComponents == 1 &&
      blf_traits::trial_operator == BlfFieldOperator::Value &&
      blf_traits::test_operator == BlfFieldOperator::Value;

  using TensorEASizes = internal::TensorEASizes<blf_traits>;

  /// Launch scalar tensor contractions using the caller's output entry policy.
  template <class Entry>
  static void LaunchScalarTensorEA(T &integrator,
      const mfem::FiniteElementSpace &trial_space,
      const mfem::FiniteElementSpace &test_space,
      const mfem::IntegrationRule &integration_rule, Entry add_entry);

  using OperatorTensorEASizes = internal::OperatorTensorEASizes<blf_traits>;

  template <class Prepared, class Entry>
  using OperatorTensorEAWorkFunctor =
      internal::OperatorTensorEAWorkFunctor<blf_traits, Prepared, Entry>;

  /// Launch vector/component tensor contractions with the same output policies.
  template <class Entry>
  static void LaunchOperatorTensorEA(T &integrator,
      const mfem::FiniteElementSpace &trial_space,
      const mfem::FiniteElementSpace &test_space,
      const mfem::IntegrationRule &integration_rule, Entry add_entry);

  template <class Entry>
  static void LaunchTensorEA(T &integrator,
      const mfem::FiniteElementSpace &trial_space,
      const mfem::FiniteElementSpace &test_space,
      const mfem::IntegrationRule &rule, Entry entry) {
    if constexpr (UsesOperatorTensorEA) {
      LaunchOperatorTensorEA(integrator, trial_space, test_space, rule, entry);
    } else {
      LaunchScalarTensorEA(integrator, trial_space, test_space, rule, entry);
    }
  }

public:
  /// Construct an element/partial-assembly integrator. The operation object and
  /// integration rule must outlive this object.
  /// @param integrator Borrowed operation supplying coefficient/geometry data.
  /// @param integration_rule Borrowed common element quadrature rule.
  /// @param tensor_product_mode Tensor selection policy; Force rejects
  /// unsupported inputs.
  /// @param tensor_product_limits Auto-mode bounds; ignored by Force/Disable.
  /// @param multiplier Uniform scale for PA actions; absolute actions use its
  /// absolute value.
  DomainBilinearFormIntegrator(
      T &integrator, const mfem::IntegrationRule &integration_rule,
      BlfTensorProductMode tensor_product_mode = BlfTensorProductMode::Auto,
      BlfTensorProductLimits tensor_product_limits = {},
      mfem::real_t multiplier = 1.0)
      : PACore(integration_rule, multiplier), integrator_(integrator),
        tensor_product_mode_(tensor_product_mode),
        tensor_product_limits_(tensor_product_limits) {
    tensor_product_limits_.Verify();
  }

  /// Assemble a self-space matrix; requires T::Mixed == false and host qdata.
  /// @param fe Finite element used on both sides.
  /// @param transformation Geometry of the element being integrated.
  /// @param[out] element_matrix Resized/overwritten local matrix in native,
  /// component-major DOF order (test rows, trial columns).
  void AssembleElementMatrix(const mfem::FiniteElement &fe,
                             mfem::ElementTransformation &transformation,
                             mfem::DenseMatrix &element_matrix) override {
    MFEM_VERIFY(!blf_traits::Mixed,
                "the single-space overload cannot assemble a mixed form");
    AssembleElementMatrix2(fe, fe, transformation, element_matrix);
  }

  /// Assemble a rectangular local matrix using T's host qdata interface.
  /// @param trial_fe Trial finite element.
  /// @param test_fe Test finite element on the same element geometry.
  /// @param transformation Geometry of the element being integrated.
  /// @param[out] element_matrix Resized/overwritten matrix in native,
  /// component-major DOF order (test rows, trial columns).
  void AssembleElementMatrix2(const mfem::FiniteElement &trial_fe,
                              const mfem::FiniteElement &test_fe,
                              mfem::ElementTransformation &transformation,
                              mfem::DenseMatrix &element_matrix) override {
    if constexpr (requires {
                    integrator_.AssembleQDataHost(
                        transformation, AssemblyRule().IntPoint(0),
                        element_matrix);
                  }) {
      AssembleElementMatrix2Impl(trial_fe, test_fe, transformation, element_matrix);
    } else {
      MFEM_ABORT("single-element assembly requires AssembleQDataHost; "
                 "use AssembleEA or AssemblePA for device-only operations");
    }
  }

  /// Assemble all element matrices in MFEM's element-assembly layout.  MFEM
  /// stores these matrices transposed (trial dof, test dof, element) so that
  /// its action kernels read contiguous trial entries for each test dof.
  /// Elements must have uniform polynomial order and geometry; this batch API
  /// assumes homogeneity and does not validate individual element layouts.
  /// @param space Trial and test space; its vdim must match both traits.
  /// @param[in,out] emat Flattened MFEM EA matrices, including vdim copies.
  /// @param add Accumulate into correctly sized emat when true; otherwise resize
  /// and overwrite.
  void AssembleEA(const mfem::FiniteElementSpace &space, mfem::Vector &emat,
                  const bool add = true) override {
    AssembleEAImpl(space, space, emat, add, true);
  }

  /// Rectangular element assembly used by MixedBilinearForm.
  /// Each space must have uniform element order/geometry; no per-element
  /// homogeneity checks are performed.
  /// @param trial_space Trial space on the common homogeneous mesh.
  /// @param test_space Test space on the same mesh with matching element count.
  /// @param[in,out] emat Flattened (trial DOF, test DOF, element) EA matrices.
  /// @param add Accumulate into correctly sized emat, or resize/overwrite when
  /// false. Accumulation requires an already correctly sized output.
  void AssembleEA(const mfem::FiniteElementSpace &trial_space,
                  const mfem::FiniteElementSpace &test_space,
                  mfem::Vector &emat, const bool add = true) override {
    AssembleEAImpl(trial_space, test_space, emat, add, false);
  }

private:
  void AssembleElementMatrix2Impl(const mfem::FiniteElement &trial_fe,
      const mfem::FiniteElement &test_fe,
      mfem::ElementTransformation &transformation, mfem::DenseMatrix &element_matrix);

  template <int TrialD1D, int TestD1D, int Q1D>
  static void AssembleFusedTensorEA(
      T &integrator, const mfem::FiniteElementSpace &trial_space,
      const mfem::FiniteElementSpace &test_space,
      const mfem::IntegrationRule &rule, mfem::Vector &emat,
      bool add, bool same_space_interface);

  template <int TrialDofs, int TestDofs, int NQ>
  static void AssembleFusedFullEA(
      T &integrator, const mfem::FiniteElementSpace &trial_space,
      const mfem::FiniteElementSpace &test_space,
      const mfem::IntegrationRule &rule, mfem::Vector &emat,
      bool add, bool same_space_interface);

  void AssembleEAImpl(const mfem::FiniteElementSpace &trial_space,
                      const mfem::FiniteElementSpace &test_space,
                      mfem::Vector &emat, bool add, bool same_space_interface);

public:
  /// Scalar value/value tensor EA: weighted qdata and matrix contraction in
  /// one kernel writing directly to the MFEM EA vector. Keys are trial/test
  /// DOFs per axis and quadrature points per axis. Unregistered sizes use the
  /// runtime kernel; e.g. AssembleEATensorKernels::Specialization<3,3,4>::Add().
  using AssembleEATensorKernelType = void (*)(
      T &, const mfem::FiniteElementSpace &, const mfem::FiniteElementSpace &,
      const mfem::IntegrationRule &, mfem::Vector &, bool, bool);
  MFEM_REGISTER_KERNELS(AssembleEATensorKernels, AssembleEATensorKernelType,
                        (int, int, int));

  /// Full-basis EA keyed by total trial/test DOFs (including vdim) and total
  /// quadrature points per element. Unregistered sizes use the fused runtime
  /// kernel; e.g. AssembleEAFullKernels::Specialization<10,10,14>::Add().
  using AssembleEAFullKernelType = AssembleEATensorKernelType;
  MFEM_REGISTER_KERNELS(AssembleEAFullKernels, AssembleEAFullKernelType,
                        (int, int, int));


private:
  /// Assemble the preferred packed/factored payload using a single layout-
  /// independent write loop. Quadrature weights are included exactly once.
  /// @tparam Storage Selected non-dense representation.
  /// @tparam SpaceDimensions Cartesian space dimension determining payload
  /// size.
  /// @param trial_space Trial space.
  /// @param test_space Test space on the same mesh.
  /// @param use_device Project and assemble on the configured device.
  template <BlfPAStorage Storage, int SpaceDimensions>
  void AssembleCompactPA(const mfem::FiniteElementSpace &trial_space,
                          const mfem::FiniteElementSpace &test_space,
                          bool use_device);

  /// Rebuild the weighted quadrature cache assuming homogeneous element
  /// layouts. Empty local spaces retain typical-FE metadata and clear all
  /// cached data; applying their assembled operator to empty E-vectors is a
  /// no-op.
  /// @param trial_space Trial space on the common mesh.
  /// @param test_space Test space on the common mesh.
  /// @param same_space_interface Whether invoked through MFEM's single-space
  /// overload; selects the corresponding element-restriction ordering.
  void Assemble(const mfem::FiniteElementSpace &trial_space,
                const mfem::FiniteElementSpace &test_space,
                bool same_space_interface);

public:
  /// Prepare cached weighted quadrature data for a self-space operator.
  /// @param space Trial/test space; requires T::Mixed == false and matching vdim.
  /// Elements must share one FE layout and quadrature rule; homogeneity is
  /// assumed, with no per-element layout checks.
  void AssemblePA(const mfem::FiniteElementSpace &space) override {
    MFEM_VERIFY(!blf_traits::Mixed,
                "the single-space partial-assembly overload cannot assemble "
                "an operation declared Mixed");
    Assemble(space, space, true);
  }

  /// Prepare cached weighted quadrature data for a rectangular operator.
  /// @param trial_space Homogeneous trial space with matching trial vdim.
  /// @param test_space Homogeneous test space with matching test vdim, on the
  /// same mesh and with the same element count as trial_space. Non-mixed
  /// operations require this to be the same space object as trial_space.
  /// Uniform element order/geometry is assumed in each space, without a scan.
  void AssemblePA(const mfem::FiniteElementSpace &trial_space,
                  const mfem::FiniteElementSpace &test_space) override {
    if constexpr (!blf_traits::Mixed) {
      MFEM_VERIFY(&trial_space == &test_space,
                  "non-mixed partial assembly requires the same trial/test "
                  "space; declare Mixed=true to use separate spaces");
    }
    Assemble(trial_space, test_space, false);
  }

};
} // namespace mfem

#endif
