#ifndef BILINEARINTEGS_PA_HPP
#define BILINEARINTEGS_PA_HPP

#include "bilinearintegs_base.hpp"

namespace mfem {
namespace internal {

/// Shared MFEM PA interface, independent of the coefficient/q-function type.
/// A domain adapter prepares the state; registrations belong to this field and
/// storage layout, so compatible operations reuse the same generated kernels.
template <class Traits, BlfPAStorage PreferredStorage>
class BilinearFormPAIntegrator : public mfem::BilinearFormIntegrator {
public:
  using blf_traits = Traits;
  mfem::real_t multiplier = 1.0;

protected:
  using TrialBasis = BlfReferenceBasis<Traits::TrialBasisOperator,
      Traits::trial_type, Traits::TrialComponents, Traits::TrialVDim>;
  using TestBasis = BlfReferenceBasis<Traits::TestBasisOperator,
      Traits::test_type, Traits::TestComponents, Traits::TestVDim>;

  BilinearFormPAIntegrator(const mfem::IntegrationRule &rule, mfem::real_t scale)
      : mfem::BilinearFormIntegrator(&rule), multiplier(scale) {}

  static constexpr bool SymmetricAction = !Traits::Mixed &&
      Traits::trial_operator == Traits::test_operator &&
      Traits::trial_type == Traits::test_type &&
      Traits::TrialVDim == Traits::TestVDim &&
      Traits::TrialOutOfPlane == Traits::TestOutOfPlane &&
      (PreferredStorage == BlfPAStorage::Symmetric ||
       PreferredStorage == BlfPAStorage::Diagonal ||
       PreferredStorage == BlfPAStorage::UniformDiagonal ||
       PreferredStorage == BlfPAStorage::SymmetricKelvin ||
       PreferredStorage == BlfPAStorage::IsotropicSymmetric);

public:
  /// Registering a specialization instantiates a tensor kernel with fixed
  /// one-dimensional sizes and adds it to the dispatch table for this canonical
  /// field/storage layout. Compatible q-functions share registrations. Registration must happen before AssemblePA/AddMultPA.
  /// Unregistered layouts continue to use the runtime-sized fallback.
  ///
  /// Forward tensor kernels use
  ///
  ///   ApplyTensorKernels::Specialization<D1DIn,D1DOut,Q1D>::Add();
  ///
  /// and transpose kernels swap the input/output sizes:
  ///
  ///   ApplyTensorTransposeKernels::Specialization<D1DOut,D1DIn,Q1D>::Add();
  ///
  /// The arguments are:
  ///
  /// - D1DIn: input basis degrees of freedom in one dimension. The input is
  ///   the trial space for ApplyTensorKernels and the test space for the
  ///   transpose registry.
  /// - D1DOut: output basis degrees of freedom in one dimension. The output is
  ///   the test space for ApplyTensorKernels and the trial space for the
  ///   transpose registry.
  /// - Q1D: quadrature points in one dimension.
  ///
  /// The same registries and arguments cover scalar and vector tensor maps.
  /// For vector maps, D1DIn and D1DOut are the closed-basis sizes. Their
  /// open-basis sizes are inferred from the input and output map types in the
  /// operator traits: H(curl) and H(div) use one fewer open dof, while a scalar
  /// side uses the same size. The reference dimension and the choice between the
  /// scalar and vector implementations are also obtained from the traits. For
  /// example, a non-mixed vector form with six closed dofs and seven
  /// quadrature points registers as
  ///
  ///   ApplyTensorKernels::Specialization<6,6,7>::Add();
  ///
  /// Kernel() is defined out of line so an application may explicitly
  /// specialize it and return a different member-function kernel.
  using ApplyTensorKernelType =
      void (BilinearFormPAIntegrator::*)(const mfem::Vector &,
                                            mfem::Vector &, mfem::real_t) const;
  /// Forward tensor registry keyed by input/output closed-basis DOFs per axis
  /// and quadrature points per axis; see ApplyTensorKernelType for registration.
  MFEM_REGISTER_KERNELS(ApplyTensorKernels, ApplyTensorKernelType,
                        (int, int, int));
  /// Transpose tensor registry with the same keys and trial/test roles swapped.
  MFEM_REGISTER_KERNELS(ApplyTensorTransposeKernels, ApplyTensorKernelType,
                        (int, int, int));

  /// Full-basis kernels may be specialized by their element input and output
  /// dof counts and quadrature-point count. Unregistered layouts use the
  /// runtime-sized full-basis implementation.
  ///
  ///   ApplyFullKernels::Specialization<InputDofs,OutputDofs,NQ>::Add();
  ///
  /// The transpose registry swaps InputDofs and OutputDofs.
  /// InputDofs and OutputDofs include scalar-space vdim copies; NQ is the total
  /// number of element quadrature points, not the number per axis.
  using ApplyFullKernelType = ApplyTensorKernelType;
  /// Forward full-basis registry keyed by input DOFs, output DOFs and total
  /// quadrature count per element; see ApplyFullKernelType for registration.
  MFEM_REGISTER_KERNELS(ApplyFullKernels, ApplyFullKernelType, (int, int, int));
  /// Transpose full-basis registry with the same keys and swapped spaces.
  MFEM_REGISTER_KERNELS(ApplyFullTransposeKernels, ApplyFullKernelType,
                        (int, int, int));

  /// Absolute PA registries use the same size keys as ordinary PA registries.
  /// Register absolute specializations separately; signed custom kernels are
  /// never used for absolute application.
  MFEM_REGISTER_KERNELS(ApplyAbsTensorKernels, ApplyTensorKernelType,
                        (int, int, int));
  MFEM_REGISTER_KERNELS(ApplyAbsTensorTransposeKernels, ApplyTensorKernelType,
                        (int, int, int));
  MFEM_REGISTER_KERNELS(ApplyAbsFullKernels, ApplyFullKernelType,
                        (int, int, int));
  MFEM_REGISTER_KERNELS(ApplyAbsFullTransposeKernels, ApplyFullKernelType,
                        (int, int, int));

  using DiagonalKernelType =
      void (BilinearFormPAIntegrator::*)(
      const mfem::Vector &,
                                            mfem::Vector &) const;
  /// Tensor diagonal registries use closed trial/test axis sizes and Q1D.
  /// ADAt contracts complete columns inside a block before weighted squaring.
  MFEM_REGISTER_KERNELS(DiagonalTensorKernels, DiagonalKernelType,
                        (int, int, int));
  MFEM_REGISTER_KERNELS(DiagonalADAtTensorKernels, DiagonalKernelType,
                        (int, int, int));
  MFEM_REGISTER_KERNELS(DiagonalFullKernels, DiagonalKernelType,
                        (int, int, int));
  MFEM_REGISTER_KERNELS(DiagonalADAtFullKernels, DiagonalKernelType,
                        (int, int, int));

protected:

  enum class Kernel { Unassembled, Tensor, Full };

  template <bool ADAt, int FixedTrialDofs, int FixedTestDofs,
            int FixedNQ>
  void DiagonalFull(const mfem::Vector &diagonal_weights,
                    mfem::Vector &diag) const;

  template <bool ADAt, int FixedD1D = 0, int FixedTestD1D = 0, int FixedQ1D = 0>
  void DiagonalTensor(const mfem::Vector &diagonal_weights, mfem::Vector &diag) const;

  template <bool ADAt, class TrialBasisType, class TestBasisType, class Projection>
  void DiagonalContract(const mfem::Vector &diagonal_weights, mfem::Vector &diag,
                        TrialBasisType trial, TestBasisType test, Projection projection) const;

  constexpr static bool is_hcurl_curl_curl =
      blf_traits::Dims >= 2 &&
      blf_traits::trial_type == mfem::FiniteElement::H_CURL &&
      blf_traits::test_type == mfem::FiniteElement::H_CURL &&
      blf_traits::trial_operator == BlfFieldOperator::Curl &&
      blf_traits::test_operator == BlfFieldOperator::Curl;

  constexpr static bool is_hdiv_div_div =
      blf_traits::Dims >= 2 &&
      blf_traits::trial_type == mfem::FiniteElement::H_DIV &&
      blf_traits::test_type == mfem::FiniteElement::H_DIV &&
      blf_traits::trial_operator == BlfFieldOperator::Divergence &&
      blf_traits::test_operator == BlfFieldOperator::Divergence;

  int space_dimensions_ = blf_traits::Dims;
  Kernel kernel_ = Kernel::Unassembled;
  const mfem::DofToQuad *trial_maps_ = nullptr;
  const mfem::DofToQuad *test_maps_ = nullptr;
  const mfem::DofToQuad *trial_open_maps_ = nullptr;
  const mfem::DofToQuad *test_open_maps_ = nullptr;
  std::unique_ptr<TrialBasis> trial_basis_;
  std::unique_ptr<TestBasis> test_basis_;
public:
  /// Weighted partial-assembly data. Scalar mass and uniformly weighted
  /// Cartesian mass use q + nq * element, matching MassIntegrator::pa_data.
  /// Other forms use the representation reported by PAStorage() and
  /// PAStoredComponents(); their buffers are not scalar mass weights.
  mfem::Vector qdata_;

protected:
  mutable mfem::Vector workspace_;
  int elements_ = 0;
  int trial_dofs_ = 0;
  int test_dofs_ = 0;
  int quadrature_points_ = 0;
  bool same_space_ = false;
  bool tensor_uses_full_basis_ = false;

  /// Smaller preferred payload, or dense when compression does not save space.
  /// @tparam SpaceDimensions Cartesian space dimension.
  template <int SpaceDimensions> static constexpr BlfPAStorage SelectedPAStorage = [] {
    constexpr auto preferred = PreferredStorage;
    constexpr int components =
        internal::BlfPADataLayout<preferred, blf_traits>::Components(SpaceDimensions);
    return components < blf_traits::MaxQDataComponents ? preferred
                                                       : BlfPAStorage::Dense;
  }();

  /// Dispatch only the space dimension when the payload depends on it.
  /// @tparam F Callable templated on selected storage and space dimension.
  /// @param action Host assembly/apply/query action; all dimension branches
  /// must return the same type. No runtime PA policy or layout is stored.
  template <class F> decltype(auto) WithPALayout(F &&action) const;

  /// Non-mixed tensor kernels share interpolation and derivative tables.
  static constexpr bool ShareTensorBasis =
      internal::BlfShareTensorBasis<blf_traits>;

  template <bool Transpose, bool Scalar, int FixedNQ>
  using FullApplySizes =
      internal::FullApplySizes<blf_traits, Transpose, Scalar, FixedNQ>;

  template <bool Transpose>
  using TensorOperatorSizes =
      internal::TensorOperatorSizes<blf_traits, Transpose>;

  using TensorApplySizes = internal::TensorApplySizes<blf_traits>;
  /// @return Whether cached qdata uses quadrature-fastest, component-major
  /// storage. Non-dense payloads always do; dense payloads do only for tensor
  /// selection without component fields, including the small-basis GPU path.
  /// Dense component-field and other full-basis payloads are point-major.
  bool UsesComponentMajorQData() const {
    if constexpr (blf_traits::HasComponentFields) {
      return PAStorage() != BlfPAStorage::Dense;
    }
    return kernel_ == Kernel::Tensor || PAStorage() != BlfPAStorage::Dense;
  }

  /// Launch a PA block kernel with shared or global per-block scratch storage.
  /// @tparam F Device callable with (begin, end, workspace) signature.
  /// @param kernel Kernel holding non-owning input/output views.
  /// @param threads Requested threads per block.
  /// @param workspace_bytes Scratch byte count per block.
  /// @param block_limit Maximum concurrently assigned element blocks.
  template <class F>
  void Launch(F &kernel, int threads, std::size_t workspace_bytes,
              int block_limit, int elements = 0) const;

  template <bool Absolute>
  using FullApplySingleFunctor = internal::FullApplySingleFunctor<Absolute>;

  template <bool Transpose, int FixedInputDofs = 0,
            int FixedOutputDofs = 0, int FixedNQ = 0, bool Absolute = false>
  using FullScalarApplyFunctor =
      internal::FullScalarApplyFunctor<blf_traits, Transpose, FixedInputDofs, FixedOutputDofs, FixedNQ, Absolute>;

  template <bool Transpose, BlfPAStorage Storage = BlfPAStorage::Dense,
            int SpaceDimensions = blf_traits::Dims, int FixedInputDofs = 0,
            int FixedOutputDofs = 0, int FixedNQ = 0, bool Absolute = false>
  using FullApplyFunctor =
      internal::FullApplyFunctor<blf_traits, Transpose, Storage, SpaceDimensions, FixedInputDofs,
      FixedOutputDofs, FixedNQ, Absolute>;

  /// Dispatch full-basis PA application, adding to an element output vector.
  /// @tparam Transpose Swap trial/test and transpose the quadrature action.
  /// @tparam FixedInputDofs Input element DOFs, or zero for runtime sizing.
  /// @tparam FixedOutputDofs Output element DOFs, or zero for runtime sizing.
  /// @tparam FixedNQ Element quadrature count, or zero for runtime sizing.
  /// @tparam Storage Inlined coefficient action layout.
  /// @tparam SpaceDimensions Cartesian space dimension for factored physical
  /// actions.
  /// @tparam Absolute Take absolute basis and reference-action entries.
  /// @param x Input E-vector.
  /// @param[in,out] y Output E-vector to accumulate into.
  template <bool Transpose, int FixedInputDofs = 0, int FixedOutputDofs = 0,
            int FixedNQ = 0, BlfPAStorage Storage = BlfPAStorage::Dense,
            int SpaceDimensions = blf_traits::Dims, bool Absolute = false>
  void ApplyFullImpl(const mfem::Vector &x, mfem::Vector &y, mfem::real_t apply_scale) const;

  /// Dispatch the coefficient layout once, outside all element/point loops.
  /// @tparam Transpose Swap trial/test basis contractions.
  /// @tparam FixedInputDofs Registered input size, or zero.
  /// @tparam FixedOutputDofs Registered output size, or zero.
  /// @tparam FixedNQ Registered quadrature size, or zero.
  /// @param x Input E-vector.
  /// @param[in,out] y Output E-vector.
  template <bool Transpose, int FixedInputDofs = 0, int FixedOutputDofs = 0,
            int FixedNQ = 0, bool Absolute = false>
  void ApplyFull(const mfem::Vector &x, mfem::Vector &y, mfem::real_t apply_scale) const {
    WithPALayout([this, &x, &y, apply_scale]<BlfPAStorage Storage, int SpaceDimensions>() {
      this->template ApplyFullImpl<Transpose, FixedInputDofs, FixedOutputDofs, FixedNQ,
                    Storage, SpaceDimensions, Absolute>(
          x, y, apply_scale);
    });
  }

  template <bool Transpose, bool Direct, int FixedD1DIn = 0,
            int FixedD1DOut = 0, int FixedQ1D = 0,
            BlfPAStorage Storage = BlfPAStorage::Dense,
            int SpaceDimensions = blf_traits::Dims, bool Absolute = false>
  using TensorOperatorApplyFunctor =
      internal::TensorOperatorApplyFunctor<blf_traits, Transpose, Direct, FixedD1DIn, FixedD1DOut, FixedQ1D, Storage, SpaceDimensions, Absolute>;

  /// Apply separable scalar/vector differential operators with open/closed
  /// maps.
  /// @tparam Transpose Transpose the action and swap trial/test roles.
  /// @tparam Absolute Use the factorwise absolute PA action.
  /// @tparam FixedD1DIn Input closed-basis size, or zero for runtime sizing.
  /// @tparam FixedD1DOut Output closed-basis size, or zero for runtime sizing.
  /// @tparam FixedQ1D Quadrature points per axis, or zero for runtime sizing.
  /// @tparam Storage Inlined dense, packed, or factored coefficient action.
  /// @param x Input E-vector.
  /// @param[in,out] y Output E-vector to accumulate into.
  template <bool Transpose, int FixedD1DIn = 0, int FixedD1DOut = 0,
            int FixedQ1D = 0, BlfPAStorage Storage = BlfPAStorage::Dense,
            int SpaceDimensions = blf_traits::Dims, bool Absolute = false>
  void ApplyVectorTensorImpl(const mfem::Vector &x, mfem::Vector &y, mfem::real_t apply_scale) const;

  /// Select the coefficient action while sharing the separable basis kernel.
  /// @tparam Transpose Swap trial/test roles.
  /// @tparam FixedD1DIn Registered input size, or zero.
  /// @tparam FixedD1DOut Registered output size, or zero.
  /// @tparam FixedQ1D Registered quadrature size, or zero.
  /// @param x Input E-vector.
  /// @param[in,out] y Output E-vector.
  template <bool Transpose, int FixedD1DIn = 0, int FixedD1DOut = 0,
            int FixedQ1D = 0, bool Absolute = false>
  void ApplyVectorTensorGeneric(const mfem::Vector &x, mfem::Vector &y, mfem::real_t apply_scale) const {
    WithPALayout([this, &x, &y, apply_scale]<BlfPAStorage Storage, int SpaceDimensions>() {
      this->template ApplyVectorTensorImpl<Transpose, FixedD1DIn, FixedD1DOut, FixedQ1D,
                            Storage, SpaceDimensions,
                                           Absolute>(x, y, apply_scale);
    });
  }

  template <bool Direct, int FixedD1DIn = 0, int FixedD1DOut = 0,
            int FixedQ1D = 0, bool Absolute = false>
  using TensorApplyFunctor = internal::TensorApplyFunctor<
      blf_traits, Direct, FixedD1DIn, FixedD1DOut, FixedQ1D,
      SelectedPAStorage<blf_traits::Dims> == BlfPAStorage::UniformDiagonal
          ? blf_traits::TrialVDim : 1,
      Absolute>;

  /// Apply scalar value/value tensor PA, adding to the output E-vector.
  /// @tparam Transpose Transpose the action and swap trial/test roles.
  /// @tparam Absolute Use the factorwise absolute PA action.
  /// @tparam FixedD1DIn Input basis DOFs per axis, or zero for runtime sizing.
  /// @tparam FixedD1DOut Output basis DOFs per axis, or zero for runtime
  /// sizing.
  /// @tparam FixedQ1D Quadrature points per axis, or zero for runtime sizing.
  /// @param x Input E-vector.
  /// @param[in,out] y Output E-vector to accumulate into.
  template <bool Transpose, int FixedD1DIn = 0, int FixedD1DOut = 0,
            int FixedQ1D = 0, bool Absolute = false>
  void ApplyScalarTensorGeneric(const mfem::Vector &x, mfem::Vector &y, mfem::real_t apply_scale) const;

  /// Select the scalar value/value or general scalar/vector tensor PA kernel.
  /// @tparam Transpose Transpose the action and swap trial/test roles.
  /// @tparam Absolute Use the factorwise absolute PA action.
  /// @tparam FixedD1DIn Input closed-basis size, or zero for runtime sizing.
  /// @tparam FixedD1DOut Output closed-basis size, or zero for runtime sizing.
  /// @tparam FixedQ1D Quadrature points per axis, or zero for runtime sizing.
  /// @param x Input E-vector.
  /// @param[in,out] y Output E-vector to accumulate into.
  template <bool Transpose, int FixedD1DIn, int FixedD1DOut,
            int FixedQ1D,
            bool Absolute = false>
  void ApplyTensorGeneric(const mfem::Vector &x, mfem::Vector &y, mfem::real_t apply_scale) const;

  /// Dispatch registered tensor PA specializations or the runtime fallback.
  /// @tparam Transpose Use the transpose registry and swap input/output spaces.
  /// @param x Input E-vector.
  /// @param[in,out] y Output E-vector to accumulate into.
  template <bool Transpose, bool Absolute = false>
  void ApplyTensor(const mfem::Vector &x, mfem::Vector &y, mfem::real_t apply_scale) const {
    const auto &input_map = Transpose ? *test_maps_ : *trial_maps_;
    const auto &output_map = Transpose ? *trial_maps_ : *test_maps_;
    if constexpr (Absolute && Transpose) {
      ApplyAbsTensorTransposeKernels::Run(input_map.ndof, output_map.ndof,
                                          input_map.nqpt, *this, x, y,
                                          apply_scale);
    } else if constexpr (Absolute) {
      ApplyAbsTensorKernels::Run(input_map.ndof, output_map.ndof,
                                 input_map.nqpt, *this, x, y, apply_scale);
    } else if constexpr (Transpose) {
      ApplyTensorTransposeKernels::Run(input_map.ndof, output_map.ndof,
                                       input_map.nqpt, *this, x, y, apply_scale);
    } else {
      ApplyTensorKernels::Run(input_map.ndof, output_map.ndof, input_map.nqpt,
                              *this, x, y, apply_scale);
    }
  }

  /// Validate assembled state/vector sizes and dispatch the cached PA kernel.
  /// @tparam Transpose Apply A^T rather than A.
  /// @param x Input E-vector.
  /// @param[in,out] y Output E-vector to accumulate into.
  template <bool Transpose, bool Absolute = false>
  void Apply(const mfem::Vector &x, mfem::Vector &y, mfem::real_t apply_scale) const;

public:
  /// @return Stored PA entries per quadrature point after assembly.
  int PAStoredComponents() const {
    return WithPALayout([=]<BlfPAStorage Storage, int SpaceDimensions>() {
      return internal::BlfPADataLayout<Storage, blf_traits>::Components(SpaceDimensions);
    });
  }
  /// @return Total number of stored PA scalar entries.
  int PADataSize() const { return qdata_.Size(); }
  /// @return Selected representation for the operation and space dimension.
  /// Assemble before querying embedded-space layouts.
  BlfPAStorage PAStorage() const {
    return WithPALayout([=]<BlfPAStorage Storage, int SpaceDimensions>() {
      return Storage;
    });
  }

  /// Add A x to y after AssemblePA().
  /// @param x Trial E-vector in the assembled element-restriction ordering.
  /// @param[in,out] y Test E-vector; existing entries are preserved and added to.
  /// Component layouts are component-major locally; global MFEM ordering is
  /// handled by the element restriction, not by this method.
  void AddMultPA(const mfem::Vector &x, mfem::Vector &y) const override {
    Apply<false>(x, y, multiplier);
  }

  /// Add A^T x to y after AssemblePA().
  /// @param x Test E-vector in the assembled element-restriction ordering.
  /// @param[in,out] y Trial E-vector; existing entries are preserved and added to.
  void AddMultTransposePA(const mfem::Vector &x,
                          mfem::Vector &y) const override {
    Apply<true>(x, y, multiplier);
  }

  /// Add |multiplier| |B_test|^T |D| |B_trial| x to y after AssemblePA().
  /// D is the weighted reference quadrature action, including geometry and
  /// coefficients. Abs is entrywise on each factor, not on the assembled
  /// element matrix or on x. Tensor derivative/curl basis signs are made
  /// positive on both sides. Compression does not change this definition:
  /// diagonal, symmetric and Kronecker structure is preserved; Kelvin and
  /// isotropic payloads reconstruct reference entries before taking Abs.
  /// @param x Trial E-vector in the assembled restriction ordering.
  /// @param[in,out] y Test E-vector; accumulate into its existing entries.
  void AddAbsMultPA(const mfem::Vector &x, mfem::Vector &y) const override {
    Apply<false, true>(x, y, std::abs(multiplier));
  }

  /// Add |multiplier| |B_trial|^T |D|^T |B_test| x to y.
  /// Uses the same factorwise Abs definition as AddAbsMultPA(), with trial
  /// and test roles swapped; x retains its signs and y is accumulated into.
  /// @param x Test E-vector in the assembled restriction ordering.
  /// @param[in,out] y Trial E-vector.
  void AddAbsMultTransposePA(const mfem::Vector &x,
                             mfem::Vector &y) const override {
    Apply<true, true>(x, y, std::abs(multiplier));
  }

  void AssembleDiagonalPA(mfem::Vector &diag) override;

  void AssembleDiagonalPA_ADAt(const mfem::Vector &diagonal_weights,
                               mfem::Vector &diag) override {
    MFEM_VERIFY(kernel_ != Kernel::Unassembled,
                "AssemblePA must be called before assembling the ADAt diagonal");
    MFEM_VERIFY(diagonal_weights.Size() == elements_ * trial_dofs_ &&
                    diag.Size() == elements_ * test_dofs_,
                "ADAt diagonal assembly requires matching trial/test E-vectors");
    if (!elements_) { return; }
    if (kernel_ == Kernel::Full || tensor_uses_full_basis_) {
      DiagonalADAtFullKernels::Run(trial_dofs_, test_dofs_, quadrature_points_,
                                  *this, diagonal_weights, diag);
    } else {
      DiagonalADAtTensorKernels::Run(trial_maps_->ndof, test_maps_->ndof,
          trial_maps_->nqpt, *this, diagonal_weights, diag);
    }
  }
};
template <class Traits, BlfPAStorage PreferredStorage>
template <class F>
decltype(auto) BilinearFormPAIntegrator<Traits, PreferredStorage>::WithPALayout(F &&action) const {
  constexpr auto preferred = PreferredStorage;
  if constexpr (preferred == BlfPAStorage::Kelvin ||
                preferred == BlfPAStorage::SymmetricKelvin ||
                preferred == BlfPAStorage::IsotropicSymmetric) {
    if constexpr (blf_traits::Dims <= 1 && blf_traits::TrialVDim <= 1 &&
                  blf_traits::TestVDim <= 1 &&
                  !blf_traits::TrialOutOfPlane && !blf_traits::TestOutOfPlane) {
      if (space_dimensions_ == 1) {
        return action.template operator()<SelectedPAStorage<1>, 1>();
      }
    }
    if constexpr (blf_traits::Dims <= 2 && blf_traits::TrialVDim <= 2 &&
                  blf_traits::TestVDim <= 2 &&
                  !blf_traits::TrialOutOfPlane && !blf_traits::TestOutOfPlane) {
      if (space_dimensions_ == 2) {
        return action.template operator()<SelectedPAStorage<2>, 2>();
      }
    }
    return action.template operator()<SelectedPAStorage<3>, 3>();
  } else {
    return action.template operator()<SelectedPAStorage<blf_traits::Dims>,
                                       blf_traits::Dims>();
  }
}

} // namespace internal
} // namespace mfem

#endif
