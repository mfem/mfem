#ifndef BILINEARINTEGS_BASE_HPP
#define BILINEARINTEGS_BASE_HPP

/// @file
/// Public volume bilinear-form operations and element/partial-assembly
/// adapters. See docs/partial_assembly_abs.md for absolute PA action semantics.

#include "../bilininteg.hpp"

#include "parallel_wrappers.hpp"
#include "bilininteg_operator_decl.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <limits>
#include <memory>
#include <type_traits>

namespace mfem {

/// Selection policy for tensor-product element/partial assembly. Auto detects
/// scalar (including Cartesian component) and native H(curl)/H(div) tensor bases
/// with compatible quadrature within any supplied runtime optimization limits.
/// Force selects the tensor path regardless of those limits, but rejects
/// unsupported inputs; PA still uses registered kernels and its small-basis GPU
/// optimization. Disable always uses the multidimensional basis path.
enum class BlfTensorProductMode { Auto, Force, Disable };

/// Runtime limits for selecting tensor-product kernels in Auto mode. Zero
/// means unbounded. These limits are checked only during assembly setup and do
/// not affect the generated contraction kernels.
struct BlfTensorProductLimits {
  /// Maximum trial closed-basis DOFs per axis; zero disables this limit.
  int max_trial_dof_1d = 0;
  /// Maximum test closed-basis DOFs per axis; zero disables this limit.
  int max_test_dof_1d = 0;
  /// Maximum quadrature points per axis; zero disables this limit.
  int max_quad_1d = 0;

  /// Reject negative limits via MFEM_VERIFY.
  void Verify() const {
    MFEM_VERIFY(max_trial_dof_1d >= 0 && max_test_dof_1d >= 0 &&
                    max_quad_1d >= 0,
                "tensor-product optimization maxima must be nonnegative");
  }

  /// @param trial_dof_1d Trial closed-basis DOFs per axis.
  /// @param test_dof_1d Test closed-basis DOFs per axis.
  /// @param quad_1d Quadrature points per axis.
  /// @return Whether all enabled limits admit this layout.
  bool Contains(int trial_dof_1d, int test_dof_1d, int quad_1d) const {
    return (max_trial_dof_1d == 0 || trial_dof_1d <= max_trial_dof_1d) &&
           (max_test_dof_1d == 0 || test_dof_1d <= max_test_dof_1d) &&
           (max_quad_1d == 0 || quad_1d <= max_quad_1d);
  }
};

namespace internal {

/// Detect an optional compact representation contract; custom operations retain
/// the original dense PrepareQData interface.
/// @tparam T Coefficient/geometry operation.
template <class T> constexpr BlfPAStorage PreferredPAStorage = [] {
  if constexpr (requires { T::PAStorage; }) { return T::PAStorage; }
  else { return BlfPAStorage::Dense; }
}();

/// A compact symmetric tensor is an explicit operation contract. Custom dense
/// assemblers cannot infer symmetry merely from matching field descriptors.
template <class T> constexpr bool HasSymmetricEA = [] {
  using Traits = BlfIntegratorTraits<T>;
  constexpr auto storage = PreferredPAStorage<T>;
  return Traits::TrialBasisOperator == Traits::TestBasisOperator &&
      Traits::trial_type == Traits::test_type &&
      Traits::TrialVDim == Traits::TestVDim &&
      Traits::TrialOutOfPlane == Traits::TestOutOfPlane &&
      (storage == BlfPAStorage::Symmetric || storage == BlfPAStorage::Diagonal ||
       storage == BlfPAStorage::UniformDiagonal ||
       storage == BlfPAStorage::SymmetricKelvin ||
       storage == BlfPAStorage::IsotropicSymmetric);
}();

/// Host setup result type passed by value into CPU/GPU quadrature kernels.
/// @tparam T Operation implementing PrepareQData(trial, test, rule, use_device).
template <class T>
using PreparedBlfQData = decltype(std::declval<T &>().PrepareQData(
    std::declval<const mfem::FiniteElementSpace &>(),
    std::declval<const mfem::FiniteElementSpace &>(),
    std::declval<const mfem::IntegrationRule &>(), bool{}));

/// Device assembly contract: setup returns a trivially copyable view whose
/// AssembleQData(element, point, qdata) fills the whole reference tensor,
/// including geometry measure but excluding the integration point's weight.
/// @tparam T Operation with PrepareQData() and a device-callable setup result.
template <class T>
concept BlfQDataAssembler =
    requires(T &integrator, const mfem::FiniteElementSpace &trial_space,
             const mfem::FiniteElementSpace &test_space,
             const mfem::IntegrationRule &integration_rule, bool use_device) {
      integrator.PrepareQData(trial_space, test_space, integration_rule,
                              use_device);
    } &&
    std::is_trivially_copyable_v<PreparedBlfQData<T>> &&
    requires(const PreparedBlfQData<T> &prepared, int element,
             int quadrature_point,
             BlfQDataMatrix<BlfIntegratorTraits<T>::TestComponents,
                              BlfIntegratorTraits<T>::TrialComponents>
                 qdata) {
      {
        prepared.AssembleQData(element, quadrature_point, qdata)
      } -> std::same_as<void>;
    };

/// Host single-element contract; caller sets the transformation's current point
/// and provides a pre-sized reference tensor. Exclude the point's weight.
/// @tparam T Operation implementing AssembleQDataHost(transformation, ip, qdata).
template <class T>
concept BlfHostQDataAssembler =
    requires(T &integrator, mfem::ElementTransformation &transformation,
             const mfem::IntegrationPoint &ip, mfem::DenseMatrix &qdata) {
      {
        integrator.AssembleQDataHost(transformation, ip, qdata)
      } -> std::same_as<void>;
    };

template <class Traits>
constexpr bool BlfShareTensorBasis = !Traits::Mixed;

template <class Traits>
constexpr bool BlfShareFullBasis =
    !Traits::Mixed && Traits::trial_operator == Traits::test_operator &&
    Traits::TrialComponents == Traits::TestComponents;

template <BlfPAStorage Storage, class Traits, int SpaceDimensions,
          bool Absolute = false>
struct BlfPAAction;
template <class Traits> struct TensorEASizes;
template <class Traits, class Prepared, class Entry,
          int FixedD1D = 0, int FixedQ1D = 0,
          int FixedTestD1D = FixedD1D> struct TensorEAWorkFunctor;
template <class Traits> struct OperatorTensorEASizes;
template <class Traits, class Prepared, class Entry>
struct OperatorTensorEAWorkFunctor;
template <class Traits, class Output,
          int FixedTrialDofs = 0, int FixedTestDofs = 0, int FixedNQ = 0>
struct FullEAEntryFunctor;
template <class Traits, class Prepared, class Output,
          int FixedTrialDofs = 0, int FixedTestDofs = 0, int FixedNQ = 0>
struct FullEAWorkFunctor;
template <bool Absolute> struct FullApplySingleFunctor;
template <class Traits, bool Transpose, bool Scalar, int FixedNQ>
struct FullApplySizes;
template <class Traits, bool Transpose> struct TensorOperatorSizes;
template <class Traits> struct TensorApplySizes;
template <class Traits, bool Transpose, int FixedInputDofs,
          int FixedOutputDofs, int FixedNQ, bool Absolute>
struct FullScalarApplyFunctor;
template <class Traits, bool Transpose, BlfPAStorage Storage,
          int SpaceDimensions, int FixedInputDofs, int FixedOutputDofs, int FixedNQ, bool Absolute>
struct FullApplyFunctor;
template <class Traits, bool Transpose, bool Direct, int FixedD1DIn,
          int FixedD1DOut, int FixedQ1D, BlfPAStorage Storage, int SpaceDimensions, bool Absolute>
struct TensorOperatorApplyFunctor;
template <class Traits, bool Direct, int FixedD1DIn, int FixedD1DOut, int FixedQ1D,
          int QDataVDim, bool Absolute>
struct TensorApplyFunctor;

/// Device-accessible, full multidimensional basis table.  This is analogous to
/// DofToQuad::FULL, but its component count follows BlfIntegratorTraits and so
/// also covers MFEM's three-component R1D/R2D finite elements.  Values use the
/// q + nq * (component + components * dof) layout.
/// Component-space DOFs are component-major (scalar DOF + scalar_dofs * field).
/// @tparam Operator Reference basis operation; use Gradient for component-space
/// physical gradient/curl/divergence, as selected by ReferenceFieldOperator().
/// @tparam Map MFEM finite-element map determining scalar versus vector shapes.
/// @tparam Components Total reference output components, including VDim copies.
/// @tparam VDim Scalar-space component count; must be 1 for native vector FEs.
template <BlfFieldOperator Operator, mfem::FiniteElement::MapType Map,
          int Components, int VDim = 1>
class BlfReferenceBasis {
  int dofs_ = 0;
  int quadrature_points_ = 0;
  mfem::Vector values_;

public:
  /// Construct an empty table; call Reset() before reading entries.
  BlfReferenceBasis() = default;

  /// @param fe Finite element providing reference shapes.
  /// @param integration_rule Points at which to tabulate shapes.
  /// @param ordering Local DOF ordering, including signed lexicographic maps.
  BlfReferenceBasis(
      const mfem::FiniteElement &fe,
      const mfem::IntegrationRule &integration_rule,
      mfem::ElementDofOrdering ordering = mfem::ElementDofOrdering::NATIVE) {
    Reset(fe, integration_rule, ordering);
  }

  /// Replace the table, evaluating reference values/derivatives without geometry.
  /// @param fe Finite element providing reference shapes.
  /// @param integration_rule Points at which to tabulate shapes.
  /// @param ordering Local DOF ordering applied within each field component.
  void
  Reset(const mfem::FiniteElement &fe,
        const mfem::IntegrationRule &integration_rule,
        mfem::ElementDofOrdering ordering = mfem::ElementDofOrdering::NATIVE);

  /// @return Element DOFs including scalar-space VDim copies.
  int Dofs() const { return dofs_; }
  /// @return Number of tabulated quadrature points.
  int QuadraturePoints() const { return quadrature_points_; }
  /// @return Total reference operator-output components.
  constexpr static int NumComponents() { return Components; }

  /// @param on_device Select a device-accessible pointer (true) or host pointer.
  /// @return Borrowed table pointer, invalidated by Reset() or destruction.
  const mfem::real_t *Read(bool on_device = true) const {
    return values_.Read(on_device);
  }

  /// @param q Zero-based quadrature index.
  /// @param component Zero-based reference-output component.
  /// @param dof Zero-based ordered local DOF, including field copies.
  /// @param quadrature_points Number of points in the table.
  /// @return Flat index; arguments are not bounds-checked.
  MFEM_HOST_DEVICE static int Index(int q, int component, int dof,
                                    int quadrature_points) {
    return q + quadrature_points * (component + Components * dof);
  }

  /// @tparam Pointer Pointer or indexable buffer of scalar basis values.
  /// @param values Table in Index() layout.
  /// @param q Zero-based quadrature index.
  /// @param component Zero-based reference-output component.
  /// @param dof Zero-based ordered local DOF.
  /// @param quadrature_points Number of points in the table.
  /// @return Basis entry without bounds checking.
  template <class Pointer>
  MFEM_HOST_DEVICE static mfem::real_t Eval(Pointer values, int q,
                                            int component, int dof,
                                            int quadrature_points) {
    return values[Index(q, component, dof, quadrature_points)];
  }
};

} // namespace internal
} // namespace mfem

#endif
