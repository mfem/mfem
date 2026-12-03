#ifndef BILINEARINTEGS_IMPL_HPP
#define BILINEARINTEGS_IMPL_HPP

/// @file
/// Reference contractions, EA/PA kernels, and out-of-line template definitions
/// for the public bilinear-form API in bilinearintegs.hpp.

#include "bilinearintegs_decl.hpp"
#include "bilininteg_operator_impl.hpp"
#include "bilinearintegs_pa_impl.hpp"

namespace mfem {

namespace internal {

/// Expand isotropic elasticity from its PA pullback and two Lame parameters.
/// Avoid projecting a dense Cartesian fourth-order tensor or contracting its
/// structural zeros. Works also for embedded component fields.
template <class Traits, class Prepared> struct IsotropicEAQData {
  Prepared prepared;
  int space_dimensions;
  template <class QData>
  MFEM_HOST_DEVICE void AssembleQData(int e, int q, QData data) const {
    constexpr int dims = Traits::Dims;
    mfem::real_t payload[11];
    prepared.AssemblePAData(e, q, payload, 1.0);
    const int offset = space_dimensions * dims;
    const auto lambda = payload[offset], mu = payload[offset + 1];
    for (int test = 0; test < Traits::TestComponents; ++test) {
      const int f = Traits::TestOutOfPlane ? 2 : test / dims;
      const int a = test % dims;
      for (int trial = 0; trial < Traits::TrialComponents; ++trial) {
        if (!QData::StoresEntry(test, trial)) { continue; }
        const int g = Traits::TrialOutOfPlane ? 2 : trial / dims;
        const int b = trial % dims;
        auto value = lambda * payload[f + space_dimensions * a] *
                              payload[g + space_dimensions * b] +
                     mu * payload[g + space_dimensions * a] *
                          payload[f + space_dimensions * b];
        if (f == g) {
          for (int p = 0; p < space_dimensions; ++p) {
            value += mu * payload[p + space_dimensions * a] *
                          payload[p + space_dimensions * b];
          }
        }
        data(test, trial) = value;
      }
    }
  }
};

template <class T>
auto PrepareEAQData(T &operation, const mfem::FiniteElementSpace &trial,
                    const mfem::FiniteElementSpace &test,
                    const mfem::IntegrationRule &rule, bool use_device) {
  if constexpr (PreferredPAStorage<T> == BlfPAStorage::IsotropicSymmetric &&
                requires { operation.PreparePAData(trial, test, rule, use_device); }) {
    const auto prepared = operation.PreparePAData(trial, test, rule, use_device);
    return IsotropicEAQData<BlfIntegratorTraits<T>, decltype(prepared)>{
        prepared, trial.GetMesh()->SpaceDimension()};
  } else {
    return operation.PrepareQData(trial, test, rule, use_device);
  }
}

/// Stage weighted quadrature data in the contraction's compile-time layout.
/// The caller supplies the synchronization before consuming the staged data.
template <class Traits, bool ComponentMajor, class Prepared>
MFEM_HOST_DEVICE MFEM_NESTED_ALWAYS_INLINE void
StageEAQData(int e, int nq, const Prepared &prepared,
             const mfem::real_t *weights, mfem::real_t *staged) {
  constexpr int tc = Traits::TestComponents, rc = Traits::TrialComponents;
  MFEM_FOREACH_THREAD(q, x, nq) {
    mfem::real_t point[tc * rc];
    prepared.AssembleQData(e, q, BlfQDataMatrix<tc, rc>(point));
    for (int c = 0; c < tc * rc; ++c) {
      const int index = ComponentMajor ? q + nq * c : c + tc * rc * q;
      staged[index] = point[c] * weights[q];
    }
  }
}

/// Scalar tensor EA extents derived from the independent axis sizes.
template <class Traits>
struct TensorEASizes {
  int trial_basis_size, staged_trial_size, test_basis_size, staged_test_size;
  int qdata_size, stage0_size, stage1_size, matrix_size;
  int quadrature_points, pair_dofs;

  /// @param trial_d1d Trial one-dimensional basis size.
  /// @param test_d1d Test one-dimensional basis size.
  /// @param q1d One-dimensional quadrature size.
  MFEM_HOST_DEVICE constexpr TensorEASizes(int trial_d1d, int test_d1d,
                                          int q1d) {
    constexpr int dims = Traits::Dims;
    constexpr bool trial_uses_derivatives =
        Traits::trial_operator == BlfFieldOperator::Gradient;
    constexpr bool test_uses_derivatives =
        Traits::test_operator == BlfFieldOperator::Gradient;
    trial_basis_size = q1d * trial_d1d;
    test_basis_size = q1d * test_d1d;
    staged_trial_size = trial_basis_size * (trial_uses_derivatives ? 2 : 1);
    staged_test_size = test_basis_size * (test_uses_derivatives ? 2 : 1);
    quadrature_points = TensorIntPow(q1d, dims);
    qdata_size = quadrature_points * Traits::TrialComponents *
                 Traits::TestComponents;
    pair_dofs = test_d1d * trial_d1d;
    matrix_size = TensorIntPow(pair_dofs, dims);
    stage0_size = dims == 1 ? 0 : pair_dofs * TensorIntPow(q1d, dims - 1);
    stage1_size = dims == 3 ? pair_dofs * pair_dofs * q1d : 0;
  }
};

/// Per-element scalar tensor EA kernel; stages basis/qdata in block workspace.
/// @tparam Prepared Trivially copyable device quadrature assembler.
/// @tparam Entry Device callable accumulating one contracted matrix entry.
template <class Traits, class Prepared, class Entry, int FixedD1D, int FixedQ1D,
          int FixedTestD1D>
struct TensorEAWorkFunctor {
  int test_d1d;
  int trial_d1d;
  int q1d;
  const mfem::real_t *trial_values;
  const mfem::real_t *trial_derivatives;
  const mfem::real_t *test_values;
  const mfem::real_t *test_derivatives;
  const mfem::real_t *quadrature_weights;
  Prepared prepared_qdata;
  Entry add_entry;
  int element_stride = 1;

  /// @param begin First element index assigned to this block.
  /// @param end Exclusive end of the block's element range.
  /// @param raw_workspace Per-block scratch buffer sized by the EA launcher.
  MFEM_HOST_DEVICE MFEM_NESTED_ALWAYS_INLINE void
  operator()(int begin, int end, char *raw_workspace) const {
    const int trial_d1d = FixedD1D ? FixedD1D : this->trial_d1d;
    const int test_d1d = FixedTestD1D ? FixedTestD1D : this->test_d1d;
    const int q1d = FixedQ1D ? FixedQ1D : this->q1d;
    constexpr int dims = Traits::Dims;
    constexpr int trial_components = Traits::TrialComponents;
    constexpr int test_components = Traits::TestComponents;
    constexpr bool trial_uses_derivatives =
        Traits::trial_operator == BlfFieldOperator::Gradient;
    constexpr bool test_uses_derivatives =
        Traits::test_operator == BlfFieldOperator::Gradient;
    const auto [trial_basis_size, staged_trial_size, test_basis_size,
                staged_test_size, qdata_size, stage0_size, stage1_size,
                matrix_size, quadrature_points, pair_dofs] =
        TensorEASizes<Traits>(trial_d1d, test_d1d, q1d);
    auto *workspace = reinterpret_cast<mfem::real_t *>(raw_workspace);
    auto *staged_trial = workspace;
    auto *staged_trial_derivatives = staged_trial + trial_basis_size;
    auto *staged_test = workspace + staged_trial_size;
    auto *staged_test_derivatives = staged_test + test_basis_size;
    auto *staged_qdata = workspace + staged_trial_size + staged_test_size;
    auto *stage0 = staged_qdata + qdata_size;
    auto *stage1 = stage0 + stage0_size;
    MFEM_FOREACH_THREAD(i, x, trial_basis_size) {
      staged_trial[i] = trial_values[i];
      if constexpr (trial_uses_derivatives) {
        staged_trial_derivatives[i] = trial_derivatives[i];
      }
    }
    MFEM_FOREACH_THREAD(i, x, test_basis_size) {
      staged_test[i] = test_values[i];
      if constexpr (test_uses_derivatives) {
        staged_test_derivatives[i] = test_derivatives[i];
      }
    }
    MFEM_SYNC_THREAD;
    for (int element = begin; element < end; element += element_stride) {
      add_entry.Initialize(element);
      StageEAQData<Traits, false>(element, quadrature_points, prepared_qdata,
                                  quadrature_weights, staged_qdata);
      MFEM_SYNC_THREAD;
      for (int test_component = 0; test_component < test_components;
           ++test_component) {
        for (int trial_component = 0; trial_component < trial_components;
             ++trial_component) {
          if constexpr (dims == 1) {
            MFEM_FOREACH_THREAD_2D(test_x, trial_x, x, test_d1d, trial_d1d) {
              if (!add_entry.StoresEntry(test_x, trial_x)) { continue; }
              mfem::real_t value = 0.0;
              for (int qx = 0; qx < q1d; ++qx) {
                const int qdata_index =
                    trial_component +
                    trial_components *
                        (test_component + test_components * qx);
                value += TensorFactor<Traits::test_operator>(
                             staged_test, staged_test_derivatives, qx, test_x,
                             test_component, 0, q1d) *
                         staged_qdata[qdata_index] *
                         TensorFactor<Traits::trial_operator>(
                             staged_trial, staged_trial_derivatives, qx,
                             trial_x, trial_component, 0, q1d);
              }
              add_entry(element, test_x, trial_x, value);
            }
          } else {
            const int nqrest = TensorIntPow(q1d, dims - 1);
            MFEM_FOREACH_THREAD_3D(test_x, trial_x, qrest, x, test_d1d,
                                   trial_d1d, nqrest) {
              mfem::real_t value = 0.0;
              for (int qx = 0; qx < q1d; ++qx) {
                const int q = qx + q1d * qrest;
                const int qdata_index =
                    trial_component +
                    trial_components * (test_component + test_components * q);
                value += TensorFactor<Traits::test_operator>(
                             staged_test, staged_test_derivatives, qx, test_x,
                             test_component, 0, q1d) *
                         staged_qdata[qdata_index] *
                         TensorFactor<Traits::trial_operator>(
                             staged_trial, staged_trial_derivatives, qx,
                             trial_x, trial_component, 0, q1d);
              }
              stage0[test_x + test_d1d * (trial_x + trial_d1d * qrest)] =
                  value;
            }
            MFEM_SYNC_THREAD;
            if constexpr (dims == 2) {
              MFEM_FOREACH_THREAD_4D(test_x, test_y, trial_x, trial_y, x,
                                     test_d1d, test_d1d, trial_d1d,
                                     trial_d1d) {
                const int test_lex = test_x + test_y * test_d1d;
                const int trial_lex = trial_x + trial_y * trial_d1d;
                if (!add_entry.StoresEntry(test_lex, trial_lex)) { continue; }
                const int pair_x = test_x + test_d1d * trial_x;
                mfem::real_t value = 0.0;
                for (int qy = 0; qy < q1d; ++qy) {
                  value += TensorFactor<Traits::test_operator>(
                               staged_test, staged_test_derivatives, qy,
                               test_y, test_component, 1, q1d) *
                           stage0[pair_x + pair_dofs * qy] *
                           TensorFactor<Traits::trial_operator>(
                               staged_trial, staged_trial_derivatives, qy,
                               trial_y, trial_component, 1, q1d);
                }
                add_entry(element, test_lex, trial_lex, value);
              }
            } else {
              MFEM_FOREACH_THREAD_4D(pair_x, test_y, trial_y, qz, x,
                                     pair_dofs, test_d1d, trial_d1d, q1d) {
                mfem::real_t value = 0.0;
                for (int qy = 0; qy < q1d; ++qy) {
                  value += TensorFactor<Traits::test_operator>(
                               staged_test, staged_test_derivatives, qy,
                               test_y, test_component, 1, q1d) *
                           stage0[pair_x + pair_dofs * (qy + q1d * qz)] *
                           TensorFactor<Traits::trial_operator>(
                               staged_trial, staged_trial_derivatives, qy,
                               trial_y, trial_component, 1, q1d);
                }
                stage1[pair_x +
                       pair_dofs *
                           (test_y + test_d1d * (trial_y + trial_d1d * qz))] =
                    value;
              }
              MFEM_SYNC_THREAD;
              MFEM_FOREACH_THREAD_6D(test_x, test_y, test_z, trial_x, trial_y,
                                     trial_z, x, test_d1d, test_d1d, test_d1d,
                                     trial_d1d, trial_d1d, trial_d1d) {
                const int test_lex =
                    test_x + test_d1d * (test_y + test_d1d * test_z);
                const int trial_lex =
                    trial_x + trial_d1d * (trial_y + trial_d1d * trial_z);
                if (!add_entry.StoresEntry(test_lex, trial_lex)) { continue; }
                const int pair_x = test_x + test_d1d * trial_x;
                const int pair_y = test_y + test_d1d * trial_y;
                mfem::real_t value = 0.0;
                for (int qz = 0; qz < q1d; ++qz) {
                  value +=
                      TensorFactor<Traits::test_operator>(
                          staged_test, staged_test_derivatives, qz, test_z,
                          test_component, 2, q1d) *
                      stage1[pair_x + pair_dofs * (pair_y + pair_dofs * qz)] *
                      TensorFactor<Traits::trial_operator>(
                          staged_trial, staged_trial_derivatives, qz, trial_z,
                          trial_component, 2, q1d);
                }
                add_entry(element, test_lex, trial_lex, value);
              }
            }
          }
          MFEM_SYNC_THREAD;
        }
      }
    }
  }
};

/// Batch scalar value/value elements in independent y lanes. Every lane has
/// the same number of elements, so block-wide contraction barriers coincide.
template <class Kernel> struct BatchedTensorEAWorkFunctor {
  Kernel kernel;
  int batch;
  int workspace_reals;
  MFEM_HOST_DEVICE MFEM_NESTED_ALWAYS_INLINE void
  operator()(int begin, int end, char *workspace) const {
    MFEM_FOREACH_THREAD(slot, y, batch) {
      kernel(begin * batch + slot, end * batch + slot,
             workspace + slot * workspace_reals * sizeof(mfem::real_t));
    }
  }
};

/// Native-vector/scalar tensor EA extents derived from closed axis sizes.
template <class Traits>
struct OperatorTensorEASizes {
  int trial_o1d, test_o1d, trial_component_dofs, test_component_dofs;
  int nq, matrix_size, qdata_size, stage0_size, stage1_size;

  /// @param trial_d1d Trial closed one-dimensional basis size.
  /// @param test_d1d Test closed one-dimensional basis size.
  /// @param q1d One-dimensional quadrature size.
  MFEM_HOST_DEVICE constexpr OperatorTensorEASizes(int trial_d1d,
                                                  int test_d1d, int q1d) {
    constexpr int dims = Traits::Dims;
    trial_o1d =
        trial_d1d -
        (internal::IsVectorTensorMap(Traits::trial_type) ? 1 : 0);
    test_o1d =
        test_d1d -
        (internal::IsVectorTensorMap(Traits::test_type) ? 1 : 0);
    if constexpr (Traits::trial_type == mfem::FiniteElement::H_CURL) {
      trial_component_dofs = trial_o1d * TensorIntPow(trial_d1d, dims - 1);
    } else if constexpr (Traits::trial_type == mfem::FiniteElement::H_DIV) {
      trial_component_dofs = trial_d1d * TensorIntPow(trial_o1d, dims - 1);
    } else {
      trial_component_dofs = TensorIntPow(trial_d1d, dims);
    }
    if constexpr (Traits::test_type == mfem::FiniteElement::H_CURL) {
      test_component_dofs = test_o1d * TensorIntPow(test_d1d, dims - 1);
    } else if constexpr (Traits::test_type == mfem::FiniteElement::H_DIV) {
      test_component_dofs = test_d1d * TensorIntPow(test_o1d, dims - 1);
    } else {
      test_component_dofs = TensorIntPow(test_d1d, dims);
    }
    constexpr int trial_fields =
        internal::IsVectorTensorMap(Traits::trial_type) ? dims : Traits::TrialVDim;
    constexpr int test_fields =
        internal::IsVectorTensorMap(Traits::test_type) ? dims : Traits::TestVDim;
    matrix_size = trial_component_dofs * trial_fields * test_component_dofs *
                  test_fields;
    nq = TensorIntPow(q1d, dims);
    qdata_size = nq * Traits::TrialComponents * Traits::TestComponents;
    const int max_pair = trial_d1d * test_d1d;
    stage0_size = max_pair * TensorIntPow(q1d, dims - 1);
    stage1_size = dims == 3 ? max_pair * max_pair * q1d : 0;
  }
};

/// Tensor EA kernel using operator terms and independent closed axis sizes.
/// @tparam Prepared Trivially copyable device quadrature assembler.
/// @tparam Entry Device callable accumulating one contracted matrix entry.
template <class Traits, class Prepared, class Entry> struct OperatorTensorEAWorkFunctor {
  int test_d1d;
  int trial_d1d;
  int q1d;
  const mfem::real_t *weights;
  const mfem::real_t *test_closed_derivatives;
  const mfem::real_t *test_closed_values;
  const mfem::real_t *test_open_values;
  const mfem::real_t *trial_closed_derivatives;
  const mfem::real_t *trial_closed_values;
  const mfem::real_t *trial_open_values;
  Prepared prepared;
  Entry add_entry;

  /// @param begin First element index assigned to this block.
  /// @param end Exclusive end of the block's element range.
  /// @param raw_workspace Per-block scratch buffer sized by the EA launcher.
  MFEM_HOST_DEVICE MFEM_NESTED_ALWAYS_INLINE void
  operator()(int begin, int end, char *raw_workspace) const {
    constexpr int dims = Traits::Dims;
    constexpr int trial_components = Traits::TrialComponents;
    constexpr int test_components = Traits::TestComponents;
    const auto [trial_o1d, test_o1d, trial_component_dofs,
                test_component_dofs, nq, matrix_size, qdata_size,
                stage0_size, stage1_size] =
        OperatorTensorEASizes<Traits>(trial_d1d, test_d1d, q1d);
    auto *qdata = reinterpret_cast<mfem::real_t *>(raw_workspace);
    auto *stage0 = qdata + qdata_size;
    auto *stage1 = stage0 + stage0_size;
    for (int e = begin; e < end; ++e) {
      add_entry.Initialize(e);
      StageEAQData<Traits, false>(e, nq, prepared, weights, qdata);
      MFEM_SYNC_THREAD;

      for (int test_component = 0; test_component < test_components;
           ++test_component) {
        constexpr auto test_operator = ReferenceFieldOperator(
            Traits::test_operator, Traits::test_type, Traits::TestVDim,
            Traits::TestOutOfPlane);
        const int test_terms = internal::TensorOperatorTermCount(
            test_operator, dims);
        for (int test_term_index = 0; test_term_index < test_terms;
             ++test_term_index) {
          const auto test_term =
              internal::TensorOperatorTerm(test_operator, dims,
                                           test_component, test_term_index);
          const bool test_closed_x = internal::TensorFieldUsesClosedMap(
              Traits::test_type, test_term.field_component, 0);
          const bool test_closed_y = internal::TensorFieldUsesClosedMap(
              Traits::test_type, test_term.field_component, 1);
          const bool test_closed_z =
              dims == 3 &&
              internal::TensorFieldUsesClosedMap(
                  Traits::test_type, test_term.field_component, 2);
          const int tx = test_closed_x ? test_d1d : test_o1d;
          const int ty = test_closed_y ? test_d1d : test_o1d;
          const int tz =
              dims == 3 ? (test_closed_z ? test_d1d : test_o1d) : 1;
          const auto *tbx =
              test_term.derivative_dimension == 0
                  ? test_closed_derivatives
                  : (test_closed_x ? test_closed_values : test_open_values);
          const auto *tby =
              test_term.derivative_dimension == 1
                  ? test_closed_derivatives
                  : (test_closed_y ? test_closed_values : test_open_values);
          const auto *tbz =
              test_term.derivative_dimension == 2
                  ? test_closed_derivatives
                  : (test_closed_z ? test_closed_values : test_open_values);

          for (int trial_component = 0; trial_component < trial_components;
               ++trial_component) {
            constexpr auto trial_operator = ReferenceFieldOperator(
                Traits::trial_operator, Traits::trial_type, Traits::TrialVDim,
                Traits::TrialOutOfPlane);
            const int trial_terms = internal::TensorOperatorTermCount(
                trial_operator, dims);
            for (int trial_term_index = 0; trial_term_index < trial_terms;
                 ++trial_term_index) {
              const auto trial_term = internal::TensorOperatorTerm(
                  trial_operator, dims, trial_component,
                  trial_term_index);
              const bool trial_closed_x = internal::TensorFieldUsesClosedMap(
                  Traits::trial_type, trial_term.field_component, 0);
              const bool trial_closed_y = internal::TensorFieldUsesClosedMap(
                  Traits::trial_type, trial_term.field_component, 1);
              const bool trial_closed_z =
                  dims == 3 &&
                  internal::TensorFieldUsesClosedMap(
                      Traits::trial_type, trial_term.field_component, 2);
              const int rx = trial_closed_x ? trial_d1d : trial_o1d;
              const int ry = trial_closed_y ? trial_d1d : trial_o1d;
              const int rz =
                  dims == 3 ? (trial_closed_z ? trial_d1d : trial_o1d) : 1;
              const auto *rbx = trial_term.derivative_dimension == 0
                                    ? trial_closed_derivatives
                                    : (trial_closed_x ? trial_closed_values
                                                      : trial_open_values);
              const auto *rby = trial_term.derivative_dimension == 1
                                    ? trial_closed_derivatives
                                    : (trial_closed_y ? trial_closed_values
                                                      : trial_open_values);
              const auto *rbz = trial_term.derivative_dimension == 2
                                    ? trial_closed_derivatives
                                    : (trial_closed_z ? trial_closed_values
                                                      : trial_open_values);
              const int pair_x_size = tx * rx;
              const int nqrest = TensorIntPow(q1d, dims - 1);
              MFEM_FOREACH_THREAD_3D(test_x, trial_x, qrest, x, tx, rx,
                                     nqrest) {
                mfem::real_t value = 0.0;
                for (int qx = 0; qx < q1d; ++qx) {
                  const int q = qx + q1d * qrest;
                  const int qdata_index =
                      trial_component +
                      trial_components *
                          (test_component + test_components * q);
                  value += tbx[qx + q1d * test_x] * qdata[qdata_index] *
                           rbx[qx + q1d * trial_x];
                }
                stage0[test_x + (trial_x + qrest * rx) * tx] = value;
              }
              MFEM_SYNC_THREAD;

              if constexpr (dims == 1) {
                MFEM_FOREACH_THREAD_2D(test_x, trial_x, x, tx, rx) {
                  add_entry(e,
                      test_x + test_component_dofs * test_term.field_component,
                      trial_x + trial_component_dofs * trial_term.field_component,
                      test_term.sign * trial_term.sign *
                          stage0[test_x + tx * trial_x]);
                }
              } else if constexpr (dims == 2) {
                MFEM_FOREACH_THREAD_4D(test_x, test_y, trial_x, trial_y, x,
                                       tx, ty, rx, ry) {
                  const int pair_x = test_x + tx * trial_x;
                  mfem::real_t value = 0.0;
                  for (int qy = 0; qy < q1d; ++qy) {
                    value += tby[qy + q1d * test_y] *
                             stage0[pair_x + pair_x_size * qy] *
                             rby[qy + q1d * trial_y];
                  }
                  const int test_local = test_x + tx * test_y;
                  const int trial_local = trial_x + rx * trial_y;
                  add_entry(e,
                            test_local + test_component_dofs *
                                             test_term.field_component,
                            trial_local + trial_component_dofs *
                                              trial_term.field_component,
                            test_term.sign * trial_term.sign * value);
                }
              } else {
                const int pair_y_size = ty * ry;
                MFEM_FOREACH_THREAD_4D(pair_x, test_y, trial_y, qz, x,
                                       pair_x_size, ty, ry, q1d) {
                  mfem::real_t value = 0.0;
                  for (int qy = 0; qy < q1d; ++qy) {
                    value += tby[qy + q1d * test_y] *
                             stage0[pair_x + pair_x_size * (qy + q1d * qz)] *
                             rby[qy + q1d * trial_y];
                  }
                  stage1[pair_x + (test_y + (trial_y + qz * ry) * ty) *
                                      pair_x_size] = value;
                }
                MFEM_SYNC_THREAD;
                MFEM_FOREACH_THREAD_6D(test_x, test_y, test_z, trial_x,
                                       trial_y, trial_z, x, tx, ty, tz, rx,
                                       ry, rz) {
                  const int pair_x = test_x + tx * trial_x;
                  const int pair_y = test_y + ty * trial_y;
                  mfem::real_t value = 0.0;
                  for (int qz = 0; qz < q1d; ++qz) {
                    value +=
                        tbz[qz + q1d * test_z] *
                        stage1[pair_x +
                               pair_x_size * (pair_y + pair_y_size * qz)] *
                        rbz[qz + q1d * trial_z];
                  }
                  const int test_local = test_x + tx * (test_y + ty * test_z);
                  const int trial_local =
                      trial_x + rx * (trial_y + ry * trial_z);
                  add_entry(e,
                            test_local + test_component_dofs *
                                             test_term.field_component,
                            trial_local + trial_component_dofs *
                                              trial_term.field_component,
                            test_term.sign * trial_term.sign * value);
                }
              }
              MFEM_SYNC_THREAD;
            }
          }
        }
      }
    }
  }
};

/// Launch any EA kernel with a common shared/global scratch policy.
template <class Kernel>
void LaunchEA(Kernel kernel, int groups, int threads, int batch,
                  std::size_t workspace_bytes, bool use_device) {
  MFEM_VERIFY(workspace_bytes <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "per-block element-assembly workspace exceeds INT_MAX");
  const int blocks = std::min(forall_nested_max_concurrent_blocks(), groups);
  const auto global_bytes = forall_nested_global_workspace_size(
      groups, blocks, static_cast<int>(workspace_bytes));
  const auto global_reals = (global_bytes + sizeof(mfem::real_t) - 1) / sizeof(mfem::real_t);
  MFEM_VERIFY(global_reals <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "global element-assembly workspace exceeds INT_MAX");
  const int reals = use_device && workspace_bytes > forall_nested_shared_memory_limit
      ? static_cast<int>(global_reals) : 0;
  mfem::Vector workspace(reals);
  workspace.UseDevice(true);
  auto *buffer = reals ? reinterpret_cast<char *>(workspace.Write(true)) : nullptr;
  forall_nested_launch_bounds_workspace<256>(
      kernel, kernel, groups, threads, batch, 1, blocks,
      static_cast<int>(workspace_bytes), buffer, reals * sizeof(mfem::real_t));
}

/// Evaluate native basis rows while storing directly in the requested EA order.
/// Signed lexicographic maps apply independently within every vdim copy.
struct DirectFullEAOutput {
  const int *test_map;
  const int *trial_map;
  int test_scalar_dofs;
  int trial_scalar_dofs;
  bool add;

  MFEM_HOST_DEVICE int Signed(int dof, const int *map, int scalar_dofs) const {
    return map ? map[dof % scalar_dofs] : dof;
  }
  MFEM_HOST_DEVICE int Native(int dof, const int *map, int scalar_dofs) const {
    if (!map) { return dof; }
    const int signed_dof = Signed(dof, map, scalar_dofs);
    return dof / scalar_dofs * scalar_dofs +
        (signed_dof >= 0 ? signed_dof : -1 - signed_dof);
  }
  MFEM_HOST_DEVICE int TestDof(int dof) const {
    return Native(dof, test_map, test_scalar_dofs);
  }
  MFEM_HOST_DEVICE int TrialDof(int dof) const {
    return Native(dof, trial_map, trial_scalar_dofs);
  }
  MFEM_HOST_DEVICE void Store(mfem::real_t *matrices, int e, int test,
      int trial, int test_dofs, int trial_dofs, mfem::real_t value) const {
    value *= (Signed(test, test_map, test_scalar_dofs) >= 0 ? 1.0 : -1.0) *
             (Signed(trial, trial_map, trial_scalar_dofs) >= 0 ? 1.0 : -1.0);
    const int index = trial + trial_dofs * (test + test_dofs * e);
    if (add) { matrices[index] += value; }
    else { matrices[index] = value; }
  }
  MFEM_HOST_DEVICE void operator()(mfem::real_t *matrices, int e, int test,
      int trial, int test_dofs, int trial_dofs, bool symmetric,
      mfem::real_t value) const {
    Store(matrices, e, test, trial, test_dofs, trial_dofs, value);
    if (symmetric && test != trial) {
      Store(matrices, e, trial, test, test_dofs, trial_dofs, value);
    }
  }
};

/// Contract one full-basis test/trial DOF pair against staged weighted qdata.
template <class Traits, class Output,
          int FixedTrialDofs = 0, int FixedTestDofs = 0, int FixedNQ = 0>
struct DirectFullEAEntryFunctor {
  using TrialBasis =
      internal::BlfReferenceBasis<Traits::TrialBasisOperator, Traits::trial_type,
                        Traits::TrialComponents, Traits::TrialVDim>;
  using TestBasis =
      internal::BlfReferenceBasis<Traits::TestBasisOperator, Traits::test_type,
                        Traits::TestComponents, Traits::TestVDim>;

  int quadrature_points;
  int test_dofs;
  int trial_dofs;
  mfem::real_t *matrices;
  bool symmetric;
  Output output{};

  MFEM_HOST_DEVICE int TrialDofs() const { return FixedTrialDofs ? FixedTrialDofs : trial_dofs; }
  MFEM_HOST_DEVICE int TestDofs() const { return FixedTestDofs ? FixedTestDofs : test_dofs; }
  MFEM_HOST_DEVICE int NQ() const { return FixedNQ ? FixedNQ : quadrature_points; }

  /// @tparam Pointer Indexable scalar scratch-buffer type.
  /// @param e Mesh element index.
  /// @param test_dof Local test row.
  /// @param trial_dof Local trial column.
  /// @param workspace Staged trial/test bases followed by weighted qdata.
  template <class Pointer>
  MFEM_HOST_DEVICE MFEM_NESTED_ALWAYS_INLINE void
  operator()(int e, int test_dof, int trial_dof, Pointer workspace) const {
    if (symmetric && test_dof > trial_dof) { return; }
    const int trial_dofs = TrialDofs(), test_dofs = TestDofs(), quadrature_points = NQ();
    const int test_native = output.TestDof(test_dof);
    const int trial_native = output.TrialDof(trial_dof);
    constexpr int trial_components = Traits::TrialComponents;
    constexpr int test_components = Traits::TestComponents;
    const int trial_basis_size =
        trial_dofs * trial_components * quadrature_points;
    const int test_basis_size =
        test_dofs * test_components * quadrature_points;
    const auto *staged_trial = workspace;
    const auto *staged_test = staged_trial + trial_basis_size;
    const auto *staged_qdata = staged_test + test_basis_size;
    mfem::real_t value = 0.0;
    for (int q = 0; q < quadrature_points; ++q) {
      for (int test_component = 0; test_component < test_components;
           ++test_component) {
        const auto test_value = TestBasis::Eval(
            staged_test, q, test_component, test_native, quadrature_points);
        for (int trial_component = 0; trial_component < trial_components;
             ++trial_component) {
          const int qdata_index =
              trial_component +
              trial_components * (test_component + test_components * q);
          value += test_value * staged_qdata[qdata_index] *
                   TrialBasis::Eval(staged_trial, q, trial_component,
                                    trial_native, quadrature_points);
        }
      }
    }
    output(matrices, e, test_dof, trial_dof, test_dofs, trial_dofs, symmetric, value);
  }
};

/// Full-basis EA block kernel staging quadrature data before entry contraction.
/// @tparam Prepared Trivially copyable device quadrature assembler.
template <class Traits, class Prepared, class Output,
          int FixedTrialDofs = 0, int FixedTestDofs = 0, int FixedNQ = 0>
struct DirectFullEAWorkFunctor {
  const mfem::real_t *test_values;
  const mfem::real_t *quadrature_weights;
  const mfem::real_t *trial_values;
  Prepared prepared_qdata;
  DirectFullEAEntryFunctor<Traits, Output, FixedTrialDofs, FixedTestDofs, FixedNQ> assemble_entry;

  /// @param begin First element index assigned to this block.
  /// @param end Exclusive end of the block's element range.
  /// @param raw_workspace Per-block scratch buffer sized by the EA launcher.
  MFEM_HOST_DEVICE MFEM_NESTED_ALWAYS_INLINE void
  operator()(int begin, int end, char *raw_workspace) const {
    constexpr int trial_components = Traits::TrialComponents;
    constexpr int test_components = Traits::TestComponents;
    const int test_dofs = assemble_entry.TestDofs();
    const int trial_dofs = assemble_entry.TrialDofs();
    const int quadrature_points = assemble_entry.NQ();
    const int test_basis_size =
        test_dofs * test_components * quadrature_points;
    const int trial_basis_size =
        trial_dofs * trial_components * quadrature_points;
    auto *workspace = reinterpret_cast<mfem::real_t *>(raw_workspace);
    MFEM_FOREACH_THREAD(i, x, trial_basis_size) { workspace[i] = trial_values[i]; }
    MFEM_FOREACH_THREAD(i, x, test_basis_size) { workspace[trial_basis_size + i] = test_values[i]; }
    MFEM_SYNC_THREAD;
    for (int e = begin; e < end; ++e) {
      auto *staged_qdata = workspace + trial_basis_size + test_basis_size;
      StageEAQData<Traits, false>(e, quadrature_points, prepared_qdata,
                                  quadrature_weights, staged_qdata);
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD_2D(test_dof, trial_dof, x, test_dofs, trial_dofs) {
        assemble_entry(e, test_dof, trial_dof, workspace);
      }
      MFEM_SYNC_THREAD;
    }
  }
};

/// Tile test rows contiguously while retaining quadrature/component ordering.
/// Use the same layout for staging, contraction, and host workspace sizing.
template <int Tile> struct EARowLayout {
  MFEM_HOST_DEVICE static constexpr int Index(int dof, int q, int c,
                                             int nq, int components) {
    return dof % Tile + Tile * (q + nq * (c + components * (dof / Tile)));
  }

  template <class SizeType = int>
  MFEM_HOST_DEVICE static constexpr SizeType Size(int dofs, int nq,
                                                  int components) {
    return static_cast<SizeType>((dofs + Tile - 1) / Tile) * Tile * components * nq;
  }
};

using FullEARowLayout = EARowLayout<8>;

/// Contract a test basis against the reusable quadrature action D B_trial.
template <class Traits, class Output, int FixedTrialDofs, int FixedTestDofs, int FixedNQ>
struct FullEAEntryFunctor {
  using TestBasis = internal::BlfReferenceBasis<Traits::TestBasisOperator,
      Traits::test_type, Traits::TestComponents, Traits::TestVDim>;
  int quadrature_points;
  int test_dofs;
  int trial_dofs;
  mfem::real_t *matrices;
  bool symmetric;
  Output output{};

  MFEM_HOST_DEVICE int TrialDofs() const { return FixedTrialDofs ? FixedTrialDofs : trial_dofs; }
  MFEM_HOST_DEVICE int TestDofs() const { return FixedTestDofs ? FixedTestDofs : test_dofs; }
  MFEM_HOST_DEVICE int NQ() const { return FixedNQ ? FixedNQ : quadrature_points; }

  MFEM_HOST_DEVICE MFEM_NESTED_ALWAYS_INLINE void
  operator()(int e, int test_dof, int trial_dof,
             const mfem::real_t *test_basis,
             const mfem::real_t *action) const {
    if (symmetric && test_dof > trial_dof) { return; }
    const int trial_dofs = TrialDofs(), test_dofs = TestDofs(), quadrature_points = NQ();
    const int test_native = output.TestDof(test_dof);
    const int trial_native = output.TrialDof(trial_dof);
    mfem::real_t value = 0.0;
    for (int c = 0; c < Traits::TestComponents; ++c) {
      for (int q = 0; q < quadrature_points; ++q) {
        const int index = FullEARowLayout::Index(
            test_native, q, c, quadrature_points, Traits::TestComponents);
        const auto basis = test_basis[index];
        // Native vector and component-field bases contain entire zero blocks.
        if (basis != 0.0) {
          value += basis * action[q + quadrature_points *
                                      (c + Traits::TestComponents * trial_native)];
        }
      }
    }
    output(matrices, e, test_dof, trial_dof, test_dofs, trial_dofs, symmetric, value);
  }
};

/// Full-basis EA reuses staged bases and each trial quadrature action.
template <class Traits, class Prepared, class Output,
          int FixedTrialDofs, int FixedTestDofs, int FixedNQ>
struct FullEAWorkFunctor {
  const mfem::real_t *test_values;
  const mfem::real_t *quadrature_weights;
  const mfem::real_t *trial_values;
  Prepared prepared_qdata;
  FullEAEntryFunctor<Traits, Output, FixedTrialDofs, FixedTestDofs, FixedNQ> assemble_entry;

  MFEM_HOST_DEVICE MFEM_NESTED_ALWAYS_INLINE void
  operator()(int begin, int end, char *raw_workspace) const {
    using TrialBasis = internal::BlfReferenceBasis<Traits::TrialBasisOperator,
        Traits::trial_type, Traits::TrialComponents, Traits::TrialVDim>;
    constexpr int tc = Traits::TestComponents, rc = Traits::TrialComponents;
    const int nq = assemble_entry.NQ();
    const int trial_dofs = assemble_entry.TrialDofs();
    const int test_dofs = assemble_entry.TestDofs();
    const int trial_size = trial_dofs * rc * nq;
    const int test_size = FullEARowLayout::Size(test_dofs, nq, tc);
    auto *trial_basis = reinterpret_cast<mfem::real_t *>(raw_workspace);
    auto *test_basis = trial_basis + trial_size;
    auto *qdata = test_basis + test_size;
    auto *action = qdata + nq * rc * tc;
    MFEM_FOREACH_THREAD(i, x, trial_size) { trial_basis[i] = trial_values[i]; }
    MFEM_FOREACH_THREAD_3D(q, c, dof, x, nq, tc, test_dofs) {
      const int index = FullEARowLayout::Index(dof, q, c, nq, tc);
      test_basis[index] = test_values[q + nq * (c + tc * dof)];
    }
    MFEM_SYNC_THREAD;
    for (int e = begin; e < end; ++e) {
      StageEAQData<Traits, true>(e, nq, prepared_qdata, quadrature_weights, qdata);
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD_3D(q, c, dof, x, nq, tc, trial_dofs) {
        mfem::real_t value = 0.0;
        for (int r = 0; r < rc; ++r) {
          const auto basis = TrialBasis::Eval(trial_basis, q, r, dof, nq);
          if (basis != 0.0) { value += qdata[q + nq * (r + rc * c)] * basis; }
        }
        action[q + nq * (c + tc * dof)] = value;
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD_2D(test_dof, trial_dof, x, test_dofs, trial_dofs) {
        assemble_entry(e, test_dof, trial_dof, test_basis, action);
      }
      MFEM_SYNC_THREAD;
    }
  }
};

/// Common native/direct-output full-basis launcher. Fixed extents are supplied
/// by the EA dispatch registry; the same contractions serve runtime sizes.
template <class Traits, class Prepared, class Output,
          int FixedTrialDofs = 0, int FixedTestDofs = 0, int FixedNQ = 0>
void LaunchFullEA(int elements, int trial_dofs, int test_dofs, int nq,
    const mfem::real_t *trial, const mfem::real_t *test,
    const mfem::real_t *weights, Prepared prepared, mfem::real_t *matrices,
    bool symmetric, Output output, bool use_device) {
  constexpr int rc = Traits::TrialComponents, tc = Traits::TestComponents;
  const int matrix_size = test_dofs * trial_dofs;
  const std::size_t trial_size = static_cast<std::size_t>(nq) * rc * trial_dofs;
  const std::size_t qdata_size = static_cast<std::size_t>(nq) * rc * tc;
  if constexpr (rc == 1 && tc == 1) {
    DirectFullEAEntryFunctor<Traits, Output, FixedTrialDofs, FixedTestDofs, FixedNQ>
        entry{nq, test_dofs, trial_dofs, matrices, symmetric, output};
    const auto bytes = (trial_size + static_cast<std::size_t>(nq) * tc * test_dofs +
                        qdata_size) * sizeof(mfem::real_t);
    DirectFullEAWorkFunctor<Traits, Prepared, Output, FixedTrialDofs, FixedTestDofs, FixedNQ>
        kernel{test, weights, trial, prepared, entry};
    LaunchEA(kernel, elements, std::min(256, std::max(matrix_size, nq)), 1, bytes, use_device);
  } else {
    const int action_size = nq * tc * trial_dofs;
    const auto bytes = (trial_size + FullEARowLayout::Size<std::size_t>(test_dofs, nq, tc) +
                        qdata_size + action_size) * sizeof(mfem::real_t);
    FullEAEntryFunctor<Traits, Output, FixedTrialDofs, FixedTestDofs, FixedNQ>
        entry{nq, test_dofs, trial_dofs, matrices, symmetric, output};
    FullEAWorkFunctor<Traits, Prepared, Output, FixedTrialDofs, FixedTestDofs, FixedNQ>
        kernel{test, weights, trial, prepared, entry};
    LaunchEA(kernel, elements, std::min(256, std::max({matrix_size, nq, action_size})),
             1, bytes, use_device);
  }
}

/// Direct scalar EA output. A triangle owner stores both contributions without
/// reading or mirroring the accumulated destination, which may be nonsymmetric.
struct BlfEADirectEntry {
  const int *test_dof_map;
  const int *trial_dof_map;
  mfem::real_t *matrices;
  int test_dofs;
  int trial_dofs;
  bool symmetric;
  bool add;

  MFEM_HOST_DEVICE void Initialize(int) const {}

  MFEM_HOST_DEVICE bool StoresEntry(int test, int trial) const {
    return !symmetric || test <= trial;
  }

  MFEM_HOST_DEVICE void Store(int element, int test, int trial,
                              mfem::real_t value) const {
    const int signed_test = test_dof_map ? test_dof_map[test] : test;
    const int signed_trial = trial_dof_map ? trial_dof_map[trial] : trial;
    const int output_test = signed_test >= 0 ? signed_test : -1 - signed_test;
    const int output_trial = signed_trial >= 0 ? signed_trial : -1 - signed_trial;
    value *= (signed_test >= 0 ? 1.0 : -1.0) *
             (signed_trial >= 0 ? 1.0 : -1.0);
    const int index = output_trial + trial_dofs * (output_test + test_dofs * element);
    if (add) { matrices[index] += value; }
    else { matrices[index] = value; }
  }
  MFEM_HOST_DEVICE void operator()(int element, int test, int trial,
                                   mfem::real_t value) const {
    Store(element, test, trial, value);
    if (symmetric && test != trial) { Store(element, trial, test, value); }
  }
};

/// Accumulate tensor operator terms directly into the requested EA order.
/// Mirroring applies only to each new contribution, preserving asymmetric input.
struct BlfEAAccumulatingEntry {
  const int *test_dof_map;
  const int *trial_dof_map;
  mfem::real_t *matrices;
  int test_dofs, trial_dofs, test_scalar_dofs, trial_scalar_dofs;
  bool symmetric, add;

  MFEM_HOST_DEVICE void Initialize(int element) const {
    if (!add) {
      const int size = test_dofs * trial_dofs;
      MFEM_FOREACH_THREAD(i, x, size) { matrices[i + size * element] = 0.0; }
    }
  }
  MFEM_HOST_DEVICE bool StoresEntry(int test, int trial) const {
    return !symmetric || test <= trial;
  }

  MFEM_HOST_DEVICE void Store(int element, int test, int trial,
                              mfem::real_t value) const {
    const int ts = test % test_scalar_dofs, rs = trial % trial_scalar_dofs;
    const int signed_test = test_dof_map ? test_dof_map[ts] : ts;
    const int signed_trial = trial_dof_map ? trial_dof_map[rs] : rs;
    const int output_test = test / test_scalar_dofs * test_scalar_dofs +
        (signed_test >= 0 ? signed_test : -1 - signed_test);
    const int output_trial = trial / trial_scalar_dofs * trial_scalar_dofs +
        (signed_trial >= 0 ? signed_trial : -1 - signed_trial);
    value *= (signed_test >= 0 ? 1.0 : -1.0) *
             (signed_trial >= 0 ? 1.0 : -1.0);
    matrices[output_trial + trial_dofs * (output_test + test_dofs * element)] += value;
  }
  MFEM_HOST_DEVICE void operator()(int element, int test, int trial,
                                   mfem::real_t value) const {
    Store(element, test, trial, value);
    if (symmetric && test != trial) { Store(element, trial, test, value); }
  }
};

template <class Traits, BlfPAStorage Storage, int SpaceDimensions,
          class Prepared>
void AssembleCompactBilinearQData(int nq, int elements, Prepared prepared,
                                  mfem::real_t *qdata,
                                  const mfem::real_t *weights) {
  using Action = BlfPAAction<Storage, Traits, SpaceDimensions>;
  constexpr int components = Action::Components;
  mfem::forall(nq, elements,
               [prepared, qdata, weights, nq] MFEM_HOST_DEVICE(int point,
                                                              int element) {
    mfem::real_t payload[components];
    if constexpr (Storage == BlfPAStorage::UniformDiagonal) {
      mfem::real_t diagonal[Traits::TrialComponents];
      prepared.AssembleQData(element, point,
          BlfPackedQDataMatrix<Traits::TrialComponents, true>(diagonal));
      payload[0] = diagonal[0];
    } else if constexpr (Storage == BlfPAStorage::Symmetric ||
                  Storage == BlfPAStorage::Diagonal) {
      prepared.AssembleQData(
          element, point,
          BlfPackedQDataMatrix<Traits::TrialComponents,
                              Storage == BlfPAStorage::Diagonal>(payload));
    } else {
      prepared.AssemblePAData(element, point, payload, weights[point]);
    }
    for (int component = 0; component < components; ++component) {
      const int index = point + nq * (component + components * element);
      if constexpr (Storage == BlfPAStorage::Symmetric ||
                    Storage == BlfPAStorage::Diagonal ||
                    Storage == BlfPAStorage::UniformDiagonal) {
        qdata[index] = weights[point] * payload[component];
      } else {
        qdata[index] = payload[component];
      }
    }
  });
}

template <class Traits, class Prepared>
void AssembleDenseBilinearQData(int nq, int elements, Prepared prepared,
                                mfem::real_t *qdata,
                                const mfem::real_t *weights,
                                bool component_major) {
  constexpr int qdata_components = Traits::TrialComponents * Traits::TestComponents;
  if (component_major) {
    // Component-major storage matches tensor contractions: threads for
    // adjacent quadrature points read contiguous matrix entries.
    mfem::forall(nq, elements, [prepared, qdata, weights,
                                nq] MFEM_HOST_DEVICE(int q, int e) {
      mfem::real_t point[qdata_components];
      prepared.AssembleQData(
          e, q,
          BlfQDataMatrix<Traits::TestComponents,
                         Traits::TrialComponents>(point));
      for (int component = 0; component < qdata_components; ++component) {
        qdata[q + nq * (component + qdata_components * e)] =
            point[component] * weights[q];
      }
    });
    return;
  }
  mfem::forall(nq, elements, [prepared, qdata, weights,
                              nq] MFEM_HOST_DEVICE(int q, int e) {
    const int index = q + nq * e;
    auto *point = qdata + qdata_components * index;
    prepared.AssembleQData(
        e, q,
        BlfQDataMatrix<Traits::TestComponents,
                       Traits::TrialComponents>(point));
    for (int component = 0; component < qdata_components; ++component) {
      point[component] *= weights[q];
    }
  });
}

}



template <BlfFieldOperator Operator, mfem::FiniteElement::MapType Map,
          int Components, int VDim>
void
  internal::BlfReferenceBasis<Operator, Map, Components, VDim>::Reset(const mfem::FiniteElement &fe,
        const mfem::IntegrationRule &integration_rule,
        mfem::ElementDofOrdering ordering) {
  const int scalar_dofs = fe.GetDof();
  dofs_ = scalar_dofs * VDim;
  quadrature_points_ = integration_rule.GetNPoints();
  values_.SetSize(dofs_ * Components * quadrature_points_);
  const auto *dof_map = ordering == mfem::ElementDofOrdering::LEXICOGRAPHIC
      ? internal::LexicographicDofMap(fe) : nullptr;
  MFEM_VERIFY(!dof_map || dof_map->Size() == 0 ||
                  dof_map->Size() == scalar_dofs,
              "invalid finite-element dof ordering map");
  mfem::DenseMatrix shape;
  auto *values = values_.HostWrite();
  for (int q = 0; q < quadrature_points_; ++q) {
    internal::CalcReferenceShape<Operator, Map, Components, VDim>(
        fe, integration_rule.IntPoint(q), shape);
    for (int ordered_dof = 0; ordered_dof < dofs_; ++ordered_dof) {
      const int scalar_dof = ordered_dof % scalar_dofs;
      const int signed_native =
          dof_map && dof_map->Size() ? (*dof_map)[scalar_dof] : scalar_dof;
      const int native_dof =
          ordered_dof / scalar_dofs * scalar_dofs +
          (signed_native >= 0 ? signed_native : -1 - signed_native);
      const mfem::real_t sign = signed_native >= 0 ? 1.0 : -1.0;
      for (int component = 0; component < Components; ++component) {
        values[Index(q, component, ordered_dof, quadrature_points_)] =
            sign * shape(native_dof, component);
      }
    }
  }
  values_.UseDevice(true);
}

template <class T>
template <class Entry>
void
  DomainBilinearFormIntegrator<T>::LaunchScalarTensorEA(T &integrator,
                                const mfem::FiniteElementSpace &trial_space,
                                const mfem::FiniteElementSpace &test_space,
                                const mfem::IntegrationRule &integration_rule,
                                Entry add_entry) {
  const auto &trial_fe = *trial_space.GetFE(0);
  const auto &test_fe = *test_space.GetFE(0);
  const auto &trial_map =
      trial_fe.GetDofToQuad(integration_rule, mfem::DofToQuad::TENSOR);
  const auto &test_map =
      test_fe.GetDofToQuad(integration_rule, mfem::DofToQuad::TENSOR);
  const int trial_d1d = trial_map.ndof;
  const int test_d1d = test_map.ndof;
  const int q1d = trial_map.nqpt;
  const int quadrature_points = integration_rule.GetNPoints();
  const int trial_dofs = trial_fe.GetDof() * blf_traits::TrialVDim;
  const int test_dofs = test_fe.GetDof() * blf_traits::TestVDim;
  const int matrix_size = trial_dofs * test_dofs;
  const int element_count = trial_space.GetNE();

  const bool use_device =
      mfem::Device::Allows(mfem::Backend::CUDA | mfem::Backend::HIP |
                           mfem::Backend::RAJA_CUDA | mfem::Backend::RAJA_HIP);
  const auto prepared_qdata = internal::PrepareEAQData(integrator,
      trial_space, test_space, integration_rule, use_device);
  const auto *trial_values = trial_map.B.Read(use_device);
  const auto *trial_derivatives = trial_map.G.Read(use_device);
  const auto *test_values = test_map.B.Read(use_device);
  const auto *test_derivatives = test_map.G.Read(use_device);
  const auto *quadrature_weights =
      integration_rule.GetWeights().Read(use_device);
  const auto sizes = TensorEASizes(trial_d1d, test_d1d, q1d);
  const int staged_trial_size = sizes.staged_trial_size;
  const int staged_test_size = sizes.staged_test_size;
  const int qdata_size = sizes.qdata_size;
  const int stage0_size = sizes.stage0_size;
  const int stage1_size = sizes.stage1_size;
  const int workspace_reals = staged_trial_size + staged_test_size +
                              qdata_size + stage0_size + stage1_size;
  const std::size_t workspace_bytes =
      static_cast<std::size_t>(workspace_reals) * sizeof(mfem::real_t);
  internal::TensorEAWorkFunctor<blf_traits, decltype(prepared_qdata), Entry> kernel{
      test_d1d, trial_d1d, q1d, trial_values, trial_derivatives, test_values,
      test_derivatives, quadrature_weights, prepared_qdata, add_entry};
  const int threads = std::min(256,
      std::max({matrix_size, quadrature_points, stage0_size, stage1_size}));
  internal::LaunchEA(kernel, element_count, threads, 1, workspace_bytes, use_device);

}

template <class T>
template <class Entry>
void DomainBilinearFormIntegrator<T>::LaunchOperatorTensorEA(
      T &integrator, const mfem::FiniteElementSpace &trial_space,
      const mfem::FiniteElementSpace &test_space,
      const mfem::IntegrationRule &integration_rule,
      Entry add_entry) {
  const auto &trial_fe = *trial_space.GetFE(0);
  const auto &test_fe = *test_space.GetFE(0);
  const auto &trial_closed =
      trial_fe.GetDofToQuad(integration_rule, mfem::DofToQuad::TENSOR);
  const auto &test_closed =
      test_fe.GetDofToQuad(integration_rule, mfem::DofToQuad::TENSOR);
  const mfem::DofToQuad *trial_open_ptr = &trial_closed;
  const mfem::DofToQuad *test_open_ptr = &test_closed;
  if constexpr (internal::IsVectorTensorMap(blf_traits::trial_type)) {
    const auto *trial_vector =
        dynamic_cast<const mfem::VectorTensorFiniteElement *>(&trial_fe);
    MFEM_VERIFY(trial_vector, "missing vector tensor trial element");
    trial_open_ptr = &trial_vector->GetDofToQuadOpen(integration_rule,
                                                     mfem::DofToQuad::TENSOR);
  }
  if constexpr (internal::IsVectorTensorMap(blf_traits::test_type)) {
    const auto *test_vector =
        dynamic_cast<const mfem::VectorTensorFiniteElement *>(&test_fe);
    MFEM_VERIFY(test_vector, "missing vector tensor test element");
    test_open_ptr = &test_vector->GetDofToQuadOpen(integration_rule,
                                                   mfem::DofToQuad::TENSOR);
  }
  const auto &trial_open = *trial_open_ptr;
  const auto &test_open = *test_open_ptr;
  const int trial_d1d = trial_closed.ndof;
  const int test_d1d = test_closed.ndof;
  const int q1d = trial_closed.nqpt;
  const int nq = integration_rule.GetNPoints();
  const int trial_dofs = trial_fe.GetDof() * blf_traits::TrialVDim;
  const int test_dofs = test_fe.GetDof() * blf_traits::TestVDim;
  const int matrix_size = trial_dofs * test_dofs;
  const int elements = trial_space.GetNE();

  const bool use_device =
      mfem::Device::Allows(mfem::Backend::CUDA | mfem::Backend::HIP |
                           mfem::Backend::RAJA_CUDA | mfem::Backend::RAJA_HIP);
  const auto prepared = internal::PrepareEAQData(integrator, trial_space, test_space,
                                                integration_rule, use_device);
  const auto *weights = integration_rule.GetWeights().Read(use_device);
  const auto *trial_closed_values = trial_closed.B.Read(use_device);
  const auto *trial_closed_derivatives = trial_closed.G.Read(use_device);
  const auto *trial_open_values = trial_open.B.Read(use_device);
  const auto *test_closed_values = test_closed.B.Read(use_device);
  const auto *test_closed_derivatives = test_closed.G.Read(use_device);
  const auto *test_open_values = test_open.B.Read(use_device);
  const auto sizes = OperatorTensorEASizes(trial_d1d, test_d1d, q1d);
  const int qdata_size = sizes.qdata_size;
  const int stage0_size = sizes.stage0_size;
  const int stage1_size = sizes.stage1_size;
  const int workspace_reals = qdata_size + stage0_size + stage1_size;
  const std::size_t workspace_bytes =
      static_cast<std::size_t>(workspace_reals) * sizeof(mfem::real_t);
  OperatorTensorEAWorkFunctor<decltype(prepared), decltype(add_entry)> kernel{
      test_d1d, trial_d1d, q1d,
      weights, test_closed_derivatives, test_closed_values, test_open_values,
      trial_closed_derivatives, trial_closed_values, trial_open_values,
      prepared, add_entry};

  constexpr int launch_bound = 256;
  const int threads = std::min(
      launch_bound, std::max({matrix_size, nq, stage0_size, stage1_size}));
  internal::LaunchEA(kernel, elements, threads, 1, workspace_bytes, use_device);
}

template <class T>
template <int TrialD1D, int TestD1D, int Q1D>
void DomainBilinearFormIntegrator<T>::AssembleFusedTensorEA(
    T &integrator, const mfem::FiniteElementSpace &trial_space,
    const mfem::FiniteElementSpace &test_space,
    const mfem::IntegrationRule &rule, mfem::Vector &emat,
    bool add, bool same_space_interface) {
  static_assert(blf_traits::TrialComponents == 1 &&
                blf_traits::TestComponents == 1 &&
                blf_traits::trial_operator == BlfFieldOperator::Value &&
                blf_traits::test_operator == BlfFieldOperator::Value,
                "direct tensor EA requires scalar value/value fields");
  const auto &trial_fe = *trial_space.GetFE(0);
  const auto &test_fe = *test_space.GetFE(0);
  const auto &trial_map = trial_fe.GetDofToQuad(rule, mfem::DofToQuad::TENSOR);
  const auto &test_map = test_fe.GetDofToQuad(rule, mfem::DofToQuad::TENSOR);
  const int trial_d1d = TrialD1D ? TrialD1D : trial_map.ndof;
  const int test_d1d = TestD1D ? TestD1D : test_map.ndof;
  const int q1d = Q1D ? Q1D : trial_map.nqpt;
  MFEM_VERIFY(trial_d1d == trial_map.ndof && test_d1d == test_map.ndof &&
                  q1d == trial_map.nqpt && q1d == test_map.nqpt,
              "registered EA kernel does not match the basis sizes");
  const int trial_dofs = trial_fe.GetDof();
  const int test_dofs = test_fe.GetDof();
  const int elements = trial_space.GetNE();
  const int matrix_size = trial_dofs * test_dofs;
  const int size = elements * matrix_size;
  const bool use_device =
      mfem::Device::Allows(mfem::Backend::CUDA | mfem::Backend::HIP |
                           mfem::Backend::RAJA_CUDA | mfem::Backend::RAJA_HIP);
  auto *matrices = internal::PrepareEAOutput(emat, size, add, use_device);
  // EA has no dependency on the PA cache: coefficients and geometry are
  // refreshed here, then weighted qdata is formed inside the contraction block.
  const auto prepared = internal::PrepareEAQData(integrator, trial_space,
                                                 test_space, rule, use_device);
  const internal::BlfEADirectEntry entry{
      internal::ReadEAOutputDofMap(test_space, same_space_interface, use_device, true),
      internal::ReadEAOutputDofMap(trial_space, same_space_interface, use_device, true), matrices,
      test_dofs, trial_dofs,
      internal::HasSymmetricEA<T> && &trial_space == &test_space, add};
  const auto sizes = TensorEASizes(trial_d1d, test_d1d, q1d);
  const int workspace_reals = sizes.staged_trial_size + sizes.staged_test_size +
      sizes.qdata_size + sizes.stage0_size + sizes.stage1_size;
  const int batch = matrix_size <= 256 && elements % 4 == 0 &&
      elements >= forall_nested_max_concurrent_blocks() &&
      4 * workspace_reals * sizeof(mfem::real_t) <= forall_nested_shared_memory_limit
      ? 4 : 1;
  internal::TensorEAWorkFunctor<blf_traits, decltype(prepared), decltype(entry),
                              TrialD1D, Q1D, TestD1D> kernel{
      test_d1d, trial_d1d, q1d, trial_map.B.Read(use_device), nullptr,
      test_map.B.Read(use_device), nullptr, rule.GetWeights().Read(use_device),
      prepared, entry, batch};
  internal::BatchedTensorEAWorkFunctor<decltype(kernel)> batched{
      kernel, batch, workspace_reals};
  const int threads = std::min(256 / batch,
      std::max({matrix_size, sizes.quadrature_points, sizes.stage0_size, sizes.stage1_size}));
  internal::LaunchEA(batched, elements / batch, threads, batch,
                     static_cast<std::size_t>(batch) * workspace_reals * sizeof(mfem::real_t),
                     use_device);
}

template <class T>
template <int TrialD1D, int TestD1D, int Q1D>
typename DomainBilinearFormIntegrator<T>::AssembleEATensorKernelType
DomainBilinearFormIntegrator<T>::AssembleEATensorKernels::Kernel() {
  return &DomainBilinearFormIntegrator<T>::template AssembleFusedTensorEA<
      TrialD1D, TestD1D, Q1D>;
}

template <class T>
typename DomainBilinearFormIntegrator<T>::AssembleEATensorKernelType
DomainBilinearFormIntegrator<T>::AssembleEATensorKernels::Fallback(int, int, int) {
  return &DomainBilinearFormIntegrator<T>::template AssembleFusedTensorEA<0, 0, 0>;
}

template <class T>
template <int TrialDofs, int TestDofs, int NQ>
void DomainBilinearFormIntegrator<T>::AssembleFusedFullEA(
    T &integrator, const mfem::FiniteElementSpace &trial_space,
    const mfem::FiniteElementSpace &test_space,
    const mfem::IntegrationRule &rule, mfem::Vector &emat,
    bool add, bool same_space_interface) {
  const auto &trial_fe = *trial_space.GetFE(0);
  const auto &test_fe = *test_space.GetFE(0);
  const int trial_dofs = TrialDofs ? TrialDofs : trial_fe.GetDof() * blf_traits::TrialVDim;
  const int test_dofs = TestDofs ? TestDofs : test_fe.GetDof() * blf_traits::TestVDim;
  const int nq = NQ ? NQ : rule.GetNPoints();
  MFEM_VERIFY(trial_dofs == trial_fe.GetDof() * blf_traits::TrialVDim &&
                  test_dofs == test_fe.GetDof() * blf_traits::TestVDim && nq == rule.GetNPoints(),
              "registered full EA kernel does not match the basis sizes");
  const int elements = trial_space.GetNE();
  const int size = elements * trial_dofs * test_dofs;
  const bool use_device =
      mfem::Device::Allows(mfem::Backend::CUDA | mfem::Backend::HIP |
                           mfem::Backend::RAJA_CUDA | mfem::Backend::RAJA_HIP);
  auto *matrices = internal::PrepareEAOutput(emat, size, add, use_device);
  TrialBasis trial_basis(trial_fe, rule);
  TestBasis test_basis(test_fe, rule);
  const auto prepared = internal::PrepareEAQData(integrator, trial_space, test_space, rule, use_device);
  const internal::DirectFullEAOutput output{
      internal::ReadEAOutputDofMap(test_space, same_space_interface, use_device, false),
      internal::ReadEAOutputDofMap(trial_space, same_space_interface, use_device, false),
      test_fe.GetDof(), trial_fe.GetDof(), add};
  internal::LaunchFullEA<blf_traits, decltype(prepared), decltype(output), TrialDofs, TestDofs, NQ>(
      elements, trial_dofs, test_dofs, nq, trial_basis.Read(use_device), test_basis.Read(use_device),
      rule.GetWeights().Read(use_device), prepared,
      matrices,
      internal::HasSymmetricEA<T> && &trial_space == &test_space, output, use_device);
}

template <class T>
template <int TrialDofs, int TestDofs, int NQ>
typename DomainBilinearFormIntegrator<T>::AssembleEAFullKernelType
DomainBilinearFormIntegrator<T>::AssembleEAFullKernels::Kernel() {
  return &DomainBilinearFormIntegrator<T>::template AssembleFusedFullEA<TrialDofs, TestDofs, NQ>;
}

template <class T>
typename DomainBilinearFormIntegrator<T>::AssembleEAFullKernelType
DomainBilinearFormIntegrator<T>::AssembleEAFullKernels::Fallback(int, int, int) {
  return &DomainBilinearFormIntegrator<T>::template AssembleFusedFullEA<0, 0, 0>;
}

template <class T>
void DomainBilinearFormIntegrator<T>::AssembleEAImpl(
    const mfem::FiniteElementSpace &trial_space,
    const mfem::FiniteElementSpace &test_space, mfem::Vector &emat,
    bool add, bool same_space_interface) {
  const auto &integration_rule = AssemblyRule();
  internal::VerifyEAElementSpaces<blf_traits>(trial_space, test_space);
  const int elements = trial_space.GetNE();
  if (elements == 0) {
    if (!add) { emat.SetSize(0); }
    MFEM_VERIFY(emat.Size() == 0, "existing element-assembly vector has the wrong size");
    return;
  }
  const auto &trial_fe = *trial_space.GetFE(0);
  const auto &test_fe = *test_space.GetFE(0);
  const bool supports = SupportsTensorProduct(trial_fe, test_fe, integration_rule);
  MFEM_VERIFY(tensor_product_mode_ != BlfTensorProductMode::Force || supports,
              "forced tensor-product EA is unsupported for these elements, "
              "operators, or quadrature rule");
  const bool use_tensor = supports && tensor_product_mode_ != BlfTensorProductMode::Disable &&
      (tensor_product_mode_ == BlfTensorProductMode::Force ||
       WithinTensorOptimizationLimits(trial_fe, test_fe, integration_rule, tensor_product_limits_));
  if (!use_tensor) {
    AssembleEAFullKernels::Run(trial_fe.GetDof() * blf_traits::TrialVDim,
        test_fe.GetDof() * blf_traits::TestVDim, integration_rule.GetNPoints(),
        integrator_, trial_space, test_space, integration_rule, emat, add, same_space_interface);
    return;
  }
  if constexpr (UsesScalarMassTensorEA) {
    const auto &trial_map = trial_fe.GetDofToQuad(integration_rule, mfem::DofToQuad::TENSOR);
    const auto &test_map = test_fe.GetDofToQuad(integration_rule, mfem::DofToQuad::TENSOR);
    AssembleEATensorKernels::Run(trial_map.ndof, test_map.ndof, trial_map.nqpt,
        integrator_, trial_space, test_space, integration_rule, emat, add, same_space_interface);
  } else {
    const int trial_dofs = trial_fe.GetDof() * blf_traits::TrialVDim;
    const int test_dofs = test_fe.GetDof() * blf_traits::TestVDim;
    const bool use_device =
        mfem::Device::Allows(mfem::Backend::CUDA | mfem::Backend::HIP |
                             mfem::Backend::RAJA_CUDA | mfem::Backend::RAJA_HIP);
    const internal::BlfEAAccumulatingEntry entry{
        internal::ReadEAOutputDofMap(test_space, same_space_interface, use_device, true),
        internal::ReadEAOutputDofMap(trial_space, same_space_interface, use_device, true),
        internal::PrepareEAOutput(emat, elements * trial_dofs * test_dofs, add, use_device),
        test_dofs, trial_dofs, test_fe.GetDof(), trial_fe.GetDof(),
        !UsesOperatorTensorEA && internal::HasSymmetricEA<T> && &trial_space == &test_space,
        add};
    LaunchTensorEA(integrator_, trial_space, test_space, integration_rule, entry);
  }
}

template <class T>
void DomainBilinearFormIntegrator<T>::AssembleElementMatrix2Impl(
    const mfem::FiniteElement &trial_fe, const mfem::FiniteElement &test_fe,
    mfem::ElementTransformation &transformation, mfem::DenseMatrix &element_matrix) {
  const auto &integration_rule = AssemblyRule();
  static_assert(internal::BlfHostQDataAssembler<T>,
                "single-element assembly requires "
                "AssembleQDataHost(ElementTransformation &, const "
                "IntegrationPoint &, DenseMatrix &)");
  VerifyElement(trial_fe, blf_traits::trial_type, "trial");
  VerifyElement(test_fe, blf_traits::test_type, "test");
  MFEM_VERIFY(transformation.GetDimension() == blf_traits::Dims,
              "element transformation has the wrong reference dimension");
  MFEM_VERIFY(transformation.GetSpaceDim() >= blf_traits::Dims &&
                  transformation.GetSpaceDim() <= 3,
              "element transformation has an invalid physical dimension");

  constexpr int trial_components = blf_traits::TrialComponents;
  constexpr int test_components = blf_traits::TestComponents;
  const int trial_dofs = trial_fe.GetDof() * blf_traits::TrialVDim;
  const int test_dofs = test_fe.GetDof() * blf_traits::TestVDim;
  mfem::DenseMatrix trial_shape(trial_dofs, trial_components);
  mfem::DenseMatrix test_shape(test_dofs, test_components);
  mfem::DenseMatrix qdata(test_components, trial_components);
  mfem::DenseMatrix test_qdata(test_dofs, trial_components);

  element_matrix.SetSize(test_dofs, trial_dofs);
  element_matrix = 0.0;
  for (int q = 0; q < integration_rule.GetNPoints(); ++q) {
    const auto &ip = integration_rule.IntPoint(q);
    transformation.SetIntPoint(&ip);
    internal::CalcReferenceShape<blf_traits::TrialBasisOperator,
                                 blf_traits::trial_type, trial_components,
                                 blf_traits::TrialVDim>(trial_fe, ip,
                                                        trial_shape);
    internal::CalcReferenceShape<blf_traits::TestBasisOperator,
                                 blf_traits::test_type, test_components,
                                 blf_traits::TestVDim>(test_fe, ip,
                                                       test_shape);

    qdata.SetSize(test_components, trial_components);
    qdata = 0.0;
    integrator_.AssembleQDataHost(transformation, ip, qdata);
    MFEM_VERIFY(qdata.Height() == test_components &&
                    qdata.Width() == trial_components,
                "AssembleQData changed the quadrature-tensor dimensions");
    qdata *= ip.weight;

    mfem::Mult(test_shape, qdata, test_qdata);
    mfem::AddMultABt(test_qdata, trial_shape, element_matrix);
  }
}

template <class T>
template <BlfPAStorage Storage, int SpaceDimensions>
void DomainBilinearFormIntegrator<T>::AssembleCompactPA(const mfem::FiniteElementSpace &trial_space,
                          const mfem::FiniteElementSpace &test_space,
                          bool use_device) {
  const auto &integration_rule = AssemblyRule();
  const int nq = quadrature_points_;
  constexpr int components =
      internal::BlfPAAction<Storage, blf_traits, SpaceDimensions>::Components;
  qdata_.SetSize(elements_ * nq * components,
      pa_mt == mfem::MemoryType::DEFAULT ? mfem::Device::GetDeviceMemoryType() : pa_mt);
  qdata_.UseDevice(true);
  auto *qdata = qdata_.Write(use_device);
  const auto *weights = integration_rule.GetWeights().Read(use_device);
  if constexpr (Storage == BlfPAStorage::Symmetric ||
                Storage == BlfPAStorage::Diagonal ||
                Storage == BlfPAStorage::UniformDiagonal) {
    const auto prepared = integrator_.PrepareQData(
        trial_space, test_space, integration_rule, use_device);
    internal::AssembleCompactBilinearQData<blf_traits, Storage, SpaceDimensions>(
        nq, elements_, prepared, qdata, weights);
  } else {
    const auto prepared = integrator_.PreparePAData(
        trial_space, test_space, integration_rule, use_device);
    internal::AssembleCompactBilinearQData<blf_traits, Storage, SpaceDimensions>(
        nq, elements_, prepared, qdata, weights);
  }
}

template <class T>
void DomainBilinearFormIntegrator<T>::Assemble(const mfem::FiniteElementSpace &trial_space,
                const mfem::FiniteElementSpace &test_space,
                bool same_space_interface) {
  const auto &integration_rule = AssemblyRule();
  MFEM_VERIFY(trial_space.GetVDim() == blf_traits::TrialVDim &&
                  test_space.GetVDim() == blf_traits::TestVDim,
              "finite-element space vdim does not match the operation");
  MFEM_VERIFY(trial_space.GetMesh() == test_space.GetMesh(),
              "trial and test spaces must use the same mesh");
  MFEM_VERIFY(trial_space.GetNE() == test_space.GetNE(),
              "trial and test spaces have different element counts");
  const auto *trial_fe = trial_space.GetTypicalFE();
  const auto *test_fe = test_space.GetTypicalFE();
  MFEM_VERIFY(trial_fe && test_fe,
              "finite-element space returned a null typical element");
  VerifyElement(*trial_fe, blf_traits::trial_type, "trial");
  VerifyElement(*test_fe, blf_traits::test_type, "test");
  elements_ = trial_space.GetNE();
  same_space_ = same_space_interface;
  trial_dofs_ = trial_fe->GetDof() * blf_traits::TrialVDim;
  test_dofs_ = test_fe->GetDof() * blf_traits::TestVDim;
  quadrature_points_ = integration_rule.GetNPoints();
  space_dimensions_ = trial_space.GetMesh()->SpaceDimension();

  const bool supports_tensor =
      SupportsTensorProduct(*trial_fe, *test_fe, integration_rule);
  MFEM_VERIFY(tensor_product_mode_ != BlfTensorProductMode::Force ||
                  supports_tensor,
              "forced tensor-product partial assembly is unsupported for "
              "these elements, operators, or quadrature rule");
  if (elements_ == 0) {
    kernel_ = Kernel::Full;
    tensor_uses_full_basis_ = false;
    trial_maps_ = test_maps_ = nullptr;
    trial_open_maps_ = test_open_maps_ = nullptr;
    trial_basis_.reset();
    test_basis_.reset();
    qdata_.SetSize(0);
    workspace_.SetSize(0);
    return;
  }
  if (supports_tensor) {
    trial_maps_ =
        &trial_fe->GetDofToQuad(integration_rule, mfem::DofToQuad::TENSOR);
    test_maps_ =
        &test_fe->GetDofToQuad(integration_rule, mfem::DofToQuad::TENSOR);
    if constexpr (internal::IsVectorTensorMap(blf_traits::trial_type)) {
      const auto *trial_vector =
          dynamic_cast<const mfem::VectorTensorFiniteElement *>(trial_fe);
      MFEM_VERIFY(trial_vector, "missing vector tensor trial element");
      trial_open_maps_ = &trial_vector->GetDofToQuadOpen(
          integration_rule, mfem::DofToQuad::TENSOR);
    } else {
      trial_open_maps_ = trial_maps_;
    }
    if constexpr (internal::IsVectorTensorMap(blf_traits::test_type)) {
      const auto *test_vector =
          dynamic_cast<const mfem::VectorTensorFiniteElement *>(test_fe);
      MFEM_VERIFY(test_vector, "missing vector tensor test element");
      test_open_maps_ = &test_vector->GetDofToQuadOpen(
          integration_rule, mfem::DofToQuad::TENSOR);
    } else {
      test_open_maps_ = test_maps_;
    }
  } else {
    trial_maps_ = test_maps_ = nullptr;
    trial_open_maps_ = test_open_maps_ = nullptr;
  }
  const bool use_tensor =
      supports_tensor &&
      (tensor_product_mode_ == BlfTensorProductMode::Force ||
       (tensor_product_mode_ == BlfTensorProductMode::Auto &&
        WithinTensorOptimizationLimits(*trial_maps_, *test_maps_)));
  kernel_ = use_tensor ? Kernel::Tensor : Kernel::Full;

  constexpr int max_full_tensor_basis_reals = 1024;
  // At order one, direct contraction with a cached full basis is cheaper
  // than synchronizing between the separable terms of curl-curl and
  // div-div. The closed/open map sizes identify the order-one tensor basis
  // for both the ND and RT families (and avoid relying on collection names).
  const bool order_one_vector_basis = trial_maps_ && trial_open_maps_ &&
                                      trial_maps_->ndof == 2 &&
                                      trial_open_maps_->ndof == 1;
  tensor_uses_full_basis_ =
      mfem::Device::Allows(mfem::Backend::CUDA | mfem::Backend::HIP |
                           mfem::Backend::RAJA_CUDA | mfem::Backend::RAJA_HIP) &&
      kernel_ == Kernel::Tensor && (is_hcurl_curl_curl || is_hdiv_div_div) &&
      same_space_ && order_one_vector_basis &&
      quadrature_points_ *
              std::max(trial_dofs_ * blf_traits::TrialComponents,
                       test_dofs_ * blf_traits::TestComponents) <=
          max_full_tensor_basis_reals;

  if (kernel_ == Kernel::Full || tensor_uses_full_basis_) {
    const auto trial_ordering = same_space_interface
                                    ? mfem::GetEVectorOrdering(trial_space)
                                    : mfem::ElementDofOrdering::LEXICOGRAPHIC;
    const auto test_ordering = same_space_interface
                                   ? mfem::GetEVectorOrdering(test_space)
                                   : mfem::ElementDofOrdering::LEXICOGRAPHIC;
    trial_basis_ = std::make_unique<TrialBasis>(*trial_fe, integration_rule,
                                                trial_ordering);
    test_basis_ = std::make_unique<TestBasis>(*test_fe, integration_rule,
                                              test_ordering);
  } else {
    trial_basis_.reset();
    test_basis_.reset();
  }

  const bool use_device =
      mfem::Device::Allows(mfem::Backend::CUDA | mfem::Backend::HIP |
                           mfem::Backend::RAJA_CUDA | mfem::Backend::RAJA_HIP);
  WithPALayout([this, &trial_space, &test_space, &integration_rule,
                use_device]<BlfPAStorage Storage, int SpaceDimensions>() {
    if constexpr (Storage != BlfPAStorage::Dense) {
      AssembleCompactPA<Storage, SpaceDimensions>(trial_space, test_space, use_device);
    } else {
      const auto prepared = integrator_.PrepareQData(
          trial_space, test_space, integration_rule, use_device);
      const auto *weights = integration_rule.GetWeights().Read(use_device);
      constexpr int qdata_components =
          blf_traits::TrialComponents * blf_traits::TestComponents;
      qdata_.SetSize(elements_ * quadrature_points_ * qdata_components,
          pa_mt == mfem::MemoryType::DEFAULT ? mfem::Device::GetDeviceMemoryType() : pa_mt);
      qdata_.UseDevice(true);
      auto *qdata = qdata_.Write(use_device);
      const int nq = quadrature_points_;
      internal::AssembleDenseBilinearQData<blf_traits>(
          nq, elements_, prepared, qdata, weights, UsesComponentMajorQData());
    }
  });
}

} // namespace mfem

#endif
