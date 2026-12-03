#ifndef LINEARINTEGS_IMPL_HPP
#define LINEARINTEGS_IMPL_HPP

#include "lininteg_operator.hpp"
#include "bilinearintegs_impl.hpp"

#include <type_traits>

namespace mfem {

namespace internal {

template <class T> struct LfIntegratorTraits {
  constexpr static int Dims = T::Dims;
  constexpr static auto test_operator = T::test_operator;
  constexpr static auto test_type = T::test_type;
  constexpr static int TestVDim = ExtractTestVDim<T>();
  constexpr static bool TestOutOfPlane = ExtractTestOutOfPlane<T>();
  using TestField = BlfFieldDescriptor<Dims, test_operator, test_type,
                                       TestVDim, TestOutOfPlane>;
  constexpr static auto TestBasisOperator = TestField::BasisOperator;
  constexpr static int TestComponents = TestField::Components;

  static_assert(Dims >= 1 && Dims <= 3);
  static_assert(IsValidFieldOperator(test_operator, test_type, TestVDim,
                                    TestOutOfPlane));
  static_assert(!IsReducedVectorMap(test_type));
};

template <class Traits>
struct LfStoredQData {
  const mfem::real_t *data;
  int nq;

  MFEM_HOST_DEVICE mfem::real_t Value(int element, int point, int channel) const {
    return data[point + nq * (channel + Traits::TestComponents * element)];
  }
};

template <class Traits, class PreparedQData> struct LfMatrixFreeQData {
  PreparedQData prepared;
  const mfem::real_t *weights;

  MFEM_HOST_DEVICE void Evaluate(int element, int point, mfem::real_t *values) const {
    prepared.AssembleQData(element, point, values);
    for (int channel = 0; channel < Traits::TestComponents; ++channel) {
      values[channel] *= weights[point];
    }
  }

  MFEM_HOST_DEVICE mfem::real_t Value(int element, int point, int channel) const {
    mfem::real_t values[Traits::TestComponents] = {};
    Evaluate(element, point, values);
    return values[channel];
  }
};

template <class Traits, class QData> struct LfTensorAssembleFunctor {
  const mfem::real_t *closed_basis;
  const mfem::real_t *open_basis;
  const mfem::real_t *gradient_basis;
  QData qdata;
  const int *markers;
  const int *dof_map;
  mfem::real_t *output;
  int d1d, o1d, q1d, scalar_dofs, dofs, buffer_size;

  MFEM_HOST_DEVICE void operator()(int begin, int end, char *workspace) const {
    auto *buffer0 = reinterpret_cast<mfem::real_t *>(workspace);
    auto *buffer1 = buffer0 + buffer_size;
    for (int element = begin; element < end; ++element) {
      if (markers && !markers[element]) { continue; }
      for (int channel = 0; channel < Traits::TestComponents; ++channel) {
        constexpr bool scalar = internal::IsScalarMap(Traits::test_type);
        constexpr auto basis_operator = Traits::TestBasisOperator;
        constexpr int terms = scalar ? 1 : internal::TensorOperatorTermCount(
            basis_operator, Traits::Dims);
        for (int term_index = 0; term_index < terms; ++term_index) {
          internal::BlfTensorOperatorTerm term;
          if constexpr (scalar) {
            if constexpr (basis_operator == BlfFieldOperator::Gradient) {
              term = {channel / Traits::Dims, channel % Traits::Dims, 1.0};
            } else {
              term = {channel, -1, 1.0};
            }
          } else {
            term = internal::TensorOperatorTerm(basis_operator, Traits::Dims,
                                                 channel, term_index);
          }
          int axis_dofs[3] = {1, 1, 1};
          int component_dofs = 1;
          for (int axis = 0; axis < Traits::Dims; ++axis) {
            axis_dofs[axis] = internal::TensorFieldUsesClosedMap(
                Traits::test_type, term.field_component, axis) ? d1d : o1d;
            component_dofs *= axis_dofs[axis];
          }
          const mfem::real_t *source = nullptr;
          int preceding = 1;
          int following = internal::TensorIntPow(q1d, Traits::Dims - 1);
          for (int axis = 0; axis < Traits::Dims; ++axis) {
            const bool closed = internal::TensorFieldUsesClosedMap(
                Traits::test_type, term.field_component, axis);
            const auto *basis = term.derivative_dimension == axis
                                    ? gradient_basis
                                    : closed ? closed_basis : open_basis;
            const int nd = axis_dofs[axis];
            const int count = preceding * nd * following;
            auto *destination = axis % 2 == 0 ? buffer0 : buffer1;
            MFEM_FOREACH_THREAD(index, x, count) {
              const int before = index % preceding;
              const int dof = (index / preceding) % nd;
              const int after = index / (preceding * nd);
              mfem::real_t value = 0.0;
              for (int point = 0; point < q1d; ++point) {
                const int source_point = before + preceding * (point + q1d * after);
                value += basis[point + q1d * dof] *
                         (axis == 0 ? qdata.Value(element, source_point, channel)
                                    : source[source_point]);
              }
              if (axis + 1 == Traits::Dims) {
                const int lex_dof = term.field_component * component_dofs + index;
                const int field_offset = scalar ? (lex_dof / scalar_dofs) * scalar_dofs : 0;
                const int local_dof = scalar ? lex_dof % scalar_dofs : lex_dof;
                const int signed_dof = dof_map ? dof_map[local_dof] : local_dof;
                const int native_dof = signed_dof < 0 ? -1 - signed_dof : signed_dof;
                output[native_dof + field_offset + dofs * element] +=
                    (signed_dof < 0 ? -term.sign : term.sign) * value;
              } else {
                destination[index] = value;
              }
            }
            MFEM_SYNC_THREAD;
            source = destination;
            preceding *= nd;
            if (axis + 1 < Traits::Dims) { following /= q1d; }
          }
        }
      }
    }
  }
};

template <class Traits, class Prepared>
void AssembleLinearQData(int nq, int elements, const int *active,
                          Prepared prepared, mfem::real_t *data,
                          const mfem::real_t *weights) {
  mfem::forall(nq, elements, [active, prepared, data, weights,
                             nq] MFEM_HOST_DEVICE(int point, int index) {
    if (active && !active[index]) { return; }
    mfem::real_t values[Traits::TestComponents];
    prepared.AssembleQData(index, point, values);
    for (int channel = 0; channel < Traits::TestComponents; ++channel) {
      data[point + nq * (channel + Traits::TestComponents * index)] =
          weights[point] * values[channel];
    }
  });
}

template <bool MatrixFree, class Traits, class TestBasis, class QData>
void AssembleLinearFull(int dofs, int elements, int nq, const int *active,
                         QData qdata, const mfem::real_t *basis,
                         mfem::real_t *values) {
  mfem::forall(dofs, elements, [active, qdata, basis, values, nq,
                               dofs] MFEM_HOST_DEVICE(int dof, int index) {
    if (active && !active[index]) { return; }
    mfem::real_t value = 0.0;
    if constexpr (MatrixFree) {
      for (int point = 0; point < nq; ++point) {
        mfem::real_t point_values[Traits::TestComponents] = {};
        qdata.Evaluate(index, point, point_values);
        for (int channel = 0; channel < Traits::TestComponents; ++channel) {
          value += TestBasis::Eval(basis, point, channel, dof, nq) *
                   point_values[channel];
        }
      }
    } else {
      for (int channel = 0; channel < Traits::TestComponents; ++channel) {
        for (int point = 0; point < nq; ++point) {
          value += TestBasis::Eval(basis, point, channel, dof, nq) *
                   qdata.Value(index, point, channel);
        }
      }
    }
    values[dof + dofs * index] += value;
  });
}

}

} // namespace mfem

#endif
