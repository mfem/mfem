// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>
#include <type_traits>
#include <numeric>
#include <iomanip>
#include <typeindex>

#include "../../general/communication.hpp"

#ifdef MFEM_USE_MPI
#include "../fe/fe_base.hpp"
#include "../fespace.hpp"
#include "../pfespace.hpp"
#include "../quadinterpolator.hpp"

#include "../../general/forall.hpp"
#include "../../general/scan.hpp"
#include "../../linalg/dtensor.hpp"
#include "../../mesh/mesh.hpp"

#include "fielddescriptor.hpp"
#include "fieldoperator.hpp"
#include "parameterspace.hpp"
#include "tuple.hpp"

namespace mfem::future
{

/// Number of points along one axis of a tensor-product set: given `total`
/// points spread over `dim` dimensions, returns the rounded `dim`-th root,
/// round(total^(1/dim)). Only valid when `total` is a perfect cube, e.g. q1d
/// from a tensor quadrature rule. ND/RT dofs are not: use DofToQuadMap::D1D().
MFEM_HOST_DEVICE inline int tensor_1d_size(int total, int dim)
{
   if (dim <= 0) { return 0; }
   return static_cast<int>(std::floor(
                              std::pow(static_cast<real_t>(total),
                                       1.0 / static_cast<real_t>(dim)) + 0.5));
}

template<typename... Ts>
constexpr auto to_array(const std::tuple<Ts...>& tuple)
{
   constexpr auto get_array = [](const Ts&... x)
   {
      return std::array<std::common_type_t<Ts...>, sizeof...(Ts)> { x... };
   };
   return std::apply(get_array, tuple);
}

template<typename T, T... values>
constexpr std::array<T, sizeof...(values)> to_array(
   std::integer_sequence<T, values...>)
{
   return {{values...}};
}

namespace detail
{

inline void SyncLVectorAliasMemory(
   const MultiVector &x,
   const std::vector<Vector *> &x_l)
{
   MFEM_ASSERT(x.NumBlocks() == static_cast<int>(x_l.size()),
               "error " << x.NumBlocks() << " vs " << x_l.size());
   for (int i = 0; i < x.NumBlocks(); i++)
   {
      if (x_l[i] != nullptr && x_l[i]->Size() == x[i].Size())
      {
         x[i].SyncMemory(*x_l[i]);
      }
   }
}

inline void SyncLVectorAliasMemory(
   const BlockVector &x,
   const std::vector<Vector *> &x_l)
{
   MFEM_ASSERT(x.NumBlocks() == static_cast<int>(x_l.size()),
               "error " << x.NumBlocks() << " vs " << x_l.size());
   for (int i = 0; i < x.NumBlocks(); i++)
   {
      if (x_l[i] != nullptr && x_l[i]->Size() == x.GetBlock(i).Size())
      {
         x.GetBlock(i).SyncMemory(*x_l[i]);
      }
   }
}

// Delete each owned Vector pointer at most once, then clear the slots.
inline void DeleteOwnedVectorPointersImpl(std::vector<Vector *> &deleted,
                                          std::vector<Vector *> &vectors)
{
   for (auto *&v : vectors)
   {
      if (v != nullptr &&
          std::find(deleted.begin(), deleted.end(), v) == deleted.end())
      {
         deleted.push_back(v);
         delete v;
      }
      v = nullptr;
   }
}

// Clean up Vector pointer groups that may contain aliases across groups.
template <typename... vector_groups_t>
inline void DeleteOwnedVectorPointers(vector_groups_t &... vector_groups)
{
   std::vector<Vector *> deleted;
   (DeleteOwnedVectorPointersImpl(deleted, vector_groups), ...);
}

template <typename lambda, std::size_t... i>
MFEM_FORCE_INLINE MFEM_HOST_DEVICE constexpr void
for_constexpr(lambda&& f,
              std::integral_constant<std::size_t, i>... Is)
{
   f(Is...);
}


template <std::size_t... n, typename lambda, typename... arg_types>
MFEM_FORCE_INLINE MFEM_HOST_DEVICE constexpr void
for_constexpr(lambda&& f,
              std::integer_sequence<std::size_t, n...>,
              arg_types... args)
{
   (detail::for_constexpr(f, args...,
                          std::integral_constant<std::size_t,n> {}), ...);
}

}  // namespace detail

template <typename lambda, std::size_t... i>
MFEM_FORCE_INLINE MFEM_HOST_DEVICE constexpr void
for_constexpr(lambda&& f,
              std::integer_sequence<std::size_t, i ... >)
{
   (f(std::integral_constant<std::size_t, i> {}), ...);
}

template <typename lambda>
MFEM_FORCE_INLINE MFEM_HOST_DEVICE constexpr void
for_constexpr(lambda&&, std::integer_sequence<std::size_t>) {}

template <int... n, typename lambda>
MFEM_FORCE_INLINE MFEM_HOST_DEVICE constexpr void for_constexpr(
   lambda&& f)
{
   detail::for_constexpr(f, std::make_integer_sequence<std::size_t, n> {}...);
}

template <typename lambda, typename arg_t>
MFEM_FORCE_INLINE MFEM_HOST_DEVICE constexpr void
for_constexpr_with_arg(lambda&&, arg_t&&, std::integer_sequence<std::size_t>)
{
   // Base case - do nothing for empty sequence
}

template <typename lambda, typename arg_t, std::size_t i, std::size_t... Is>
MFEM_FORCE_INLINE MFEM_HOST_DEVICE constexpr void
for_constexpr_with_arg(lambda&& f, arg_t&& arg,
                       std::integer_sequence<std::size_t, i, Is...>)
{
   f(std::integral_constant<std::size_t, i> {}, get<i>(arg));
   for_constexpr_with_arg(f, std::forward<arg_t>(arg),
                          std::integer_sequence<std::size_t, Is...> {});
}

template <typename lambda, typename arg_t>
MFEM_FORCE_INLINE MFEM_HOST_DEVICE constexpr void
for_constexpr_with_arg(lambda&& f, arg_t&& arg)
{
   using indices =
      std::make_index_sequence<tuple_size<std::remove_reference_t<arg_t>>::value>;
   for_constexpr_with_arg(std::forward<lambda>(f), std::forward<arg_t>(arg),
                          indices{});
}

/// Host-only versions of for_constexpr, for host lambdas outside of kernels
template <typename lambda, std::size_t... i>
constexpr void for_constexpr_host(lambda&& f,
                                  std::integer_sequence<std::size_t, i...>)
{
   (f(std::integral_constant<std::size_t, i> {}), ...);
}

template <int n, typename lambda>
constexpr void for_constexpr_host(lambda&& f)
{
   for_constexpr_host(f, std::make_integer_sequence<std::size_t, n> {});
}

template <typename lambda, typename arg_t>
constexpr void for_constexpr_with_arg_host(lambda&& f, arg_t&& arg)
{
   using indices =
      std::make_index_sequence<tuple_size<std::remove_reference_t<arg_t>>::value>;
   for_constexpr_host([&](auto i) { f(i, get<i>(arg)); }, indices{});
}

template <auto start, auto end, auto inc = 1, typename F>
constexpr void constexpr_for(F&& f)
{
   if constexpr (start < end)
   {
      f(std::integral_constant<decltype(start), start>());
      constexpr_for<start + inc, end, inc>(f);
   }
}

template <std::size_t I, typename Tuple, std::size_t... Is>
std::array<bool, sizeof...(Is)>
make_dependency_array(const Tuple& inputs, std::index_sequence<Is...>)
{
   return { (get<I>(inputs).GetFieldId() == get<Is>(inputs).GetFieldId())... };
}

template <typename... input_ts, std::size_t... Is>
auto make_dependency_map_impl(tuple<input_ts...> inputs,
                              std::index_sequence<Is...>)
{
   constexpr std::size_t N = sizeof...(input_ts);

   if constexpr (N == 0)
      return std::unordered_map<int, std::array<bool, 0>> {};

   std::unordered_map<int, std::array<bool, N>> map;

   (void)std::initializer_list<int>
   {
      (
         map[get<Is>(inputs).GetFieldId()] =
      make_dependency_array<Is>(inputs, std::make_index_sequence<N>{}),
      0
      )...
   };

   return map;
}

// Activity tags
struct Active {}; // Argument is differentiated (needs tangent)
struct Const {};  // Argument is not differentiated (no tangent)

inline std::ostream& operator<<(std::ostream& out, Active)
{
   return out << "Active";
}

inline std::ostream& operator<<(std::ostream& out, Const)
{
   return out << "Const";
}

// @brief Create a dependency map from a tuple of inputs.
//
// @param inputs a tuple of objects derived from FieldOperator.
// @returns an unordered_map where the keys are the field IDs and the values
// are arrays of booleans indicating which inputs depend on each field ID.
template <typename... input_ts>
auto make_dependency_map(tuple<input_ts...> inputs)
{
   return make_dependency_map_impl(inputs, std::index_sequence_for<input_ts...> {});
}

// @brief True if any input in InputsTuple is attached to field ID FieldId.
template <int FieldId, typename InputsTuple, size_t... Js>
constexpr bool any_input_has_field_id_impl(std::index_sequence<Js...>)
{
   return ((std::decay_t<std::tuple_element_t<Js, InputsTuple>>::GetFieldId() ==
            FieldId) || ...);
}

template <int FieldId, typename InputsTuple>
constexpr bool any_input_has_field_id()
{
   return any_input_has_field_id_impl<FieldId, InputsTuple>(
             std::make_index_sequence<std::tuple_size_v<std::decay_t<InputsTuple>>> {});
}

// Whether input J of InputsTuple is attached to one of the field IDs
// DerFieldIds.
template <typename InputsTuple, size_t J, size_t... DerFieldIds>
constexpr bool input_has_any_field_id =
   ((std::decay_t<std::tuple_element_t<J, InputsTuple>>::GetFieldId() ==
     static_cast<int>(DerFieldIds)) || ...);

// @brief Compile-time dependency tuple for the derivatives w.r.t. the field
// IDs DerFieldIds.
//
// Returns tuple<..., N> where entry j is Active iff input j is attached to
// one of the field IDs DerFieldIds, otherwise Const.
//
// @note DerFieldIds are field IDs, not positions in InputsTuple. The same
// field can appear in several inputs (e.g. Value<U> and Gradient<U>), and its
// ID is unrelated to where those inputs sit in the tuple.
template <typename InputsTuple, size_t... DerFieldIds, size_t... Js>
constexpr auto make_dependency_tuple_ct_impl(std::integer_sequence<size_t,
                                             DerFieldIds...>,
                                             std::index_sequence<Js...>)
{
   return tuple<
          std::conditional_t<
          input_has_any_field_id<InputsTuple, Js, DerFieldIds...>,
          Active,
          Const
          >...
          > {};
}

/// The activity of the inputs for the derivatives w.r.t. all the field IDs
/// @a DerFieldIds at once (input is Active if it is attached to any of them)
template <typename InputsTuple, size_t... DerFieldIds>
constexpr auto make_dependency_tuple_ct(std::integer_sequence<size_t,
                                        DerFieldIds...> derivative_ids)
{
   static_assert(
      (any_input_has_field_id<static_cast<int>(DerFieldIds), InputsTuple>() &&
       ...),
      "no quadrature function input is attached to the requested derivative "
      "field ID; the derivative would be identically zero");

   return make_dependency_tuple_ct_impl<InputsTuple>(
             derivative_ids,
             std::make_index_sequence<std::tuple_size_v<std::decay_t<InputsTuple>>> {});
}

// Convenience wrapper for a single derivative field ID
template <size_t DerFieldId, typename InputsTuple>
constexpr auto make_dependency_tuple_ct()
{
   return make_dependency_tuple_ct<InputsTuple>(
             std::integer_sequence<size_t, DerFieldId> {});
}

// NOTE: `qf_param_uses_dual` and the activity/dual query built on it
// (`active_qparams_use_dual`) live in backends/local_qf/util.hpp, next to the
// other q-function parameter traits: they need tensor.hpp / dual.hpp, which
// this header does not pull in.

template <size_t>
using active_for_index_t = Active;

template <size_t... Is>
constexpr auto make_active_tuple_impl(std::index_sequence<Is...>)
{
   return tuple<active_for_index_t<Is>...> {};
}

template <size_t N>
using make_active_tuple_t = decltype(make_active_tuple_impl(
                                        std::make_index_sequence<N> {}));

template <typename activity_tuple_t, size_t I>
inline constexpr bool qf_param_is_active_v =
   std::is_same_v<tuple_element_t<I, activity_tuple_t>, Active>;

template <typename activity_tuple_t, size_t Lo, size_t Hi, size_t... Is>
constexpr size_t find_single_active_qparam_impl(std::index_sequence<Is...>)
{
   size_t idx = tuple_size<activity_tuple_t>::value, count = 0;
   (((Is >= Lo && Is < Hi && qf_param_is_active_v<activity_tuple_t, Is>) ?
     void((idx = Is, ++count)) : void()), ...);
   return count == 1 ? idx : tuple_size<activity_tuple_t>::value;
}

template <typename activity_tuple_t, size_t Lo, size_t Hi>
constexpr size_t find_single_active_qparam()
{
   return find_single_active_qparam_impl<activity_tuple_t, Lo, Hi>(
             std::make_index_sequence<tuple_size<activity_tuple_t>::value> {});
}

template <typename... Tuples>
struct tuple_cat_type;

template <>
struct tuple_cat_type<>
{
   using type = tuple<>;
};

template <typename... Ts>
struct tuple_cat_type<tuple<Ts...>>
{
   using type = tuple<Ts...>;
};

template <typename... Ts, typename... Us, typename... Rest>
struct tuple_cat_type<tuple<Ts...>, tuple<Us...>, Rest...>
{
   using type = typename tuple_cat_type<tuple<Ts..., Us...>, Rest...>::type;
};

template <typename... Tuples>
using tuple_cat_type_t = typename tuple_cat_type<Tuples...>::type;

// @brief Outputs of the first derivatives of a functional w.r.t. the field
// IDs DerFieldIds.
//
// Every input attached to one of DerFieldIds contributes one output, which is
// integrated against the basis functions of that FieldOperator. For example,
// differentiating w.r.t. a field entering as both Value<U> and Gradient<U>
// yields tuple<Value<U>, Gradient<U>>.
//
// @note DerFieldIds are field IDs, not positions in InputsTuple.
template <typename InputsTuple, size_t... Js, size_t... DerFieldIds>
constexpr auto make_first_derivative_outputs_impl(
   std::index_sequence<Js...>, std::integer_sequence<size_t, DerFieldIds...>)
{
   using outputs_t = tuple_cat_type_t<
                     std::conditional_t<
                     input_has_any_field_id<InputsTuple, Js, DerFieldIds...>,
                     tuple<std::decay_t<std::tuple_element_t<Js, InputsTuple>>>,
                     tuple<>
                     >...
                     >;
   return outputs_t {};
}

/// The outputs of the first derivatives of a functional w.r.t. all the field
/// IDs @a DerFieldIds at once, in the order of the inputs like the shadows of
/// the reverse-mode q-function
template <typename InputsTuple, size_t... DerFieldIds>
constexpr auto make_first_derivative_outputs(
   std::integer_sequence<size_t, DerFieldIds...> ids)
{
   static_assert((any_input_has_field_id<static_cast<int>(DerFieldIds),
                  InputsTuple>() && ...),
                 "no quadrature function input is attached to one of the "
                 "requested derivative field IDs");
   return make_first_derivative_outputs_impl<InputsTuple>(
             std::make_index_sequence<std::tuple_size_v<std::decay_t<InputsTuple>>> {},
             ids);
}

// Convenience wrapper for a single derivative field ID
template <size_t DerFieldId, typename InputsTuple>
constexpr auto make_first_derivative_outputs()
{
   return make_first_derivative_outputs<InputsTuple>(
             std::integer_sequence<size_t, DerFieldId> {});
}


// @brief Get the type name of a template parameter T.
//
// Convenient helper function for debugging.
// Usage example
// ```c++
// mfem::out << get_type_name<int>() << std::endl;
// ```
// prints "int".
template <typename T>
constexpr auto get_type_name() -> std::string_view
{
#if defined(__clang__)
   constexpr auto prefix = std::string_view {"[T = "};
   constexpr auto suffix = "]";
   constexpr auto function = std::string_view{__PRETTY_FUNCTION__};
#elif defined(__GNUC__)
   constexpr auto prefix = std::string_view {"with T = "};
   constexpr auto suffix = "; ";
   constexpr auto function = std::string_view{__PRETTY_FUNCTION__};
#elif defined(_MSC_VER)
   constexpr auto prefix = std::string_view {"get_type_name<"};
   constexpr auto suffix = ">(void)";
   constexpr auto function = std::string_view{__FUNCSIG__};
#else
#error Unsupported compiler
#endif

   const auto start = function.find(prefix) + prefix.size();
   const auto end = function.find(suffix);
   const auto size = end - start;

   return function.substr(start, size);
}

template <typename...> struct static_type;

template <typename Tuple, std::size_t... Is>
void print_tuple_impl(const Tuple& t, std::index_sequence<Is...>)
{
   ((out << (Is == 0 ? "" : ", ") << std::get<Is>(t)), ...);
}

// @brief Helper function to print a single tuple.
//
// @param t The tuple to print.
template <typename... Args>
void print_tuple(const std::tuple<Args...>& t)
{
   out << "(";
   print_tuple_impl(t, std::index_sequence_for<Args...> {});
   out << ")";
}

/// @brief Pretty print an mfem::DenseMatrix to out
///
/// Formatted s.t. the output is
/// [[v00, v01, ..., v0n],
///  [v10, v11, ..., v1n],
///             ..., vmn]]
/// which is compatible with numpy syntax.
///
/// @param out ostream to print to
/// @param A mfem::DenseMatrix to print
inline
void pretty_print(std::ostream &out, const mfem::DenseMatrix &A)
{
   // Determine the max width of any entry in scientific notation
   int max_width = 0;
   for (int i = 0; i < A.NumRows(); ++i)
   {
      for (int j = 0; j < A.NumCols(); ++j)
      {
         std::ostringstream oss;
         oss << std::scientific << std::setprecision(2) << A(i, j);
         max_width = std::max(max_width, static_cast<int>(oss.str().length()));
      }
   }

   out << "[\n";
   for (int i = 0; i < A.NumRows(); ++i)
   {
      out << "  [";
      for (int j = 0; j < A.NumCols(); ++j)
      {
         out << std::setw(max_width) << std::scientific << std::setprecision(2) <<
             A(i, j);

         if (j < A.NumCols() - 1)
         {
            out << ", ";
         }
      }
      out << "]";
      if (i < A.NumRows() - 1)
      {
         out << ",\n";
      }
      else
      {
         out << "\n";
      }
   }
   out << "]\n";
}

/// @brief Pretty print an mfem::Vector to out
///
/// Formatted s.t. the output is [v0, v1, ..., vn] which
/// is compatible with numpy syntax.
///
/// @param v vector of vectors to print
inline
void pretty_print(const mfem::Vector& v)
{
   out << "[";
   for (int i = 0; i < v.Size(); i++)
   {
      out << v(i);
      if (i < v.Size() - 1)
      {
         out << ", ";
      }
   }
   out << "]\n";
}

/// @brief Pretty print an mfem::Array to out
///
/// T has to have an overloaded operator<<
///
/// Formatted s.t. the output is [v0, v1, ..., vn] which
/// is compatible with numpy syntax.
///
/// @param v vector of vectors to print
template <typename T>
void pretty_print(const mfem::Array<T>& v)
{
   out << "[";
   for (int i = 0; i < v.Size(); i++)
   {
      out << v[i];
      if (i < v.Size() - 1)
      {
         out << ", ";
      }
   }
   out << "]\n";
}

/// @brief Pretty prints an unordered map of std::array to out
///
/// Useful for printing the output of make_dependency_map
///
/// @param map unordered map to print
/// @tparam T type of array elements
/// @tparam N size of array
template<typename K, typename T, std::size_t N>
void pretty_print(const std::unordered_map<K,std::array<T,N>>& map)
{
   out << "{";
   std::size_t count = 0;
   for (const auto& [key, value] : map)
   {
      out << key << ": [";
      for (std::size_t i = 0; i < N; i++)
      {
         out << value[i];
         if (i < N-1) { out << ", "; }
      }
      out << "]";
      if (count < map.size() - 1)
      {
         out << ", ";
      }
      count++;
   }
   out << "}\n";
}

inline
void print_mpi_root(const std::string& msg)
{
   auto myrank = Mpi::WorldRank();
   if (myrank == 0)
   {
      out << msg << std::endl;
      out.flush(); // Ensure output is flushed
   }
}

/// @brief print with MPI rank synchronization
///
/// @param msg Message to print
inline
void print_mpi_sync(const std::string& msg)
{
   auto myrank = static_cast<size_t>(Mpi::WorldRank());
   auto nranks = static_cast<size_t>(Mpi::WorldSize());

   if (nranks == 1)
   {
      // Single process case - just print directly
      out << msg << std::endl;
      return;
   }

   // First gather string lengths
   size_t msg_len = msg.length();
   std::vector<size_t> lengths(nranks);
   MPI_Gather(&msg_len, 1, MPITypeMap<size_t>::mpi_type,
              lengths.data(), 1, MPITypeMap<size_t>::mpi_type,
              0, MPI_COMM_WORLD);

   if (myrank == 0)
   {
      // Rank 0: Allocate receive buffer based on gathered lengths
      std::vector<std::string> messages(nranks);
      messages[0] = msg; // Store rank 0's message

      // Receive messages from other ranks
      for (size_t r = 1; r < nranks; r++)
      {
         std::vector<char> buffer(lengths[r] + 1);
         MPI_Recv(buffer.data(), static_cast<int>(lengths[r]), MPI_CHAR,
                  static_cast<int>(r), 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
         messages[r] = std::string(buffer.data(), static_cast<size_t>(lengths[r]));
      }

      // Print all messages in rank order
      for (size_t r = 0; r < nranks; r++)
      {
         out << "[Rank " << r << "] " << messages[r] << std::endl;
      }
      out.flush();
   }
   else
   {
      // Other ranks: Send message to rank 0
      MPI_Send(const_cast<char*>(msg.c_str()), static_cast<int>(msg_len), MPI_CHAR,
               0, 0, MPI_COMM_WORLD);
   }

   // Final barrier to ensure completion
   MPI_Barrier(MPI_COMM_WORLD);
}

/// @brief Pretty print an mfem::Vector with MPI rank
///
/// @param v vector to print
inline
void pretty_print_mpi(const mfem::Vector& v)
{
   std::stringstream ss;
   ss << "[";
   for (int i = 0; i < v.Size(); i++)
   {
      ss << v(i);
      if (i < v.Size() - 1) { ss << ", "; }
   }
   ss << "]";

   print_mpi_sync(ss.str());
}


template <typename ... Ts>
constexpr auto decay_types(tuple<Ts...> const &)
-> tuple<std::remove_cv_t<std::remove_reference_t<Ts>>...>;

template <typename T>
using decay_tuple = decltype(decay_types(std::declval<T>()));

template <class F> struct FunctionSignature;

template <typename output_t, typename... input_ts>
struct FunctionSignature<output_t(input_ts...)>
{
   using return_t = output_t;
   using parameter_ts = tuple<input_ts...>;
};

template <class T> struct create_function_signature;

// Specialization for member functions (lambdas)
template <typename output_t, typename T, typename... input_ts>
struct create_function_signature<output_t (T::*)(input_ts...) const>
{
   using type = FunctionSignature<output_t(input_ts...)>;
};

// Specialization for function pointers
template <typename output_t, typename... input_ts>
struct create_function_signature<output_t (*)(input_ts...)>
{
   using type = FunctionSignature<output_t(input_ts...)>;
};

template <typename...>
using void_t = void;

template <typename T, typename = void>
struct get_function_signature
{
   using type = typename create_function_signature<T>::type;
};

template <typename T>
struct get_function_signature<T, void_t<decltype(&T::operator())>>
{
   using type = typename create_function_signature<decltype(&T::operator())>::type;
};

// Helper to create tuples for e.g. FieldOperators
template <typename... Ops>
using Inputs = tuple<Ops...>;

template <typename... Ops>
using Outputs = tuple<Ops...>;

/// Whether one of the field operators in @a fops_t satisfies @a trait.
template <template <typename> class trait, typename fops_t>
struct tuple_has_fop;

template <template <typename> class trait, typename... fops>
struct tuple_has_fop<trait, tuple<fops...>>
                                         : std::bool_constant<(trait<std::decay_t<fops>>::value || ...)> {};

// Convenience wrapper to encode Derivatives as integer sequence
template <size_t... FieldIds>
using Derivatives = std::integer_sequence<size_t, FieldIds...>;


// Bit-mask selecting which derivative kernels are instantiated for an integrator.
// Predefined families (MF, PA, AllAssembly, and All), individual kernels,
// and bitwise combinations are supported.
//
// Usage:
//
// constexpr auto kernels = DerivativeKernels::PA; // Predefined family (MF, PA, AllAssembly, All)
// constexpr auto kernels = DerivativeKernels::Action | DerivativeKernels::AssembleDiagonal; (combination of individual kernels)
//
// dop.AddDomainIntegrator<LocalQFBackend, kernels>(qfunc, inputs, outputs, ir, attributes, derivatives);
//
// By default, All kernels are requested. Selecting a smaller set reduces
// compile time and binary size when the other operations are not needed.
//
// Setup is not explicitly requested but triggered by kernels that need that (see NeedsQpCache()).
enum class DerivativeKernels : unsigned
{
   None             = 0,
   Apply            = 1u << 0,  // DerivativeOperator::Mult
   ApplyTranspose   = 1u << 1,  // DerivativeOperator::MultTranspose
   AssembleMatrix   = 1u << 2,  // DerivativeOperator::Assemble
   AssembleDiagonal = 1u << 3,  // DerivativeOperator::AssembleDiagonal
   Action           = 1u << 4,  // matrix-free derivative action


   // Convenience families of kernels
   MF = Action,                 // Matrix free action (just an alias for Action)
   PA = Apply | ApplyTranspose, // Partially-assembled action (setup+apply)
   AllAssembly  = AssembleMatrix | AssembleDiagonal, // Enable all assembly callbacks
   All = PA | AllAssembly | Action
};

constexpr DerivativeKernels operator|(DerivativeKernels a, DerivativeKernels b)
{
   return static_cast<DerivativeKernels>(static_cast<unsigned>(a) |
                                         static_cast<unsigned>(b));
}

// True if @a set and @a requested have at least one kernel in common.
// ( HasAnyKernel(A,B) --> A \cap B != emptyset )
constexpr bool HasAnyKernel(DerivativeKernels set,
                            DerivativeKernels requested)
{
   return (static_cast<unsigned>(set) &
           static_cast<unsigned>(requested)) != 0;
}

// True if @a set contains every kernel in @a requested.
// ( HasAllKernels(A,B) --> B \subseteq A )
constexpr bool HasAllKernels(DerivativeKernels set,
                             DerivativeKernels requested)
{
   return (static_cast<unsigned>(set) & static_cast<unsigned>(requested)) ==
          static_cast<unsigned>(requested);
}

// The families below read the quadrature point cache filled by DerivativeSetup.
constexpr bool NeedsQpCache(DerivativeKernels set)
{
   constexpr auto qp_cache_kernels =
      DerivativeKernels::Apply |
      DerivativeKernels::ApplyTranspose |
      DerivativeKernels::AssembleMatrix |
      DerivativeKernels::AssembleDiagonal;
   return HasAnyKernel(set, qp_cache_kernels);
}

// The name of the single kernel @a kernel, for error messages.
constexpr const char *KernelName(DerivativeKernels kernel)
{
   switch (kernel)
   {
      case DerivativeKernels::Apply: return "Apply";
      case DerivativeKernels::ApplyTranspose: return "ApplyTranspose";
      case DerivativeKernels::AssembleMatrix: return "AssembleMatrix";
      case DerivativeKernels::AssembleDiagonal: return "AssembleDiagonal";
      case DerivativeKernels::Action: return "Action";
      default: return "(a combination of kernels)";
   }
}

// A single second derivative (Hessian) block of a functional f, obtained by
// differentiating the gradient grad_G f in the direction of the field D, i.e.
// DerivativePair<G, D> denotes d/dD (grad_G f). The two ids play different
// roles: G has to be one of the requested first derivatives, while D only has
// to be an input field of the quadrature function.
template <size_t GradientFieldId, size_t DirectionFieldId>
struct DerivativePair
{
   static constexpr size_t gradient_id = GradientFieldId;
   static constexpr size_t direction_id = DirectionFieldId;
};

// The second derivative blocks to be made available for a functional f, given
// to AddDomainIntegrator() or AddBoundaryIntegrator() right after the first
// derivatives:
//
//    dop->AddDomainIntegrator<LocalQFBackend>(
//       functional, inputs, outputs, ir, all_domain_attr,
//       Derivatives<X, Y> {}, second_derivatives);
//
// With the first derivatives grad_X f and grad_Y f requested as above,
// second_derivatives is one of:
//
// - SecondDerivatives<Pairs::None> {}
//      No second derivatives at all, i.e. the default.
//
// - SecondDerivatives<Pairs::All> {}
//      All four blocks d/dX (grad_X f), d/dY (grad_X f), d/dX (grad_Y f) and
//      d/dY (grad_Y f).
//
// - SecondDerivatives<Pairs::Diagonal> {}
//      Only d/dX (grad_X f) and d/dY (grad_Y f), i.e. no mixed derivatives.
//
// - SecondDerivatives<DerivativePair<X, X>, DerivativePair<X, Y>> {}
//      Only the two listed blocks d/dX (grad_X f) and d/dY (grad_X f). This one
//      never differentiates grad_Y f, so Derivatives<X> {} would do as well.
//
// Blocks that are not requested here are not available from
// DifferentiableOperator::GetSecondDerivative(). Requesting anything but
// Pairs::None from an integrator that is not a functional is a compile time
// error, and so is a DerivativePair whose gradient id is missing from the first
// derivatives, since such a block could never be registered.
template <typename... Pairs>
using SecondDerivatives = tuple<Pairs...>;

// Markers selecting a set of blocks from the requested first derivatives
// instead of listing them one by one. They never reach a field that is not
// itself a requested first derivative, e.g. with Derivatives<X, Y> {} none of
// them expresses d/dZ (grad_X f), which needs a DerivativePair<X, Z>.
struct Pairs
{
   // No second derivatives at all, i.e. the default.
   struct None {};

   // Every block that can be formed from the requested first derivatives.
   struct All {};

   // Only the diagonal blocks d/dX (grad_X f), i.e. no mixed derivatives.
   struct Diagonal {};
};

template <size_t... FieldIds>
constexpr bool contains_field_id(size_t field_id,
                                 std::integer_sequence<size_t, FieldIds...>)
{
   return ((field_id == FieldIds) || ...);
}

// True if the gradient id of every requested block is also a requested first
// derivative. The direction ids are unconstrained, they only have to be input
// fields of the quadrature function.
template <typename... Pairs, size_t... FieldIds>
constexpr bool second_derivative_gradients_available(
   SecondDerivatives<Pairs...>,
   std::integer_sequence<size_t, FieldIds...> derivative_ids)
{
   return (contains_field_id(Pairs::gradient_id, derivative_ids) && ...);
}

/// @name Utils for fused second derivatives
///@{
// True if the block d/dD (grad_G f) of every requested first derivative G is
// requested, i.e. the column of the direction D is complete.
template <size_t DirectionId, typename... Pairs, size_t... FieldIds>
constexpr bool second_derivative_column_complete(
   SecondDerivatives<Pairs...>, std::integer_sequence<size_t, FieldIds...>)
{
   constexpr auto has = [](size_t gradient_id)
   {
      return ((Pairs::gradient_id == gradient_id &&
               Pairs::direction_id == DirectionId) || ...);
   };
   return (has(FieldIds) && ...);
}

// Pairs::All completes every column.
template <size_t DirectionId, size_t... FieldIds>
constexpr bool second_derivative_column_complete(
   SecondDerivatives<Pairs::All>, std::integer_sequence<size_t, FieldIds...>)
{
   return true;
}

// Pairs::Diagonal completes a column only for a single derivative.
template <size_t DirectionId, size_t... FieldIds>
constexpr bool second_derivative_column_complete(
   SecondDerivatives<Pairs::Diagonal>, std::integer_sequence<size_t, FieldIds...>)
{
   return sizeof...(FieldIds) == 1;
}

// Call f(D) for the direction D of each requested block d/dD (grad_G f) of the
// gradient G.
template <size_t GradientId, typename... Pairs, size_t... FieldIds,
          typename F>
void for_each_second_derivative_direction(
   SecondDerivatives<Pairs...> pairs, std::integer_sequence<size_t, FieldIds...>,
   F &&f)
{
   for_constexpr_with_arg_host([&](auto, auto pair)
   {
      using pair_t = decltype(pair);
      if constexpr (pair_t::gradient_id == GradientId)
      {
         f(std::integral_constant<size_t, pair_t::direction_id> {});
      }
   }, pairs);
}

// Pairs::None has no blocks.
template <size_t GradientId, size_t... FieldIds, typename F>
void for_each_second_derivative_direction(
   SecondDerivatives<Pairs::None>, std::integer_sequence<size_t, FieldIds...>,
   F &&) { }

// Pairs::All differentiates in the direction of every requested derivative.
template <size_t GradientId, size_t... FieldIds, typename F>
void for_each_second_derivative_direction(
   SecondDerivatives<Pairs::All>,
   std::integer_sequence<size_t, FieldIds...> derivative_ids, F &&f)
{
   for_constexpr_host(f, derivative_ids);
}

// Pairs::Diagonal differentiates only in the direction of G.
template <size_t GradientId, size_t... FieldIds, typename F>
void for_each_second_derivative_direction(
   SecondDerivatives<Pairs::Diagonal>, std::integer_sequence<size_t, FieldIds...>,
   F &&f)
{
   f(std::integral_constant<size_t, GradientId> {});
}
///@}


template <typename T>
constexpr int GetFieldId()
{
   return T::GetFieldId();
}

template <typename Tuple, std::size_t... Is>
constexpr auto extract_field_ids_impl(Tuple&& t, std::index_sequence<Is...>)
{
   return std::array<int, sizeof...(Is)>
   {
      std::decay_t<decltype(std::get<Is>(t))>{}.GetFieldId()...
   };
}

/// @brief Extracts field IDs from a tuple of objects derived from FieldOperator.
///
/// @param t the tuple to extract field IDs from.
/// @returns an array of field IDs.
template <typename... Ts>
constexpr auto extract_field_ids(const std::tuple<Ts...>& t)
{
   return extract_field_ids_impl(t, std::index_sequence_for<Ts...> {});
}

/// @brief Helper function to check if an element is in the array.
///
/// @param arr the array to search in.
/// @param size the size of the array.
/// @param value the value to search for.
/// @returns true if the value is found, false otherwise.
constexpr bool contains(const int* arr, std::size_t size, int value)
{
   for (std::size_t i = 0; i < size; ++i)
   {
      if (arr[i] == value)
      {
         return true;
      }
   }
   return false;
}

/// @brief Function to count unique field IDs in a tuple.
///
/// @param t the tuple to count unique field IDs from.
/// @returns the number of unique field IDs.
template <typename... Ts>
constexpr std::size_t count_unique_field_ids(const std::tuple<Ts...>& t)
{
   auto ids = extract_field_ids(t);
   constexpr std::size_t size = sizeof...(Ts);

   std::array<int, size> unique_ids = {};
   std::size_t unique_count = 0;

   for (std::size_t i = 0; i < size; ++i)
   {
      if (!contains(unique_ids.data(), unique_count, ids[i]))
      {
         unique_ids[unique_count] = ids[i];
         ++unique_count;
      }
   }

   return unique_count;
}

/// @brief Get marked entries from an std::array based on a marker array.
///
/// @param a the std::array to get entries from.
/// @param marker the marker std::array indicating which entries to get.
/// @returns a std::vector containing the marked entries.
template <typename T, std::size_t N>
auto get_marked_entries(
   const std::array<T, N> &a,
   const std::array<bool, N> &marker)
{
   std::vector<T> r;
   for (int i = 0; i < N; i++)
   {
      if (marker[i])
      {
         r.push_back(a[i]);
      }
   }
   return r;
}

/// @brief Filter fields from a tuple based on their field IDs.
///
/// @param t the tuple to filter fields from.
/// @returns a tuple containing only the fields with field IDs not equal to -1.
template <typename... Ts>
constexpr auto filter_fields([[maybe_unused]] const std::tuple<Ts...> &t)
{
   return std::tuple_cat(
             std::conditional_t<Ts::GetFieldId() != -1, std::tuple<Ts>, std::tuple<>> {}...);
}

template <typename... Ts>
constexpr bool check_if_functional(const tuple<Ts...>&)
{
   return (is_functionalvalue_fop<std::decay_t<Ts>>() && ...);
}

template <typename T>
constexpr bool check_if_functional_v = false;

template <typename... Ts>
constexpr bool check_if_functional_v<tuple<Ts...>> =
                                                   (is_functionalvalue_fop<std::decay_t<Ts>>() && ...);

template <typename T>
constexpr bool any_functional_output_v = false;

template <typename... Ts>
constexpr bool any_functional_output_v<tuple<Ts...>> =
                                                     (is_functionalvalue_fop<std::decay_t<Ts>>() || ...);

template <typename... Ts>
constexpr bool distinct_field_ids()
{
   constexpr int ids[] = {-1, Ts::GetFieldId()...};
   for (size_t i = 1; i <= sizeof...(Ts); i++)
   {
      for (size_t j = i + 1; j <= sizeof...(Ts); j++)
      {
         if (ids[i] == ids[j]) { return false; }
      }
   }
   return true;
}

template <typename T>
constexpr bool distinct_field_ids_v = true;

template <typename... Ts>
constexpr bool distinct_field_ids_v<tuple<Ts...>> =
                                                  distinct_field_ids<std::decay_t<Ts>...>();


namespace dfem
{
template <class... T> constexpr bool always_false = false;
}

/// @brief Properties of the entity type @a entity_t, see entity_utils.hpp.
template <typename entity_t>
struct EntityTraits;

/// Entity types, defined in entity_utils.hpp.
namespace Entity
{
struct Element;
struct BoundaryElement;
}

/// @brief ThreadBlocks struct
///
/// This struct is used to store information about thread blocks
/// for GPU dispatch.
struct ThreadBlocks
{
   int x = 1;
   int y = 1;
   int z = 1;
   /// Items per block, launched on ceil(N / batch) blocks. With batch > 1 the
   /// z threads of a block index its items, see thread_item().
   int batch = 1;
};

// When B items share the k threads of a block: the number of k threads of
// each item, ceil(blockDim.k / B), and the calling thread's index among the
// threads of its item.
#define MFEM_BATCH_THREAD_SIZE(k,B) ((MFEM_THREAD_SIZE(k) + (B) - 1) / (B))
#define MFEM_BATCH_THREAD_ID(k,B) \
   (MFEM_THREAD_ID(k) % MFEM_BATCH_THREAD_SIZE(k,B))

// MFEM_FOREACH_THREAD(i,k,N) when the k threads of a block are shared by a
// batch of B items: the threads of each item split i = 0..N-1. With B = 1 it
// is MFEM_FOREACH_THREAD.
//
// Example: MFEM_FOREACH_THREAD_BATCHED(qz, z, N, B) in a block of 4 z threads
//   B = 1, N = 4: 4 threads per element, z thread t runs qz = t
//   B = 2, N = 4: 2 threads per element, z thread t runs qz = t % 2, t % 2 + 2
//   B = 4, N = 1: 1 thread per element, every z thread runs qz = 0
//
// Note: it only uses MFEM_THREAD_ID and MFEM_THREAD_SIZE, so it could move to
// general/backends.hpp next to MFEM_FOREACH_THREAD.
#define MFEM_FOREACH_THREAD_BATCHED(i,k,N,B)                   \
   for (int i = MFEM_BATCH_THREAD_ID(k,B); i < (N);            \
        i += MFEM_BATCH_THREAD_SIZE(k,B))

#if defined(MFEM_USE_CUDA_OR_HIP)
// Clang 19 does not know __grid_constant__ and warns at each use
#if defined(MFEM_USE_CUDA) && defined(__CUDACC__) && \
    (defined(__NVCC__) || __has_attribute(grid_constant))
#define MFEM_DFEM_GRID_CONSTANT __grid_constant__
#else
#define MFEM_DFEM_GRID_CONSTANT
#endif

/// Item of the calling thread in a launch with @a batch items per block
__device__ inline int thread_item(const int batch)
{
   return (batch > 1) ? blockIdx.x * batch + threadIdx.z : blockIdx.x;
}

template <typename func_t>
__global__ void forall_kernel_shmem(MFEM_DFEM_GRID_CONSTANT const func_t f,
                                    int n, int batch)
{
   const int i = thread_item(batch);
   extern __shared__ real_t shmem[];
   if (i < n)
   {
      f(i, shmem);
   }
}

template <typename func_t>
__global__ void forall_kernel_static_smem(
   MFEM_DFEM_GRID_CONSTANT const func_t f, int n, int batch)
{
   const int i = thread_item(batch);
   if (i >= n) { return; }
   f(i, nullptr);
}

template <int MAX_THREADS_PER_BLOCK, typename func_t>
__global__
MFEM_LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
static void forall_kernel_static_smem_launch_bounds(
   MFEM_DFEM_GRID_CONSTANT const func_t f, int n, int batch)
{
   // Every launch site uses one block per item or batch of items, so this is
   // deliberately not a grid-stride loop.
   const int i = thread_item(batch);
   if (i >= n) { return; }
   f(i, nullptr);
}

/// @brief Per-block dynamic shared-memory limits in bytes for the active GPU.
struct DynamicShmemLimits
{
   int default_max; ///< Hard limit without opting in (on CUDA, typically 48 KB).
   int optin_max;   ///< Maximum that can be obtained via cudaFuncSetAttribute
   ///< (on HIP, equals @ref default_max).
};

/// @brief Returns the device's dynamic shared-memory limits, queried once and
/// cached. On CUDA, default_max comes from cudaDevAttrMaxSharedMemoryPerBlock
/// and optin_max from cudaDevAttrMaxSharedMemoryPerBlockOptin. On HIP the
/// distinction does not apply and both fields are set to
/// hipDeviceAttributeMaxSharedMemoryPerBlock.
inline const DynamicShmemLimits &dfem_dynamic_shmem_limits()
{
   static DynamicShmemLimits cached = { -1, -1 };
   if (cached.optin_max < 0)
   {
      int dev = 0;
#if defined(MFEM_USE_CUDA)
      MFEM_GPU_CHECK(cudaGetDevice(&dev));
      MFEM_GPU_CHECK(cudaDeviceGetAttribute(
                        &cached.default_max,
                        cudaDevAttrMaxSharedMemoryPerBlock, dev));
      MFEM_GPU_CHECK(cudaDeviceGetAttribute(
                        &cached.optin_max,
                        cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
#elif defined(MFEM_USE_HIP)
      MFEM_GPU_CHECK(hipGetDevice(&dev));
      MFEM_GPU_CHECK(hipDeviceGetAttribute(
                        &cached.default_max,
                        hipDeviceAttributeMaxSharedMemoryPerBlock, dev));
      cached.optin_max = cached.default_max;
#endif
   }
   return cached;
}

/// @brief Per-block dynamic shared-memory budget in bytes for the active GPU
/// (the opt-in maximum on CUDA, the regular per-block limit on HIP).
inline int dfem_max_dynamic_shmem_per_block()
{
   return dfem_dynamic_shmem_limits().optin_max;
}

/// @brief Verify that @a num_bytes of dynamic shared memory can be requested
/// for @a kernel and, on CUDA, opt the kernel in to that size when it
/// exceeds the default per-block limit (typically 48 KB). The attribute is
/// set to @a num_bytes (not the device max) to preserve occupancy. Without
/// this opt-in, the runtime refuses any launch with @a num_bytes greater
/// than the default limit; with it, requests up to the device's opt-in
/// maximum succeed. Requests beyond that maximum trigger a clear
/// MFEM_VERIFY abort rather than a cryptic launch failure later in
/// cudaGetLastError / MFEM_DEVICE_SYNC.
template <typename kernel_t>
inline void dfem_prepare_dynamic_shmem(kernel_t *kernel, int num_bytes)
{
   const DynamicShmemLimits &lim = dfem_dynamic_shmem_limits();
   MFEM_VERIFY(num_bytes <= lim.optin_max,
               "Dynamic shared-memory request of " << num_bytes
               << " bytes exceeds the device's per-block limit of "
               << lim.optin_max << " bytes. Reduce the kernel's shmem "
               "footprint (e.g. coarser tiling, smaller order, or split "
               "the work).");
#if defined(MFEM_USE_CUDA)
   // Only opt in when the launch is actually about to exceed the default
   // (non-opt-in) per-block limit; below that, no attribute change is
   // needed and we keep the runtime's default occupancy heuristics.
   if (num_bytes > lim.default_max)
   {
      MFEM_GPU_CHECK(cudaFuncSetAttribute(
                        reinterpret_cast<const void*>(kernel),
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        num_bytes));
   }
#else
   (void)kernel;
#endif
}
#endif

template </*typename kernel_tag,*/ typename func_t>
void forall(func_t f,
            const int &N,
            [[maybe_unused]] const ThreadBlocks &blocks,
            [[maybe_unused]] int num_shmem = 0,
            real_t *shmem = nullptr)
{
   if (Device::Allows(Backend::CUDA_MASK) ||
       Device::Allows(Backend::HIP_MASK))
   {
#if defined(MFEM_USE_CUDA_OR_HIP)
      // int gridsize = (N + Z - 1) / Z;
      int num_bytes = num_shmem * sizeof(decltype(shmem));
      dim3 block_size(blocks.x, blocks.y, blocks.z);
      const int NB = (N + blocks.batch - 1) / blocks.batch;
      if (num_bytes > 0)
      {
         dfem_prepare_dynamic_shmem(&forall_kernel_shmem<func_t>, num_bytes);
         forall_kernel_shmem<<<NB, block_size, num_bytes>>>(f, N, blocks.batch);
      }
      else
      {
         forall_kernel_static_smem<<<NB, block_size>>>(f, N, blocks.batch);
      }
#if defined(MFEM_USE_CUDA)
      MFEM_GPU_CHECK(cudaGetLastError());
#elif defined(MFEM_USE_HIP)
      MFEM_GPU_CHECK(hipGetLastError());
#endif
      MFEM_DEVICE_SYNC;
#endif
   }
   else if (Device::Allows(Backend::CPU_MASK))
   {
      MFEM_ASSERT(!((bool)num_shmem != (bool)shmem),
                  "Backend::CPU needs a pre-allocated shared memory block");
      for (int i = 0; i < N; i++)
      {
         f(i, shmem);
      }
   }
   else
   {
      MFEM_ABORT("no compute backend available");
   }
}

namespace dfem
{

template <int MAX_THREADS_PER_BLOCK = 0, typename func_t>
void forall(func_t f,
            const int &N,
            [[maybe_unused]] const ThreadBlocks &blocks,
            [[maybe_unused]] int num_shmem = 0,
            real_t *shmem = nullptr)
{
   if (Device::Allows(Backend::CUDA_MASK) ||
       Device::Allows(Backend::HIP_MASK))
   {
#if defined(MFEM_USE_CUDA_OR_HIP)
      int num_bytes = num_shmem * sizeof(decltype(shmem));
      dim3 block_size(blocks.x, blocks.y, blocks.z);
      // A zero grid dim is a valid no-op, but CUDA reports it as
      // cudaErrorInvalidConfiguration, so screen it out here.
      if (N <= 0) { return; }
      // One block per batch of items, N blocks by default (batch = 1)
      const int NB = (N + blocks.batch - 1) / blocks.batch;
      if constexpr (MAX_THREADS_PER_BLOCK > 0)
      {
         assert(num_bytes == 0);
         forall_kernel_static_smem_launch_bounds
         <MAX_THREADS_PER_BLOCK><<<NB, block_size>>> (f, N, blocks.batch);
      }
      else
      {
         static_assert(MAX_THREADS_PER_BLOCK == 0);
         if (num_bytes == 0)
         {
            forall_kernel_static_smem<<<NB, block_size>>>(f, N, blocks.batch);
         }
         else
         {
            dfem_prepare_dynamic_shmem(&forall_kernel_shmem<func_t>, num_bytes);
            forall_kernel_shmem<<<NB, block_size, num_bytes>>>(f, N, blocks.batch);
         }
      }
#if defined(MFEM_USE_CUDA)
      MFEM_GPU_CHECK(cudaGetLastError());
#elif defined(MFEM_USE_HIP)
      MFEM_GPU_CHECK(hipGetLastError());
#endif
#endif
   }
   else if (Device::Allows(Backend::CPU_MASK))
   {
      MFEM_ASSERT(!((bool)num_shmem != (bool)shmem),
                  "Backend::CPU needs a pre-allocated shared memory block");
      for (int i = 0; i < N; i++)
      {
         f(i, shmem);
      }
   }
   else
   {
      MFEM_ABORT("no compute backend available");
   }
}

/// @cond Suppress_Doxygen_warnings

#if defined(MFEM_USE_CUDA_OR_HIP)
template <typename data_t, typename body_t>
__global__ void forall_data_kernel(MFEM_DFEM_GRID_CONSTANT const data_t data,
                                   int n, int batch)
{
   const int i = thread_item(batch);
   if (i >= n) { return; }
   body_t::run(data, i);
}

template <int MAX_THREADS_PER_BLOCK, typename data_t, typename body_t>
__global__
MFEM_LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
static void forall_data_kernel_launch_bounds(
   MFEM_DFEM_GRID_CONSTANT const data_t data, int n, int batch)
{
   const int i = thread_item(batch);
   if (i >= n) { return; }
   body_t::run(data, i);
}

#undef MFEM_DFEM_GRID_CONSTANT
#endif

/// @endcond

template <int MAX_THREADS_PER_BLOCK = 0, typename body_t, typename data_t>
void forall_data(data_t data,
                 const int &N,
                 [[maybe_unused]] const ThreadBlocks &blocks)
{
   if (Device::Allows(Backend::CUDA_MASK) ||
       Device::Allows(Backend::HIP_MASK))
   {
#if defined(MFEM_USE_CUDA_OR_HIP)
      dim3 block_size(blocks.x, blocks.y, blocks.z);
      if (N <= 0) { return; }
      // One block per batch of items, N blocks by default (batch = 1)
      const int NB = (N + blocks.batch - 1) / blocks.batch;
      if constexpr (MAX_THREADS_PER_BLOCK > 0)
      {
         forall_data_kernel_launch_bounds
         <MAX_THREADS_PER_BLOCK, data_t, body_t><<<NB, block_size>>>(
            data, N, blocks.batch);
      }
      else
      {
         forall_data_kernel<data_t, body_t><<<NB, block_size>>>(
            data, N, blocks.batch);
      }
#if defined(MFEM_USE_CUDA)
      MFEM_GPU_CHECK(cudaGetLastError());
#elif defined(MFEM_USE_HIP)
      MFEM_GPU_CHECK(hipGetLastError());
#endif
#endif
   }
   else if (Device::Allows(Backend::CPU_MASK))
   {
      for (int i = 0; i < N; i++)
      {
         body_t::run(data, i);
      }
   }
   else
   {
      MFEM_ABORT("no compute backend available");
   }
}

} // namespace dfem

/// @todo To be removed.
class FDJacobian : public Operator
{
public:
   FDJacobian(const Operator &op, const Vector &x, real_t fixed_eps = 0.0) :
      Operator(op.Height(), op.Width()),
      op(op),
      x(x),
      fixed_eps(fixed_eps)
   {
      f.UseDevice(x.UseDevice());
      f.SetSize(Height());

      xpev.UseDevice(x.UseDevice());
      xpev.SetSize(Width());

      op.Mult(x, f);

      const real_t xnorm_local = x.Norml2();
      MPI_Allreduce(&xnorm_local, &xnorm, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                    MPI_COMM_WORLD);
   }

   void Mult(const Vector &v, Vector &y) const override;

   virtual MemoryClass GetMemoryClass() const override
   {
      return Device::GetDeviceMemoryClass();
   }

private:
   const Operator &op;
   Vector x, f;
   mutable Vector xpev;
   real_t lambda = 1.0e-6;
   real_t fixed_eps;
   real_t xnorm;
};

/// @brief Find the index of a field descriptor in a vector of field descriptors.
///
/// @param id the field ID to search for.
/// @param fields the vector of field descriptors.
/// @returns the index of the field descriptor with the given ID,
/// or SIZE_MAX if not found.
inline
std::size_t FindIdx(const std::size_t& id,
                    const std::vector<FieldDescriptor>& fields)
{
   for (std::size_t i = 0; i < fields.size(); i++)
   {
      if (fields[i].id == id)
      {
         return i;
      }
   }
   return SIZE_MAX;
}

/// @brief Get the vdof size of a field descriptor.
///
/// @param f the field descriptor.
/// @returns the vdof size of the field descriptor.
inline
int GetVSize(const FieldDescriptor &f)
{
   return std::visit([](auto arg)
   {
      if (arg == nullptr)
      {
         MFEM_ABORT("FieldDescriptor data is nullptr");
      }

      using T = std::decay_t<decltype(arg)>;
      if constexpr (std::is_same_v<T, const FiniteElementSpace *> ||
                    std::is_same_v<T, const ParFiniteElementSpace *>)
      {
         return arg->GetVSize();
      }
      else if constexpr (std::is_same_v<T, const VectorQuadratureSpace *>)
      {
         return arg->GetVSize();
      }
      else if constexpr (std::is_same_v<T, const ParameterSpace *>)
      {
         return arg->GetVSize();
      }
      else
      {
         static_assert(dfem::always_false<T>, "can't use GetVSize on type");
      }
      return 0; // Unreachable, but avoids compiler warning
   }, f.data);
}

/// @brief Get the element vdofs of a field descriptor.
///
/// @note Can't be used with ParameterSpace.
///
/// @param f the field descriptor.
/// @param el the element index.
/// @param vdofs the array to store the element vdofs.
inline
void GetElementVDofs(const FieldDescriptor &f, int el, Array<int> &vdofs)
{
   return std::visit([&](auto arg)
   {
      if (arg == nullptr)
      {
         MFEM_ABORT("FieldDescriptor data is nullptr");
      }

      using T = std::decay_t<decltype(arg)>;
      if constexpr (std::is_same_v<T, const FiniteElementSpace *>)
      {
         arg->GetElementVDofs(el, vdofs);
      }
      else if constexpr (std::is_same_v<T, const ParFiniteElementSpace *>)
      {
         arg->GetElementVDofs(el, vdofs);
      }
      else if constexpr (std::is_same_v<T, const VectorQuadratureSpace *>)
      {
         MFEM_ABORT("internal error");
      }
      else if constexpr (std::is_same_v<T, const ParameterSpace *>)
      {
         MFEM_ABORT("internal error");
      }
      else
      {
         static_assert(dfem::always_false<T>, "can't use GetElementVdofs on type");
      }
   }, f.data);
}

/// @brief Get the true dof size of a field descriptor.
///
/// @param f the field descriptor.
/// @returns the true dof size of the field descriptor.
inline
int GetTrueVSize(const FieldDescriptor &f)
{
   return std::visit([](auto arg)
   {
      if (arg == nullptr)
      {
         MFEM_ABORT("FieldDescriptor data is nullptr");
      }

      using T = std::decay_t<decltype(arg)>;
      if constexpr (std::is_same_v<T, const FiniteElementSpace *>)
      {
         return arg->GetTrueVSize();
      }
      else if constexpr (std::is_same_v<T, const ParFiniteElementSpace *>)
      {
         return arg->GetTrueVSize();
      }
      else if constexpr (std::is_same_v<T, const VectorQuadratureSpace *>)
      {
         return arg->GetVSize();
      }
      else if constexpr (std::is_same_v<T, const ParameterSpace *>)
      {
         return arg->GetTrueVSize();
      }
      else
      {
         static_assert(dfem::always_false<T>, "can't use GetTrueVSize on type");
      }
      return 0; // Unreachable, but avoids compiler warning
   }, f.data);
}

/// @brief Get the vdim of a field descriptor.
///
/// @param f the field descriptor.
/// @returns the vdim of the field descriptor.
inline
int GetVDim(const FieldDescriptor &f)
{
   return std::visit([](auto && arg)
   {
      using T = std::decay_t<decltype(arg)>;
      if constexpr (std::is_same_v<T, const FiniteElementSpace *>)
      {
         return arg->GetVDim();
      }
      else if constexpr (std::is_same_v<T, const ParFiniteElementSpace *>)
      {
         return arg->GetVDim();
      }
      else if constexpr (std::is_same_v<T, const VectorQuadratureSpace *>)
      {
         return arg->GetVDim();
      }
      else if constexpr (std::is_same_v<T, const ParameterSpace *>)
      {
         return arg->GetVDim();
      }
      else
      {
         static_assert(dfem::always_false<T>, "can't use GetVDim on type");
      }
      return 0; // Unreachable, but avoids compiler warning
   }, f.data);
}

/// @brief Get the spatial dimension of a field descriptor.
///
/// @param f the field descriptor.
/// @tparam entity_t the entity type (see Entity).
/// @returns the spatial dimension of the field descriptor.
template <typename entity_t>
int GetDimension(const FieldDescriptor &f)
{
   return std::visit([](auto && arg)
   {
      using T = std::decay_t<decltype(arg)>;
      if constexpr (std::is_same_v<T, const FiniteElementSpace *> ||
                    std::is_same_v<T, const ParFiniteElementSpace *>)
      {
         return EntityTraits<entity_t>::Dimension(*arg->GetMesh());
      }
      else if constexpr (std::is_same_v<T, const VectorQuadratureSpace *>)
      {
         return EntityTraits<entity_t>::Dimension(*arg->GetSpace()->GetMesh());
      }
      else if constexpr (std::is_same_v<T, const ParameterSpace *>)
      {
         return arg->Dimension();
      }
      else
      {
         static_assert(dfem::always_false<T>, "can't use GetDimension on type");
      }
      return 0; // Unreachable, but avoids compiler warning
   }, f.data);
}

inline
std::variant<const QuadratureInterpolator *, const Operator *>get_qinterp(
   const FieldDescriptor &f,
   const IntegrationRule &ir)
{
   return std::visit([&ir](auto && arg) -> const QuadratureInterpolator*
   {
      using T = std::decay_t<decltype(arg)>;
      if constexpr (std::is_same_v<T, const FiniteElementSpace *> ||
                    std::is_same_v<T, const ParFiniteElementSpace *>)
      {
         return arg->GetQuadratureInterpolator(ir);
      }
      else if constexpr (std::is_same_v<T, const VectorQuadratureSpace *>)
      {
         // VectorQuadratureSpace doesn't need a QuadratureInterpolator
         return nullptr;
      }
      else if constexpr (std::is_same_v<T, const ParameterSpace *>)
      {
         return nullptr;
      }
      else
      {
         static_assert(dfem::always_false<T>, "internal error");
      }

      return nullptr; // Unreachable, but avoids compiler warning
   }, f.data);
}

/// @brief Get the GetDofToQuad object for a given entity type.
///
/// This function retrieves the DofToQuad object for a given field descriptor
/// and integration rule.
///
/// @param f the field descriptor.
/// @param ir the integration rule.
/// @param mode the mode of the DofToQuad object.
/// @tparam entity_t the entity type (see Entity).
template <typename entity_t>
inline
const DofToQuad *GetDofToQuad(const FieldDescriptor &f,
                              const IntegrationRule &ir,
                              DofToQuad::Mode mode)
{
   return std::visit([&ir, &mode](auto&& arg) -> const DofToQuad*
   {
      using T = std::decay_t<decltype(arg)>;
      if constexpr (std::is_same_v<T, const FiniteElementSpace *>
                    || std::is_same_v<T, const ParFiniteElementSpace *>)
      {
         return &EntityTraits<entity_t>::TypicalFE(*arg)->GetDofToQuad(ir, mode);
      }
      else if constexpr (std::is_same_v<T, const VectorQuadratureSpace *>)
      {
         return nullptr;
      }
      else if constexpr (std::is_same_v<T, const ParameterSpace *>)
      {
         return &arg->GetDofToQuad();
      }
      else
      {
         static_assert(dfem::always_false<T>, "can't use GetDofToQuad on type");
      }
      return nullptr; // Unreachable, but avoids compiler warning
   }, f.data);
}

/// @brief Get the representative finite element for an entity type.
template <typename entity_t>
inline const FiniteElement *GetTypicalFiniteElement(const FieldDescriptor &f)
{
   return std::visit([](auto &&arg) -> const FiniteElement *
   {
      using T = std::decay_t<decltype(arg)>;
      if constexpr (std::is_same_v<T, const FiniteElementSpace *> ||
                    std::is_same_v<T, const ParFiniteElementSpace *>)
      {
         if constexpr (std::is_same_v<entity_t, Entity::Element>)
         {
            return arg->GetTypicalFE();
         }
         else if constexpr (std::is_same_v<entity_t, Entity::BoundaryElement>)
         {
            return arg->GetTypicalTraceElement();
         }
      }
      return nullptr;
   }, f.data);
}

/// @brief Return whether @a f is an ND (H_CURL) or RT (H_DIV) space.
inline bool IsVectorFESpace(const FieldDescriptor &f)
{
   const auto *fe = GetTypicalFiniteElement<Entity::Element>(f);
   return fe && (fe->GetMapType() == FiniteElement::H_DIV ||
                 fe->GetMapType() == FiniteElement::H_CURL);
}

/// @brief Return whether a field operator can be applied to a field.
///
/// The general compatibility rules are:
///
/// - Value<>: any finite element and ParameterSpace
/// - Gradient<>: finite elements with VALUE map type
/// - Curl<>: finite elements with H_CURL map type
/// - Div<>: finite elements with H_DIV map type
/// - Identity<>: ParameterSpace and VectorQuadratureSpace
/// - FunctionalValue<> and Sum<>: VectorQuadratureSpace
template <typename entity_t, typename field_operator_t>
bool IsCompatible(const FieldDescriptor &f)
{
   return std::visit([](auto &&arg)
   {
      using T = std::decay_t<decltype(arg)>;
      if constexpr (std::is_same_v<T, const FiniteElementSpace *> ||
                    std::is_same_v<T, const ParFiniteElementSpace *>)
      {
         if constexpr (is_value_fop_v<field_operator_t>)
         {
            return true;
         }

         const FiniteElement *fe = nullptr;
         if constexpr (std::is_same_v<entity_t, Entity::Element>)
         {
            fe = arg->GetTypicalFE();
         }
         else if constexpr (std::is_same_v<entity_t, Entity::BoundaryElement>)
         {
            fe = arg->GetTypicalTraceElement();
         }

         if (fe == nullptr) { return false; }
         if constexpr (is_gradient_fop_v<field_operator_t>)
         {
            return fe->GetMapType() == FiniteElement::MapType::VALUE;
         }
         else if constexpr (is_curl_fop_v<field_operator_t>)
         {
            return fe->GetMapType() == FiniteElement::MapType::H_CURL &&
                   fe->GetDerivType() == FiniteElement::DerivType::CURL;
         }
         else if constexpr (is_div_fop_v<field_operator_t>)
         {
            return fe->GetMapType() == FiniteElement::MapType::H_DIV &&
                   fe->GetDerivType() == FiniteElement::DerivType::DIV;
         }
         return false;
      }
      else if constexpr (std::is_same_v<T, const ParameterSpace *>)
      {
         return is_identity_fop_v<field_operator_t> ||
                is_value_fop_v<field_operator_t>;
      }
      else if constexpr (std::is_same_v<T, const VectorQuadratureSpace *>)
      {
         return is_identity_fop_v<field_operator_t> ||
                is_functionalvalue_fop_v<field_operator_t> ||
                is_sum_fop_v<field_operator_t>;
      }
      return false;
   }, f.data);
}

/// @brief Check the compatibility of a field operator type with a
/// FieldDescriptor.
///
/// This function checks if the field operator type is compatible with the
/// FieldDescriptor type.
///
/// @param f the field descriptor.
/// @tparam field_operator_t the field operator type.
template <typename entity_t, typename field_operator_t>
void CheckCompatibility(const FieldDescriptor &f)
{
   if constexpr (std::is_same_v<entity_t, Entity::BoundaryElement>)
   {
      // The boundary trace of an ND/RT field would be read as a scalar field.
      MFEM_VERIFY(!IsVectorFESpace(f),
                  "boundary integrators do not support ND/RT fields");
   }
   MFEM_VERIFY((IsCompatible<entity_t, field_operator_t>(f)),
               "FieldOperator is not compatible with its FieldDescriptor");
}

/// @brief Get the size on quadrature point for a field operator type
/// and FieldDescriptor combination.
///
/// @tparam entity_t the entity type (see Entity).
/// @tparam field_operator_t the field operator type.
/// @param f the field descriptor.
/// @returns the size on quadrature point.
template <typename entity_t, typename field_operator_t>
int GetSizeOnQP(const field_operator_t &, const FieldDescriptor &f)
{
   CheckCompatibility<entity_t, field_operator_t>(f);

   if constexpr (is_value_fop<field_operator_t>::value)
   {
      const FiniteElement *fe = GetTypicalFiniteElement<entity_t>(f);
      return GetVDim(f) * (fe ? std::max(fe->GetRangeDim(), 1) : 1);
   }
   else if constexpr (is_gradient_fop<field_operator_t>::value)
   {
      return GetVDim(f) * GetDimension<entity_t>(f);
   }
   else if constexpr (is_curl_fop<field_operator_t>::value)
   {
      const FiniteElement *fe = GetTypicalFiniteElement<entity_t>(f);
      MFEM_VERIFY(fe != nullptr && fe->GetCurlDim() > 0,
                  "Curl FieldOperator requires an H(curl) finite element");
      return GetVDim(f) * fe->GetCurlDim();
   }
   else if constexpr (is_div_fop<field_operator_t>::value)
   {
      return GetVDim(f);
   }
   else if constexpr (is_identity_fop<field_operator_t>::value)
   {
      return GetVDim(f);
   }
   else if constexpr (is_functionalvalue_fop<field_operator_t>::value)
   {
      return GetVDim(f);
   }
   else if constexpr (is_sum_fop<field_operator_t>::value)
   {
      return 1;
   }
   else
   {
      MFEM_ABORT("can't get size on quadrature point for field descriptor");
   }
   return 0; // Unreachable, but avoids compiler warning
}

/// @brief Create a map from field operator types to FieldDescriptor indices.
///
/// @param fields the vector of field descriptors.
/// @param fops the field operator types.
/// @tparam entity_t the entity type (see Entity).
/// @returns an array mapping field operator types to field descriptor indices.
template <typename entity_t, typename field_operator_ts>
std::array<size_t, tuple_size<field_operator_ts>::value>
create_descriptors_to_fields_map(
   const std::vector<FieldDescriptor> &fields,
   field_operator_ts &fops)
{
   std::array<size_t, tuple_size<field_operator_ts>::value> map;

   auto find_id = [](const std::vector<FieldDescriptor> &fields, std::size_t i)
   {
      auto it = std::find_if(begin(fields), end(fields),
                             [&](const FieldDescriptor &field)
      {
         return field.id == i;
      });

      if (it == fields.end())
      {
         return SIZE_MAX;
      }
      return static_cast<size_t>(it - fields.begin());
   };

   auto f = [&](auto &fop, auto &map)
   {
      if constexpr (is_weight_fop<std::decay_t<decltype(fop)>>::value ||
                    is_orientation_fop<std::decay_t<decltype(fop)>>::value)
      {
         // TODO-bug: stealing dimension from the first field
         fop.dim = GetDimension<entity_t>(fields[0]);
         fop.vdim = 1;
         fop.size_on_qp = 1;
         map = SIZE_MAX;
      }
      else
      {
         int i = find_id(fields, fop.GetFieldId());
         if (i != -1)
         {
            fop.dim = GetDimension<entity_t>(fields[i]);
            fop.vdim = GetVDim(fields[i]);
            fop.size_on_qp = GetSizeOnQP<entity_t>(fop, fields[i]);
            map = i;
         }
         else
         {
            MFEM_ABORT("can't find field for id: " << fop.GetFieldId());
         }
      }
   };

   for_constexpr_host<tuple_size<field_operator_ts>::value>([&](auto idx)
   {
      f(get<idx>(fops), map[idx]);
   });

   return map;
}

/// @brief Wrap input memory for a given set of inputs.
template <typename input_t, std::size_t... i>
std::array<DeviceTensor<3>, sizeof...(i)> wrap_input_memory(
   std::array<Vector, sizeof...(i)> &input_qp_mem, int num_qp, int num_entities,
   const input_t &inputs, std::index_sequence<i...>)
{
   return {DeviceTensor<3>(input_qp_mem[i].Write(), get<i>(inputs).size_on_qp, num_qp, num_entities) ...};
}

/// @brief Create input memory for a given set of inputs.
template <typename input_t, std::size_t... i>
std::array<Vector, sizeof...(i)> create_input_qp_memory(
   int num_qp,
   int num_entities,
   input_t &inputs,
   std::index_sequence<i...>)
{
   return {Vector(get<i>(inputs).size_on_qp * num_qp * num_entities)...};
}

/// @brief DofToQuadMap struct
///
/// This struct is used to store the mapping from degrees of freedom to
/// quadrature points for a given field operator type.
///
/// This is used both for scalar and vector finite element mappings.
/// In the second case, the mapping also includes the open 1D basis functions
/// on top of the standard closed one.
struct DofToQuadMap
{
   /// Enumeration for the indices of the mappings B and G.
   enum Index
   {
      QP,
      DIM,
      DOF
   };

   /// @brief Basis functions evaluated at quadrature points.
   ///        For Vector FE this represents the closed 1D basis functions.
   ///
   /// This is a 3D tensor with dimensions (num_qp, dim, num_dofs).
   DeviceTensor<3, const real_t> B;

   /// @brief Gradient of the basis functions evaluated at quadrature points.
   ///        For Vector FE this represents the gradient of the closed 1D basis functions.
   ///
   /// This is a 3D tensor with dimensions (num_qp, dim, num_dofs).
   DeviceTensor<3, const real_t> G;

   /// Open 1D basis and its derivative, for a tensor-product vector
   /// element only; empty for every other family.
   ///
   /// ND/RT elements need two 1D bases, since the dof extent changes per axis:
   ///
   ///   - H(div):  closed along the component's own direction, open transversally
   ///   - H(curl): open along the component's own direction, closed transversally
   ///
   /// The two behaviors are encoded in Closed().
   DeviceTensor<3, const real_t> Bo;
   DeviceTensor<3, const real_t> Go;

   /// Which finite element family this map describes.
   enum Family { SCALAR = 0, HDIV = 1, HCURL = 2 };

   int family = SCALAR;
   int range_dim = 0;   ///< vector families: range dimension (2 or 3)
   int ndof = 0;        ///< vector families: element dofs, sum of block sizes

   /// Number of 1D degrees of freedom, i.e. the DOF extent of @ref B.
   MFEM_HOST_DEVICE int D1D() const { return B.GetShape()[DOF]; }

   /// Number of 1D quadrature points, i.e. the QP extent of @ref B. The closed
   /// and open bases of a vector element share their quadrature rule.
   MFEM_HOST_DEVICE int Q1D() const { return B.GetShape()[QP]; }

   /// True when this map describes a tensor-product vector element (ND/RT),
   /// i.e. when the kernels have to take the component-block path.
   MFEM_HOST_DEVICE bool IsVectorFE() const { return family != SCALAR; }

   /// True when component @a c uses the closed 1D basis along direction @a k.
   MFEM_HOST_DEVICE bool Closed(int c, int k) const
   {
      return (family == HDIV) ? (c == k) : (c != k);
   }

   /// 1D dof extent of component @a c along direction @a k. Directions past the
   /// range dimension are degenerate and have extent 1.
   MFEM_HOST_DEVICE int Extent(int c, int k) const
   {
      if (k >= range_dim) { return 1; }
      return (Closed(c, k) ? B : Bo).GetShape()[DOF];
   }

   /// Number of dofs in the block of component @a c.
   MFEM_HOST_DEVICE int BlockSize(int c) const
   {
      int n = 1;
      for (int k = 0; k < range_dim; k++) { n *= Extent(c, k); }
      return n;
   }

   /// Offset of the block of component @a c in the element vector.
   MFEM_HOST_DEVICE int Offset(int c) const
   {
      int off = 0;
      for (int j = 0; j < c; j++) { off += BlockSize(j); }
      return off;
   }

   /// Return basis matrix for component c along direction k, shaped (q1d x d1d).
   /// Useful to retrieve per axis basis factors, and store it in loop, since
   /// it does not change during the sweep.
   MFEM_HOST_DEVICE const real_t *Basis(int c, int k, bool deriv) const
   {
      const bool closed = Closed(c, k);
      return deriv ? (closed ? G : Go) : (closed ? B : Bo);
   }

   /// Convenience for creating an empty DofToQuadMap.
   static DofToQuadMap Empty(int nqp = 0, int value_dim = 0, int grad_dim = 0,
                             int ndof = 0)
   {
      DofToQuadMap m
      {
         DeviceTensor<3, const real_t>(nullptr, nqp, value_dim, ndof),
         DeviceTensor<3, const real_t>(nullptr, nqp, grad_dim, ndof)
      };
      m.Bo = DeviceTensor<3, const real_t>(nullptr, 0, 0, 0);
      m.Go = DeviceTensor<3, const real_t>(nullptr, 0, 0, 0);
      return m;
   }

   /// @brief Device view of the scalar basis @a dtq.
   static DofToQuadMap Scalar(const DofToQuad &dtq, int value_dim = 1,
                              int grad_dim = 1)
   {
      DofToQuadMap m = Empty();
      m.B = DeviceTensor<3, const real_t>(dtq.B.Read(), dtq.nqpt, value_dim,
                                          dtq.ndof);
      m.G = DeviceTensor<3, const real_t>(dtq.G.Read(), dtq.nqpt, grad_dim,
                                          dtq.ndof);
      return m;
   }

   /// @brief Device view of a tensor-product vector element: the closed basis
   /// @a c in B/G, the open basis @a o in Bo/Go.
   static DofToQuadMap Vector(const DofToQuad &c, const DofToQuad &o,
                              int family, int range_dim, int ndof)
   {
      MFEM_VERIFY(o.ndof == c.ndof - 1 && o.nqpt == c.nqpt,
                  "a vector tensor element expects an open basis with one dof "
                  "less than the closed one and a shared quadrature rule");
      DofToQuadMap m = Scalar(c);
      m.Bo = DeviceTensor<3, const real_t>(o.B.Read(), o.nqpt, 1, o.ndof);
      m.Go = DeviceTensor<3, const real_t>(o.G.Read(), o.nqpt, 1, o.ndof);
      m.family = family;
      m.range_dim = range_dim;
      m.ndof = ndof;
      int total = 0;
      for (int k = 0; k < range_dim; k++) { total += m.BlockSize(k); }
      MFEM_VERIFY(total == ndof, "vector element dof count " << ndof <<
                  " does not match the component-major layout size " << total);
      return m;
   }
};

/// @brief Get the size on quadrature point for a given set of inputs.
///
/// @param inputs the inputs tuple.
/// @returns an array containing the size on quadrature point for each input.
template <typename input_t, std::size_t... i>
std::array<int, sizeof...(i)> get_input_size_on_qp(
   const input_t &inputs,
   std::index_sequence<i...>)
{
   return {get<i>(inputs).size_on_qp...};
}


template <
   typename entity_t,
   typename field_operator_ts,
   std::size_t N = tuple_size<field_operator_ts>::value,
   std::size_t... Is>
std::array<DofToQuadMap, N> create_dtq_maps_impl(
   field_operator_ts &fops,
   const std::vector<const DofToQuad*> &dtqs,
   const std::array<size_t, N> &field_map,
   const std::vector<FieldDescriptor> &fds,
   const IntegrationRule &ir,
   std::index_sequence<Is...>)
{
   auto f = [&](auto fop, std::size_t idx)
   {
      // Get the DofToQuad for a given field operator and return the dimensions
      const auto get_dtq_dims = [&](int idx)
      {
         const auto *dtq = dtqs[field_map[idx]];

         int value_dim = 1;
         int grad_dim = 1;

         // if (dtq == nullptr)
         // {
         //    // For VectorQuadratureSpace with Identity, use the vector dimension
         //    // Data is point-wise at qpts: [nqpt][vdim]
         //    const auto &fd = fds[field_map[idx]];
         //    if (std::holds_alternative<const VectorQuadratureSpace *>(fd.data))
         //    {
         //       const auto *vqs = std::get<const VectorQuadratureSpace *>(fd.data);
         //       value_dim = vqs->GetVDim();
         //    }
         //    return std::tuple{dtq, value_dim, grad_dim};
         // }

         if ((!is_identity_fop<decltype(fop)>::value) &&
             (!is_functionalvalue_fop<decltype(fop)>::value) &&
             (dtq->FE != nullptr) &&
             (dtq->mode != DofToQuad::Mode::TENSOR))
         {
            value_dim = dtq->FE->GetRangeDim() ? dtq->FE->GetRangeDim() : 1;
            grad_dim = dtq->FE->GetDim();
         }
         return std::tuple{dtq, value_dim, grad_dim};
      };

      if constexpr (is_value_fop<decltype(fop)>::value ||
                    is_gradient_fop<decltype(fop)>::value ||
                    is_div_fop_v<decltype(fop)> ||
                    is_curl_fop_v<decltype(fop)>)
      {
         auto [dtq, value_dim, grad_dim] = get_dtq_dims(idx);
         // ParameterSpace: dtq is non-null but has no B/G data (nqpt/ndof
         // uninitialized, B.Size()==0). Treat as a pass-through
         // (which_input=-1); only dependent inputs need B/G tensors.
         if (dtq == nullptr || dtq->B.Size() == 0)
         {
            return DofToQuadMap::Empty();
         }

         // A tensor-product vector element (ND/RT) carries a second, open 1D
         // basis; every other space is described by the single basis above.
         if (const auto *vte =
                dynamic_cast<const VectorTensorFiniteElement *>(dtq->FE))
         {
            const int map_type = vte->GetMapType();
            const int family = (map_type == FiniteElement::H_DIV)
                               ? DofToQuadMap::HDIV
                               : (map_type == FiniteElement::H_CURL)
                               ? DofToQuadMap::HCURL
                               : DofToQuadMap::SCALAR;
            if (family != DofToQuadMap::SCALAR)
            {
               return DofToQuadMap::Vector(
                         vte->GetDofToQuad(ir, DofToQuad::TENSOR),
                         vte->GetDofToQuadOpen(ir, DofToQuad::TENSOR),
                         family, vte->GetRangeDim(), vte->GetDof());
            }
         }
         return DofToQuadMap::Scalar(*dtq, value_dim, grad_dim);
      }
      else if constexpr (std::is_same_v<decltype(fop), Weight> ||
                         std::is_same_v<decltype(fop), Orientation>)
      {
         return DofToQuadMap::Empty(1, 1, 1, 1);
      }
      else if constexpr (is_identity_fop<decltype(fop)>::value ||
                         is_sum_fop<decltype(fop)>::value ||
                         is_functionalvalue_fop<decltype(fop)>::value)
      {
         auto [dtq, value_dim, grad_dim] = get_dtq_dims(idx);

         const auto &fd = fds[field_map[idx]];
         int mesh_dimension = -1;
         if (std::holds_alternative<const VectorQuadratureSpace *>(fd.data))
         {
            const auto *vqs = std::get<const VectorQuadratureSpace *>(fd.data);
            mesh_dimension =
               EntityTraits<entity_t>::Dimension(*vqs->GetSpace()->GetMesh());
         }
         else
         {
            MFEM_ABORT("identity/sum only implemented for VectorQuadratureSpace");
         }

         // bool use_tensor_dtq = false;
         // for (const auto *candidate_dtq : dtqs)
         // {
         //    if (candidate_dtq != nullptr)
         //    {
         //       use_tensor_dtq = (candidate_dtq->mode == DofToQuad::Mode::TENSOR);
         //       break;
         //    }
         // }

         // TODO: force tensor dtq rn, figure out a better way to handle this

         int nqpt = ir.GetNPoints();
         int ndof = nqpt;
         const int q1d = tensor_1d_size(ir.GetNPoints(), mesh_dimension);
         nqpt = q1d;
         ndof = q1d;

         return DofToQuadMap::Empty(nqpt, value_dim, grad_dim, ndof);
      }
      else
      {
         static_assert(dfem::always_false<decltype(fop)>,
                       "field operator type is not implemented");
      }
      return DofToQuadMap::Empty(); // Unreachable, silences a warning
   };
   return std::array<DofToQuadMap, N>
   {
      f(get<Is>(fops), Is)...
   };
}

/// @brief Create DofToQuad maps for a given set of field operators.
///
/// @param fops field operators
/// @param dtqmaps DofToQuad maps
/// @param to_field_map mapping from input indices to field indices
/// @param fds field descriptors
/// @param ir integration rule
/// @tparam entity_t type of the entity
/// @return array of DofToQuad maps
template <
   typename entity_t,
   typename field_operator_ts,
   std::size_t num_fields>
std::array<DofToQuadMap, num_fields> create_dtq_maps(
   field_operator_ts &fops,
   const std::vector<const DofToQuad*> &dtqmaps,
   const std::array<size_t, num_fields> &to_field_map,
   const std::vector<FieldDescriptor> &fds,
   const IntegrationRule &ir)
{
   return create_dtq_maps_impl<entity_t>(
             fops, dtqmaps,
             to_field_map,
             fds, ir,
             std::make_index_sequence<num_fields> {});
}

struct QLayoutEntry
{
   std::type_index type;
   std::vector<int> layout;

   template <class Fop>
   QLayoutEntry(Fop, std::initializer_list<int> idx) :
      type(typeid(Fop)), layout(idx) {}
};

inline static void ExtractQLayouts(
   const std::initializer_list<QLayoutEntry> entries,
   std::unordered_map<std::type_index, std::vector<int>>& out)
{
   for (const auto& e : entries)
   {
      out[e.type] = e.layout;
   }
}

namespace detail
{

/// @brief Device implementation of A + B for two finalized SparseMatrix objects
inline SparseMatrix *AddSparseMatrices(const SparseMatrix &A,
                                       const SparseMatrix &B)
{
   MFEM_VERIFY(A.Height() == B.Height() && A.Width() == B.Width(),
               "the matrices differ in size");
   const int n = A.Height();
   const int *Ai = A.ReadI(), *Aj = A.ReadJ(), *Bi = B.ReadI(), *Bj = B.ReadJ();
   const real_t *Ad = A.ReadData(), *Bd = B.ReadData();

   auto *C = new SparseMatrix;
   C->OverrideSize(n, A.Width());
   C->GetMemoryI().New(n + 1, C->GetMemoryI().GetMemoryType());
   int *Ci = C->WriteI();

   // 1. Entries per row: A's, plus B's on columns A lacks. Ci[n] = 0.
   mfem::forall(n + 1, [=] MFEM_HOST_DEVICE (int r)
   {
      int count = 0;
      if (r < n)
      {
         count = Ai[r + 1] - Ai[r];
         for (int kb = Bi[r]; kb < Bi[r + 1]; kb++)
         {
            bool in_A = false;
            for (int ka = Ai[r]; ka < Ai[r + 1] && !in_A; ka++)
            {
               in_A = (Aj[ka] == Bj[kb]);
            }
            count += in_A ? 0 : 1;
         }
      }
      Ci[r] = count;
   });

   // 2. Row offsets; Ci[n] becomes the number of entries.
   ExclusiveScan(true, Ci, Ci, n + 1, 0);

   // 3. Allocate J and data, copying only Ci[n] to the host.
   int nnz;
   Memory<int> last(C->GetMemoryI(), n, 1);
   last.CopyToHost(&nnz, 1);
   last.Delete();
   C->GetMemoryJ().New(nnz, C->GetMemoryJ().GetMemoryType());
   C->GetMemoryData().New(nnz, C->GetMemoryData().GetMemoryType());
   int *Cj = C->WriteJ();
   real_t *Cd = C->WriteData();

   // 4. Write each row: A's entries plus B's on the same columns, then B's on
   //    columns A lacks.
   mfem::forall(n, [=] MFEM_HOST_DEVICE (int r)
   {
      int k = Ci[r];
      for (int ka = Ai[r]; ka < Ai[r + 1]; ka++)
      {
         real_t v = Ad[ka];
         for (int kb = Bi[r]; kb < Bi[r + 1]; kb++)
         {
            if (Bj[kb] == Aj[ka]) { v += Bd[kb]; }
         }
         Cj[k] = Aj[ka];
         Cd[k] = v;
         k++;
      }
      for (int kb = Bi[r]; kb < Bi[r + 1]; kb++)
      {
         bool in_A = false;
         for (int ka = Ai[r]; ka < Ai[r + 1] && !in_A; ka++)
         {
            in_A = (Aj[ka] == Bj[kb]);
         }
         if (!in_A)
         {
            Cj[k] = Bj[kb];
            Cd[k] = Bd[kb];
            k++;
         }
      }
   });
   return C;
}

} // namespace detail

} // namespace mfem::future

#endif // MFEM_USE_MPI
