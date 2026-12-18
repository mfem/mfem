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

#ifndef MFEM_TENSOR_ARRAYS_HPP
#define MFEM_TENSOR_ARRAYS_HPP

#include "tensor.hpp"
#include "../general/enzyme.hpp"
#include <cstddef>     // std::size_t
#include <type_traits> /* std::remove_cv_t, std::remove_reference_t,
                          std::is_const_v */
#include <utility>     /* std::forward, std::index_sequence,
                          std::make_index_sequence */
#include <algorithm>   // std::min
#include <tuple>       // std::apply, std::tuple_size_v

namespace mfem
{

namespace future
{

namespace detail
{

template <std::size_t... Is, typename Fn>
constexpr inline void for_unrolled_simple(std::index_sequence<Is...>, Fn &&fn)
{
   (fn(Is), ...);
}


template <int... loop_sizes>
MFEM_ENZYME_INACTIVE
constexpr inline auto to_multiindex(std::size_t i)
{
   constexpr auto dims = sizeof...(loop_sizes);
   constexpr tensor<std::size_t,dims> sizes{loop_sizes...};
   tensor<std::size_t,dims> is{};  // value initialization with zeros
   for (std::size_t d = 0; d < dims; d++)
   {
      is[d] = i%sizes[d];
      i /= sizes[d];
   }
   return is;
}

// lambda_t:
// - input: const tensor<std::size_t,sizeof...(loop_sizes)> &
// - output: void
// Note: 0D loop executes the lambda one time with a tensor of dim 0.
template <int... loop_sizes, typename lambda_t>
constexpr inline void for_multiindex(lambda_t &&f)
{
   constexpr auto dims = sizeof...(loop_sizes);
   if constexpr (dims == 0)
   {
      f(tensor<std::size_t,0> {});
   }
   else
   {
      if constexpr (std::min({loop_sizes...}) > 0)
      {
         constexpr auto total_loop_size = (loop_sizes * ...);
         for_unrolled_simple(std::make_index_sequence<total_loop_size> {},
                             [&f](std::size_t i)
         {
            f(to_multiindex<loop_sizes...>(i));
         });
      }
   }
}

} // namespace detail


/// Multi-dimensional array of tensors of the same size.
/** The array sizes are dynamic while the tensor sizes are static, i.e. template
    parameters.

    This class provides flexible global data layout where the dynamic (array)
    dimensions and the tensor dimensions are stored in memory using a runtime
    defined strided layout. */
template <typename scalar_t, int ndims, int... tensor_sizes>
class tensor_ndarray
{
   static_assert(ndims >= 0);

public:
   using scalar_type = scalar_t;
   using tensor_type = tensor<std::remove_cv_t<scalar_t>,tensor_sizes...>;

   static constexpr auto tensor_dims = sizeof...(tensor_sizes);
   static constexpr auto total_dims = ndims + tensor_dims;
   // Note: this method can be replaced with a static constrexpr data member,
   // however, nvcc has issues with that implementation.
   static constexpr auto tensor_sizes_array() noexcept
   {
      return tensor<std::size_t, tensor_dims> {tensor_sizes...};
   }

private:
   scalar_t *m_data;  /// Global data array. Not owned.
   tensor<std::size_t,ndims> dyn_sizes;
   tensor<std::size_t,total_dims> strides;

public:
   /** @brief Constructor with the default, column-major or left, layout where
       the dynamic dimensions are first, on the left, and the tensor dimensions
       are second. */
   MFEM_HOST_DEVICE
   tensor_ndarray(scalar_t *ptr, tensor<std::size_t,ndims> dynamic_sizes)
      : m_data(ptr), dyn_sizes(dynamic_sizes), strides{}
   {
      tensor<std::size_t,total_dims> default_perm{};
      for (std::size_t i = 0; i < total_dims; i++)
      {
         default_perm[i] = i;
      }
      set_layout(default_perm);
   }

   /// Access the underlying global data array.
   MFEM_HOST_DEVICE scalar_t *data() const { return m_data; }

   /// Number of dynamic array dimensions.
   static constexpr std::size_t rank() { return ndims; }

   /// Array size in the @a k-th dynamic dimension.
   MFEM_HOST_DEVICE std::size_t size(int k = 0) const { return dyn_sizes[k]; }

   /// Returns the product of all sizes of the dynamic dimensions.
   MFEM_HOST_DEVICE std::size_t total_size() const
   {
      std::size_t t = 1;
      for (int d = 0; d < ndims; d++)
      {
         t *= dyn_sizes[d];
      }
      return t;
   }

   /// Number of tensor (static) dimensions.
   static constexpr std::size_t tensor_rank() { return tensor_dims; }

   /// Tensor size in the @a k-th tensor (static) dimension.
   static constexpr std::size_t tensor_size(int k = 0)
   {
      return tensor_sizes_array()[k];
   }

   /// Returns the product of all sizes of the static (tensor) dimensions.
   static constexpr std::size_t total_tensor_size()
   { return (std::size_t(1) * ... * std::size_t(tensor_sizes)); }

   /// Set the global data layout based on the given permutation @a perm.
   /** The entries of @a perm are numbers identifying either a dynamic or a
       tensor (static) dimension. Values in the range [0,rank()) identify the
       dynamic dimensions and values in the range [rank(),rank()+tensor_rank())
       identify the tensor dimensions. The first entry in @a perm determines
       which dynamic or tensor dimension will have stride 1. The k-th entry of
       @a perm determines which dimension will use the next stride which is
       defined as the product of the sizes of all k-1 previous dimensions from
       @a perm.

       @note The default layout corresponds to the identity permutation:
       { 0, 1, ..., rank()+tensor_rank()-1 }.

       @note This method does not permute the global 1D data array. */
   MFEM_HOST_DEVICE
   MFEM_ENZYME_INACTIVE
   void set_layout(tensor<std::size_t,rank()+tensor_rank()> perm)
   {
      std::size_t stride = 1;
      for (std::size_t d_g = 0; d_g < total_dims; d_g++)
      {
         const auto d_l = perm[d_g];
         strides[d_l] = stride;
         stride *= (d_l < ndims) ? dyn_sizes[d_l] : tensor_size(d_l-ndims);
      }
   }

   /** @brief Compute the dynamic offset for a given dynamic multi-index @a is.
       The total offset in the global data array is the sum of the dynamic and
       static (tensor) offsets. */
   MFEM_HOST_DEVICE
   std::size_t get_dynamic_offset(const tensor<std::size_t,rank()> &is) const
   {
      std::size_t dynamic_offset = 0;
      for (int d = 0; d < ndims; d++)
      {
         dynamic_offset += is[d]*strides[d];
      }
      return dynamic_offset;
   }

   /** @brief Compute the static (tensor) offset for a given tensor multi-index
       @a js. The total offset in the global data array is the sum of the
       dynamic and static (tensor) offsets. */
   MFEM_HOST_DEVICE
   std::size_t get_static_offset(
      const tensor<std::size_t,tensor_rank()> &js) const
   {
      std::size_t static_offset = 0;
      if constexpr (tensor_dims > 0)
      {
         for (std::size_t d = 0; d < tensor_dims; d++)
         {
            static_offset += js[d]*strides[ndims+d];
         }
      }
      return static_offset;
   }

   /** @brief Return a local tensor extracted from the global data array
       corresponding to the given dynamic multi-index @a is. */
   /** @note Return a const tensor to prevent attempts to assign to the
       temporary object which is considered a mistake. */
   MFEM_HOST_DEVICE
   const tensor_type get_tensor(tensor<std::size_t,rank()> is) const
   {
      tensor_type result{};
      const std::size_t dynamic_offset = get_dynamic_offset(is);
      detail::for_multiindex<tensor_sizes...>(
         [&result, this, dynamic_offset](
            const tensor<std::size_t,tensor_rank()> &js)
      {
         ::mfem::future::apply(result, js) =
            m_data[dynamic_offset + get_static_offset(js)];
      });
      return result;
   }

   /** @brief Return a local tensor extracted from the global data array
       corresponding to the given dynamic indices @a is. */
   /** @note Return a const tensor to prevent attempts to assign to the
       temporary object which is considered a mistake. */
   template <typename... index_types> MFEM_HOST_DEVICE
   const tensor_type get_tensor(index_types... is) const
   {
      static_assert(sizeof...(is) == rank(), "invalid number of indices!");
      return get_tensor(tensor<std::size_t,rank()> {std::size_t(is)...});
   }

   /** @brief Returns one of the following depending on the type scalar_t:
       - get_tensor(tensor<std::size_t,rank()>) iff scalar_t is const,
       - get_accessor(tensor<std::size_t,rank()>) iff scalar_t is not
         const. */
   MFEM_HOST_DEVICE
   decltype(auto) operator()(tensor<std::size_t,rank()> is) const
   {
      if constexpr (std::is_const_v<scalar_t>) { return get_tensor(is); }
      else { return get_accessor(is); }
   }

   /** @brief Returns one of the following depending on the type scalar_t:
       - get_tensor(index_types...) iff scalar_t is const,
       - get_accessor(index_types...) iff scalar_t is not const. */
   template <typename... index_types> MFEM_HOST_DEVICE
   decltype(auto) operator()(index_types... is) const
   {
      if constexpr (std::is_const_v<scalar_t>) { return get_tensor(is...); }
      else { return get_accessor(is...); }
   }

   /** @brief Helper class facilitating the reading/writing of local tensor
       objects to the global data array of the tensor_ndarray. */
   class tensor_accessor
   {
   private:
      tensor<std::size_t,tensor_rank()> strides;
      scalar_t *offset_data;  /// Not owned

   public:
      /** @brief Construct a tensor_accessor to @a base for the given dynamic
          multi-index @a is.

          This object is allowed to outlive the @a base array. */
      MFEM_HOST_DEVICE
      tensor_accessor(const tensor_ndarray &base,
                      const tensor<std::size_t,rank()> &is)
         : strides{}, offset_data(base.data())
      {
         if constexpr (total_tensor_size() != 0)
         {
            offset_data += base.get_dynamic_offset(is);
         }
         for (std::size_t d = 0; d < tensor_dims; d++)
         {
            strides[d] = base.strides[ndims+d];
         }
      }

      /// Enable default copy construction: shallow copy
      MFEM_HOST_DEVICE
      tensor_accessor(const tensor_accessor &) = default;

      /// Enable default move construction: shallow copy
      MFEM_HOST_DEVICE
      tensor_accessor(tensor_accessor &&) = default;

      /// Delete copy assignment to avoid ambiguity that it does deep copy
      MFEM_HOST_DEVICE
      tensor_accessor &operator=(const tensor_accessor &) = delete;

      /// Delete move assignment to avoid ambiguity that it does deep copy
      MFEM_HOST_DEVICE
      tensor_accessor &operator=(tensor_accessor &&) = delete;

      /// Compute the tensor offset for a given tensor multi-index
      MFEM_HOST_DEVICE
      std::size_t get_offset(const tensor<std::size_t,tensor_rank()> &js) const
      {
         std::size_t offset = 0;
         if constexpr (tensor_dims > 0)
         {
            for (std::size_t d = 0; d < tensor_dims; d++)
            {
               offset += js[d]*strides[d];
            }
         }
         return offset;
      }

      /// Read-write access to a particular entry of the referenced tensor.
      /** The returned reference points to the corresponding entry in the global
          data array of the base tensor_ndarray. */
      MFEM_HOST_DEVICE
      scalar_t &operator()(const tensor<std::size_t,tensor_rank()> &js) const
      {
         return offset_data[get_offset(js)];
      }

      /// Read-write access to a particular entry of the referenced tensor.
      /** The returned reference points to the corresponding entry in the global
          data array of the base tensor_ndarray. */
      template <typename... index_types> MFEM_HOST_DEVICE
      scalar_t &operator()(index_types... js) const
      {
         static_assert(sizeof...(js) == tensor_rank(),
                       "invalid number of indices!");
         return operator()({std::size_t(js)...});
      }

      /** @brief Write a tensor to the referenced tensor in the global data
          array of the base tensor_ndarray. */
      MFEM_HOST_DEVICE
      tensor_accessor &operator=(const tensor_type &rhs)
      {
         detail::for_multiindex<tensor_sizes...>(
            [&](const tensor<std::size_t,tensor_rank()> &js)
         {
            operator()(js) = ::mfem::future::apply(rhs, js);
         });
         return *this;
      }

      /** @brief For 0D (scalar) tensor arrays, allow direct binding as a
          scalar reference so that @c array(i) can be passed to functions
          expecting a @c scalar_t& in/out parameter. */
      template <bool Enable = (sizeof...(tensor_sizes) == 0),
                std::enable_if_t<Enable, int> = 0>
      MFEM_HOST_DEVICE
      operator scalar_t &() const
      {
         return *offset_data;
      }

      /** @brief Return a local tensor extracted from the global data array
          corresponding to the tensor_accessor. */
      /** @note Return a const tensor to prevent attempts to assign to the
          temporary object which is considered a mistake. */
      MFEM_HOST_DEVICE
      const tensor_type get_tensor() const
      {
         tensor_type result{};
         detail::for_multiindex<tensor_sizes...>(
            [&result, this](const tensor<std::size_t,tensor_rank()> &js)
         {
            ::mfem::future::apply(result, js) = operator()(js);
         });
         return result;
      }
   };

   /** @brief Get a tensor_accessor object referencing the tensor stored at the
       dynamic multi-index @a is. This object can be used to write tensor
       objects into the global data array of the tensor_ndarray. */
   MFEM_HOST_DEVICE
   tensor_accessor get_accessor(tensor<std::size_t,rank()> is) const
   {
      return tensor_accessor(*this, is);
   }

   /** @brief Get a tensor_accessor object referencing the tensor stored at the
       dynamic indices @a is. This object can be used to write tensor objects
       into the global data array of the tensor_ndarray. */
   template <typename... index_types> MFEM_HOST_DEVICE
   tensor_accessor get_accessor(index_types... is) const
   {
      static_assert(sizeof...(is) == rank(), "invalid number of indices!");
      return get_accessor(tensor<std::size_t,rank()> {std::size_t(is)...});
   }
};


/** @brief Construct a tensor_ndarray where only the tensor sizes have to be
    explicitly given as template parameters, the rest can be deduced from the
    function call arguments. */
template <int... tensor_sizes, typename scalar_t, typename... dyn_sizes_t>
MFEM_HOST_DEVICE
decltype(auto) make_tensor_ndarray(scalar_t *ptr, dyn_sizes_t... dynamic_sizes)
{
   return tensor_ndarray<scalar_t,sizeof...(dynamic_sizes),tensor_sizes...>(
             ptr, {std::size_t(dynamic_sizes)...});
}


/// Alias for make_tensor_ndarray = make_tensor_array.
template <int... tensor_sizes, typename scalar_t, typename... dyn_sizes_t>
MFEM_HOST_DEVICE
decltype(auto) make_tensor_array(scalar_t *ptr, dyn_sizes_t... dynamic_sizes)
{
   return tensor_ndarray<scalar_t,sizeof...(dynamic_sizes),tensor_sizes...>(
             ptr, {std::size_t(dynamic_sizes)...});
}


/// Short name for one-dimensional tensor_ndarray: tensor_array.
template <typename scalar_t, int... tensor_sizes>
using tensor_array = tensor_ndarray<scalar_t, 1, tensor_sizes...>;

} // namespace mfem::future

} // namespace mfem

#endif // MFEM_TENSOR_ARRAYS_HPP
