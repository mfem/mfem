// Copyright (c) 2010-2025, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

// Implementation of data type vector

#include "../general/forall.hpp"
#include "../general/reducers.hpp"
#include "../general/hash.hpp"
#include "../general/scan.hpp"
#include "vector.hpp"

#ifdef MFEM_USE_OPENMP
#include <omp.h>
#endif

#include <iostream>
#include <cmath>
#include <ctime>

namespace mfem
{

/**
 * Reducer for helping to compute L2-norms. Given two partial results:
 * a0 = sum_i (|v_i|/a1)^2
 * b0 = sum_j (|v_j|/b1)^2 (j disjoint from i for vector v)
 * computes:
 * a1 = max(a1, b1)
 * a0 = (a1 == 0 ? 0 : sum_{k in union(i,j)} (|v_k|/a1)^2)
 *
 * This form is resiliant against overflow/underflow, similar to std::hypot
 */
struct L2Reducer
{
   using value_type = DevicePair<double, double>;
   static MFEM_HOST_DEVICE void Join(value_type& a, const value_type &b)
   {
      double scale = fmax(a.second, b.second);
      if (scale > 0)
      {
         double s = a.second / scale;
         a.first *= s * s;
         s = b.second / scale;
         a.first += b.first * s * s;
         a.second = scale;
      }
   }

   static MFEM_HOST_DEVICE void SetInitialValue(value_type &a)
   {
      a.first = 0;
      a.second = 0;
   }
};

/**
 * Reducer for helping to compute Lp-norms. Given two partial results:
 * a0 = sum_i (|v_i|/a1)^p
 * b0 = sum_j (|v_j|/b1)^p (j disjoint from i for vector v)
 * computes:
 * a1 = max(a1, b1)
 * a0 = (a1 == 0 ? 0 : sum_{k in union(i,j)} (|v_k|/a1)^p)
 *
 * This form is resiliant against overflow/underflow, similar to std::hypot
 */
struct LpReducer
{
   double p;
   using value_type = DevicePair<double, double>;
   MFEM_HOST_DEVICE void Join(value_type& a, const value_type &b) const
   {
      double scale = fmax(a.second, b.second);
      if (scale > 0)
      {
         a.first = a.first * pow(a.second / scale, p) +
         b.first * pow(b.second / scale, p);
         a.second = scale;
      }
   }

   static MFEM_HOST_DEVICE void SetInitialValue(value_type &a)
   {
      a.first = 0;
      a.second = 0;
   }
};

static Array<double>& vector_workspace()
{
   static Array<double> instance;
   return instance;
}

static Array<DevicePair<double, double>> &Lpvector_workspace()
{
   static Array<DevicePair<double, double>> instance;
   return instance;
}

void Vector::ResetStorage(VectorPrecision precision)
{
   MFEM_VERIFY(Capacity() == 0, "cannot change live Vector storage");
   switch (precision)
   {
      case VectorPrecision::SINGLE: storage.emplace<Memory<float>>(); break;
      case VectorPrecision::DOUBLE: storage.emplace<Memory<double>>(); break;
      default: MFEM_ABORT("unsupported Vector precision");
   }
}

Vector::Vector(int n) : Vector(n, PrecisionOf<real_t>()) { }

Vector::Vector(int n, VectorPrecision precision) : size(n)
{
   MFEM_VERIFY(n >= 0, "negative Vector size");
   ResetStorage(precision);
   if (n) { VisitMemory([&](auto &mem) { mem.New(n); }); }
}

Vector::Vector(int n, VectorPrecision precision, MemoryType mt) : size(n)
{
   MFEM_VERIFY(n >= 0, "negative Vector size");
   ResetStorage(precision);
   VisitMemory([&](auto &mem) { mem.New(n, mt); });
}

Vector::Vector(int n, VectorPrecision precision, MemoryType h_mt, MemoryType d_mt)
: size(n)
{
   MFEM_VERIFY(n >= 0, "negative Vector size");
   ResetStorage(precision);
   VisitMemory([&](auto &mem) { mem.New(n, h_mt, d_mt); });
}

Vector::Vector(const Vector &v) : Vector(v, v.GetPrecision()) { }

Vector::Vector(const Vector &v, VectorPrecision precision)
: Vector(v.Size(), precision, v.GetMemoryType())
{
   UseDevice(v.UseDevice());
   *this = v;
}

Vector::Vector(Vector &&v) : size(0)
{
   v.VerifyPrecision(v.GetPrecision());
   storage = std::move(v.storage);
   size = v.size;
   v.size = 0;
}

void Vector::SetSize(int n)
{
   SetSize(n, GetMemoryType());
}

void Vector::SetSize(int n, MemoryType mt)
{
   MFEM_VERIFY(n >= 0, "negative Vector size");
   const bool same_mt = mt == GetMemoryType();
   if (same_mt && n <= Capacity()) { size = n; return; }
   const bool use_dev = UseDevice();
   VisitMemory([&](auto &mem)
   {
      const MemoryType d_mt = same_mt ? mem.GetDeviceMemoryType() : MemoryType::DEFAULT;
      mem.Delete();
      if (n) { mem.New(n, mt); }
      else { mem.Reset(); }
      if (d_mt != MemoryType::DEFAULT) { mem.SetDeviceMemoryType(d_mt); }
      mem.UseDevice(use_dev);
   });
   size = n;
}

void Vector::Reserve(int n)
{
   if (n <= Capacity()) { return; }
   VisitMemory([&](auto &mem)
   {
      Memory<MemoryValue<decltype(mem)>> tmp(n, mem.GetMemoryType());
      tmp.SetDeviceMemoryType(mem.GetDeviceMemoryType());
      tmp.CopyFrom(mem, size);
      tmp.UseDevice(mem.UseDevice());
      mem.Delete();
      mem = std::move(tmp);
   });
}

void Vector::NewMemoryAndSize(const Memory<real_t> &mem, int n, bool own_mem)
{
   NewMemoryAndSize<real_t>(mem, n, own_mem);
}

void Vector::MakeRef(Vector &base, int offset, int n)
{
   VerifyPrecision(base.GetPrecision());
   MFEM_VERIFY(this != &base, "a Vector cannot alias itself");
   MFEM_VERIFY(offset >= 0 && n >= 0 && offset <= base.Size() - n,
      "invalid Vector subview");
   DeleteStorage();
   ResetStorage(base.GetPrecision());
   VisitMemory([&](auto &mem)
   { mem.MakeAlias(base.GetMemoryAs<MemoryValue<decltype(mem)>>(), offset, n); });
   size = n;
}

void Vector::MakeRef(Vector &base, int offset) { MakeRef(base, offset, size); }

void Vector::Destroy()
{
   const bool use_dev = UseDevice();
   DeleteStorage();
   size = 0;
   UseDevice(use_dev);
}

real_t Vector::GetValue(int i) const
{
   MFEM_VERIFY(i >= 0 && i < size, "Vector index out of bounds");
   return ReadDispatch(false, [&](const auto *p) -> real_t { return p[i]; });
}

void Vector::SetValue(int i, real_t value)
{
   MFEM_VERIFY(i >= 0 && i < size, "Vector index out of bounds");
   ReadWriteDispatch(false, [&](auto *p) { p[i] = value; });
}

int Vector::CheckFinite() const
{
   return ReadDispatch(false, [&](const auto *p)
   {
      int bad = 0;
      for (int i = 0; i < size; i++) { bad += !std::isfinite(p[i]); }
      return bad;
   });
}

void Vector::Load(std::istream **in, int np, int *dim)
{
   int i, j, s;

   s = 0;
   for (i = 0; i < np; i++)
   {
      s += dim[i];
   }

   SetSize(s);
   return WriteDispatch(false, [&](auto data) -> void
   {

      int p = 0;
      for (i = 0; i < np; i++)
      {
         for (j = 0; j < dim[i]; j++)
         {
            *in[i] >> data[p++];
            // Clang's libc++ sets the failbit when (correctly) parsing subnormals,
            // so we reset the failbit here.
            if (!*in[i] && errno == ERANGE)
            {
               in[i]->clear();
            }
         }
      }
   });
}

void Vector::Load(std::istream &in, int Size)
{
   SetSize(Size);
   return WriteDispatch(false, [&](auto data) -> void
   {

      for (int i = 0; i < size; i++)
      {
         in >> data[i];
         // Clang's libc++ sets the failbit when (correctly) parsing subnormals,
         // so we reset the failbit here.
         if (!in && errno == ERANGE)
         {
            in.clear();
         }
      }
   });
}

real_t &Vector::Elem(int i)
{
   return operator()(i);
}

const real_t &Vector::Elem(int i) const
{
   return operator()(i);
}

real_t Vector::operator*(const real_t *v) const
{
   return ReadDispatch(false, [&](auto data) -> real_t
   {
      double dot = 0.0;
#ifdef MFEM_USE_LEGACY_OPENMP
   #pragma omp parallel for reduction(+:dot)
#endif
      for (int i = 0; i < size; i++)
      {
         dot += double(data[i]) * double(v[i]);
      }
      return dot;
   });
}

Vector &Vector::operator=(const real_t *v)
{
   return WriteDispatch(false, [&](auto *dst) -> Vector &
   {
      for (int i = 0; i < size; i++) { dst[i] = v[i]; }
      return *this;
   });
}

Vector &Vector::operator=(const Vector &v)
{
   if (this == &v) { return *this; }
   SetSize(v.Size());
   if (!size) { return *this; }
   const bool use_dev = UseDevice() || v.UseDevice();
   const int n = size;
   return v.ReadDispatch(use_dev, [&](const auto *src) -> Vector &
   {
      return WriteDispatch(use_dev, [&](auto *dst) -> Vector &
      {
         mfem::forall_switch(use_dev, n, [=] MFEM_HOST_DEVICE (int i)
         { dst[i] = src[i]; });
         return *this;
      });
   });
}

Vector &Vector::operator=(Vector &&v)
{
   if (this != &v)
   {
      v.Swap(*this);
      v.Destroy();
   }
   return *this;
}

Vector &Vector::operator=(real_t value)
{
   const bool use_dev = UseDevice();
   const int N = size;
   return WriteDispatch(use_dev, [&](auto y) -> Vector &
   {
      mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { y[i] = value; });
      return *this;
   });
}

Vector &Vector::operator*=(real_t c)
{
   const bool use_dev = UseDevice();
   const int N = size;
   return ReadWriteDispatch(use_dev, [&](auto y) -> Vector &
   {
      mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { y[i] *= c; });
      return *this;
   });
}

Vector &Vector::operator*=(const Vector &v)
{
   MFEM_ASSERT(size == v.size, "incompatible Vectors!");

   const bool use_dev = UseDevice() || v.UseDevice();
   const int N = size;
   return v.ReadDispatch(use_dev, [&](auto x) -> Vector &
   {
      return ReadWriteDispatch(use_dev, [&](auto y) -> Vector &
      {
         mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { y[i] *= x[i]; });
         return *this;
      });
   });
}

Vector &Vector::operator/=(real_t c)
{
   const bool use_dev = UseDevice();
   const int N = size;
   const real_t m = 1.0/c;
   return ReadWriteDispatch(use_dev, [&](auto y) -> Vector &
   {
      mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { y[i] *= m; });
      return *this;
   });
}

Vector &Vector::operator/=(const Vector &v)
{
   MFEM_ASSERT(size == v.size, "incompatible Vectors!");

   const bool use_dev = UseDevice() || v.UseDevice();
   const int N = size;
   return v.ReadDispatch(use_dev, [&](auto x) -> Vector &
   {
      return ReadWriteDispatch(use_dev, [&](auto y) -> Vector &
      {
         mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { y[i] /= x[i]; });
         return *this;
      });
   });
}

Vector &Vector::operator-=(real_t c)
{
   const bool use_dev = UseDevice();
   const int N = size;
   return ReadWriteDispatch(use_dev, [&](auto y) -> Vector &
   {
      mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { y[i] -= c; });
      return *this;
   });
}

Vector &Vector::operator-=(const Vector &v)
{
   MFEM_ASSERT(size == v.size, "incompatible Vectors!");

   const bool use_dev = UseDevice() || v.UseDevice();
   const int N = size;
   return v.ReadDispatch(use_dev, [&](auto x) -> Vector &
   {
      return ReadWriteDispatch(use_dev, [&](auto y) -> Vector &
      {
         mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { y[i] -= x[i]; });
         return *this;
      });
   });
}

Vector &Vector::operator+=(real_t c)
{
   const bool use_dev = UseDevice();
   const int N = size;
   return ReadWriteDispatch(use_dev, [&](auto y) -> Vector &
   {
      mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { y[i] += c; });
      return *this;
   });
}

Vector &Vector::operator+=(const Vector &v)
{
   MFEM_ASSERT(size == v.size, "incompatible Vectors!");

   const bool use_dev = UseDevice() || v.UseDevice();
   const int N = size;
   return v.ReadDispatch(use_dev, [&](auto x) -> Vector &
   {
      return ReadWriteDispatch(use_dev, [&](auto y) -> Vector &
      {
         mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { y[i] += x[i]; });
         return *this;
      });
   });
}

Vector &Vector::Add(const real_t a, const Vector &Va)
{
   MFEM_ASSERT(size == Va.size, "incompatible Vectors!");

   if (a != 0.0)
   {
      const int N = size;
      const bool use_dev = UseDevice() || Va.UseDevice();
      return Va.ReadDispatch(use_dev, [&](auto x) -> Vector &
      {
         return ReadWriteDispatch(use_dev, [&](auto y) -> Vector &
         {
            mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { y[i] += a * x[i]; });
            return *this;
         });
      });
   }
   return *this;
}

Vector &Vector::Set(const real_t a, const Vector &Va)
{
   MFEM_ASSERT(size == Va.size, "incompatible Vectors!");

   const bool use_dev = UseDevice() || Va.UseDevice();
   const int N = size;
   return Va.ReadDispatch(use_dev, [&](auto x) -> Vector &
   {
      return WriteDispatch(use_dev, [&](auto y) -> Vector &
      {
         mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { y[i] = a * x[i]; });
         return *this;
      });
   });
}

void Vector::SetVector(const Vector &v, int offset)
{
   MFEM_ASSERT(v.Size() + offset <= size, "invalid sub-vector");

   const bool use_dev = UseDevice() || v.UseDevice();
   const int vs = v.Size();
   return v.ReadDispatch(use_dev, [&](auto vp) -> void
   {
      // Use read+write access for *this - we only modify some of its entries
      return ReadWriteDispatch(use_dev, [&](auto p) -> void
      {
         mfem::forall_switch(use_dev, vs, [=] MFEM_HOST_DEVICE (int i) { p[i + offset] = vp[i]; });
      });
   });
}

void Vector::AddSubVector(const Vector &v, int offset)
{
   MFEM_ASSERT(v.Size() + offset <= size, "invalid sub-vector");

   const bool use_dev = UseDevice() || v.UseDevice();
   const int vs = v.Size();
   return v.ReadDispatch(use_dev, [&](auto vp) -> void
   {
      return ReadWriteDispatch(use_dev, [&](auto p) -> void
      {
         mfem::forall_switch(use_dev, vs, [=] MFEM_HOST_DEVICE (int i) { p[i + offset] += vp[i]; });
      });
   });
}

void Vector::Neg()
{
   const bool use_dev = UseDevice();
   const int N = size;
   return ReadWriteDispatch(use_dev, [&](auto y) -> void
   {
      mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { y[i] = -y[i]; });
   });
}

void Vector::Reciprocal()
{
   const bool use_dev = UseDevice();
   const int N = size;
   return ReadWriteDispatch(use_dev, [&](auto y) -> void
   {
      mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { y[i] = 1.0/y[i]; });
   });
}

void Vector::Abs()
{
   const bool use_dev = UseDevice();
   const int N = size;
   return ReadWriteDispatch(use_dev, [&](auto y) -> void
   {
      mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i)
      {
         y[i] = std::abs(y[i]);
      });
   });
}

void Vector::Pow(const real_t p)
{
   const bool use_dev = UseDevice();
   const int N = size;
   return ReadWriteDispatch(use_dev, [&](auto y) -> void
   {
      mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i)
      {
         y[i] = std::pow(y[i], p);
      });
   });
}

void add(const Vector &v1, const Vector &v2, Vector &v)
{
   MFEM_ASSERT(v.size == v1.size && v.size == v2.size,
      "incompatible Vectors!");

#if !defined(MFEM_USE_LEGACY_OPENMP)
   const bool use_dev = v1.UseDevice() || v2.UseDevice() || v.UseDevice();
   const int N = v.size;
   // Note: get read access first, in case v is the same as v1/v2.
   return v1.ReadDispatch(use_dev, [&](auto x1) -> void
   {
      return v2.ReadDispatch(use_dev, [&](auto x2) -> void
      {
         return v.WriteDispatch(use_dev, [&](auto y) -> void
         {
            mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { y[i] = x1[i] + x2[i]; });
         });
      });
   });
#else
   return v1.ReadDispatch(false, [&](auto xp) -> void
   {
      return v2.ReadDispatch(false, [&](auto zp) -> void
      {
         return v.WriteDispatch(false, [&](auto yp) -> void
         {
   #pragma omp parallel for
            for (int i = 0; i < v.size; i++)
            {
               yp[i] = xp[i] + zp[i];
            }
         });
      });
   });
#endif
}

void add(const Vector &v1, real_t alpha, const Vector &v2, Vector &v)
{
   MFEM_ASSERT(v.size == v1.size && v.size == v2.size,
      "incompatible Vectors!");

   if (alpha == 0.0)
   {
      v = v1;
   }
   else if (alpha == 1.0)
   {
      add(v1, v2, v);
   }
   else
   {
#if !defined(MFEM_USE_LEGACY_OPENMP)
      const bool use_dev = v1.UseDevice() || v2.UseDevice() || v.UseDevice();
      const int N = v.size;
      // Note: get read access first, in case v is the same as v1/v2.
      return v1.ReadDispatch(use_dev, [&](auto d_x) -> void
      {
         return v2.ReadDispatch(use_dev, [&](auto d_y) -> void
         {
            return v.WriteDispatch(use_dev, [&](auto d_z) -> void
            {
               mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i)
               {
                  d_z[i] = d_x[i] + alpha * d_y[i];
               });
            });
         });
      });
#else
      return v1.ReadDispatch(false, [&](auto v1p) -> void
      {
         return v2.ReadDispatch(false, [&](auto v2p) -> void
         {
            return v.WriteDispatch(false, [&](auto vp) -> void
            {
               const int s = v.size;
      #pragma omp parallel for
               for (int i = 0; i < s; i++)
               {
                  vp[i] = v1p[i] + alpha*v2p[i];
               }
            });
         });
      });
#endif
   }
}

void add(const real_t a, const Vector &x, const Vector &y, Vector &z)
{
   MFEM_ASSERT(x.size == y.size && x.size == z.size,
      "incompatible Vectors!");

   if (a == 0.0)
   {
      z = 0.0;
   }
   else if (a == 1.0)
   {
      add(x, y, z);
   }
   else
   {
#if !defined(MFEM_USE_LEGACY_OPENMP)
      const bool use_dev = x.UseDevice() || y.UseDevice() || z.UseDevice();
      const int N = x.size;
      // Note: get read access first, in case z is the same as x/y.
      return x.ReadDispatch(use_dev, [&](auto xd) -> void
      {
         return y.ReadDispatch(use_dev, [&](auto yd) -> void
         {
            return z.WriteDispatch(use_dev, [&](auto zd) -> void
            {
               mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i)
               {
                  zd[i] = a * (xd[i] + yd[i]);
               });
            });
         });
      });
#else
      return x.ReadDispatch(false, [&](auto xp) -> void
      {
         return y.ReadDispatch(false, [&](auto yp) -> void
         {
            return z.WriteDispatch(false, [&](auto zp) -> void
            {
               const int      s = x.size;
      #pragma omp parallel for
               for (int i = 0; i < s; i++)
               {
                  zp[i] = a * (xp[i] + yp[i]);
               }
            });
         });
      });
#endif
   }
}

void add(const real_t a, const Vector &x,
   const real_t b, const Vector &y, Vector &z)
{
   MFEM_ASSERT(x.size == y.size && x.size == z.size,
      "incompatible Vectors!");

   if (a == 0.0)
   {
      z.Set(b, y);
   }
   else if (b == 0.0)
   {
      z.Set(a, x);
   }
#if 0
   else if (a == 1.0)
   {
      add(x, b, y, z);
   }
   else if (b == 1.0)
   {
      add(y, a, x, z);
   }
   else if (a == b)
   {
      add(a, x, y, z);
   }
#endif
   else
   {
#if !defined(MFEM_USE_LEGACY_OPENMP)
      const bool use_dev = x.UseDevice() || y.UseDevice() || z.UseDevice();
      const int N = x.size;
      // Note: get read access first, in case z is the same as x/y.
      return x.ReadDispatch(use_dev, [&](auto xd) -> void
      {
         return y.ReadDispatch(use_dev, [&](auto yd) -> void
         {
            return z.WriteDispatch(use_dev, [&](auto zd) -> void
            {
               mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i)
               {
                  zd[i] = a * xd[i] + b * yd[i];
               });
            });
         });
      });
#else
      return x.ReadDispatch(false, [&](auto xp) -> void
      {
         return y.ReadDispatch(false, [&](auto yp) -> void
         {
            return z.WriteDispatch(false, [&](auto zp) -> void
            {
               const int      s = x.size;
      #pragma omp parallel for
               for (int i = 0; i < s; i++)
               {
                  zp[i] = a * xp[i] + b * yp[i];
               }
            });
         });
      });
#endif
   }
}

void subtract(const Vector &x, const Vector &y, Vector &z)
{
   MFEM_ASSERT(x.size == y.size && x.size == z.size,
      "incompatible Vectors!");

#if !defined(MFEM_USE_LEGACY_OPENMP)
   const bool use_dev = x.UseDevice() || y.UseDevice() || z.UseDevice();
   const int N = x.size;
   // Note: get read access first, in case z is the same as x/y.
   return x.ReadDispatch(use_dev, [&](auto xd) -> void
   {
      return y.ReadDispatch(use_dev, [&](auto yd) -> void
      {
         return z.WriteDispatch(use_dev, [&](auto zd) -> void
         {
            mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i)
            {
               zd[i] = xd[i] - yd[i];
            });
         });
      });
   });
#else
   return x.ReadDispatch(false, [&](auto xp) -> void
   {
      return y.ReadDispatch(false, [&](auto yp) -> void
      {
         return z.WriteDispatch(false, [&](auto zp) -> void
         {
            const int     s = x.size;
   #pragma omp parallel for
            for (int i = 0; i < s; i++)
            {
               zp[i] = xp[i] - yp[i];
            }
         });
      });
   });
#endif
}

void subtract(const real_t a, const Vector &x, const Vector &y, Vector &z)
{
   MFEM_ASSERT(x.size == y.size && x.size == z.size,
      "incompatible Vectors!");

   if (a == 0.)
   {
      z = 0.;
   }
   else if (a == 1.)
   {
      subtract(x, y, z);
   }
   else
   {
#if !defined(MFEM_USE_LEGACY_OPENMP)
      const bool use_dev = x.UseDevice() || y.UseDevice() || z.UseDevice();
      const int N = x.size;
      // Note: get read access first, in case z is the same as x/y.
      return x.ReadDispatch(use_dev, [&](auto xd) -> void
      {
         return y.ReadDispatch(use_dev, [&](auto yd) -> void
         {
            return z.WriteDispatch(use_dev, [&](auto zd) -> void
            {
               mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i)
               {
                  zd[i] = a * (xd[i] - yd[i]);
               });
            });
         });
      });
#else
      return x.ReadDispatch(false, [&](auto xp) -> void
      {
         return y.ReadDispatch(false, [&](auto yp) -> void
         {
            return z.WriteDispatch(false, [&](auto zp) -> void
            {
               const int      s = x.size;
      #pragma omp parallel for
               for (int i = 0; i < s; i++)
               {
                  zp[i] = a * (xp[i] - yp[i]);
               }
            });
         });
      });
#endif
   }
}

void Vector::cross3D(const Vector &vin, Vector &vout) const
{
   MFEM_VERIFY(size == 3 && vin.Size() == 3, "Only 3D vectors supported in cross.");
   // Read all inputs first, including when the output aliases an input.
   double result[3];
   ReadDispatch(false, [&](const auto *a)
   {
      vin.ReadDispatch(false, [&](const auto *b)
      {
         for (int i = 0; i < 3; i++)
         {
            const int j = (i + 1) % 3, k = (i + 2) % 3;
            result[i] = double(a[j])*b[k] - double(a[k])*b[j];
         }
      });
   });
   vout.SetSize(3);
   vout.WriteDispatch(false, [&](auto *out)
   { for (int i = 0; i < 3; i++) { out[i] = result[i]; } });
}

void Vector::median(const Vector &lo, const Vector &hi)
{
   MFEM_ASSERT(size == lo.size && size == hi.size,
      "incompatible Vectors!");

   const bool use_dev = UseDevice() || lo.UseDevice() || hi.UseDevice();
   const int N = size;
   // Note: get read access first, in case *this is the same as lo/hi.
   return lo.ReadDispatch(use_dev, [&](auto l) -> void
   {
      return hi.ReadDispatch(use_dev, [&](auto h) -> void
      {
         return ReadWriteDispatch(use_dev, [&](auto m) -> void
         {
            mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i)
            {
               if (m[i] < l[i])
               {
                  m[i] = l[i];
               }
               else if (m[i] > h[i])
               {
                  m[i] = h[i];
               }
            });
         });
      });
   });
}

void Vector::GetSubVector(const Array<int> &dofs, Vector &elemvect) const
{
   const int n = dofs.Size();
   elemvect.SetSize(n);
   const bool use_dev = dofs.UseDevice() || elemvect.UseDevice();
   return ReadDispatch(use_dev, [&](auto d_X) -> void
   {
      const auto d_dofs = dofs.Read(use_dev);
      return elemvect.WriteDispatch(use_dev, [&](auto d_y) -> void
      {
         mfem::forall_switch(use_dev, n, [=] MFEM_HOST_DEVICE (int i)
         {
            const int dof_i = d_dofs[i];
            d_y[i] = dof_i >= 0 ? d_X[dof_i] : -d_X[-dof_i-1];
         });
      });
   });
}

void Vector::GetSubVector(const Array<int> &dofs, real_t *elem_data) const
{
   return ReadDispatch(false, [&](auto data) -> void
   {
      const int n = dofs.Size();
      for (int i = 0; i < n; i++)
      {
         const int j = dofs[i];
         elem_data[i] = (j >= 0) ? data[j] : -data[-1-j];
      }
   });
}

void Vector::SetSubVector(const Array<int> &dofs, const real_t value)
{
   const bool use_dev = UseDevice() || dofs.UseDevice();
   const int n = dofs.Size();
   // Use read+write access for *this - we only modify some of its entries
   return ReadWriteDispatch(use_dev, [&](auto d_X) -> void
   {
      const auto d_dofs = dofs.Read(use_dev);
      mfem::forall_switch(use_dev, n, [=] MFEM_HOST_DEVICE (int i)
      {
         const int j = d_dofs[i];
         if (j >= 0)
         {
            d_X[j] = value;
         }
         else
         {
            d_X[-1-j] = -value;
         }
      });
   });
}

void Vector::SetSubVectorHost(const Array<int> &dofs, const real_t value)
{
   return ReadWriteDispatch(false, [&](auto data) -> void
   {
      for (int i = 0; i < dofs.Size(); ++i)
      {
         const int j = dofs[i];
         if (j >= 0)
         {
            data[j] = value;
         }
         else
         {
            data[-1-j] = -value;
         }
      }
   });
}

void Vector::SetSubVector(const Array<int> &dofs, const Vector &elemvect)
{
   MFEM_ASSERT(dofs.Size() <= elemvect.Size(),
      "Size mismatch: length of dofs is " << dofs.Size()
   << ", length of elemvect is " << elemvect.Size());

   const bool use_dev = dofs.UseDevice() || elemvect.UseDevice();
   const int n = dofs.Size();
   // Use read+write access for X - we only modify some of its entries
   return ReadWriteDispatch(use_dev, [&](auto d_X) -> void
   {
      return elemvect.ReadDispatch(use_dev, [&](auto d_y) -> void
      {
         const auto d_dofs = dofs.Read(use_dev);
         mfem::forall_switch(use_dev, n, [=] MFEM_HOST_DEVICE (int i)
         {
            const int dof_i = d_dofs[i];
            if (dof_i >= 0)
            {
               d_X[dof_i] = d_y[i];
            }
            else
            {
               d_X[-1-dof_i] = -d_y[i];
            }
         });
      });
   });
}

void Vector::SetSubVector(const Array<int> &dofs, real_t *elem_data)
{
   // Use read+write access because we overwrite only part of the data.
   return ReadWriteDispatch(false, [&](auto data) -> void
   {
      const int n = dofs.Size();
      for (int i = 0; i < n; i++)
      {
         const int j= dofs[i];
         if (j >= 0)
         {
            data[j] = elem_data[i];
         }
         else
         {
            data[-1-j] = -elem_data[i];
         }
      }
   });
}

void Vector::AddElementVector(const Array<int> &dofs, const Vector &elemvect)
{
   MFEM_ASSERT(dofs.Size() <= elemvect.Size(), "Size mismatch: "
      "length of dofs is " << dofs.Size() <<
   ", length of elemvect is " << elemvect.Size());

   const bool use_dev = dofs.UseDevice() || elemvect.UseDevice();
   const int n = dofs.Size();
   return elemvect.ReadDispatch(use_dev, [&](auto d_y) -> void
   {
      const auto d_dofs = dofs.Read(use_dev);
      return ReadWriteDispatch(use_dev, [&](auto d_X) -> void
      {
         mfem::forall_switch(use_dev, n, [=] MFEM_HOST_DEVICE (int i)
         {
            const int j = d_dofs[i];
            if (j >= 0)
            {
               d_X[j] += d_y[i];
            }
            else
            {
               d_X[-1-j] -= d_y[i];
            }
         });
      });
   });
}

void Vector::AddElementVector(const Array<int> &dofs, real_t *elem_data)
{
   return ReadWriteDispatch(false, [&](auto data) -> void
   {
      const int n = dofs.Size();
      for (int i = 0; i < n; i++)
      {
         const int j = dofs[i];
         if (j >= 0)
         {
            data[j] += elem_data[i];
         }
         else
         {
            data[-1-j] -= elem_data[i];
         }
      }
   });
}

void Vector::AddElementVector(const Array<int> &dofs, const real_t a,
   const Vector &elemvect)
{
   MFEM_ASSERT(dofs.Size() <= elemvect.Size(), "Size mismatch: "
      "length of dofs is " << dofs.Size() <<
   ", length of elemvect is " << elemvect.Size());

   const bool use_dev = dofs.UseDevice() || elemvect.UseDevice();
   const int n = dofs.Size();
   return elemvect.ReadDispatch(use_dev, [&](auto d_x) -> void
   {
      const auto d_dofs = dofs.Read(use_dev);
      return ReadWriteDispatch(use_dev, [&](auto d_y) -> void
      {
         mfem::forall_switch(use_dev, n, [=] MFEM_HOST_DEVICE (int i)
         {
            const int j = d_dofs[i];
            if (j >= 0)
            {
               d_y[j] += a * d_x[i];
            }
            else
            {
               d_y[-1-j] -= a * d_x[i];
            }
         });
      });
   });
}

void Vector::SetSubVectorComplement(const Array<int> &dofs, const real_t val)
{
   const bool use_dev = UseDevice() || dofs.UseDevice();
   const int n = dofs.Size();
   const int N = size;
   Vector dofs_vals(n, GetPrecision(), use_dev ?
   Device::GetDeviceMemoryType() :
   Device::GetHostMemoryType());
   return ReadWriteDispatch(use_dev, [&](auto d_data) -> void
   {
      return dofs_vals.WriteDispatch(use_dev, [&](auto d_dofs_vals) -> void
      {
         const auto d_dofs = dofs.Read(use_dev);
         mfem::forall_switch(use_dev, n, [=] MFEM_HOST_DEVICE (int i) { d_dofs_vals[i] = d_data[d_dofs[i]]; });
         mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i) { d_data[i] = val; });
         mfem::forall_switch(use_dev, n, [=] MFEM_HOST_DEVICE (int i) { d_data[d_dofs[i]] = d_dofs_vals[i]; });
      });
   });
}

void Vector::Print(std::ostream &os, int width) const
{
   if (!size) { return; }
   return ReadDispatch(false, [&](auto data) -> void
   {
      for (int i = 0; 1; )
      {
         os << ZeroSubnormal(data[i]);
         i++;
         if (i == size)
         {
            break;
         }
         if ( i % width == 0 )
         {
            os << '\n';
         }
         else
         {
            os << ' ';
         }
      }
      os << '\n';
   });
}

#ifdef MFEM_USE_ADIOS2
void Vector::Print(adios2stream &os,
   const std::string& variable_name) const
{
   if (!size) { return; }
   const real_t *data = HostRead();
   os.engine.Put(variable_name, &data[0] );
}
#endif

void Vector::Print_HYPRE(std::ostream &os) const
{
   int i;
   std::ios::fmtflags old_fmt = os.flags();
   os.setf(std::ios::scientific);
   std::streamsize old_prec = os.precision(14);

   os << size << '\n';  // number of rows

   return ReadDispatch(false, [&](auto data) -> void
   {
      for (i = 0; i < size; i++)
      {
         os << ZeroSubnormal(data[i]) << '\n';
      }

      os.precision(old_prec);
      os.flags(old_fmt);
   });
}

void Vector::PrintMathematica(std::ostream & os) const
{
   std::ios::fmtflags old_fmt = os.flags();
   os.setf(std::ios::scientific);
   std::streamsize old_prec = os.precision(14);

   os << "(* Read file into Mathematica using: "
   << "myVec = Get[\"this_file_name\"] *)\n";
   os << "{\n";

   return ReadDispatch(false, [&](auto data) -> void
   {
      for (int i = 0; i < size; i++)
      {
         os << "Internal`StringToMReal[\"" << ZeroSubnormal(data[i]) << "\"]";
         if (i < size - 1) { os << ','; }
         os << '\n';
      }

      os << "}\n";

      os.precision(old_prec);
      os.flags(old_fmt);
   });
}

void Vector::PrintHash(std::ostream &os) const
{
   os << "size: " << size << '\n';
   HashFunction hf;
   if (UsesRealType()) { hf.AppendDoubles(HostRead(), size); }
   else
   {
      Vector canonical(*this, PrecisionOf<real_t>());
      hf.AppendDoubles(canonical.HostRead(), size);
   }
   os << "hash: " << hf.GetHash() << '\n';
}

void Vector::Randomize(int seed)
{
   if (seed == 0) { seed = (int)time(0); }

   srand((unsigned)seed);

   return WriteDispatch(false, [&](auto data) -> void
   {
      for (int i = 0; i < size; i++)
      {
         data[i] = rand_real();
      }
   });
}

real_t Vector::Norml2() const
{
   // Scale entries of Vector on the fly, using algorithms from
   // std::hypot() and LAPACK's drm2. This scaling ensures that the
   // argument of each call to std::pow is <= 1 to avoid overflow.
   if (size == 0) { return 0.0; }

   return ReadDispatch(UseDevice(), [&](auto m_data) -> real_t
   {
      using value_type = DevicePair<double, double>;
      value_type res;
      res.first = 0;
      res.second = 0;
      // first compute sum (|m_data|/scale)^2
      reduce(size, res, [=] MFEM_HOST_DEVICE(int i, value_type &r)
      {
         double n = fabs(m_data[i]);
         if (n > 0)
         {
            if (r.second <= n)
            {
               double arg = r.second / n;
               r.first = r.first * (arg * arg) + 1;
               r.second = n;
            }
            else
            {
               double arg = n / r.second;
               r.first += arg * arg;
            }
         }
      },
         L2Reducer{}, UseDevice(), Lpvector_workspace());
      // final answer
      return res.second * sqrt(res.first);
   });
}

real_t Vector::Normlinf() const
{
   if (size == 0) { return 0; }

   double res = 0;
   return ReadDispatch(UseDevice(), [&](auto m_data) -> real_t
   {
      reduce(size, res, [=] MFEM_HOST_DEVICE(int i, double &r)
      {
         r = fmax(r, fabs(m_data[i]));
      },
         MaxReducer<double> {}, UseDevice(), vector_workspace());
      return res;
   });
}

real_t Vector::Norml1() const
{
   if (size == 0) { return 0.0; }

   double res = 0;
   return ReadDispatch(UseDevice(), [&](auto m_data) -> real_t
   {
      reduce(size, res, [=] MFEM_HOST_DEVICE(int i, double &r)
      {
         r += fabs(m_data[i]);
      },
         SumReducer<double> {}, UseDevice(), vector_workspace());
      return res;
   });
}

real_t Vector::Normlp(real_t p) const
{
   MFEM_ASSERT(p > 0.0, "Vector::Normlp");

   if (p == 1.0) { return Norml1(); }

   if (p == 2.0) { return Norml2(); }

   if (p < infinity())
   {
      // Scale entries of Vector on the fly, using algorithms from
      // std::hypot() and LAPACK's drm2. This scaling ensures that the
      // argument of each call to std::pow is <= 1 to avoid overflow.
      if (size == 0) { return 0.0; }

      using value_type = DevicePair<double, double>;
      value_type res;
      res.first = 0;
      res.second = 0;
      return ReadDispatch(UseDevice(), [&](auto m_data) -> real_t
      {
         // first compute sum (|m_data|/scale)^p
         reduce(size, res, [=] MFEM_HOST_DEVICE(int i, value_type &r)
         {
            double n = fabs(m_data[i]);
            if (n > 0)
            {
               if (r.second <= n)
               {
                  double arg = r.second / n;
                  r.first = r.first * pow(arg, p) + 1;
                  r.second = n;
               }
               else
               {
                  double arg = n / r.second;
                  r.first += pow(arg, p);
               }
            }
         },
            LpReducer{p}, UseDevice(), Lpvector_workspace());
         // final answer
         return res.second * pow(res.first, 1.0 / p);
      });
   } // end if p < infinity()

   return Normlinf(); // else p >= infinity()
}

real_t Vector::operator*(const Vector &v) const
{
   MFEM_ASSERT(size == v.size, "incompatible Vectors!");

   if (size == 0) { return 0.0; }

   const bool use_dev = UseDevice() || v.UseDevice();
   return ReadDispatch(use_dev, [&](auto m_data) -> real_t
   {
      return v.ReadDispatch(use_dev, [&](auto v_data) -> real_t
      {

         // If OCCA is enabled, it handles all selected backends
#ifdef MFEM_USE_OCCA
         if (use_dev && DeviceCanUseOcca() && UsesRealType() && v.UsesRealType())
         {
            return occa::linalg::dot<real_t, real_t, real_t>(
            OccaMemoryRead(GetMemory(), size), OccaMemoryRead(v.GetMemory(), size));
         }
#endif

         const auto compute_dot = [&]()
         {
            double res = 0;
            reduce(size, res, [=] MFEM_HOST_DEVICE (int i, double &r)
            {
               r += double(m_data[i]) * double(v_data[i]);
            },
               SumReducer<double> {}, use_dev, vector_workspace());
            return res;
         };

         // Device backends have top priority
         if (Device::Allows(Backend::DEVICE_MASK)) { return compute_dot(); }

         // Special path for OpenMP
#ifdef MFEM_USE_OPENMP
         if (use_dev && Device::Allows(Backend::OMP_MASK))
         {
            // By default, use a deterministic way of computing the dot product
#define MFEM_USE_OPENMP_DETERMINISTIC_DOT
#ifdef MFEM_USE_OPENMP_DETERMINISTIC_DOT
            static Array<double> th_dot;
      #pragma omp parallel
            {
               const int nt = omp_get_num_threads();
         #pragma omp master
               th_dot.SetSize(nt);
               const int tid = omp_get_thread_num();
               const int stride = (size + nt - 1) / nt;
               const int start = tid * stride;
               const int stop = std::min(start + stride, size);
               double my_dot = 0.0;
               for (int i = start; i < stop; i++)
               {
                  my_dot += double(m_data[i]) * double(v_data[i]);
               }
         #pragma omp barrier
               th_dot[tid] = my_dot;
            }
            double sum = 0;
            for (int i = 0; i < th_dot.Size(); i++) { sum += th_dot[i]; }
            return sum;
#else
            // The standard way of computing the dot product is non-deterministic
            double prod = 0.0;
      #pragma omp parallel for reduction(+ : prod)
            for (int i = 0; i < size; i++)
            {
               prod += double(m_data[i]) * double(v_data[i]);
            }
            return prod;
#endif // MFEM_USE_OPENMP_DETERMINISTIC_DOT
         }
#endif // MFEM_USE_OPENMP

         // All other CPU backends
         return compute_dot();
      });
   });
}

real_t Vector::Min() const
{
   if (size == 0) { return infinity(); }

   const auto use_dev = UseDevice();
   return ReadDispatch(use_dev, [&](auto m_data) -> real_t
   {

#ifdef MFEM_USE_OCCA
      if (use_dev && DeviceCanUseOcca() && UsesRealType())
      {
         return occa::linalg::min<real_t,real_t>(OccaMemoryRead(GetMemory(), size));
      }
#endif

      const auto compute_min = [&]()
      {
         double res = infinity();
         reduce(size, res, [=] MFEM_HOST_DEVICE(int i, double &r)
         {
            r = fmin(r, m_data[i]);
         },
            MinReducer<double> {}, use_dev, vector_workspace());
         return res;
      };

      // Device backends have top priority
      if (Device::Allows(Backend::DEVICE_MASK)) { return compute_min(); }

      // Special path for OpenMP
#ifdef MFEM_USE_OPENMP
      if (use_dev && Device::Allows(Backend::OMP_MASK))
      {
         double minimum = m_data[0];
      #pragma omp parallel for reduction(min:minimum)
         for (int i = 0; i < size; i++)
         {
            minimum = std::min(minimum, double(m_data[i]));
         }
         return minimum;
      }
#endif

      // All other CPU backends
      return compute_min();
   });
}

real_t Vector::Max() const
{
   if (size == 0) { return -infinity(); }

   const auto use_dev = UseDevice();
   return ReadDispatch(use_dev, [&](auto m_data) -> real_t
   {

#ifdef MFEM_USE_OCCA
      if (use_dev && DeviceCanUseOcca() && UsesRealType())
      {
         return occa::linalg::max<real_t, real_t>(OccaMemoryRead(GetMemory(), size));
      }
#endif

      const auto compute_max = [&]()
      {
         double res = -infinity();
         reduce(size, res, [=] MFEM_HOST_DEVICE(int i, double &r)
         {
            r = fmax(r, m_data[i]);
         },
            MaxReducer<double> {}, use_dev, vector_workspace());
         return res;
      };

      // Device backends have top priority
      if (Device::Allows(Backend::DEVICE_MASK)) { return compute_max(); }

      // Special path for OpenMP
#ifdef MFEM_USE_OPENMP
      if (use_dev && Device::Allows(Backend::OMP_MASK))
      {
         double maximum = m_data[0];
      #pragma omp parallel for reduction(max : maximum)
         for (int i = 0; i < size; i++)
         {
            maximum = fmax(maximum, m_data[i]);
         }
         return maximum;
      }
#endif

      // All other CPU backends
      return compute_max();
   });
}

real_t Vector::Sum() const
{
   if (size == 0) { return 0.0; }

   double res = 0;
   return ReadDispatch(UseDevice(), [&](auto m_data) -> real_t
   {
      reduce(size, res, [=] MFEM_HOST_DEVICE(int i, double &r)
      {
         r += m_data[i];
      },
         SumReducer<double> {}, UseDevice(), vector_workspace());
      return res;
   });
}

void Vector::DeleteAt(const Array<int> &indices)
{
   if (indices.Size())
   {
      const bool use_dev = UseDevice();

      // extra entry for number of selected out
      Array<int> workspace(size + 1);
      const auto d_flag = workspace.Write(use_dev);
      mfem::forall_switch(use_dev, size,
         [=] MFEM_HOST_DEVICE(int i) { d_flag[i] = true; });
      const auto d_indices = indices.Read(use_dev);
      mfem::forall_switch(use_dev, indices.Size(), [=] MFEM_HOST_DEVICE(int i)
      {
         // fine as long as indices are unique; to support non-unique indices
         // assignment to d_flag must be atomic
         d_flag[d_indices[i]] = false;
      });

      Vector copy(*this);
      return copy.ReadDispatch(use_dev, [&](auto d_in) -> void
      {
         return WriteDispatch(use_dev, [&](auto d_out) -> void
         {
            CopyFlagged(use_dev, d_in, d_flag, d_out, d_flag + size, size);

            // assumes indices are unique
            size -= indices.Size();
         });
      });
   }
}

} // namespace mfem
