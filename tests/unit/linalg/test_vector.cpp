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

#include "mfem.hpp"
#include "unit_tests.hpp"
#include <numeric>

using namespace mfem;

TEST_CASE("Vector init-list and C-style array constructors", "[Vector]")
{
   real_t ContigData[6] = {6.0, 5.0, 4.0, 3.0, 2.0, 1.0};
   // Point and size constructor
   Vector a(ContigData, 6);
   // Braced-list constructor
   Vector b({6.0, 5.0, 4.0, 3.0, 2.0, 1.0});
   // Statically sized C-style array constructor
   Vector c(ContigData);
   // Convertible type constructor
   Vector d({6, 5, 4, 3, 2, 1});

   for (int i = 0; i < a.Size(); i++)
   {
      REQUIRE(a[i] == b[i]);
      REQUIRE(a[i] == c[i]);
      REQUIRE(a[i] == d[i]);
   }
}

TEST_CASE("Vector Move Constructor", "[Vector]")
{
   constexpr int N = 6;
   real_t ContigData[N] = {6.0, 5.0, 4.0, 3.0, 2.0, 1.0};
   Vector a(ContigData, N);
   Vector b(N);
   for (int i = 0; i < N; i++)
   {
      b(i) = N - i;
   }

   real_t* a_data = a.GetData();
   real_t* b_data = b.GetData();

   Vector move_non_owning(std::move(a));
   Vector move_owning(std::move(b));

   REQUIRE(a.Size() == 0);
   REQUIRE(a.GetData() == nullptr);
   REQUIRE(b.Size() == 0);
   REQUIRE(b.GetData() == nullptr);

   // Should both be no-ops
   a.Destroy();
   b.Destroy();

   REQUIRE(move_non_owning.OwnsData() == false);
   REQUIRE(move_owning.OwnsData() == true);

   REQUIRE(move_non_owning.Size() == N);
   REQUIRE(move_owning.Size() == N);

   // Make sure that the pointers were reused
   REQUIRE(move_non_owning.GetData() == a_data);
   REQUIRE(move_owning.GetData() == b_data);

   for (int i = 0; i < N; i++)
   {
      REQUIRE(move_non_owning(i) == N - i);
      REQUIRE(move_owning(i) == N - i);
   }
}

TEST_CASE("Vector Move Assignment", "[Vector]")
{
   constexpr int N = 6;
   real_t ContigData[N] = {6.0, 5.0, 4.0, 3.0, 2.0, 1.0};
   Vector a(ContigData, N);
   Vector b(N);
   for (int i = 0; i < N; i++)
   {
      b(i) = N - i;
   }

   real_t* a_data = a.GetData();
   real_t* b_data = b.GetData();

   Vector move_non_owning;
   move_non_owning = std::move(a);
   Vector move_owning;
   move_owning = std::move(b);

   REQUIRE(a.Size() == 0);
   REQUIRE(a.GetData() == nullptr);
   REQUIRE(b.Size() == 0);
   REQUIRE(b.GetData() == nullptr);

   // Should both be no-ops
   a.Destroy();
   b.Destroy();

   REQUIRE(move_non_owning.OwnsData() == false);
   REQUIRE(move_owning.OwnsData() == true);

   REQUIRE(move_non_owning.Size() == N);
   REQUIRE(move_owning.Size() == N);

   // Make sure that the pointers were reused
   REQUIRE(move_non_owning.GetData() == a_data);
   REQUIRE(move_owning.GetData() == b_data);

   for (int i = 0; i < N; i++)
   {
      REQUIRE(move_non_owning(i) == N - i);
      REQUIRE(move_owning(i) == N - i);
   }
}



TEST_CASE("Vector Tests", "[Vector]")
{
   real_t tol = 1e-12;

   Vector a(3),b(3);
   a(0) = 1.0;
   a(1) = 3.0;
   a(2) = 5.0;

   b(0) = 2.0;
   b(1) = 1.0;
   b(2) = 4.0;

   real_t bp[3];
   bp[0] = b(0);
   bp[1] = b(1);
   bp[2] = b(2);

   Vector apb(3), amb(3);
   apb(0) = 3.0;
   apb(1) = 4.0;
   apb(2) = 9.0;

   amb(0) = -1.0;
   amb(1) = 2.0;
   amb(2) = 1.0;

   Vector tmp(3);
   Vector diff(3);

   SECTION("Dot product")
   {
      REQUIRE(a*b  - 25.0 < tol);
      REQUIRE(a*bp - 25.0 < tol);
   }

   SECTION("Multiply and divide")
   {
      a *= 3.0;
      b /= -4.0;

      REQUIRE(a*b  + 3.0*25.0/4.0 < tol);
      REQUIRE(a*bp - 3.0*25.0     < tol);
   }

   SECTION("Minus scalar")
   {
      a -= 3.0;
      REQUIRE(a.Norml2() - sqrt(8.0) < tol);
   }

   SECTION("Minus vector")
   {
      a -= b;
      subtract(a, amb, diff);
      REQUIRE(diff.Norml2() < tol);
   }

   SECTION("Subtract vector")
   {
      subtract(0.5, a, b, tmp);
      tmp*= 2.0;
      subtract(tmp, amb, diff);
      REQUIRE(diff.Norml2() < tol);
   }

   SECTION("Plus scalar")
   {
      a += 2.0;
      REQUIRE(a.Norml2() - sqrt(83.0) < tol);
   }

   SECTION("Plus vector")
   {
      a += b;
      add(1.0, a, -1.0, apb, diff);
      REQUIRE(diff.Norml2() < tol);
   }

   SECTION("Add vector 1")
   {
      a.Add(1.0, b);
      add(1.0, a, -1.0, apb, diff);
      REQUIRE(diff.Norml2() < tol);
   }

   SECTION("Add vector 2")
   {
      add(a, b, tmp);
      apb.Neg();
      add(tmp, apb, diff);
      REQUIRE(diff.Norml2() < tol);
   }

   SECTION("Add vector 3")
   {
      add(a, 1.0, b, tmp);
      apb.Neg();
      add(tmp, apb, diff);
      REQUIRE(diff.Norml2() < tol);
   }

   SECTION("Add vector 4")
   {
      add(1.0, a, b, tmp);
      subtract(tmp, apb, diff);
      REQUIRE(diff.Norml2() < tol);
   }
}

TEST_CASE("Vector Sum", "[Vector],[GPU]")
{
   Vector x(1024);
   x.Randomize(1);
   x.UseDevice(true);

   x.HostRead();
   const real_t sum_1 = std::accumulate(x.begin(), x.end(), 0.0);
   const real_t sum_2 = x.Sum();

   REQUIRE(sum_1 == MFEM_Approx(sum_2));
}

TEST_CASE("Vector delete at indices", "[Vector],[GPU]")
{
   for (int use_dev = 0; use_dev < 2; use_dev++)
   {
      Vector           test({0,1,2,3,4,5,6,7,8});
      Array<int> rm_indices({0,    3,4,  6,  8});
      Vector         result({  1,2,    5,  7  });

      test.UseDevice(use_dev);
      test.DeleteAt(rm_indices);

      REQUIRE(test.Size() == result.Size());

      test.HostReadWrite();
      for (int i = 0; i < test.Size(); i++)
      {
         CHECK(test[i] == result[i]);
      }
   }
}

TEST_CASE("Vector runtime precision arithmetic", "[Vector][RuntimePrecision][GPU]")
{
   const auto px = GENERATE(VectorPrecision::SINGLE, VectorPrecision::DOUBLE);
   const auto py = GENERATE(VectorPrecision::SINGLE, VectorPrecision::DOUBLE);
   const auto pz = GENERATE(VectorPrecision::SINGLE, VectorPrecision::DOUBLE);
   Vector x(4, px), y(4, py), z(4, pz);
   x.UseDevice(true);
   y.UseDevice(true);
   z.UseDevice(true);
   const real_t xv[] = {1, -2, 3, -4}, yv[] = {2, 4, -1, -2};
   x = xv;
   y = yv;
   REQUIRE(x.GetPrecision() == px);
   REQUIRE(x * y == MFEM_Approx(-1));
   REQUIRE(x.Norml1() == MFEM_Approx(10));
   REQUIRE(x.Norml2() == MFEM_Approx(std::sqrt(30.0), 1e-6));
   REQUIRE(x.Normlinf() == MFEM_Approx(4));
   REQUIRE(x.Normlp(3) == MFEM_Approx(std::pow(100.0, 1.0/3), 1e-6));
   REQUIRE(x.Min() == MFEM_Approx(-4));
   REQUIRE(x.Max() == MFEM_Approx(3));
   REQUIRE(x.Sum() == MFEM_Approx(-2));
   REQUIRE(x.CheckFinite() == 0);
   REQUIRE(x.DistanceSquaredTo(y) == MFEM_Approx(57));

   add(2.0, x, -0.5, y, z);
   for (int i = 0; i < 4; i++)
   { REQUIRE(z.GetValue(i) == MFEM_Approx(2*xv[i] - 0.5*yv[i])); }
   REQUIRE(z.GetPrecision() == pz);
   z = x;
   REQUIRE(z.GetPrecision() == pz);
   z.Add(2.0, y).Add(0.0, x);
   z -= y;
   z -= x;
   for (int i = 0; i < 4; i++) { REQUIRE(z.GetValue(i) == yv[i]); }
   z *= y;
   z /= y;
   z *= 2;
   z /= 2;
   z += 1;
   z -= 1;
   subtract(z, y, z);
   REQUIRE(z.Normlinf() == 0);
   z.Set(2, x);
   z.Abs();
   z.Pow(2);
   REQUIRE(z.Sum() == MFEM_Approx(120));
   z.Neg();
   REQUIRE(z.Max() == MFEM_Approx(-4));

   // Inputs may also be the output.
   add(x, 2.0, y, x);
   for (int i = 0; i < 4; i++)
   { REQUIRE(x.GetValue(i) == MFEM_Approx(xv[i] + 2*yv[i])); }
}

TEST_CASE("Vector runtime precision storage and views", "[Vector][RuntimePrecision][GPU]")
{
   const auto precision = GENERATE(VectorPrecision::SINGLE, VectorPrecision::DOUBLE);
   Vector x(5, precision);
   x.UseDevice(true);
   x = 2;
   x.SetValue(2, 7);
   Vector copy(x);
   REQUIRE(copy.GetPrecision() == precision);
   REQUIRE(copy.UseDevice());
   x.SetValue(2, 9);
   REQUIRE(copy.GetValue(2) == 7);
   Vector view(x, 1, 3);
   REQUIRE(view.GetPrecision() == precision);
   REQUIRE_FALSE(view.OwnsData());
   view.UseDevice(true);
   view *= 3;
   view.SyncAliasMemory(x);
   REQUIRE(x.GetValue(1) == 6);
   REQUIRE(x.GetValue(2) == 27);
   REQUIRE(x.GetValue(4) == 2);
   view.Destroy();
   x.Reserve(20);
   REQUIRE(x.Capacity() >= 20);
   REQUIRE(x.GetValue(2) == 27);
   x.SetSize(3);
   x.SetSize(5);
   REQUIRE(x.GetValue(4) == 2);
   Vector moved(std::move(x));
   REQUIRE(moved.GetPrecision() == precision);
   REQUIRE(x.Size() == 0);
   REQUIRE(moved.GetValue(2) == 27);
   Vector target(2);
   target = std::move(moved);
   REQUIRE(target.GetPrecision() == precision);
   REQUIRE(moved.Size() == 0);
   target = std::move(target);
   REQUIRE(target.GetValue(2) == 27);
   target.Destroy();
   REQUIRE(target.GetPrecision() == precision);
   target.SetSize(2);
   target = 4;
   REQUIRE(target.Sum() == 8);

   Vector empty(0, precision);
   REQUIRE(empty.Sum() == 0);
   REQUIRE(empty.Norml2() == 0);
   REQUIRE(std::isinf(empty.Min()));
   REQUIRE(std::isinf(empty.Max()));
   REQUIRE(empty.CheckFinite() == 0);
}

TEST_CASE("Vector runtime precision typed access and conversion", "[Vector][RuntimePrecision]")
{
   double d[] = {1.0 + 0x1p-30, 0.1, -3.5};
   Vector xd(d, 3, VectorPrecision::DOUBLE);
   xd.UseDevice(true);
   Vector xf(xd, VectorPrecision::SINGLE);
   REQUIRE(xf.HostReadAs<float>()[0] == 1.0f);
   REQUIRE(xf.HostReadAs<float>()[1] == float(d[1]));
   REQUIRE(xd.HostReadAs<double>()[0] == d[0]);
   Vector back(xf, VectorPrecision::DOUBLE);
   REQUIRE(back.HostReadAs<double>()[1] == double(float(d[1])));
   REQUIRE_FALSE(xd.OwnsData());
   back.Swap(xf);
   REQUIRE(back.GetPrecision() == VectorPrecision::SINGLE);
   REQUIRE(xf.GetPrecision() == VectorPrecision::DOUBLE);
   float f[] = {4, 5};
   Memory<float> mem(f, 2, MemoryType::HOST, false);
   back.NewMemoryAndSize(mem, 2, false);
   back.HostReadWriteAs<float>()[0] = 6;
   REQUIRE(f[0] == 6);
   REQUIRE_FALSE(back.OwnsData());
   back.Destroy();
   mem.Delete();
   Vector owned(2, VectorPrecision::SINGLE, MemoryType::HOST);
   owned = 3;
   float *stolen = owned.StealDataAs<float>();
   REQUIRE(owned.Size() == 0);
   REQUIRE(stolen[1] == 3);
   delete [] stolen;

   // Products must be promoted before multiplication, not only before summing.
   Vector large(2, VectorPrecision::SINGLE);
   large = real_t(1e20);
   REQUIRE(std::isfinite(large.Norml2()));
#ifdef MFEM_USE_DOUBLE
   REQUIRE(std::isfinite(large * large));
   REQUIRE(large * large == MFEM_Approx(2*double(float(1e20))*float(1e20), 0, 1e-12));
#endif
}

TEST_CASE("Vector runtime precision subvectors and I/O", "[Vector][RuntimePrecision][GPU]")
{
   const auto precision = GENERATE(VectorPrecision::SINGLE, VectorPrecision::DOUBLE);
   Vector x(4, precision), y(0, precision);
   x.UseDevice(true);
   y.UseDevice(true);
   const real_t values[] = {1, 2, 3, 4};
   x = values;
   Array<int> dofs({0, -3});
   x.GetSubVector(dofs, y);
   REQUIRE(y.GetValue(0) == 1);
   REQUIRE(y.GetValue(1) == -3);
   y = 5;
   x.SetSubVector(dofs, y);
   REQUIRE(x.GetValue(0) == 5);
   REQUIRE(x.GetValue(2) == -5);
   x.AddElementVector(dofs, 2.0, y);
   REQUIRE(x.GetValue(0) == 15);
   REQUIRE(x.GetValue(2) == -15);
   x.SetSubVectorComplement(Array<int>({0, 2}), 8);
   REQUIRE(x.GetValue(0) == 15);
   REQUIRE(x.GetValue(1) == 8);
   REQUIRE(x.GetValue(2) == -15);
   x.DeleteAt(Array<int>({1}));
   REQUIRE(x.Size() == 3);
   REQUIRE(x.GetValue(1) == -15);
   std::stringstream stream;
   x.Print(stream);
   Vector loaded(0, precision);
   loaded.Load(stream, 3);
   REQUIRE(loaded.DistanceSquaredTo(x) == 0);
   loaded.Randomize(123);
   REQUIRE(loaded.Min() >= 0);
   REQUIRE(loaded.Max() <= 1);
   Vector lo(3, precision), hi(3, precision);
   lo = 0.25;
   hi = 0.75;
   loaded.median(lo, hi);
   REQUIRE(loaded.Min() >= 0.25);
   REQUIRE(loaded.Max() <= 0.75);
   Vector a(3, precision), b(3, precision);
   const real_t av[] = {1, 0, 0}, bv[] = {0, 1, 0};
   a = av;
   b = bv;
   a.cross3D(b, a);
   REQUIRE(a.GetValue(0) == 0);
   REQUIRE(a.GetValue(1) == 0);
   REQUIRE(a.GetValue(2) == 1);
}

#ifdef MFEM_USE_EXCEPTIONS
TEST_CASE("Vector runtime precision rejects incompatible access", "[Vector][RuntimePrecision]")
{
   const auto alternate = std::is_same<real_t, double>::value ?
                          VectorPrecision::SINGLE : VectorPrecision::DOUBLE;
   Vector x(3, alternate);
   const Vector &cx = x;
   REQUIRE_THROWS_AS(x.GetMemory(), ErrorException);
   REQUIRE_THROWS_AS(x.GetData(), ErrorException);
   REQUIRE_THROWS_AS(x.Read(), ErrorException);
   REQUIRE_THROWS_AS(x.HostRead(), ErrorException);
   REQUIRE_THROWS_AS(x.Write(), ErrorException);
   REQUIRE_THROWS_AS(x.ReadWrite(), ErrorException);
   REQUIRE_THROWS_AS(x.begin(), ErrorException);
   REQUIRE_THROWS_AS(cx.end(), ErrorException);
   REQUIRE_THROWS_AS(x(0), ErrorException);
   REQUIRE_THROWS_AS(cx[0], ErrorException);
   REQUIRE_THROWS_AS(x.StealData(), ErrorException);
   GridFunction gf;
   Vector &base = gf;
   REQUIRE_THROWS_AS(base.MakeRef(x, 0, 3), ErrorException);
   REQUIRE_THROWS_AS(base.Swap(x), ErrorException);
   REQUIRE(base.Size() == 0);
   REQUIRE(x.Size() == 3);
   Mesh mesh = Mesh::MakeCartesian1D(2);
   H1_FECollection fec(1, 1);
   FiniteElementSpace fes(&mesh, &fec);
   REQUIRE_THROWS_AS(GridFunction(&fes, x), ErrorException);
}
#endif

TEST_CASE("Vector typed real_t access preserves virtual dispatch", "[Vector][RuntimePrecision]")
{
   struct ObservedVector : Vector
   {
      mutable int reads = 0;
      int writes = 0;
      ObservedVector() : Vector(2) { }
      const real_t *HostRead() const override
      { reads++; return Vector::HostRead(); }
      real_t *HostWrite() override
      { writes++; return Vector::HostWrite(); }
   } x;
   Vector &base = x;
   base = 3;
   REQUIRE(x.writes == 1);
   REQUIRE(base.Sum() == 6);
   REQUIRE(x.reads == 1);
   REQUIRE(base.HostReadAs<real_t>()[0] == 3);
   REQUIRE(x.reads == 2);
}
