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

#include "mfem.hpp"
#include "unit_tests.hpp"


using namespace mfem;


TEST_CASE("BandMatrix", "[BandMatrix]")
{
   int size = GENERATE(4,6,8);
   int bandwidth =GENERATE(0,1,2);

   DenseMatrix dm(size,size);
   dm = 0.0;

   for (int i = 0; i < dm.Height(); i++)
   {
      for (int j  = std::max(i - bandwidth,0) ;
           j <= std::min(i + bandwidth, size-1) ; j++)
      {
         dm(i,j) = 10*(i+1) + (j+1);
      }
   }
   BandMatrix bm(dm);

   SECTION("DenseMatrix Constructor")
   {
      DenseMatrix diff(size);
      Add(dm,  bm, -1.0,diff);
      REQUIRE(diff.FNorm() == MFEM_Approx(0.0));
      Add(bm,  dm, -1.0, diff);
      REQUIRE(diff.FNorm() == MFEM_Approx(0.0));
   }

   SECTION("ToDenseMatrix")
   {
      DenseMatrix diff(size);
      DenseMatrix dm2 = bm.ToDenseMatrix();
      Add(bm, dm2, -1.0, diff);
      REQUIRE(diff.FNorm() == MFEM_Approx(0.0));
   }

   SECTION("Reset")
   {
      // An int argument is a bandwidth, a real_t argument a tolerance
      BandMatrix bm_bw;
      bm_bw.Reset(dm, 0);
      REQUIRE(bm_bw.GetBandWidth() == 0);
      BandMatrix bm_tol;
      bm_tol.ResetWithTolerance(dm, 0.0);
      REQUIRE(bm_tol.GetBandWidth() == bandwidth);

      // A bandwidth larger than size - 1 is reduced to size - 1
      BandMatrix bm_big(dm, 2*size);
      REQUIRE(bm_big.GetBandWidth() == size - 1);
      DenseMatrix diff(size);
      Add(dm, bm_big, -1.0, diff);
      REQUIRE(diff.FNorm() == MFEM_Approx(0.0));

      // Same for the BandMatrix constructor
      BandMatrix bm_big2(bm, 2*size);
      REQUIRE(bm_big2.GetBandWidth() == size - 1);
      Add(dm, bm_big2, -1.0, diff);
      REQUIRE(diff.FNorm() == MFEM_Approx(0.0));
   }

   SECTION("Mult")
   {
      Vector x(size);
      for (int i = 0; i < dm.Height(); i++)
      {
         x[i] = i + 1.25;
      }

      Vector bd(size), bb(size);
      bm.Mult(x, bb);
      dm.Mult(x, bd);

      Vector diff(size);
      add(bd, -1.0, bb, diff);

      REQUIRE(diff.Norml2() == MFEM_Approx(0.0));
   }

   MatrixInverse *idm = dm.Inverse();
   MatrixInverse *ibm = bm.Inverse();

   SECTION("Det")
   {
      REQUIRE(ibm->Det() == MFEM_Approx(dm.Det(), 1e-6, 1e-6));
      REQUIRE(ibm->Det() == MFEM_Approx(idm->Det(), 1e-6, 1e-6));
   }

   SECTION("Solve")
   {
      Vector x(size);
      for (int i = 0; i < dm.Height(); i++)
      {
         x[i] = i+1;
      }

      Vector bd(size), bb(size);
      ibm->Mult(x, bb);
      idm->Mult(x, bd);

      Vector diff(size);
      add(bd, -1.0, bb, diff);

      REQUIRE(diff.Norml2() == MFEM_Approx(0.0, 1e-6, 1e-6));
   }
   delete ibm;
   delete idm;

   SECTION("Invert")
   {
      BandMatrix inv = bm;
      inv.Invert();
      DenseMatrix ans(size);
      Mult(inv, bm, ans);
      ans -= DenseMatrix::Identity(size);
      REQUIRE(ans.FNorm() == MFEM_Approx(0.0, 1e-6, 1e-6));
   }
}

TEST_CASE("Empty BandMatrix", "[BandMatrix]")
{
   BandMatrix bm(0, 0);
   REQUIRE(bm.Height() == 0);
   REQUIRE(bm.Width() == 0);
   REQUIRE(bm.GetBandWidth() == 0);

   bm.SetSize(2, 1);
   bm.SetSize(0, 0, 0);
   REQUIRE(bm.Height() == 0);
   REQUIRE(bm.Width() == 0);
}

TEST_CASE("Approximate inverse of BandMatrix", "[BandMatrix]")
{
   int size = 16;
   int bandwidth = GENERATE(1,2,4);
   int power = GENERATE(2,4);
   Vector val(2*bandwidth + 1);
   for (int i = 0; i < bandwidth +1; i++)
   {
      val[i] = val[2*bandwidth - i] = pow(i+1, power);
   }

   DenseMatrix dm(size,size);
   for (int i = 0; i < dm.Height(); i++)
   {
      for (int j  = std::max(i - bandwidth,0) ;
           j <= std::min(i + bandwidth, size-1) ; j++)
      {
         dm(i,j) = val[i - j + bandwidth];
      }
   }
   BandMatrix bm(dm);

   SECTION("DenseMatrix Constructor")
   {
      DenseMatrix diff(size);
      Add(dm,  bm, -1.0,diff);
      REQUIRE(diff.FNorm() == MFEM_Approx(0.0));
      Add(bm,  dm, -1.0, diff);
      REQUIRE(diff.FNorm() == MFEM_Approx(0.0));
   }


   SECTION("Approx Inverse -- reduce bandwidth of inverse")
   {
      mfem::out<<"-------------------------------------"<<std::endl;
      DenseMatrix I = DenseMatrix::Identity(size);
      DenseMatrix ans(size);

      real_t tol = 0.1;
      int steps  = 4;
      real_t fac = 10;
      mfem::out<<"Approximate inverse of band matrix"<<std::endl;
      mfem::out<<"req.tol --> bandwidth/bandwidth & achieved tol"<<std::endl;
      for (int i = 0; i < steps; i++, tol/=fac)
      {
         BandMatrix ainv(bm);

         ainv.Invert(tol);
         mfem::Mult(ainv, bm, ans);
         DenseMatrix diff(size);
         Add(ans, I, -1.0, diff);
         mfem::out<<std::setw(8)<<tol
                  <<" --> "<<std::setw(3)<<ainv.GetBandWidth()
                  <<"/"<<std::setw(3)<<bandwidth
                  <<" : "<<diff.FNorm()<<std::endl;
         REQUIRE(diff.FNorm() <tol);

         // Specify the bandwidth found above, should achieve the tolerance
         const int bw = ainv.GetBandWidth();
         BandMatrix ainv_bw(bm);
         ainv_bw.Invert(tol, bw);
         REQUIRE(ainv_bw.GetBandWidth() == bw);
         mfem::Mult(ainv_bw, bm, ans);
         Add(ans, I, -1.0, diff);
         REQUIRE(diff.FNorm() < tol);

#ifdef MFEM_USE_EXCEPTIONS
         // A smaller bandwidth should not achieve the tolerance
         BandMatrix ainv_small(bm);
         REQUIRE_THROWS(ainv_small.Invert(tol, bw - 1));
#endif
      }
   }


   SECTION("Approx Inverse -- truncate without tolerance")
   {
      // Without tolerance the exact inverse is truncated to the given bandwidth
      BandMatrix exact(bm);
      exact.Invert();
      for (int bw = 0; bw < size; bw++)
      {
         BandMatrix ainv(bm);
         ainv.Invert(-1.0, bw);
         REQUIRE(ainv.GetBandWidth() == bw);

         DenseMatrix diff = ainv.ToDenseMatrix();
         diff -= BandMatrix(exact, bw).ToDenseMatrix();
         REQUIRE(diff.FNorm() == MFEM_Approx(0.0));
      }

      // A larger bandwidth is reduced to size - 1
      BandMatrix ainv(bm);
      ainv.Invert(0.0, 2*size);
      REQUIRE(ainv.GetBandWidth() == size - 1);
   }

   SECTION("Approx Inverse -- reduce bandwidth of input")
   {
      DenseMatrix ans(size);

      real_t tol = 0.1;
      int steps  = 4;
      real_t fac = 10;
      mfem::out<<"Inverse of approx band matrix"<<std::endl;
      mfem::out<<"req.tol --> bandwidth/bandwidth & achieved tol"<<std::endl;
      for (int i = 0; i < steps; i++, tol/=fac)
      {
         int bw_used;
         MatrixInverse *ainv = bm.Inverse(tol, bw_used);
         real_t inv_err = bm.TestInverse(ainv);

         mfem::out<<std::setw(8)<<tol
                  <<" --> "<<std::setw(3)<<bw_used
                  <<"/"<<std::setw(3)<<bandwidth
                  <<" : "<<inv_err<<std::endl;
         REQUIRE(inv_err <tol);
         delete ainv;
      }
   }
}
