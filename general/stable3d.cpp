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


#include "error.hpp"
#include "stable3d.hpp"

#include <algorithm>
#include <cstdint>

using namespace std;

namespace mfem
{

STable3D::STable3D (int nr)
   : Size(nr), NElem(0)
{
   std::size_t capacity = 16;
   while (capacity < 2*std::size_t(nr)) { capacity *= 2; }
   slots.assign(capacity, Entry{0, 0, 0, -1});
}

inline void Sort3 (int &r, int &c, int &f)
{
   int t;

   if (r > c)
      if (c > f)
      {
         t = r;  r = f;  f = t;  //  (r,c,f) --> (f,c,r)
      }
      else if (r > f)
      {
         t = r;  r = c;  c = f;  f = t;  //  (r,c,f) --> (c,f,r)
      }
      else
      {
         t = r;  r = c;  c = t;  //  (r,c,f) --> (c,r,f)
      }
   else if (c > f)
   {
      if (r > f)
      {
         t = f;  f = c;  c = r;  r = t;  //  (r,c,f) --> (f,r,c)
      }
      else
      {
         t = c;  c = f;  f = t;  //  (r,c,f) --> (r,f,c)
      }
   }
}

std::size_t STable3D::Find(int r, int c, int f) const
{
   // Pack the keys (exactly while they fit in 21 bits) and scramble them with
   // the splitmix64 finalizer, so that nearby triplets land in distant slots.
   std::uint64_t h = (std::uint64_t(r) << 42) ^ (std::uint64_t(c) << 21) ^ f;
   h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
   h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
   h ^= h >> 31;
   const std::size_t mask = slots.size() - 1;
   for (std::size_t i = h & mask; ; i = (i + 1) & mask)
   {
      const Entry &e = slots[i];
      if (e.number < 0 || (e.r == r && e.c == c && e.f == f)) { return i; }
   }
}

void STable3D::Grow()
{
   std::vector<Entry> old(2*slots.size(), Entry{0, 0, 0, -1});
   old.swap(slots);
   for (const Entry &e : old)
   {
      if (e.number >= 0) { slots[Find(e.r, e.c, e.f)] = e; }
   }
}

int STable3D::Push (int r, int c, int f)
{
   MFEM_ASSERT(r != c && c != f && f != r,
               "STable3D::Push : r = " << r << ", c = " << c << ", f = " << f);

   Sort3 (r, c, f);

   Entry &e = slots[Find(r, c, f)];
   if (e.number >= 0) { return e.number; }
   e = Entry{r, c, f, NElem};
   if (2*std::size_t(++NElem) > slots.size()) { Grow(); }
   return NElem - 1;
}

int STable3D::operator() (int r, int c, int f) const
{
   const int number = Index(r, c, f);
   if (number < 0) { MFEM_ABORT("(r,c,f) = (" << r << "," << c << "," << f << ")"); }
   return number;
}

int STable3D::Index (int r, int c, int f) const
{
   if (r >= Size) { return -1; }
   Sort3 (r, c, f);
   return slots[Find(r, c, f)].number;
}

int STable3D::Push4 (int r, int c, int f, int t)
{
   MFEM_ASSERT(r != c && r != f && r != t && c != f && c != t && f != t,
               " r = " << r << ", c = " << c << ", f = " << f << ", t = " << t);

   int i = 0;
   int max = r;

   if (max < c) { max = c, i = 1; }
   if (max < f) { max = f, i = 2; }
   if (max < t) { i = 3; }

   switch (i)
   {
      case 0:
         return Push (c,f,t);
      case 1:
         return Push (r,f,t);
      case 2:
         return Push (r,c,t);
      case 3:
         return Push (r,c,f);
   }

   return -1;
}

int STable3D::operator() (int r, int c, int f, int t) const
{
   int i = 0;
   int max = r;

   if (max < c) { max = c, i = 1; }
   if (max < f) { max = f, i = 2; }
   if (max < t) { i = 3; }

   switch (i)
   {
      case 0:
         return (*this)(c,f,t);
      case 1:
         return (*this)(r,f,t);
      case 2:
         return (*this)(r,c,t);
      case 3:
         return (*this)(r,c,f);
   }

   return -1;
}

STable3D::~STable3D () = default;

void STable3D::Print(std::ostream & os) const
{
   // List the entries row by row, the newest first within a row.
   std::vector<Entry> entries;
   for (const Entry &e : slots) { if (e.number >= 0) { entries.push_back(e); } }
   std::sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b)
   { return a.r != b.r ? a.r < b.r : a.number > b.number; });
   os << NElem << endl;
   for (const Entry &e : entries)
   {
      os << e.r << ' ' << e.c << ' ' << e.f << ' ' << e.number << endl;
   }
}

}
