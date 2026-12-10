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

#ifndef MFEM_STABLE3D
#define MFEM_STABLE3D

#include "../general/globals.hpp"
#include <vector>

namespace mfem
{

/** @brief Symmetric 3D Table: a set of unordered triplets of distinct
    integers (row, column, floor), each numbered from zero in the order it is
    first pushed. Only one entry is stored for all 6 permutations of a triplet.

    The entries live in an open-addressing hash table with linear probing, so a
    lookup touches one or two cache lines instead of walking a linked list of
    heap nodes. */
class STable3D
{
private:
   /// A sorted triplet r < c < f and its number; number < 0 marks a free slot.
   struct Entry { int r, c, f, number; };

   int Size, NElem;
   std::vector<Entry> slots; // capacity is a power of two, at most half full

   /// The slot holding the sorted triplet (r,c,f), or the free slot ending
   /// its probe sequence.
   std::size_t Find(int r, int c, int f) const;
   void Grow();

public:
   /// Construct the table with a total of 'nr' rows.
   explicit STable3D (int nr);

   /** @brief Check to see if this entry is in the table and add it to the table
       if it is not there. Returns the number assigned to the table entry. */
   int Push (int r, int c, int f);

   /// Return the number assigned to the table entry. Abort if it's not there.
   int operator() (int r, int c, int f) const;

   /** Return the number assigned to the table entry. Return -1 if it's not
       there. */
   int Index (int r, int c, int f) const;

   /** @brief Check to see if this entry is in the table and add it to the table
       if it is not there. The entry is addressed by the three smallest values
       of (r,c,f,t). Returns the number assigned to the table entry. */
   int Push4 (int r, int c, int f, int t);

   /** @brief Return the number assigned to the table entry. The entry is
       addressed by the three smallest values of (r,c,f,t). Return -1 if it is
       not there. */
   int operator() (int r, int c, int f, int t) const;

   /// Return the number of elements added to the table.
   int NumberOfElements() { return NElem; }

   /// Print out all of the table elements.
   void Print(std::ostream &out = mfem::out) const;

   ~STable3D ();
};

}

#endif
