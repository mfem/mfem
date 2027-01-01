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

#include "../config/config.hpp"

#ifdef MFEM_USE_MPI

#include "mesh_headers.hpp"
#include "pncmesh.hpp"
#include "../general/binaryio.hpp"
#include "../general/communication.hpp"

#include <algorithm>
#include <numeric> // std::accumulate
#include <map>
#include <climits> // INT_MIN, INT_MAX
#include <array>
#include <cstdint>
#include <limits>

namespace mfem
{

using namespace bin_io;
using internal::RefinementScaleCode;

static int GetHexEdgeSplit(const int* nodes, int v1, int v2);
int FindHexFace(const int* no, int vn1, int vn2, int vn3, int vn4);

struct ProposedHexRefinement
{
   Refinement ref;
   int owner;
   int original_index;
};

namespace
{
// Whether an edge starting at this local hex vertex opposes its axis.
bool HexEdgeReversed(int vertex, int direction)
{
   return direction == 0 ? vertex % 4 == 1 || vertex % 4 == 2 :
          direction == 1 ? vertex % 4 >= 2 : vertex >= 4;
}

// A single scalar reference coordinate represented as the rational number n/d.
// Arithmetic reduces this fraction; subdivisions into halves and thirds yield
// denominators d of the form 2^a * 3^b for nonnegative integers a and b.
// Check intermediate arithmetic before overflow, and bound stored coordinates.
struct FaceCoordinate
{
   std::int64_t n; ///< Numerator.
   std::int64_t d; ///< Denominator; must be positive.
   FaceCoordinate(std::int64_t n = 0, std::int64_t d = 1) : n(n), d(d) { }
   /// Compute the greatest common divisor using the Euclidean algorithm.
   static std::int64_t GCD(std::int64_t a, std::int64_t b)
   {
      a = std::abs(a);
      while (b) { const std::int64_t r = a % b; a = b; b = r; }
      return a;
   }
   static std::int64_t Product(std::int64_t a, std::int64_t b)
   {
      MFEM_VERIFY(!b || std::abs(a) <=
                  std::numeric_limits<std::int64_t>::max() / std::abs(b),
                  "Anisotropic face arithmetic overflow");
      return a*b;
   }
   static FaceCoordinate Make(std::int64_t n, std::int64_t d)
   {
      MFEM_VERIFY(d > 0, "Invalid face coordinate denominator");
      const std::int64_t g = GCD(n, d);
      n /= g; d /= g;
      const std::int64_t limit = std::int64_t(1) << 60;
      MFEM_VERIFY(n > -limit && n < limit && d < limit,
                  "Anisotropic face subdivision exceeds exact arithmetic limit");
      return FaceCoordinate(n, d);
   }
   FaceCoordinate operator+(FaceCoordinate b) const
   {
      const std::int64_t g = GCD(d, b.d);
      const std::int64_t a1 = Product(n, b.d/g), b1 = Product(b.n, d/g);
      MFEM_VERIFY((b1 >= 0 && a1 <= std::numeric_limits<std::int64_t>::max()-b1) ||
                  (b1 < 0 && a1 >= -std::numeric_limits<std::int64_t>::max()-b1),
                  "Anisotropic face arithmetic overflow");
      return Make(a1+b1, Product(d, b.d/g));
   }
   FaceCoordinate operator-(FaceCoordinate b) const
   { return *this + FaceCoordinate(-b.n, b.d); }
   FaceCoordinate operator*(FaceCoordinate b) const
   {
      const std::int64_t g1 = GCD(n, b.d), g2 = GCD(b.n, d);
      return Make(Product(n/g1, b.n/g2), Product(d/g2, b.d/g1));
   }
   bool operator<(FaceCoordinate b) const
   {
      if (d == b.d) { return n < b.n; }
      if ((n < 0) != (b.n < 0)) { return n < 0; }
      // Compare continued fractions without multiplying the denominators.
      // For two negative inputs, comparing magnitudes reverses the ordering.
      bool reverse = n < 0;
      std::int64_t a0 = std::abs(n), a1 = d, b0 = std::abs(b.n), b1 = b.d;
      while (true)
      {
         // First compare integer division for inequality.
         if (a0/a1 != b0/b1) { return reverse ? a0/a1 > b0/b1 : a0/a1 < b0/b1; }
         // Equal integer parts leave the fractional parts ar/a1 and br/b1.
         const std::int64_t ar = a0%a1, br = b0%b1;
         // A zero remainder is smaller than a positive fractional part;
         // two zero remainders mean equality. Account for prior reversals.
         if (!ar || !br) { return ar == br ? false : (reverse ? br == 0 : ar == 0); }
         // Compare reciprocals of the nonzero fractional parts. This reverses
         // their order and decreases the denominators, ensuring termination.
         a0 = a1; a1 = ar; b0 = b1; b1 = br;
         reverse = !reverse;
      }
   }
   bool operator<=(FaceCoordinate b) const { return !(b < *this); }
   bool operator>=(FaceCoordinate b) const { return !(*this < b); }
   bool operator==(FaceCoordinate b) const { return n == b.n && d == b.d; }
   bool operator!=(FaceCoordinate b) const { return !(*this == b); }
};

FaceCoordinate ExactScale(real_t s)
{
   const int code = RefinementScaleCode(s);
   MFEM_VERIFY(code >= 0, "Unsupported anisotropic refinement scale");
   return code == 0 ? FaceCoordinate(1, 2) : FaceCoordinate(code, 3);
}

using FacePoints = std::array<std::array<FaceCoordinate, 2>, 4>;

/** A current or prospective leaf-face subrectangle used to compare the two
    sides of a hexahedral interface without modifying the mesh.

    Both sides are mapped into the same unit-square reference coordinates:
    the master's square for a nonconforming interface, or the square of the
    selected first face for a conforming interface. These two coordinate axes
    are tangential reference axes, not physical-space or hex-local axes. Face
    orientation and existing slave offsets are included in the mapping.

    Applying proposed refinements changes the rectangle bounds and can produce
    several rectangles for one current leaf face. Each part retains the source
    element and its promotion metadata. The metadata is populated only when
    collecting refinement additions; ordinary conflict checks use just the
    bounds and element. */
struct FaceRectangle
{
   /// Lower (lo) and upper (hi) bounds along each common-square axis, stored as
   /// exact rational coordinates. The rectangle is [lo[0], hi[0]] x
   /// [lo[1], hi[1]], with positive extent along both axes.
   FaceCoordinate lo[2], hi[2];

   /// Index of the source current leaf in this ParNCMesh's elements array,
   /// including ghost leaves. This is neither an owner-local refinement input
   /// index nor a global element number. It identifies the proposal to report
   /// or the element to which additional refinement bits should be assigned.
   int element;

   /// Midpoint of the source leaf's full face extent along each common-square
   /// axis, computed before applying its proposal. PromotedFaces uses these
   /// coordinates for additional half splits; they remain unchanged in copied
   /// subrectangles and need not be the midpoints of those smaller rectangles.
   FaceCoordinate midpoint[2];

   /// Map each common-square axis to a single hex-local Refinement::X, Y, or Z
   /// bit on the source element. These are bit masks, not axis indices; the
   /// face-normal direction is absent. The mapping accounts for orientation
   /// and lets PromotedFaces interpret an element's additional direction bits.
   /// Both entries remain zero when promotion metadata is not requested.
   unsigned char direction[2] = {0, 0};

   /// Mask of face-tangential direction bits absent from the source element's
   /// current proposal (both tangential bits if it has no proposal). AddFaceRepair
   /// searches subsets of this mask, so it can add only previously unset bits.
   /// The mask remains zero when promotion metadata is not requested.
   unsigned char missing = 0;
};

/** Return whether two rectangles in the same face coordinate system are
    compatible: their interiors do not overlap, or one contains the other.
    Boundary-only contact is compatible; overlapping rectangles with neither
    containing the other form an anisotropic face crossing. */
bool CompatibleFaces(const FaceRectangle &a, const FaceRectangle &b)
{
   if (std::max(a.lo[0], b.lo[0]) >= std::min(a.hi[0], b.hi[0]) ||
       std::max(a.lo[1], b.lo[1]) >= std::min(a.hi[1], b.hi[1]))
   { return true; }
   return (a.lo[0] <= b.lo[0] && a.lo[1] <= b.lo[1] &&
           a.hi[0] >= b.hi[0] && a.hi[1] >= b.hi[1]) ||
          (b.lo[0] <= a.lo[0] && b.lo[1] <= a.lo[1] &&
           b.hi[0] >= a.hi[0] && b.hi[1] >= a.hi[1]);
}

/** Compute the prospective subdivision of a face rectangle for additional
    hex-local refinement direction bits in mask. Tangential cuts use the
    stored midpoints of the current leaf, and split only parts whose interiors
    contain the cut. Normal direction bits are ignored. The input rectangle
    and mesh are unchanged; without an interior cut, return the original
    rectangle as the sole part. */
std::vector<FaceRectangle> PromotedFaces(const FaceRectangle &face, int mask)
{
   std::vector<FaceRectangle> parts(1, face);
   for (int d = 0; d < 2; d++)
   {
      if (!(mask & face.direction[d])) { continue; }
      const int count = int(parts.size());
      for (int p = 0; p < count; p++)
      {
         const auto cut = face.midpoint[d];
         if (!(parts[p].lo[d] < cut && cut < parts[p].hi[d])) { continue; }
         auto upper = parts[p];
         parts[p].hi[d] = cut;
         upper.lo[d] = cut;
         parts.push_back(upper);
      }
   }
   return parts;
}

// Search only missing face-tangential bits, at most four in all. Every
// candidate is checked geometrically, including nonmatching current extents.
// Midpoint dyadic interfaces admit a repair by splitting both current leaves.
void AddFaceRepair(const FaceRectangle &a, const FaceRectangle &b,
                   std::map<int, unsigned char> &additions)
{
   unsigned char best_a = 0, best_b = 0;
   int best_cost = 5;
   for (unsigned char ma = 0; ma <= Refinement::XYZ; ma++)
   {
      if (ma & ~a.missing) { continue; }
      for (unsigned char mb = 0; mb <= Refinement::XYZ; mb++)
      {
         if (mb & ~b.missing) { continue; }
         const unsigned char mask = ma | (mb << 3);
         int cost = 0;
         for (unsigned char bits = mask; bits; bits >>= 1) { cost += bits & 1; }
         if (cost >= best_cost) { continue; }
         const auto aa = PromotedFaces(a, ma), bb = PromotedFaces(b, mb);
         bool compatible = true;
         for (const auto &pa : aa)
         {
            for (const auto &pb : bb)
            { compatible &= CompatibleFaces(pa, pb); }
         }
         if (compatible) { best_a = ma; best_b = mb; best_cost = cost; }
      }
   }
   if (best_a) { additions[a.element] |= best_a; }
   if (best_b) { additions[b.element] |= best_b; }
}
} // namespace

ParNCMesh::ParNCMesh(MPI_Comm comm, const NCMesh &ncmesh,
                     const int *partitioning)
   : NCMesh(ncmesh)
{
   MyComm = comm;
   MPI_Comm_size(MyComm, &NRanks);
   MPI_Comm_rank(MyComm, &MyRank);

   // assign leaf elements to the processors by simply splitting the
   // sequence of leaf elements into 'NRanks' parts
   for (int i = 0; i < leaf_elements.Size(); i++)
   {
      elements[leaf_elements[i]].rank =
         partitioning ? partitioning[i] : InitialPartition(i);
   }

   Update();

   // note that at this point all processors still have all the leaf elements;
   // we however may now start pruning the refinement tree to get rid of
   // branches that only contain someone else's leaves (see Prune())
}

ParNCMesh::ParNCMesh(MPI_Comm comm, std::istream &input, int version,
                     int &curved, int &is_nc)
   : NCMesh(input, version, curved, is_nc)
{
   MFEM_VERIFY(version != 11, "Nonconforming mesh format \"MFEM NC mesh v1.1\""
               " is supported only in serial.");

   MyComm = comm;
   MPI_Comm_size(MyComm, &NRanks);

   int my_rank;
   MPI_Comm_rank(MyComm, &my_rank);

   int max_rank = 0;
   for (int i = 0; i < leaf_elements.Size(); i++)
   {
      max_rank = std::max(elements[leaf_elements[i]].rank, max_rank);
   }

   MFEM_VERIFY((my_rank == MyRank) && (max_rank < NRanks),
               "Parallel mesh file doesn't seem to match current MPI setup. "
               "Loading a parallel NC mesh with a non-matching communicator "
               "size is not supported.");

   bool iso = Iso;
   MPI_Allreduce(&iso, &Iso, 1, MFEM_MPI_CXX_BOOL, MPI_LAND, MyComm);

   Update();
}

ParNCMesh::ParNCMesh(const ParNCMesh &other)
// copy primary data only
   : NCMesh(other)
   , MyComm(other.MyComm)
   , NRanks(other.NRanks)
{
   Update(); // mark all secondary stuff for recalculation
}

ParNCMesh::~ParNCMesh()
{
   ClearAuxPM();
}

void ParNCMesh::Update()
{
   // Invalidate acceptance, but preserve Applying during ghost synchronization.
   accepted_refinements.reset();
   NCMesh::Update();

   groups.clear();
   group_id.clear();

   CommGroup self;
   self.push_back(MyRank);
   groups.push_back(self);
   group_id[self] = SelfGroupId;

   for (int i = 0; i < 3; i++)
   {
      entity_owner[i].DeleteAll();
      entity_pmat_group[i].DeleteAll();
      entity_index_rank[i].DeleteAll();
      entity_conf_group[i].DeleteAll();
      entity_elem_local[i].DeleteAll();
   }

   shared_vertices.Clear();
   shared_edges.Clear();
   shared_faces.Clear();

   element_type.SetSize(0);
   ghost_layer.SetSize(0);
   boundary_layer.SetSize(0);
}

void ParNCMesh::ElementSharesFace(int elem, int local, int face)
{
   // Analogous to ElementSharesEdge.

   Element &el = elements[elem];
   int f_index = faces[face].index;

   int &owner = tmp_owner[f_index];
   owner = std::min(owner, el.rank);

   char &flag = tmp_shared_flag[f_index];
   flag |= (el.rank == MyRank) ? 0x1 : 0x2;

   entity_index_rank[2].Append(Connection(f_index, el.rank));

   // derive globally consistent face ID from the global element sequence
   int &el_loc = entity_elem_local[2][f_index];
   if (el_loc < 0 || leaf_sfc_index[el.index] < leaf_sfc_index[(el_loc >> 4)])
   {
      el_loc = (el.index << 4) | local;
   }
}

void ParNCMesh::BuildFaceList()
{
   if (HaveTets()) { GetEdgeList(); } // needed by TraverseTetEdge()

   // This is an extension of NCMesh::BuildFaceList() which also determines
   // face ownership and prepares face processor groups.

   face_list.Clear();
   shared_faces.Clear();

   // In 2D, the boundary faces are collected by BuildEdgeList, as in the serial
   // NCMesh::BuildFaceList.
   if (Dim < 3) { return; }

   boundary_faces.SetSize(0);

   if (!leaf_elements.Size()) { return; }

   int nfaces = NFaces + NGhostFaces;

   tmp_owner.SetSize(nfaces);
   tmp_owner = INT_MAX;

   tmp_shared_flag.SetSize(nfaces);
   tmp_shared_flag = 0;

   entity_index_rank[2].SetSize(6*leaf_elements.Size() * 3/2);
   entity_index_rank[2].SetSize(0);

   entity_elem_local[2].SetSize(nfaces);
   entity_elem_local[2] = -1;

   NCMesh::BuildFaceList();

   InitOwners(nfaces, entity_owner[2]);
   MakeSharedList(face_list, shared_faces);

   tmp_owner.DeleteAll();
   tmp_shared_flag.DeleteAll();

   // create simple conforming (cut-mesh) groups now
   CreateGroups(NFaces, entity_index_rank[2], entity_conf_group[2]);
   // NOTE: entity_index_rank[2] is not deleted until CalculatePMatrixGroups

   CalcFaceOrientations();
}

void ParNCMesh::ElementSharesEdge(int elem, int local, int enode)
{
   // Called by NCMesh::BuildEdgeList when an edge is visited in a leaf element.
   // This allows us to determine edge ownership and whether it is shared
   // without duplicating all the HashTable lookups in NCMesh::BuildEdgeList().

   Element &el= elements[elem];
   int e_index = nodes[enode].edge_index;

   int &owner = tmp_owner[e_index];
   owner = std::min(owner, el.rank);

   char &flag = tmp_shared_flag[e_index];
   flag |= (el.rank == MyRank) ? 0x1 : 0x2;

   entity_index_rank[1].Append(Connection(e_index, el.rank));

   // derive globally consistent edge ID from the global element sequence
   int &el_loc = entity_elem_local[1][e_index];
   if (el_loc < 0 || leaf_sfc_index[el.index] < leaf_sfc_index[(el_loc >> 4)])
   {
      el_loc = (el.index << 4) | local;
   }
}

void ParNCMesh::BuildEdgeList()
{
   // This is an extension of NCMesh::BuildEdgeList() which also determines
   // edge ownership and prepares edge processor groups.

   edge_list.Clear();
   shared_edges.Clear();
   if (Dim < 3) { boundary_faces.SetSize(0); }

   if (Dim < 2 || !leaf_elements.Size()) { return; }

   int nedges = NEdges + NGhostEdges;

   tmp_owner.SetSize(nedges);
   tmp_owner = INT_MAX;

   tmp_shared_flag.SetSize(nedges);
   tmp_shared_flag = 0;

   entity_index_rank[1].SetSize(12*leaf_elements.Size() * 3/2);
   entity_index_rank[1].SetSize(0);

   entity_elem_local[1].SetSize(nedges);
   entity_elem_local[1] = -1;

   NCMesh::BuildEdgeList();

   InitOwners(nedges, entity_owner[1]);
   MakeSharedList(edge_list, shared_edges);

   tmp_owner.DeleteAll();
   tmp_shared_flag.DeleteAll();

   // create simple conforming (cut-mesh) groups now
   CreateGroups(NEdges, entity_index_rank[1], entity_conf_group[1]);
   // NOTE: entity_index_rank[1] is not deleted until CalculatePMatrixGroups
}

void ParNCMesh::FindEdgesOfGhostFace(int face, Array<int> & edges)
{
   const NCList &faceList = GetFaceList();
   NCList::MeshIdAndType midt = faceList.GetMeshIdAndType(face);
   if (!midt.id)
   {
      edges.SetSize(0);
      return;
   }

   int V[4], E[4], Eo[4];
   const int nfv = GetFaceVerticesEdges(*midt.id, V, E, Eo);
   MFEM_ASSERT(nfv == 4, "");

   edges.SetSize(nfv);
   for (int i=0; i<nfv; ++i)
   {
      edges[i] = E[i];
   }
}

void ParNCMesh::FindEdgesOfGhostElement(int elem, Array<int> & edges)
{
   NCMesh::Element &el = elements[elem]; // ghost element
   MFEM_ASSERT(el.rank != MyRank, "");

   MFEM_ASSERT(!el.ref_type, "not a leaf element.");

   GeomInfo& gi = GI[el.Geom()];
   edges.SetSize(gi.ne);

   for (int j = 0; j < gi.ne; j++)
   {
      // get node for this edge
      const int* ev = gi.edges[j];
      int node[2] = { el.node[ev[0]], el.node[ev[1]] };

      int enode = nodes.FindId(node[0], node[1]);
      MFEM_ASSERT(enode >= 0, "edge node not found!");

      Node &nd = nodes[enode];
      MFEM_ASSERT(nd.HasEdge(), "edge not found!");

      edges[j] = nd.edge_index;
   }
}

void ParNCMesh::FindFacesOfGhostElement(int elem, Array<int> & faces)
{
   NCMesh::Element &el = elements[elem]; // ghost element
   MFEM_ASSERT(el.rank != MyRank, "");
   MFEM_ASSERT(!el.ref_type, "not a leaf element.");

   faces.SetSize(GI[el.Geom()].nf);
   for (int j = 0; j < faces.Size(); j++)
   {
      faces[j] = GetFace(el, j)->index;
   }
}

void ParNCMesh::ElementSharesVertex(int elem, int local, int vnode)
{
   // Analogous to ElementSharesEdge.

   Element &el = elements[elem];
   int v_index = nodes[vnode].vert_index;

   int &owner = tmp_owner[v_index];
   owner = std::min(owner, el.rank);

   char &flag = tmp_shared_flag[v_index];
   flag |= (el.rank == MyRank) ? 0x1 : 0x2;

   entity_index_rank[0].Append(Connection(v_index, el.rank));

   // derive globally consistent vertex ID from the global element sequence
   int &el_loc = entity_elem_local[0][v_index];
   if (el_loc < 0 || leaf_sfc_index[el.index] < leaf_sfc_index[(el_loc >> 4)])
   {
      el_loc = (el.index << 4) | local;
   }
}

void ParNCMesh::BuildVertexList()
{
   // This is an extension of NCMesh::BuildVertexList() which also determines
   // vertex ownership and creates vertex processor groups.

   GetEdgeList();
   if (Dim >= 3) { GetFaceList(); }

   int nvertices = NVertices + NGhostVertices;

   tmp_owner.SetSize(nvertices);
   tmp_owner = INT_MAX;

   tmp_shared_flag.SetSize(nvertices);
   tmp_shared_flag = 0;

   entity_index_rank[0].SetSize(8*leaf_elements.Size());
   entity_index_rank[0].SetSize(0);

   entity_elem_local[0].SetSize(nvertices);
   entity_elem_local[0] = -1;

   NCMesh::BuildVertexList();

   // The owner needs a local slave to build the vertex constraint.
   // Vertex-neighbor ghosts give all sharing ranks the same candidates.
   Array<int> hanging_owner(nvertices);
   hanging_owner = INT_MAX;

   auto owner_rank = [&](int entity, int index, int nlocal)
   {
      // For a ghost, SelfGroupId means unknown owner, not self.
      if (index < 0 || index >= entity_owner[entity].Size() ||
          (index >= nlocal && entity_owner[entity][index] == SelfGroupId))
      {
         return INT_MAX;
      }
      return groups[entity_owner[entity][index]][0];
   };
   auto update_owner = [&](int vertex, int owner, const int *master, int nmaster)
   {
      if (vertex >= 0 && vertex < nvertices && owner != INT_MAX &&
          std::find(master, master + nmaster, vertex) == master + nmaster)
      {
         hanging_owner[vertex] = std::min(hanging_owner[vertex], owner);
      }
   };

   int mv[4], me[4], mo[4], sv[4];
   for (const auto &master : edge_list.masters)
   {
      GetEdgeVertices(master, mv);
      for (int i = master.slaves_begin; i < master.slaves_end; i++)
      {
         const Slave &slave = edge_list.slaves[i];
         const int owner = owner_rank(1, slave.index, NEdges);
         if (owner == INT_MAX) { continue; }
         MFEM_ASSERT(slave.element >= 0, "observed slave edge has no element");
         GetEdgeVertices(slave, sv);
         update_owner(sv[0], owner, mv, 2);
         update_owner(sv[1], owner, mv, 2);
      }
   }
   for (const auto &master : face_list.masters)
   {
      const int nmv = GetFaceVerticesEdges(master, mv, me, mo);
      for (int i = master.slaves_begin; i < master.slaves_end; i++)
      {
         const Slave &slave = face_list.slaves[i];
         if (slave.index >= 0)
         {
            if (slave.element < 0 || elements[slave.element].rank < 0) { continue; }
            const int owner = owner_rank(2, slave.index, NFaces);
            const int nsv = GetFaceVerticesEdges(slave, sv, me, mo);
            for (int j = 0; j < nsv; j++)
            {
               update_owner(sv[j], owner, mv, nmv);
            }
         }
         else
         {
            const int edge = FlipIndexSign(slave.index);
            const int owner = owner_rank(1, edge, NEdges);
            if (owner == INT_MAX) { continue; }
            MFEM_ASSERT(slave.element >= 0, "observed edge-face slave has no element");
            GetEdgeVertices(slave, sv);
            update_owner(sv[0], owner, mv, nmv);
            update_owner(sv[1], owner, mv, nmv);
         }
      }
   }
   for (int i = 0; i < nvertices; i++)
   {
      if (hanging_owner[i] != INT_MAX) { tmp_owner[i] = hanging_owner[i]; }
   }

   InitOwners(nvertices, entity_owner[0]);
   MakeSharedList(vertex_list, shared_vertices);

   tmp_owner.DeleteAll();
   tmp_shared_flag.DeleteAll();

   // create simple conforming (cut-mesh) groups now
   CreateGroups(NVertices, entity_index_rank[0], entity_conf_group[0]);
   // NOTE: entity_index_rank[0] is not deleted until CalculatePMatrixGroups
}

void ParNCMesh::InitOwners(int num, Array<GroupId> &entity_owner_)
{
   entity_owner_.SetSize(num);
   for (int i = 0; i < num; i++)
   {
      entity_owner_[i] = (tmp_owner[i] != INT_MAX) ?
                         GetSingletonGroup(tmp_owner[i]) : SelfGroupId;
   }
}

void ParNCMesh::MakeSharedList(const NCList &list, NCList &shared)
{
   MFEM_VERIFY(tmp_shared_flag.Size(), "wrong code path");

   // combine flags of masters and slaves
   for (int i = 0; i < list.masters.Size(); i++)
   {
      const Master &master = list.masters[i];
      char &master_flag = tmp_shared_flag[master.index];
      char master_old_flag = master_flag;

      for (int j = master.slaves_begin; j < master.slaves_end; j++)
      {
         int si = list.slaves[j].index;
         if (si >= 0)
         {
            char &slave_flag = tmp_shared_flag[si];
            master_flag |= slave_flag;
            slave_flag |= master_old_flag;
         }
         else // special case: edge-face constraint
         {
            if (entity_owner[1][FlipIndexSign(si)] != SelfGroupId)
            {
               master_flag |= 0x2;
            }
         }
      }
   }

   shared.Clear();

   for (int i = 0; i < list.conforming.Size(); i++)
   {
      if (tmp_shared_flag[list.conforming[i].index] == 0x3)
      {
         shared.conforming.Append(list.conforming[i]);
      }
   }
   for (int i = 0; i < list.masters.Size(); i++)
   {
      if (tmp_shared_flag[list.masters[i].index] == 0x3)
      {
         shared.masters.Append(list.masters[i]);
      }
   }
   for (int i = 0; i < list.slaves.Size(); i++)
   {
      int si = list.slaves[i].index;
      if (si >= 0 && tmp_shared_flag[si] == 0x3)
      {
         shared.slaves.Append(list.slaves[i]);
      }
   }
}

bool operator<(const ParNCMesh::CommGroup &lhs, const ParNCMesh::CommGroup &rhs)
{
   if (lhs.size() == rhs.size())
   {
      for (unsigned i = 0; i < lhs.size(); i++)
      {
         if (lhs[i] < rhs[i]) { return true; }
      }
      return false;
   }
   return lhs.size() < rhs.size();
}

#ifdef MFEM_DEBUG
static bool group_sorted(const ParNCMesh::CommGroup &group)
{
   for (unsigned i = 1; i < group.size(); i++)
   {
      if (group[i] <= group[i-1]) { return false; }
   }
   return true;
}
#endif

ParNCMesh::GroupId ParNCMesh::GetGroupId(const CommGroup &group)
{
   if (group.size() == 1 && group[0] == MyRank)
   {
      return SelfGroupId;
   }
   MFEM_ASSERT(group_sorted(group), "invalid group");
   GroupId &id = group_id[group];
   if (!id)
   {
      id = groups.size();
      groups.push_back(group);
   }
   return id;
}

ParNCMesh::GroupId ParNCMesh::GetSingletonGroup(int rank)
{
   MFEM_ASSERT(rank != INT_MAX, "invalid rank");
   static std::vector<int> group;
   group.resize(1);
   group[0] = rank;
   return GetGroupId(group);
}

bool ParNCMesh::GroupContains(GroupId id, int rank) const
{
   // TODO: would std::lower_bound() pay off here? Groups are usually small.
   const CommGroup &group = groups[id];
   for (unsigned i = 0; i < group.size(); i++)
   {
      if (group[i] == rank) { return true; }
   }
   return false;
}

void ParNCMesh::CreateGroups(int nentities, Array<Connection> &index_rank,
                             Array<GroupId> &entity_group)
{
   index_rank.Sort();
   index_rank.Unique();

   entity_group.SetSize(nentities);
   entity_group = 0;

   CommGroup group;

   for (auto begin = index_rank.begin(); begin != index_rank.end(); /* nothing */)
   {
      const auto &index = begin->from;
      if (index >= nentities) { break; }

      // Locate the next connection that is not from this index
      const auto end = std::find_if(begin, index_rank.end(),
      [&index](const mfem::Connection &c) { return c.from != index;});

      // For each connection from this index, collect the ranks connected.
      group.resize(std::distance(begin, end));
      std::transform(begin, end, group.begin(), [](const mfem::Connection &c) { return c.to; });

      // assign this entity's group and advance the search start
      entity_group[index] = GetGroupId(group);
      begin = end;
   }
}

void ParNCMesh::AddConnections(int entity, int index, const Array<int> &ranks)
{
   for (auto rank : ranks)
   {
      entity_index_rank[entity].Append(Connection(index, rank));
   }
}

void ParNCMesh::CalculatePMatrixGroups()
{
   // make sure all entity_index_rank[i] arrays are filled
   GetSharedVertices();
   GetSharedEdges();
   GetSharedFaces();

   int v[4], e[4], eo[4];

   Array<int> ranks;
   ranks.Reserve(256);

   // connect slave edges to master edges and their vertices
   for (const auto &master_edge : shared_edges.masters)
   {
      ranks.SetSize(0);
      for (int j = master_edge.slaves_begin; j < master_edge.slaves_end; j++)
      {
         int owner = entity_owner[1][edge_list.slaves[j].index];
         ranks.Append(groups[owner][0]);
      }
      ranks.Sort();
      ranks.Unique();

      AddConnections(1, master_edge.index, ranks);

      GetEdgeVertices(master_edge, v);
      for (int j = 0; j < 2; j++)
      {
         AddConnections(0, v[j], ranks);
      }
   }

   // connect slave faces to master faces and their edges and vertices
   for (const auto &master_face : shared_faces.masters)
   {
      ranks.SetSize(0);
      for (int j = master_face.slaves_begin; j < master_face.slaves_end; j++)
      {
         const int si = face_list.slaves[j].index;
         const int owner =
            (si >= 0) ? entity_owner[2][si] : // standard face dependency
            entity_owner[1][FlipIndexSign(si)]; // prism edge-face dep
         ranks.Append(groups[owner][0]);
      }
      ranks.Sort();
      ranks.Unique();

      AddConnections(2, master_face.index, ranks);

      int nfv = GetFaceVerticesEdges(master_face, v, e, eo);
      for (int j = 0; j < nfv; j++)
      {
         AddConnections(0, v[j], ranks);
         AddConnections(1, e[j], ranks);
      }
   }

   int nentities[3] =
   {
      NVertices + NGhostVertices,
      NEdges + NGhostEdges,
      NFaces + NGhostFaces
   };

   // compress the index-rank arrays into group representation
   for (int i = 0; i < 3; i++)
   {
      CreateGroups(nentities[i], entity_index_rank[i], entity_pmat_group[i]);
      entity_index_rank[i].DeleteAll();
   }
}

int ParNCMesh::get_face_orientation(const Face &face, const Element &e1,
                                    const Element &e2,
                                    int local[2])
{
   // Return face orientation in e2, assuming the face has orientation 0 in e1.
   int ids[2][4];
   const Element * const e[2] = { &e1, &e2 };
   for (int i = 0; i < 2; i++)
   {
      // get local face number (remember that p1, p2, p3 are not in order, and
      // p4 is not stored)
      int lf = find_local_face(e[i]->Geom(),
                               find_node(*e[i], face.p1),
                               find_node(*e[i], face.p2),
                               find_node(*e[i], face.p3));
      // optional output
      if (local) { local[i] = lf; }

      // get node IDs for the face as seen from e[i]
      const int* fv = GI[e[i]->Geom()].faces[lf];
      for (int j = 0; j < 4; j++)
      {
         ids[i][j] = e[i]->node[fv[j]];
      }
   }

   return (ids[0][3] >= 0) ? Mesh::GetQuadOrientation(ids[0], ids[1])
          /*            */ : Mesh::GetTriOrientation(ids[0], ids[1]);
}

void ParNCMesh::CalcFaceOrientations()
{
   if (Dim < 3) { return; }

   // Calculate orientation of shared conforming faces.
   // NOTE: face orientation is calculated relative to its lower rank element.
   // Thanks to the ghost layer this can be done locally, without communication.

   face_orient.SetSize(NFaces);
   face_orient = 0;

   for (const auto &face : faces)
   {
      if (face.elem[0] >= 0 && face.elem[1] >= 0 && face.index < NFaces)
      {
         Element *e1 = &elements[face.elem[0]];
         Element *e2 = &elements[face.elem[1]];

         if (e1->rank == e2->rank) { continue; }
         if (e1->rank > e2->rank) { std::swap(e1, e2); }

         face_orient[face.index] = get_face_orientation(face, *e1, *e2);
      }
   }
}

void ParNCMesh::GetBoundaryClosure(const Array<int> &bdr_attr_marked,
                                   Array<int> &bdr_vertices,
                                   Array<int> &bdr_edges, Array<int> &bdr_faces)
{
   NCMesh::GetBoundaryClosure(bdr_attr_marked, bdr_vertices, bdr_edges, bdr_faces);

   if (Dim == 3)
   {
      // Add the masters of shared slave boundary faces with marked attributes.
      // Some master faces may only have slave children.
      for (const auto &mf : shared_faces.masters)
      {
         if (elements[mf.element].rank != MyRank) { continue; }
         for (int j = mf.slaves_begin; j < mf.slaves_end; j++)
         {
            const auto &sf = GetFaceList().slaves[j];
            if (sf.index < 0)
            {
               // Edge-face constraint. Skip this edge.
               continue;
            }
            const Face &face = *GetFace(elements[sf.element], sf.local);
            if (face.Boundary() && bdr_attr_marked[face.attribute - 1])
            {
               bdr_faces.Append(mf.index);
            }
         }
      }
   }
   else if (Dim == 2)
   {
      // Add the masters of shared slave boundary edges with marked attributes.
      // Some master edges may only have slave children.
      for (const auto &me : shared_edges.masters)
      {
         if (elements[me.element].rank != MyRank) { continue; }
         for (int j = me.slaves_begin; j < me.slaves_end; j++)
         {
            const auto &se = GetEdgeList().slaves[j];
            Face *face = GetFace(elements[se.element], se.local);
            if (face && face->Boundary() && bdr_attr_marked[face->attribute - 1])
            {
               bdr_edges.Append(me.index);
            }
         }
      }
   }

   FilterSortUnique(bdr_vertices, NVertices);
   FilterSortUnique(bdr_edges, NEdges);
   FilterSortUnique(bdr_faces, NFaces);
}


//// Neighbors /////////////////////////////////////////////////////////////////

void ParNCMesh::UpdateLayers()
{
   if (element_type.Size()) { return; }

   int nleaves = leaf_elements.Size();

   element_type.SetSize(nleaves);
   for (int i = 0; i < nleaves; i++)
   {
      element_type[i] = (elements[leaf_elements[i]].rank == MyRank) ? 1 : 0;
   }

   // determine the ghost layer
   Array<char> ghost_set;
   FindSetNeighbors(element_type, NULL, &ghost_set);

   // find the neighbors of the ghost layer
   Array<char> boundary_set;
   FindSetNeighbors(ghost_set, NULL, &boundary_set);

   ghost_layer.SetSize(0);
   boundary_layer.SetSize(0);
   for (int i = 0; i < nleaves; i++)
   {
      char &etype = element_type[i];
      if (ghost_set[i])
      {
         etype = 2;
         ghost_layer.Append(leaf_elements[i]);
      }
      else if (boundary_set[i] && etype)
      {
         etype = 3;
         boundary_layer.Append(leaf_elements[i]);
      }
   }
}

bool ParNCMesh::CheckElementType(int elem, int type)
{
   Element &el = elements[elem];
   if (!el.ref_type)
   {
      return (element_type[el.index] == type);
   }
   else
   {
      for (int i = 0; i < 8 && el.child[i] >= 0; i++)
      {
         if (!CheckElementType(el.child[i], type)) { return false; }
      }
      return true;
   }
}

void ParNCMesh::ElementNeighborProcessors(int elem, Array<int> &ranks)
{
   ranks.SetSize(0); // preserve capacity

   // big shortcut: there are no neighbors if element_type == 1
   if (CheckElementType(elem, 1)) { return; }

   // ok, we do need to look for neighbors;
   // at least we can only search in the ghost layer
   tmp_neighbors.SetSize(0);
   FindNeighbors(elem, tmp_neighbors, &ghost_layer);

   // return a list of processors
   for (int i = 0; i < tmp_neighbors.Size(); i++)
   {
      ranks.Append(elements[tmp_neighbors[i]].rank);
   }
   ranks.Sort();
   ranks.Unique();
}

template<class T>
static void set_to_array(const std::set<T> &set, Array<T> &array)
{
   array.Reserve(static_cast<int>(set.size()));
   array.SetSize(0);
   for (auto x : set)
   {
      array.Append(x);
   }
}

void ParNCMesh::NeighborProcessors(Array<int> &neighbors)
{
   UpdateLayers();

   // TODO: look at groups instead?

   std::set<int> ranks;
   for (int i = 0; i < ghost_layer.Size(); i++)
   {
      ranks.insert(elements[ghost_layer[i]].rank);
   }
   set_to_array(ranks, neighbors);
}


//// ParMesh compatibility /////////////////////////////////////////////////////

void ParNCMesh::MakeSharedTable(int ngroups, int ent, Array<int> &shared_local,
                                Table &group_shared, Array<char> *entity_geom,
                                char geom)
{
   const Array<GroupId> &conf_group = entity_conf_group[ent];

   group_shared.MakeI(ngroups-1);

   // count shared entities
   int num_shared = 0;
   for (int i = 0; i < conf_group.Size(); i++)
   {
      if (conf_group[i])
      {
         if (entity_geom && (*entity_geom)[i] != geom) { continue; }

         num_shared++;
         group_shared.AddAColumnInRow(conf_group[i]-1);
      }
   }

   shared_local.SetSize(num_shared);
   group_shared.MakeJ();

   // fill shared_local and group_shared
   for (int i = 0, j = 0; i < conf_group.Size(); i++)
   {
      if (conf_group[i])
      {
         if (entity_geom && (*entity_geom)[i] != geom) { continue; }

         shared_local[j] = i;
         group_shared.AddConnection(conf_group[i]-1, j);
         j++;
      }
   }
   group_shared.ShiftUpI();

   // sort the groups consistently across processors
   for (int i = 0; i < group_shared.Size(); i++)
   {
      int size = group_shared.RowSize(i);
      int *row = group_shared.GetRow(i);

      Array<int> ref_row(row, size);
      ref_row.Sort([&](const int a, const int b)
      {
         int el_loc_a = entity_elem_local[ent][shared_local[a]];
         int el_loc_b = entity_elem_local[ent][shared_local[b]];

         int lsi_a = leaf_sfc_index[el_loc_a >> 4];
         int lsi_b = leaf_sfc_index[el_loc_b >> 4];

         if (lsi_a != lsi_b) { return lsi_a < lsi_b; }

         return (el_loc_a & 0xf) < (el_loc_b & 0xf);
      });
   }
}

void ParNCMesh::GetConformingSharedStructures(ParMesh &pmesh)
{
   if (leaf_elements.Size())
   {
      // make sure we have entity_conf_group[x] and the ordering arrays
      for (int ent = 0; ent < Dim; ent++)
      {
         GetSharedList(ent);
         MFEM_VERIFY(entity_conf_group[ent].Size() ||
                     pmesh.GetNE() == 0, "Non empty partitions must be connected");
         MFEM_VERIFY(entity_elem_local[ent].Size() ||
                     pmesh.GetNE() == 0, "Non empty partitions must be connected");
      }
   }

   // create ParMesh groups, and the map (ncmesh_group -> pmesh_group)
   Array<int> group_map(static_cast<int>(groups.size()));
   {
      group_map = 0;
      IntegerSet iset;
      ListOfIntegerSets int_groups;
      for (unsigned i = 0; i < groups.size(); i++)
      {
         if (groups[i].size() > 1 || !i) // skip singleton groups
         {
            iset.Recreate(static_cast<int>(groups[i].size()), groups[i].data());
            group_map[i] = int_groups.Insert(iset);
         }
      }
      pmesh.gtopo.Create(int_groups, 822);
   }

   // renumber groups in entity_conf_group[] (due to missing singletons)
   for (int ent = 0; ent < 3; ent++)
   {
      for (int i = 0; i < entity_conf_group[ent].Size(); i++)
      {
         GroupId &ecg = entity_conf_group[ent][i];
         ecg = group_map[ecg];
      }
   }

   // create shared to local index mappings and group tables
   int ng = pmesh.gtopo.NGroups();
   MakeSharedTable(ng, 0, pmesh.svert_lvert, pmesh.group_svert);
   MakeSharedTable(ng, 1, pmesh.sedge_ledge, pmesh.group_sedge);

   Array<int> slt, slq;
   MakeSharedTable(ng, 2, slt, pmesh.group_stria, &face_geom, Geometry::TRIANGLE);
   MakeSharedTable(ng, 2, slq, pmesh.group_squad, &face_geom, Geometry::SQUARE);

   pmesh.sface_lface = slt;
   pmesh.sface_lface.Append(slq);

   // create shared_edges
   for (int i = 0; i < pmesh.shared_edges.Size(); i++)
   {
      delete pmesh.shared_edges[i];
   }
   pmesh.shared_edges.SetSize(pmesh.sedge_ledge.Size());
   for (int i = 0; i < pmesh.shared_edges.Size(); i++)
   {
      int el_loc = entity_elem_local[1][pmesh.sedge_ledge[i]];
      MeshId edge_id(-1, leaf_elements[(el_loc >> 4)], (el_loc & 0xf));

      int v[2];
      GetEdgeVertices(edge_id, v, false);
      pmesh.shared_edges[i] = new Segment(v, 1);
   }

   // create shared_trias
   pmesh.shared_trias.SetSize(slt.Size());
   for (int i = 0; i < slt.Size(); i++)
   {
      int el_loc = entity_elem_local[2][slt[i]];
      MeshId face_id(-1, leaf_elements[(el_loc >> 4)], (el_loc & 0xf));

      int v[4], e[4], eo[4];
      GetFaceVerticesEdges(face_id, v, e, eo);
      pmesh.shared_trias[i].Set(v);
   }

   // create shared_quads
   pmesh.shared_quads.SetSize(slq.Size());
   for (int i = 0; i < slq.Size(); i++)
   {
      int el_loc = entity_elem_local[2][slq[i]];
      MeshId face_id(-1, leaf_elements[(el_loc >> 4)], (el_loc & 0xf));

      int e[4], eo[4];
      GetFaceVerticesEdges(face_id, pmesh.shared_quads[i].v, e, eo);
   }

   // free the arrays, they're not needed anymore (until next mesh update)
   for (int ent = 0; ent < Dim; ent++)
   {
      entity_conf_group[ent].DeleteAll();
      entity_elem_local[ent].DeleteAll();
   }
}

void ParNCMesh::GetFaceNeighbors(ParMesh &pmesh)
{
   ClearAuxPM();

   const NCList &shared = (Dim == 3) ? GetSharedFaces() : GetSharedEdges();
   const NCList &full_list = (Dim == 3) ? GetFaceList() : GetEdgeList();

   Array<Element*> fnbr;
   Array<Connection> send_elems;
   std::map<int, std::vector<int>> recv_elems;

   // Counts the number of slave faces of a master. This may be larger than the
   // number of shared slaves if there exist degenerate slave-faces from
   // face-edge constraints.
   auto count_slaves = [&](int i, const Master& x)
   {
      return i + (x.slaves_end - x.slaves_begin);
   };

   const int bound = shared.conforming.Size() + std::accumulate(
                        shared.masters.begin(), shared.masters.end(),
                        0, count_slaves);

   fnbr.Reserve(bound);
   send_elems.Reserve(bound);

   // go over all shared faces and collect face neighbor elements
   for (int i = 0; i < shared.conforming.Size(); i++)
   {
      const MeshId &cf = shared.conforming[i];
      Face* face = GetFace(elements[cf.element], cf.local);
      MFEM_ASSERT(face != NULL, "");

      MFEM_ASSERT(face->elem[0] >= 0 && face->elem[1] >= 0, "");
      Element* e[2] = { &elements[face->elem[0]], &elements[face->elem[1]] };

      if (e[0]->rank == MyRank) { std::swap(e[0], e[1]); }
      MFEM_ASSERT(e[0]->rank != MyRank && e[1]->rank == MyRank, "");

      fnbr.Append(e[0]);
      send_elems.Append(Connection(e[0]->rank, e[1]->index));
      recv_elems[e[0]->rank].push_back(e[0]->index);
   }

   for (int i = 0; i < shared.masters.Size(); i++)
   {
      const Master &mf = shared.masters[i];
      for (int j = mf.slaves_begin; j < mf.slaves_end; j++)
      {
         const Slave &sf = full_list.slaves[j];
         if (sf.element < 0 || sf.index < 0) { continue; }

         MFEM_ASSERT(mf.element >= 0, "");
         Element* e[2] = { &elements[mf.element], &elements[sf.element] };

         bool loc0 = (e[0]->rank == MyRank);
         bool loc1 = (e[1]->rank == MyRank);
         if (loc0 == loc1)
         {
            // neither or both of these elements are on this rank.
            continue;
         }
         if (loc0) { std::swap(e[0], e[1]); }

         fnbr.Append(e[0]);
         send_elems.Append(Connection(e[0]->rank, e[1]->index));
         recv_elems[e[0]->rank].push_back(e[0]->index);
      }
   }

   MFEM_ASSERT(fnbr.Size() <= bound,
               "oops, bad upper bound. fnbr.Size(): " << fnbr.Size() << ", bound: " << bound);

   // remove duplicate face neighbor elements and sort them by rank & index
   // (note that the send table is sorted the same way and the order is also the
   // same on different processors, this is important for ExchangeFaceNbrData)
   fnbr.Sort();
   fnbr.Unique();
   fnbr.Sort([](const Element* a, const Element* b)
   {
      return (a->rank != b->rank) ? a->rank < b->rank
             /*                */ : a->index < b->index;
   });

   // put the ranks into 'face_nbr_group'
   for (int i = 0; i < fnbr.Size(); i++)
   {
      if (!i || fnbr[i]->rank != pmesh.face_nbr_group.Last())
      {
         pmesh.face_nbr_group.Append(fnbr[i]->rank);
      }
   }
   const int nranks = pmesh.face_nbr_group.Size();

   // create a new mfem::Element for each face neighbor element
   pmesh.face_nbr_elements.SetSize(0);
   pmesh.face_nbr_elements.Reserve(fnbr.Size());

   pmesh.face_nbr_elements_offset.SetSize(0);
   pmesh.face_nbr_elements_offset.Reserve(pmesh.face_nbr_group.Size()+1);

   Array<int> fnbr_index(NGhostElements);
   fnbr_index = -1;

   std::map<int, int> vert_map;
   for (int i = 0; i < fnbr.Size(); i++)
   {
      NCMesh::Element* elem = fnbr[i];
      // Allocate through the mesh so tetrahedra come from its MemAlloc pool:
      // these elements are freed by Mesh::FreeElement (DeleteFaceNbrData),
      // which returns tetrahedra to the pool and would leak plain new'd ones.
      mfem::Element* fne = pmesh.NewElement(elem->geom);
      fne->SetAttribute(elem->attribute);
      pmesh.face_nbr_elements.Append(fne);

      GeomInfo& gi = GI[(int) elem->geom];
      for (int k = 0; k < gi.nv; k++)
      {
         int &v = vert_map[elem->node[k]];
         if (!v) { v = static_cast<int>(vert_map.size()); }
         fne->GetVertices()[k] = v-1;
      }

      if (!i || elem->rank != fnbr[i-1]->rank)
      {
         pmesh.face_nbr_elements_offset.Append(i);
      }

      MFEM_ASSERT(elem->index >= NElements, "not a ghost element");
      fnbr_index[elem->index - NElements] = i;
   }
   pmesh.face_nbr_elements_offset.Append(fnbr.Size());

   // create vertices in 'face_nbr_vertices'
   {
      pmesh.face_nbr_vertices.SetSize(static_cast<int>(vert_map.size()));
      if (coordinates.Size())
      {
         tmp_vertex = new TmpVertex[nodes.NumIds()]; // TODO: something cheaper?
         for (const auto &v : vert_map)
         {
            pmesh.face_nbr_vertices[v.second-1].SetCoords(
               spaceDim, CalcVertexPos(v.first));
         }
         delete [] tmp_vertex;
      }
   }

   // make the 'send_face_nbr_elements' table
   send_elems.Sort();
   send_elems.Unique();

   for (auto &kv : recv_elems)
   {
      std::sort(kv.second.begin(), kv.second.end());
      kv.second.erase(std::unique(kv.second.begin(), kv.second.end()),
                      kv.second.end());
   }

   for (int i = 0, last_rank = -1; i < send_elems.Size(); i++)
   {
      Connection &c = send_elems[i];
      if (c.from != last_rank)
      {
         // renumber rank to position in 'face_nbr_group'
         last_rank = c.from;
         c.from = pmesh.face_nbr_group.Find(c.from);
      }
      else
      {
         c.from = send_elems[i-1].from; // avoid search
      }
   }
   pmesh.send_face_nbr_elements.MakeFromList(nranks, send_elems);

   // go over the shared faces again and modify their Mesh::FaceInfo
   for (const auto& cf : shared.conforming)
   {
      Face* face = GetFace(elements[cf.element], cf.local);
      Element* e[2] = { &elements[face->elem[0]], &elements[face->elem[1]] };
      if (e[0]->rank == MyRank) { std::swap(e[0], e[1]); }

      Mesh::FaceInfo &fi = pmesh.faces_info[cf.index];
      fi.Elem2No = FlipIndexSign(fnbr_index[e[0]->index - NElements]);

      if (Dim == 3)
      {
         int local[2];
         int o = get_face_orientation(*face, *e[1], *e[0], local);
         fi.Elem2Inf = 64*local[1] + o;
      }
      else
      {
         fi.Elem2Inf = 64*find_element_edge(*e[0], face->p1, face->p3) + 1;
      }
   }

   // If there are shared slaves, they will also need to be updated. First,
   // check whether the update has already been done.
   bool sharedUpdated = false;
   if (shared.slaves.Size())
   {
      int nfaces = NFaces, nghosts = NGhostFaces;
      if (Dim <= 2) { nfaces = NEdges, nghosts = NGhostEdges; }
      sharedUpdated = (pmesh.faces_info.Size() == nfaces + nghosts);
   }

   if (shared.slaves.Size() && !sharedUpdated)
   {
      int nfaces = NFaces, nghosts = NGhostFaces;
      if (Dim <= 2) { nfaces = NEdges, nghosts = NGhostEdges; }

      // enlarge Mesh::faces_info for ghost slaves
      MFEM_ASSERT(pmesh.GetNumFaces() == nfaces, "");
      pmesh.faces_info.SetSize(nfaces + nghosts);
      for (int i = nfaces; i < pmesh.faces_info.Size(); i++)
      {
         Mesh::FaceInfo &fi = pmesh.faces_info[i];
         fi.Elem1No  = fi.Elem2No  = -1;
         fi.Elem1Inf = fi.Elem2Inf = -1;
         fi.NCFace = -1;
      }
      // Note that some of the indices i >= nfaces in pmesh.faces_info will
      // remain untouched below and they will have Elem1No == -1, in particular.

      // fill in FaceInfo for shared slave faces
      for (int i = 0; i < shared.masters.Size(); i++)
      {
         const Master &mf = shared.masters[i];
         for (int j = mf.slaves_begin; j < mf.slaves_end; j++)
         {
            const Slave &sf = full_list.slaves[j];
            if (sf.element < 0) { continue; }

            MFEM_ASSERT(mf.element >= 0, "");
            Element &sfe = elements[sf.element];
            Element &mfe = elements[mf.element];

            bool sloc = (sfe.rank == MyRank);
            bool mloc = (mfe.rank == MyRank);
            if (sloc == mloc // both or neither face is owned by this processor
                || sf.index < 0) // the face is degenerate (i.e. a edge-face constraint)
            {
               continue;
            }

            // This is a genuine slave face, the info associated with it must
            // be updated.
            Mesh::FaceInfo &fi = pmesh.faces_info[sf.index];
            fi.Elem1No = sfe.index;
            fi.Elem2No = mfe.index;
            fi.Elem1Inf = 64 * sf.local;
            fi.Elem2Inf = 64 * mf.local;

            if (!sloc)
            {
               // 'fi' is the info for a ghost slave face with index:
               // sf.index >= nfaces
               std::swap(fi.Elem1No, fi.Elem2No);
               std::swap(fi.Elem1Inf, fi.Elem2Inf);
               // After the above swap, Elem1No refers to the local, master-side
               // element. In other words, side 1 IS NOT the side that generated
               // the face.
            }
            else
            {
               // 'fi' is the info for a local slave face with index:
               // sf.index < nfaces
               // Here, Elem1No refers to the local, slave-side element.
               // In other words, side 1 IS the side that generated the face.
            }
            MFEM_ASSERT(fi.Elem2No >= NElements, "");
            fi.Elem2No = FlipIndexSign(fnbr_index[fi.Elem2No - NElements]);

            const DenseMatrix* pm = full_list.point_matrices[sf.geom][sf.matrix];
            if (!sloc && Dim == 3)
            {
               // ghost slave in 3D needs flipping orientation
               DenseMatrix* pm2 = new DenseMatrix(*pm);
               if (sf.geom == Geometry::Type::SQUARE)
               {
                  std::swap((*pm2)(0, 1), (*pm2)(0, 3));
                  std::swap((*pm2)(1, 1), (*pm2)(1, 3));
               }
               else if (sf.geom == Geometry::Type::TRIANGLE)
               {
                  std::swap((*pm2)(0, 0), (*pm2)(0, 1));
                  std::swap((*pm2)(1, 0), (*pm2)(1, 1));
               }
               aux_pm_store.Append(pm2);

               fi.Elem2Inf ^= 1;
               pm = pm2;

               // The problem is that sf.point_matrix is designed for P matrix
               // construction and always has orientation relative to the slave
               // face. In ParMesh::GetSharedFaceTransformations the result
               // would therefore be the same on both processors, which is not
               // how that function works for conforming faces. The orientation
               // of Loc1, Loc2 and Face needs to always be relative to Element
               // 1, which is the element containing the slave face on one
               // processor, but on the other it is the element containing the
               // master face. In the latter case we need to flip the pm.
            }
            else if (!sloc && Dim == 2)
            {
               fi.Elem2Inf ^= 1; // set orientation to 1
               // The point matrix (used to define "side 1" which is the same as
               // "parent side" in this case) does not require a flip since it
               // is aligned with the parent side, so NO flip is performed in
               // Mesh::ApplyLocalSlaveTransformation.
            }

            fi.NCFace = pmesh.nc_faces_info.Size();
            pmesh.nc_faces_info.Append(Mesh::NCFaceInfo(true, sf.master, pm));
         }
      }
   }

   // In 3D some extra orientation data structures can be needed.
   if (Dim == 3)
   {
      // Populates face_nbr_el_to_face, always needed.
      pmesh.BuildFaceNbrElementToFaceTable();

      // Exchange the orientations of the faces of the face neighbor elements
      // to build face_nbr_el_ori, as the conforming ExchangeFaceNbrData does.
      // This is done with every face neighbor whatever the element types:
      // skipping it based on data local to a rank, e.g. when no face neighbor
      // has triangular faces, leaves that rank out of an exchange its
      // neighbors take part in.
      using RankToOrientation = std::map<int, std::vector<std::array<int, 6>>>;
      constexpr std::array<int, 6> unset_ori{{-1,-1,-1,-1,-1,-1}};
      // Each pair of face neighbors exchanges one message in each direction,
      // so a constant tag suffices. It differs from the tag 0 of the face
      // neighbor exchanges of ParMesh, ParFiniteElementSpace and
      // ParGridFunction that follow.
      constexpr int tag = MessageTag::NC_FACE_NBR_ORIENTATIONS;

      // Loop over send elems, compute the orientation and place in the
      // buffer to send to each processor. Note elements are
      // lexicographically sorted with rank and element number, and this
      // ordering holds across processors.
      RankToOrientation send_rank_to_face_neighbor_orientations;
      Array<int> orientations, faces;

      // send_elems goes from rank of the receiving processor, to the index
      // of the face neighbor element on this processor.
      for (const auto &se : send_elems)
      {
         const auto &true_rank = pmesh.face_nbr_group[se.from];
         pmesh.GetElementFaces(se.to, faces, orientations);

         // Place a new entry of unset orientations
         auto &rank_ori = send_rank_to_face_neighbor_orientations[true_rank];
         rank_ori.emplace_back(unset_ori);

         // Copy the entries, any unset faces will remain -1.
         std::copy(orientations.begin(), orientations.end(),
                   rank_ori.back().begin());
      }

      // Initialize the receive buffers, one per face neighbor rank, with the
      // number of elements received from it, which can differ from the number
      // sent to it.
      auto recv_rank_to_face_neighbor_orientations =
         send_rank_to_face_neighbor_orientations;
      for (auto &kv : recv_rank_to_face_neighbor_orientations)
      {
         kv.second.resize(recv_elems[kv.first].size());
      }

      // For asynchronous send/recv, will use arrays of requests to monitor the
      // status of the connections.
      std::vector<MPI_Request> send_requests, recv_requests;
      std::vector<MPI_Status> status(nranks);

      // NOTE: This is CRITICAL, to ensure the addresses of these requests
      // do not change between the send/recv and the wait.
      send_requests.reserve(nranks);
      recv_requests.reserve(nranks);

      // Shared face communication is bidirectional -> any rank to whom
      // orientations must be sent, will need to send orientations back. The
      // orientation data is contiguous because std::array<int,6> is an
      // aggregate. Loop over each communication pairing, and dispatch the
      // buffer loaded with all the orientation data.
      for (const auto &kv : send_rank_to_face_neighbor_orientations)
      {
         send_requests.emplace_back(); // instantiate a request for tracking.

         MPI_Isend(const_cast<int*>(&kv.second[0][0]),
                   int(kv.second.size() * 6), MPI_INT, kv.first, tag,
                   pmesh.MyComm, &send_requests.back());
      }

      // Loop over the communication pairing again, and receive the
      // symmetric buffer from the other processor.
      for (auto &kv : recv_rank_to_face_neighbor_orientations)
      {
         recv_requests.emplace_back(); // instantiate a request for tracking

         MPI_Irecv(&kv.second[0][0], int(kv.second.size() * 6),
                   MPI_INT, kv.first, tag, pmesh.MyComm, &recv_requests.back());
      }

      // Wait until all receive buffers are full before beginning to process.
      MPI_Waitall(int(recv_requests.size()), recv_requests.data(),
                  status.data());

      pmesh.face_nbr_el_ori.reset(new Table(pmesh.face_nbr_elements.Size(), 6));
      int elem = 0;
      for (const auto &kv : recv_rank_to_face_neighbor_orientations)
      {
         // All elements associated to this face-neighbor rank
         for (const auto &eo : kv.second)
         {
            std::copy(eo.begin(), eo.end(),
                      pmesh.face_nbr_el_ori->GetRow(elem));
            ++elem;
         }
      }
      pmesh.face_nbr_el_ori->Finalize();

      // Must wait for all send buffers to be released before the scope closes.
      MPI_Waitall(int(send_requests.size()), send_requests.data(),
                  status.data());
   }
   // NOTE: this function skips ParMesh::send_face_nbr_vertices and
   // ParMesh::face_nbr_vertices_offset, these are not used outside of ParMesh
}

void ParNCMesh::ClearAuxPM()
{
   for (int i = 0; i < aux_pm_store.Size(); i++)
   {
      delete aux_pm_store[i];
   }
   aux_pm_store.DeleteAll();
}

//// Prune, Refine, Derefine ///////////////////////////////////////////////////

bool ParNCMesh::PruneTree(int elem)
{
   Element &el = elements[elem];
   if (el.ref_type)
   {
      bool remove[8];
      bool removeAll = true;

      // determine which subtrees can be removed (and whether it's all of them)
      for (int i = 0; i < 8; i++)
      {
         remove[i] = false;
         if (el.child[i] >= 0)
         {
            remove[i] = PruneTree(el.child[i]);
            if (!remove[i]) { removeAll = false; }
         }
      }

      // all children can be removed, let the (maybe indirect) parent do it
      if (removeAll) { return true; }

      // not all children can be removed, but remove those that can be
      for (int i = 0; i < 8; i++)
      {
         if (remove[i]) { DerefineElement(el.child[i]); }
      }

      return false; // need to keep this element and up
   }
   else
   {
      // return true if this leaf can be removed
      return el.rank < 0;
   }
}

void ParNCMesh::Prune()
{
   if (!Iso && Dim == 3)
   {
      if (MyRank == 0)
      {
         MFEM_WARNING("Can't prune 3D aniso meshes yet.");
      }
      return;
   }

   UpdateLayers();

   for (int i = 0; i < leaf_elements.Size(); i++)
   {
      // rank of elements beyond the ghost layer is unknown / not updated
      if (element_type[i] == 0)
      {
         elements[leaf_elements[i]].rank = -1;
         // NOTE: rank == -1 will make the element disappear from leaf_elements
         // on next Update, see NCMesh::CollectLeafElements
      }
   }

   // derefine subtrees whose leaves are all unneeded
   for (int i = 0; i < root_state.Size(); i++)
   {
      if (PruneTree(i)) { DerefineElement(i); }
   }

   Update();
}

bool ParNCMesh::CheckAnisotropicBatchRequirements(
   const Array<Refinement> &refinements)
{
   if (Dim < 3) { return false; }

   // An isotropic hierarchy and an all-XYZ batch cannot introduce an
   // anisotropic conflict. Keep the ordinary scale-aware refinement path for
   // this case, including scales other than the midpoint 0.5.
   bool local_isotropic = Iso;
   for (const Refinement &ref : refinements)
   {
      local_isotropic &= ref.GetType() == Refinement::XYZ;
   }
   bool global_isotropic = false;
   MPI_Allreduce(&local_isotropic, &global_isotropic, 1,
                 MFEM_MPI_CXX_BOOL, MPI_LAND, MyComm);
   if (global_isotropic)
   {
      return false;
   }

   // Both stages of a trisection, and reversed stored thirds, are supported.
   // Other histories retain the ordinary isotropic path above.
   bool local_supported = true;
   for (const Node &node : nodes)
   {
      local_supported &= RefinementScaleCode(node.GetScale()) >= 0;
   }
   for (const Refinement &ref : refinements)
   {
      for (int d = 0; d < 3; d++)
      {
         if (ref.GetType() & (1 << d))
         {
            const int code = RefinementScaleCode(ref.s[d]);
            local_supported &= code >= 0;
         }
      }
   }
   bool local_hexahedra = true;
   for (int elem : leaf_elements)
   {
      local_hexahedra &= elements[elem].geom == Geometry::CUBE;
   }
   std::set<int> marked;
   for (const Refinement &ref : refinements)
   {
      MFEM_VERIFY(ref.index >= 0 && ref.index < NElements,
                  "Invalid refinement index");
      MFEM_VERIFY(marked.insert(ref.index).second,
                  "More than one proposed refinement for an element");
   }
   const bool local_valid[2] = {local_supported, local_hexahedra};
   bool global_valid[2];
   MPI_Allreduce(local_valid, global_valid, 2, MFEM_MPI_CXX_BOOL,
                 MPI_LAND, MyComm);
   MFEM_VERIFY(global_valid[0],
               "Anisotropic batch refinement requires scales 1/2, 1/3, or 2/3");
   MFEM_VERIFY(global_valid[1],
               "Anisotropic batch refinement requires hexahedra");

   return true;
}

bool ParNCMesh::HasAcceptedRefinements(
   const Array<Refinement> &refinements) const
{
   if (!accepted_refinements ||
       accepted_refinements->Size() != refinements.Size()) { return false; }
   for (int i = 0; i < refinements.Size(); i++)
   {
      const Refinement &a = (*accepted_refinements)[i];
      const Refinement &b = refinements[i];
      if (a.index != b.index || a.GetType() != b.GetType()) { return false; }
      for (int d = 0; d < 3; d++)
      {
         if (a.s[d] != b.s[d]) { return false; }
      }
   }
   return true;
}

bool ParNCMesh::AnisotropicConflict(const Array<Refinement> &refinements,
                                    std::set<int> &conflicts)
{
   return EvaluateAnisotropicBatch(refinements, conflicts, nullptr);
}

bool ParNCMesh::PromoteAnisotropicRefinements(Array<Refinement> &refinements)
{
   // Restrict promotion to 3D hexes with midpoint history and proposals. Each
   // direction bit can request only one cut per current leaf axis; other
   // histories may require different cut positions or several cuts on an axis.
   // Check both owned and retained ghost leaves, existing node scales, and the
   // scales of the requested directions (scale code zero denotes a midpoint).
   bool supported = Dim == 3;
   for (int elem : leaf_elements)
   { supported &= elements[elem].geom == Geometry::CUBE; }
   for (const Node &node : nodes)
   { supported &= node.GetScale() == real_t(0.5); }
   for (const Refinement &ref : refinements)
   {
      MFEM_VERIFY(ref.index >= 0 && ref.index < NElements,
                  "Invalid refinement index");
      for (int d = 0; d < 3; d++)
      {
         if (ref.GetType() & (1 << d))
         { supported &= RefinementScaleCode(ref.s[d]) == 0; }
      }
   }
   // Reject unsupported input collectively before any proposal exchange, so
   // every rank follows the same communication path, including empty ranks.
   bool global_supported;
   MPI_Allreduce(&supported, &global_supported, 1, MFEM_MPI_CXX_BOOL,
                 MPI_LAND, MyComm);
   if (!global_supported) { return false; }

   // Plan on a private copy. Only a globally accepted batch is copied back to
   // the caller; unsupported or stalled promotion leaves its input unchanged.
   // Entries use owner-local mesh indices, and position maps them to work slots.
   Array<Refinement> work;
   std::map<int, int> position;
   // Merge repeated requests with OR, preserving the first occurrence's order.
   // A new target is appended, marking an additional leaf for refinement.
   // Return true only when an entry or direction bit is actually added.
   auto merge = [&](const Refinement &ref) -> bool
   {
      const auto it = position.find(ref.index);
      if (it == position.end())
      {
         position.emplace(ref.index, work.Size());
         work.Append(ref);
         return true;
      }
      Refinement &old = work[it->second];
      const int added = ref.GetType() & ~old.GetType();
      if (!added) { return false; }
      // SetType resets all scales. Restore scales for existing directions and
      // take scales for newly added directions from the incoming request.
      const Refinement saved = old;
      old.SetType(old.GetType() | added);
      for (int d = 0; d < 3; d++)
      {
         if (saved.GetType() & (1 << d)) { old.s[d] = saved.s[d]; }
         else if (added & (1 << d)) { old.s[d] = ref.s[d]; }
      }
      return true;
   };
   // Normalize the caller's duplicate entries before the first conflict check.
   for (const Refinement &ref : refinements) { merge(ref); }

   // The mesh and partition stay fixed while planning, so the processor
   // neighbor set can be reused throughout the promotion rounds.
   Array<int> neighbors;
   NeighborProcessors(neighbors);
   while (true)
   {
      std::set<int> conflicts;
      std::map<int, unsigned char> additions;
      // Exchange this round's proposals and compare prospective face pieces.
      // Each crossing pair proposes the fewest missing tangential bits needed
      // for that pair. Repairs are OR'ed per tree element; simultaneous repairs
      // need not minimize the total number of added bits for the entire batch.
      // All comparisons use work before this round's additions are applied.
      if (!EvaluateAnisotropicBatch(work, conflicts, &additions))
      {
         // The checker reduces conflicts across all ranks and caches an
         // accepted batch for Refine. Commit the plan only when none remain.
         refinements = work;
         return true;
      }

      // Only owners modify their proposals. Route repairs for ghost targets
      // using element-tree messages, which translate tree IDs between ranks.
      // Send one message to every neighbor, even if empty, so ranks with no
      // requests or local repairs still receive requests to mark additional
      // elements for refinement.
      NeighborRefinementMessage::Map send;
      for (int rank : neighbors) { send[rank].SetNCMesh(this); }
      bool changed = false;
      for (const auto &entry : additions)
      {
         const int elem = entry.first, owner = elements[elem].rank;
         MFEM_VERIFY(owner >= 0, "Face repair target has no owner");
         // Owned targets use mesh indices rather than local tree IDs. New
         // repair directions use the default midpoint scale.
         if (owner == MyRank)
         { changed |= merge(Refinement(elements[elem].index, entry.second)); }
         else
         {
            MFEM_VERIFY(send.count(owner), "Face repair owner is not a neighbor");
            send[owner].AddRefinement(elem, Refinement(elem, entry.second), 0);
         }
      }
      NeighborRefinementMessage::IsendAll(send, MyComm);
      // Receive every neighbor's repairs and combine them with the local ones.
      // Multiple interfaces or ranks may request bits for the same owned leaf;
      // merge makes repeated requests harmless and records only real progress.
      for (int n = 0; n < neighbors.Size(); n++)
      {
         int source, size;
         NeighborRefinementMessage::Probe(source, size, MyComm);
         NeighborRefinementMessage msg;
         msg.SetNCMesh(this);
         msg.Recv(source, size, MyComm);
         for (int i = 0; i < msg.Size(); i++)
         {
            const int elem = msg.elements[i];
            MFEM_VERIFY(elements[elem].rank == MyRank,
                        "Face repair received by a nonowner");
            changed |= merge(Refinement(elements[elem].index,
                                        msg.values[i].ref_type));
         }
      }
      NeighborRefinementMessage::WaitAllSent(send);
      // Progress anywhere requires another collective conflict check. Marking
      // an additional leaf or adding a direction may create crossings on other
      // interfaces, so promotion can propagate across several owners over
      // successive rounds.
      bool global_changed;
      MPI_Allreduce(&changed, &global_changed, 1, MFEM_MPI_CXX_BOOL,
                    MPI_LOR, MyComm);
      // Bits are only added, and at most three can be set on each current owned
      // leaf, including additional leaves marked for refinement. Thus successful
      // rounds make bounded progress. If conflicts remain but no owner changed
      // its plan, promotion has stalled: discard work and return false on all ranks.
      if (!global_changed) { return false; }
   }
}

bool ParNCMesh::EvaluateAnisotropicBatch(
   const Array<Refinement> &refinements, std::set<int> &conflicts,
   std::map<int, unsigned char> *additions)
{
   accepted_refinements.reset();
   if (!CheckAnisotropicBatchRequirements(refinements))
   {
      aniso_batch_state = AnisotropicBatchState::Disabled;
      return false;
   }

   // Keep proposals until every interface has been evaluated. The master's
   // owner needs the proposals of all of its slaves, including remote slaves.
   NeighborRefinementMessage::Map send_ref;
   Array<int> neighbors;
   NeighborProcessors(neighbors);
   for (int i = 0; i < neighbors.Size(); i++)
   {
      send_ref[neighbors[i]].SetNCMesh(this);
   }

   std::map<int, ProposedHexRefinement> proposals;
   Array<int> ranks;
   ranks.Reserve(64);
   for (int i = 0; i < refinements.Size(); i++)
   {
      const Refinement &ref = refinements[i];
      MFEM_VERIFY(ref.index >= 0 && ref.index < NElements,
                  "Invalid refinement index");
      const int elem = leaf_elements[ref.index];
      MFEM_VERIFY(elements[elem].geom == Geometry::CUBE,
                  "AnisotropicConflict requires hexahedra");
      MFEM_VERIFY(proposals.emplace(elem, ProposedHexRefinement
      {
         Refinement(elem, ref.GetType()), MyRank, i}).second,
      "More than one proposed refinement for an element");

      proposals[elem].ref.SetScaleForType(ref.s);
      ElementNeighborProcessors(elem, ranks);
      for (int j = 0; j < ranks.Size(); j++)
      {
         send_ref[ranks[j]].AddRefinement(elem, ref, i);
      }
   }
   NeighborRefinementMessage::IsendAll(send_ref, MyComm);
   for (int j = 0; j < neighbors.Size(); j++)
   {
      int rank, size;
      NeighborRefinementMessage::Probe(rank, size, MyComm);
      NeighborRefinementMessage msg;
      msg.SetNCMesh(this);
      msg.Recv(rank, size, MyComm);
      for (int i = 0; i < msg.Size(); i++)
      {
         const int elem = msg.elements[i];
         Refinement ref(elem, msg.values[i].ref_type);
         ref.SetScaleForType(msg.values[i].scale);
         MFEM_VERIFY(proposals.emplace(elem, ProposedHexRefinement
         {
            ref, rank, msg.values[i].original_index}).second,
         "Duplicate ghost refinement");
      }
   }
   NeighborRefinementMessage::WaitAllSent(send_ref);

   // Preserve the dyadic point-matrix shortcut for exactly midpoint history.
   // Nearby stored scales use the exact split-tree traversal instead: their
   // real_t point matrices need not lie exactly on the dyadic grid.
   bool midpoint = true;
   for (const Node &node : nodes) { midpoint &= node.GetScale() == real_t(0.5); }
   constexpr int grid_bits = std::numeric_limits<real_t>::digits > 24 ? 40 : 20;
   const std::int64_t unit = std::int64_t(1) << grid_bits;
   const FacePoints identity = {{{{0, 0}}, {{1, 0}}, {{1, 1}}, {{0, 1}}}};

   // Append the prospective rectangles on one current leaf face. point gives its
   // four local face corners in the common comparison square, including any
   // rotation/reflection and, for a slave, its location within the master.
   // The face's proposal cuts it at the directed scale in each tangential axis;
   // a split normal to the face does not subdivide this boundary face.
   auto add_faces = [&](std::vector<FaceRectangle> &out, int elem,
                        int local, const FacePoints &point)
   {
      MFEM_VERIFY(elements[elem].geom == Geometry::CUBE,
                  "AnisotropicConflict requires hexahedra");
      FaceRectangle initial{{1, 1}, {0, 0}, elem};
      for (int v = 0; v < 4; v++)
      {
         for (int d = 0; d < 2; d++)
         {
            initial.lo[d] = std::min(initial.lo[d], point[v][d]);
            initial.hi[d] = std::max(initial.hi[d], point[v][d]);
         }
      }
      MFEM_VERIFY(initial.lo[0] < initial.hi[0] &&
                  initial.lo[1] < initial.hi[1],
                  "Degenerate prospective face");
      const auto it = proposals.find(elem);
      if (additions)
      {
         const int *no = elements[elem].node;
         const int *fv = Geometry::Constants<Geometry::CUBE>::FaceVert[local];
         for (int k = 0; k < 2; k++)
         {
            const int axis = point[k][0] != point[k+1][0] ? 0 : 1;
            const int dir = GetHexEdgeSplit(no, no[fv[k]], no[fv[k+1]]);
            initial.direction[axis] = 1 << dir;
            initial.midpoint[axis] = (initial.lo[axis] + initial.hi[axis]) *
                                     FaceCoordinate(1, 2);
            if (it == proposals.end() || !(it->second.ref.GetType() & (1 << dir)))
            { initial.missing |= 1 << dir; }
         }
      }
      std::vector<FaceRectangle> parts(1, initial);
      if (it != proposals.end())
      {
         // Match the face's two local edge directions to the axes of the
         // common square, accounting for the face orientation.
         const int *no = elements[elem].node;
         const int *fv = Geometry::Constants<Geometry::CUBE>::FaceVert[local];
         const int edge_dir[2] =
         {
            GetHexEdgeSplit(no, no[fv[0]], no[fv[1]]),
            GetHexEdgeSplit(no, no[fv[1]], no[fv[2]])
         };
         const int coord[2] =
         {
            point[0][0] != point[1][0] ? 0 : 1,
            point[1][0] != point[2][0] ? 0 : 1
         };
         MFEM_VERIFY(coord[0] != coord[1], "Invalid face orientation");

         // Apply each proposed tangential split to every rectangle present at
         // the start of this direction. Newly appended halves wait until the
         // next direction, so a two-direction split produces four parts.
         for (int k = 0; k < 2; k++)
         {
            if (!(it->second.ref.GetType() & (1 << edge_dir[k]))) { continue; }
            const int axis = coord[k];
            const int count = int(parts.size());
            for (int p = 0; p < count; p++)
            {
               const int v0 = k, v1 = k + 1;
               const int direction = edge_dir[k];
               // The hex-local positive axis can oppose the face edge, and
               // that edge can oppose the increasing common square axis.
               const bool local_reverse = HexEdgeReversed(fv[v0], direction);
               FaceCoordinate scale = ExactScale(it->second.ref.s[direction]);
               if (local_reverse != (point[v1][axis] < point[v0][axis]))
               { scale = FaceCoordinate(1) - scale; }
               const FaceCoordinate mid = parts[p].lo[axis] +
                                          scale * (parts[p].hi[axis] - parts[p].lo[axis]);
               // Keep the lower half in place and append the upper half.
               FaceRectangle upper = parts[p];
               parts[p].hi[axis] = mid;
               upper.lo[axis] = mid;
               parts.push_back(upper);
            }
         }
      }
      // out accumulates the resulting subfaces from every face on this side.
      out.insert(out.end(), parts.begin(), parts.end());
   };

   std::set<std::pair<int, int>> reports; // Pairs of (owner, original_index)
   bool local_conflict = false;
   // Compare directed cuts even when the participating hexes meet only
   // along an edge. Unsplit edge nodes have a default, uncommitted scale.
   using EdgeCut = std::pair<FaceCoordinate, const ProposedHexRefinement*>;
   std::map<std::pair<int, int>, std::vector<EdgeCut>> cuts;
   for (const auto &entry : proposals)
   {
      const auto &proposal = entry.second;
      const int *no = elements[entry.first].node;
      for (int e = 0; e < 12; e++)
      {
         const int *ev = Geometry::Constants<Geometry::CUBE>::Edges[e];
         const int dir = GetHexEdgeSplit(no, no[ev[0]], no[ev[1]]);
         if (!(proposal.ref.GetType() & (1 << dir))) { continue; }
         // Use the element-local positive direction, then canonical node order.
         int v0 = ev[0], v1 = ev[1];
         if (HexEdgeReversed(v0, dir)) { std::swap(v0, v1); }
         const int n0 = no[v0], n1 = no[v1];
         const auto key = std::minmax(n0, n1);
         const FaceCoordinate scale = n0 < n1 ? ExactScale(proposal.ref.s[dir]) :
                                      FaceCoordinate(1) - ExactScale(proposal.ref.s[dir]);
         bool mismatch = false;
         const Node *node = nodes.Find(n0, n1);
         if (node && node->IsScaleSet())
         { mismatch |= scale != ExactScale(node->GetScale()); }
         auto &previous = cuts[key];
         for (const auto &cut : previous)
         {
            if (cut.first != scale)
            {
               mismatch = true;
               reports.insert({cut.second->owner, cut.second->original_index});
            }
         }
         if (mismatch)
         {
            local_conflict = true;
            reports.insert({proposal.owner, proposal.original_index});
         }
         previous.push_back({scale, &proposal});
      }
   }

   // Compare the final face partitions on opposite sides of one interface.
   // Boundary-only contact has no crossing area. A positive-area overlap is
   // compatible when one rectangle contains the other (including equality),
   // which permits ordinary master/slave faces. Otherwise their cuts cross;
   // report any proposed elements involved by owner rank and input index.
   auto compare_faces = [&](const std::vector<FaceRectangle> &side1,
                            const std::vector<FaceRectangle> &side2)
   {
      for (const auto &a : side1)
      {
         for (const auto &b : side2)
         {
            if (CompatibleFaces(a, b)) { continue; }
            if (additions) { AddFaceRepair(a, b, *additions); }
            local_conflict = true;
            const auto ia = proposals.find(a.element);
            const auto ib = proposals.find(b.element);
            if (ia != proposals.end())
            {
               reports.insert({ia->second.owner, ia->second.original_index});
            }
            if (ib != proposals.end())
            {
               reports.insert({ib->second.owner, ib->second.original_index});
            }
         }
      }
   };

   const NCList &face_list = GetFaceList();
   for (const Master &master : face_list.masters)
   {
      if (elements[master.element].rank != MyRank) { continue; }
      bool affected = proposals.count(master.element) != 0;
      for (int s = master.slaves_begin; s < master.slaves_end; s++)
      {
         affected |= proposals.count(face_list.slaves[s].element) != 0;
      }
      if (!affected) { continue; }
      std::vector<FaceRectangle> side1, side2;
      add_faces(side1, master.element, master.local, identity);
      std::map<int, FacePoints> exact_slaves;
      if (!midpoint)
      {
         // Thirds cannot be recovered exactly by rounding real_t slave point
         // matrices onto the dyadic grid. Follow the face split tree as in
         // TraverseQuadFace, carrying rational corners in the master's square.
         // Cache each slave's corners by face index for the comparison below.
         const int *no = elements[master.element].node;
         const int *fv = Geometry::Constants<Geometry::CUBE>::FaceVert[master.local];
         auto traverse = [&](auto &&self, std::array<int, 4> v,
                             const FacePoints &pm, int depth) -> void
         {
            MFEM_VERIFY(depth < 128, "Anisotropic face tree is too deep");
            Face *face = faces.Find(v[0], v[1], v[2], v[3]);
            if (depth && face)
            {
               // Below the master, an existing face terminates this branch at
               // a slave. Reorder its corners into the slave element's local
               // face order, preserving the mapping into the master's square.
               const int elem = face->GetSingleElement();
               const int local = FindHexFace(elements[elem].node,
                                             v[0], v[1], v[2], v[3]);
               const int *sv = Geometry::Constants<Geometry::CUBE>::FaceVert[local];
               FacePoints oriented;
               for (int i = 0; i < 4; i++)
               {
                  int j = 0;
                  while (j < 4 && elements[elem].node[sv[i]] != v[j]) { j++; }
                  MFEM_VERIFY(j < 4, "Invalid slave face orientation");
                  oriented[i] = pm[j];
               }
               exact_slaves.emplace(face->index, oriented);
               return;
            }
            // No slave face yet: obtain the historical split direction and
            // directed scale, and interpolate its new corners exactly.
            int mid[5];
            real_t s;
            const int split = QuadFaceSplitType(v[0], v[1], v[2], v[3], s, mid);
            MFEM_VERIFY(split == 1 || split == 2, "Missing face split tree");
            const FaceCoordinate scale = ExactScale(s);
            auto interpolate = [&](int a, int b)
            {
               std::array<FaceCoordinate, 2> p;
               for (int d = 0; d < 2; d++)
               { p[d] = pm[a][d] + scale * (pm[b][d] - pm[a][d]); }
               return p;
            };
            if (split == 1)
            {
               // Split between edges 0->1 and 3->2, using the same direction
               // on both edges. Pass the two child faces and their corners on.
               const auto p0 = interpolate(0, 1), p2 = interpolate(3, 2);
               self(self, {{v[0], mid[0], mid[2], v[3]}},
               {{pm[0], p0, p2, pm[3]}}, depth+1);
               self(self, {{mid[0], v[1], v[2], mid[2]}},
               {{p0, pm[1], pm[2], p2}}, depth+1);
            }
            else
            {
               // The other split direction uses edges 1->2 and 0->3.
               const auto p1 = interpolate(1, 2), p3 = interpolate(0, 3);
               self(self, {{v[0], v[1], mid[1], mid[3]}},
               {{pm[0], pm[1], p1, p3}}, depth+1);
               self(self, {{mid[3], mid[1], v[2], v[3]}},
               {{p3, p1, pm[2], pm[3]}}, depth+1);
            }
         };
         // The master's ordered corners start at the identity reference square.
         traverse(traverse, {{no[fv[0]], no[fv[1]], no[fv[2]], no[fv[3]]}},
         identity, 0);
      }
      for (int s = master.slaves_begin; s < master.slaves_end; s++)
      {
         const Slave &slave = face_list.slaves[s];
         FacePoints point;
         if (midpoint)
         {
            // With midpoint-only history, the oriented slave point matrix
            // already gives dyadic corners in the master's square. Convert
            // them to exact fractions n/unit using the existing grid shortcut.
            DenseMatrix pm;
            face_list.OrientedPointMatrix(slave, pm);
            for (int v = 0; v < 4; v++)
            {
               for (int d = 0; d < 2; d++)
               {
                  const double c = double(pm(d, v));
                  MFEM_VERIFY(std::isfinite(c) && c >= 0 && c <= 1,
                              "Invalid face reference coordinate");
                  const std::int64_t n = std::llround(std::ldexp(c, grid_bits));
                  // Require an exact round trip so a corner finer than the
                  // grid is rejected instead of silently moved by rounding.
                  MFEM_VERIFY(std::ldexp(double(n), -grid_bits) == c,
                              "Face coordinate is finer than the midpoint grid");
                  point[v][d] = FaceCoordinate::Make(n, unit);
               }
            }
         }
         else
         {
            // Use the exact, locally ordered corners from the split traversal.
            const auto it = exact_slaves.find(slave.index);
            MFEM_VERIFY(it != exact_slaves.end(), "Missing exact slave coordinates");
            point = it->second;
         }
         // Both paths supply corners in the same master reference square.
         add_faces(side2, slave.element, slave.local, point);
      }
      // Signed rectangle corners cancel inside a complete, nonoverlapping
      // tiling. Subtract the master square and require all counts to vanish.
      // This checks coverage without multiplying coordinate denominators,
      // which can overflow even when each face coordinate is representable.
      std::map<std::pair<FaceCoordinate, FaceCoordinate>, int> corners;
      for (const auto &part : side2)
      {
         corners[ {part.lo[0], part.lo[1]}]++;
         corners[ {part.hi[0], part.lo[1]}]--;
         corners[ {part.lo[0], part.hi[1]}]--;
         corners[ {part.hi[0], part.hi[1]}]++;
      }
      corners[ {FaceCoordinate(0), FaceCoordinate(0)}]--;
      corners[ {FaceCoordinate(1), FaceCoordinate(0)}]++;
      corners[ {FaceCoordinate(0), FaceCoordinate(1)}]++;
      corners[ {FaceCoordinate(1), FaceCoordinate(1)}]--;
      bool complete = true;
      for (const auto &corner : corners) { complete &= corner.second == 0; }
      MFEM_VERIFY(complete,
                  "Incomplete nonconforming master-face coverage on rank "
                  << MyRank << ", element " << master.element
                  << ", local face " << int(master.local));
      compare_faces(side1, side2);
   }

   for (const MeshId &f : face_list.conforming)
   {
      const int *no = elements[f.element].node;
      const int *fv = Geometry::Constants<Geometry::CUBE>::FaceVert[f.local];
      Face *face = faces.Find(no[fv[0]], no[fv[1]], no[fv[2]], no[fv[3]]);
      MFEM_VERIFY(face, "Missing conforming face");
      const int other = face->elem[0] == f.element ? face->elem[1] : face->elem[0];
      if (other < 0 ||
          std::min(elements[f.element].rank, elements[other].rank) != MyRank ||
          (!proposals.count(f.element) && !proposals.count(other)))
      {
         continue;
      }
      const int local = FindHexFace(elements[other].node,
                                    no[fv[0]], no[fv[1]], no[fv[2]], no[fv[3]]);
      // A conforming neighbor covers the whole square. Permute identity's
      // corner columns to account for its local face vertex orientation.
      FacePoints other_pm;
      const int *on = elements[other].node;
      const int *ofv = Geometry::Constants<Geometry::CUBE>::FaceVert[local];
      for (int v = 0; v < 4; v++)
      {
         int j = 0;
         for (; j < 4 && on[ofv[v]] != no[fv[j]]; j++) { }
         MFEM_VERIFY(j < 4, "Inconsistent conforming face orientation");
         other_pm[v] = identity[j];
      }
      std::vector<FaceRectangle> side1, side2;
      add_faces(side1, f.element, f.local, identity);
      add_faces(side2, other, local, other_pm);
      compare_faces(side1, side2);
   }

   // Reports carry owner-local input indices. The public checker gathers them
   // only for conflicts. Promotion routes tree-element repairs to owners below
   // and does not need the global report list.
   bool global_conflict = false;
   MPI_Allreduce(&local_conflict, &global_conflict, 1, MFEM_MPI_CXX_BOOL,
                 MPI_LOR, MyComm);
   if (global_conflict && !additions)
   {
      std::vector<int> mine;
      for (const auto &report : reports)
      {
         mine.push_back(report.first);
         mine.push_back(report.second);
      }
      const int count = int(mine.size());
      std::vector<int> counts(NRanks), offsets(NRanks);
      MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, MyComm);
      int total = 0;
      for (int r = 0; r < NRanks; r++)
      {
         offsets[r] = total;
         total += counts[r];
      }
      std::vector<int> all(total);
      MPI_Allgatherv(mine.data(), count, MPI_INT, all.data(), counts.data(),
                     offsets.data(), MPI_INT, MyComm);
      for (int i = 0; i < total; i += 2)
      {
         if (all[i] == MyRank) { conflicts.insert(all[i+1]); }
      }
   }
   aniso_batch_state = global_conflict ? AnisotropicBatchState::Disabled
                       : AnisotropicBatchState::Enabled;
   if (!global_conflict) { accepted_refinements.emplace(refinements); }
   return global_conflict;
}

int FindHexFace(const int* no, int vn1, int vn2, int vn3, int vn4)
{
   std::set<int> v;
   v.insert({vn1, vn2, vn3, vn4});

   int face = -1;
   for (int f=0; f<6; ++f)
   {
      bool allFound = true;
      for (int i=0; i<4; ++i)
      {
         const int vi = no[Geometry::Constants<Geometry::CUBE>::FaceVert[f][i]];
         if (v.count(vi) == 0)
         {
            allFound = false;
         }
      }

      if (allFound)
      {
         MFEM_ASSERT(face == -1, "");
         face = f;
      }
   }

   MFEM_ASSERT(face >= 0, "");
   return face;
}

// Assumption: v1 and v2 are indices of hex vertices connected by an edge.
// The return value is {0,1,2} denoting split {X,Y,Z}.
static int GetHexEdgeSplit(const int* nodes, int v1, int v2)
{
   Array<int> v(2);
   v[0] = v1;
   v[1] = v2;
   v.Sort();

   // Find the edge in the hexahedron
   int edge = -1;
   Array<int> ev(2);
   for (int i=0; i<12; ++i)
   {
      for (int j=0; j<2; ++j)
      {
         ev[j] = nodes[Geometry::Constants<Geometry::CUBE>::Edges[i][j]];
      }
      ev.Sort();

      if (ev == v)
      {
         MFEM_ASSERT(edge == -1, "");
         edge = i;
      }
   }

   MFEM_ASSERT(edge >= 0, "");

   constexpr int edgeDir[12] = {0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2};
   return edgeDir[edge];
}

void ParNCMesh::SynchronizeAnisotropicGhosts()
{
   // Exchange tree descriptions collectively, including owners which are no
   // longer neighbors of the active ghost layer. No mesh is changed until both
   // request and response exchanges have completed. Responses include directed
   // split scales so retained branches preserve the owner's geometry.
   auto exchange = [&](const std::vector<std::string> &send)
   {
      std::vector<int> scount(NRanks), rcount(NRanks), soff(NRanks), roff(NRanks);
      int ssize = 0, rsize = 0;
      for (int r = 0; r < NRanks; r++)
      {
         scount[r] = int(send[r].size());
         soff[r] = ssize;
         ssize += scount[r];
      }
      MPI_Alltoall(scount.data(), 1, MPI_INT, rcount.data(), 1, MPI_INT, MyComm);
      for (int r = 0; r < NRanks; r++)
      {
         roff[r] = rsize;
         rsize += rcount[r];
      }
      std::vector<char> sbuf(ssize), rbuf(rsize);
      for (int r = 0; r < NRanks; r++)
      {
         std::copy(send[r].begin(), send[r].end(), sbuf.begin() + soff[r]);
      }
      MPI_Alltoallv(sbuf.data(), scount.data(), soff.data(), MPI_CHAR,
                    rbuf.data(), rcount.data(), roff.data(), MPI_CHAR, MyComm);
      std::vector<std::string> recv(NRanks);
      for (int r = 0; r < NRanks; r++)
      {
         if (rcount[r]) { recv[r].assign(rbuf.data() + roff[r], rcount[r]); }
      }
      return recv;
   };

   std::vector<Array<int>> requested(NRanks);
   for (int elem : leaf_elements)
   {
      const int owner = elements[elem].rank;
      if (owner >= 0 && owner != MyRank) { requested[owner].Append(elem); }
   }
   std::vector<std::string> send(NRanks);
   for (int r = 0; r < NRanks; r++)
   {
      if (!requested[r].Size()) { continue; }
      ElementSet request(this);
      request.Encode(requested[r]);
      std::ostringstream os;
      request.Dump(os);
      send[r] = os.str();
   }
   const auto requests = exchange(send);
   send.assign(NRanks, std::string());
   for (int r = 0; r < NRanks; r++)
   {
      if (requests[r].empty()) { continue; }
      std::istringstream is(requests[r]);
      ElementSet request(this);
      request.Load(is);
      Array<int> ancestors;
      request.Decode(ancestors);
      std::set<int> leaves;
      auto collect = [&](auto &&self, int elem) -> void
      {
         const Element &el = elements[elem];
         if (!el.ref_type) { leaves.insert(elem); }
         else
         {
            for (int c = 0; c < MaxElemChildren; c++)
            {
               if (el.child[c] >= 0) { self(self, el.child[c]); }
            }
         }
      };
      for (int elem : ancestors) { collect(collect, elem); }
      Array<int> current;
      for (int elem : leaves) { current.Append(elem); }
      ElementSet response(this, true, true);
      response.Encode(current);
      std::ostringstream os;
      response.Dump(os);
      // Decode locally to use the same tree order for the accompanying ranks.
      current.SetSize(0);
      response.Decode(current);
      for (int elem : current) { bin_io::write<int>(os, elements[elem].rank); }
      send[r] = os.str();
   }
   const auto responses = exchange(send);
   for (int r = 0; r < NRanks; r++)
   {
      if (responses[r].empty()) { continue; }
      std::istringstream is(responses[r]);
      ElementSet response(this, true, true);
      response.Load(is);
      Array<int> current;
      // Decode calls RefineElement for missing branches, creating ghost
      // children and updating refinement types, nodes, edges, faces, and their
      // references. current then identifies the resulting leaves; assign their
      // owner ranks explicitly, since new children initially inherit a rank.
      response.Decode(current);
      for (int elem : current) { elements[elem].rank = bin_io::read<int>(is); }
   }
   // Rebuild leaf/vertex indices and counts, and invalidate cached face/edge
   // lists, processor groups, and ghost layers for subsequent reconstruction.
   Update();
}

void ParNCMesh::Refine(const Array<Refinement> &refinements,
                       bool assume_no_aniso_conflicts)
{
   if (NRanks == 1 && (Dim < 3 ||
                       (aniso_batch_state == AnisotropicBatchState::Disabled &&
                        !assume_no_aniso_conflicts)))
   {
      NCMesh::Refine(refinements, assume_no_aniso_conflicts);
      return;
   }

   bool aniso_batch = false;
   if (Dim == 3)
   {
      // One reduction checks the policy, whether any rank has enabled batch
      // handling, and whether any rank lacks an exact accepted-batch match.
      // A local cache miss must send every rank through the full checker.
      enum { Trusted = 1, Checked = 2, Enabled = 4, CacheMiss = 8 };
      int local_status = assume_no_aniso_conflicts ? Trusted : Checked;
      if (aniso_batch_state != AnisotropicBatchState::Disabled)
      {
         local_status |= Enabled;
      }
      if (!assume_no_aniso_conflicts && !HasAcceptedRefinements(refinements))
      {
         local_status |= CacheMiss;
      }
      int global_status;
      MPI_Allreduce(&local_status, &global_status, 1, MPI_INT, MPI_BOR, MyComm);
      MFEM_VERIFY((global_status & (Trusted | Checked)) != (Trusted | Checked),
                  "All ranks must use the same assume_no_aniso_conflicts flag");
      if (assume_no_aniso_conflicts)
      {
         // Trust face compatibility, while retaining geometry/scale checks and
         // explicitly enabling the mode even without a prior checker call.
         aniso_batch_state = CheckAnisotropicBatchRequirements(refinements) ?
                             AnisotropicBatchState::Enabled :
                             AnisotropicBatchState::Disabled;
      }
      else if (global_status & Enabled)
      {
         if (global_status & CacheMiss)
         {
            std::set<int> conflicts;
            MFEM_VERIFY(!AnisotropicConflict(refinements, conflicts),
                        "Parallel anisotropic refinement batch has conflicts");
         }
      }
      // The full checker can select the ordinary isotropic path on a miss.
      aniso_batch = aniso_batch_state != AnisotropicBatchState::Disabled;
   }
   // Acceptance is single-use and must not survive any application mutation.
   accepted_refinements.reset();
   if (NRanks == 1 && !aniso_batch)
   {
      NCMesh::Refine(refinements, assume_no_aniso_conflicts);
      return;
   }

   bool midpoint_batch = false;
   if (aniso_batch)
   {
      bool local_midpoint = true;
      for (const Node &node : nodes)
      { local_midpoint &= node.GetScale() == real_t(0.5); }
      for (const Refinement &ref : refinements)
      {
         for (int d = 0; d < 3; d++)
         {
            if (ref.GetType() & (1 << d))
            { local_midpoint &= RefinementScaleCode(ref.s[d]) == 0; }
         }
      }
      MPI_Allreduce(&local_midpoint, &midpoint_batch, 1, MFEM_MPI_CXX_BOOL,
                    MPI_LAND, MyComm);
   }

   // Include each ancestor's split type so a forwarded path can be checked
   // against an incomplete ghost tree. Siblings still sort by child slot.
   auto refinement_path = [&](int elem)
   {
      std::vector<int> path;
      while (elements[elem].parent >= 0)
      {
         const int parent = elements[elem].parent;
         const Element &ancestor = elements[parent];
         int child = 0;
         while (child < MaxElemChildren && ancestor.child[child] != elem)
         { child++; }
         MFEM_VERIFY(child < MaxElemChildren, "Invalid refinement path");
         path.push_back(MaxElemChildren * ancestor.ref_type + child);
         elem = parent;
      }
      path.push_back(elem);
      std::reverse(path.begin(), path.end());
      return path;
   };

   std::vector<std::vector<int>> aniso_interfaces;
   if (aniso_batch)
   {
      // Capture interfaces while faces still have their Mesh indices. Ghost
      // synchronization creates faces which are numbered only after Refine.
      const NCList &face_list = GetFaceList();
      for (const Master &master : face_list.masters)
      {
         if (elements[master.element].rank != MyRank) { continue; }
         aniso_interfaces.emplace_back(1, master.element);
         for (int s = master.slaves_begin; s < master.slaves_end; s++)
         {
            aniso_interfaces.back().push_back(face_list.slaves[s].element);
         }
      }
      aniso_batch_state = AnisotropicBatchState::Applying;
      deferred_aniso_faces.clear();
      if (!midpoint_batch) { SynchronizeAnisotropicGhosts(); }
   }

   for (int i = 0; i < refinements.Size() && Iso; i++)
   {
      const Refinement &ref = refinements[i];
      if (ref.GetType() != Refinement::XYZ)
      {
         Iso = false;
      }
   }

   NeighborRefinementMessage::Map send_ref;

   // create refinement messages to all neighbors (NOTE: some may be empty)
   Array<int> neighbors;
   NeighborProcessors(neighbors);
   for (int i = 0; i < neighbors.Size(); i++)
   {
      send_ref[neighbors[i]].SetNCMesh(this);
   }

   // populate messages: all refinements that occur next to the processor
   // boundary need to be sent to the adjoining neighbors so they can keep
   // their ghost layer up to date
   Array<int> ranks;
   ranks.Reserve(64);
   for (int i = 0; i < refinements.Size(); i++)
   {
      const Refinement &ref = refinements[i];
      MFEM_ASSERT(ref.index < NElements, "");
      const int elem = leaf_elements[ref.index];
      ElementNeighborProcessors(elem, ranks);
      for (int j = 0; j < ranks.Size(); j++)
      {
         send_ref[ranks[j]].AddRefinement(elem, ref);
      }
   }

   // send the messages (overlap with local refinements)
   NeighborRefinementMessage::IsendAll(send_ref, MyComm);

   // Decode ghost proposals against the old hierarchy. In anisotropic batch
   // mode they must all be known before any element is changed.
   std::vector<Refinement> ghost_refs;
   if (aniso_batch)
   {
      ghost_refs.reserve(refinements.Size());
      for (int j = 0; j < neighbors.Size(); j++)
      {
         int rank, size;
         NeighborRefinementMessage::Probe(rank, size, MyComm);
         NeighborRefinementMessage msg;
         msg.SetNCMesh(this);
         msg.Recv(rank, size, MyComm);
         for (int i = 0; i < msg.Size(); i++)
         {
            Refinement ref(msg.elements[i], msg.values[i].ref_type);
            ref.SetScaleForType(msg.values[i].scale);
            ghost_refs.push_back(ref);
         }
      }
      NeighborRefinementMessage::WaitAllSent(send_ref);

      // An application rank can retain participants of a master/slave
      // interface beyond its immediate ghost layer. The master's owner
      // forwards the proposals before any rank starts applying the batch.
      MPI_Barrier(MyComm);
      std::map<int, Refinement> pending;
      for (int i = 0; i < refinements.Size(); i++)
      {
         Refinement ref = refinements[i];
         ref.index = leaf_elements[ref.index];
         pending.emplace(ref.index, ref);
      }
      for (const Refinement &ref : ghost_refs)
      {
         pending.emplace(ref.index, ref);
      }
      std::map<int, std::set<int>> forward;
      for (int rank : neighbors) { forward.try_emplace(rank); }
      for (const auto &participants : aniso_interfaces)
      {
         std::set<int> recipients;
         for (int elem : participants)
         {
            const int owner = elements[elem].rank;
            if (owner >= 0 && owner != MyRank)
            {
               recipients.insert(owner);
            }
            else if (midpoint_batch && owner == MyRank && pending.count(elem))
            {
               // A receiver of this split may keep other participants in the
               // face outside its own immediate ghost layer.
               ElementNeighborProcessors(elem, ranks);
               for (int rank : ranks) { recipients.insert(rank); }
            }
         }
         for (int recipient : recipients)
         {
            MFEM_VERIFY(forward.count(recipient),
                        "Missing processor neighbor for a slave face");
            for (int elem : participants)
            {
               if (pending.count(elem) && elements[elem].rank != recipient)
               {
                  forward[recipient].insert(elem);
               }
            }
         }
      }

      // The expanded recipients may have only part of the face's refinement
      // tree. Read proposals without reconstructing or mutating those trees.
      struct ForwardMessage : VarMessage<VarMessageTag::NEIGHBOR_REFINEMENT_VM>
      {
         void Encode(int) override {}
         void Decode(int) override {}
      };
      std::map<int, ForwardMessage> forward_ref;
      for (const auto &entry : forward)
      {
         std::ostringstream out;
         write<int>(out, static_cast<int>(entry.second.size()));
         for (int elem : entry.second)
         {
            const auto path = refinement_path(elem);
            write<int>(out, static_cast<int>(path.size()));
            for (int step : path) { write<int>(out, step); }
            write<int>(out, elements[elem].rank);
            const Refinement &ref = pending.at(elem);
            write<char>(out, ref.GetType());
            for (real_t scale : ref.s) { write<real_t>(out, scale); }
         }
         forward_ref[entry.first].data = out.str();
      }
      ForwardMessage::IsendAll(forward_ref, MyComm);
      for (int j = 0; j < neighbors.Size(); j++)
      {
         int rank, size;
         ForwardMessage::Probe(rank, size, MyComm);
         ForwardMessage msg;
         msg.Recv(rank, size, MyComm);
         std::istringstream in(msg.data);
         const int count = read<int>(in);
         for (int i = 0; i < count; i++)
         {
            const int depth = read<int>(in);
            int elem = read<int>(in);
            for (int d = 1; d < depth; d++)
            {
               const int step = read<int>(in);
               if (elem < 0) { continue; }
               const Element &ancestor = elements[elem];
               elem = ancestor.ref_type &&
                      ancestor.ref_type == step / MaxElemChildren ?
                      ancestor.child[step % MaxElemChildren] : -1;
            }
            const int owner = read<int>(in);
            Refinement ref(elem, read<char>(in));
            for (real_t &scale : ref.s) { scale = read<real_t>(in); }
            if (elem >= 0 && !elements[elem].ref_type &&
                elements[elem].rank == owner && pending.emplace(elem, ref).second)
            { ghost_refs.push_back(ref); }
         }
      }
      ForwardMessage::WaitAllSent(forward_ref);
   }

   if (aniso_batch)
   {
      // Every copy of a shared element must see the same sequence of splits.
      // Applying local proposals before ghost proposals gives different node
      // parentage on different ranks even when the prospective faces agree.
      // All ranks have the same root hierarchy, so the root and child path is
      // a partition-independent key for each proposal.
      struct OrderedRefinement
      {
         Refinement ref;
         // Root ID followed by the encoded child slots. Lexicographic
         // ordering gives shared proposals the same relative refinement order on
         // all ranks, independently of local element IDs and message arrival.
         std::vector<int> path;
      };
      std::vector<OrderedRefinement> ordered;
      auto add_ordered = [&](const Refinement &ref)
      {
         ordered.push_back({ref, refinement_path(ref.index)});
      };
      for (int i = 0; i < refinements.Size(); i++)
      {
         Refinement ref = refinements[i];
         ref.index = leaf_elements[ref.index];
         add_ordered(ref);
      }
      for (const Refinement &ref : ghost_refs) { add_ordered(ref); }
      std::sort(ordered.begin(), ordered.end(),
                [](const OrderedRefinement &a, const OrderedRefinement &b)
      {
         return std::lexicographical_compare(a.path.begin(), a.path.end(),
                                             b.path.begin(), b.path.end());
      });
      for (const OrderedRefinement &item : ordered)
      {
         NCMesh::RefineElement(item.ref);
      }
      // Also catch up remote leaves refined in this batch which lie outside
      // the active halo. Keep shadow aliases until their old edges are released.
      SynchronizeAnisotropicGhosts();
      // Stop deferring forced refinements before final validation and cleanup.
      aniso_batch_state = AnisotropicBatchState::Enabled;
      for (const auto &face : deferred_aniso_faces)
      {
         const bool unresolved = faces.Find(face[0], face[1],
                                            face[2], face[3]);
         MFEM_VERIFY(!unresolved,
                     "A proposed refinement did not resolve a face crossing");
      }
      deferred_aniso_faces.clear();
      shadow.DeleteAll();
      aniso_batch_state = AnisotropicBatchState::Disabled;
   }
   else
   {
      for (int i = 0; i < refinements.Size(); i++)
      {
         Refinement ref = refinements[i];
         ref.index = leaf_elements[ref.index];
         NCMesh::RefineElement(ref);
      }

      // Receive ghost refinements after local refinement in the ordinary mode.
      for (int j = 0; j < neighbors.Size(); j++)
      {
         int rank, size;
         NeighborRefinementMessage::Probe(rank, size, MyComm);

         NeighborRefinementMessage msg;
         msg.SetNCMesh(this);
         msg.Recv(rank, size, MyComm);

         for (int i = 0; i < msg.Size(); i++)
         {
            Refinement ghost_ref(msg.elements[i], msg.values[i].ref_type);
            ghost_ref.SetScaleForType(msg.values[i].scale);
            NCMesh::RefineElement(ghost_ref);
         }
      }
   }

   Update();

   if (aniso_batch)
   {
      // This verifies refinement bookkeeping.
      for (int elem : leaf_elements)
      {
         const Element &el = elements[elem];
         const GeomInfo &gi = GI[el.Geom()];
         for (int j = 0; j < gi.ne; j++)
         {
            const int *ev = gi.edges[j];
            const int edge = nodes.FindId(el.node[ev[0]], el.node[ev[1]]);
            MFEM_VERIFY(edge >= 0 && nodes[edge].HasEdge(),
                        "Invalid anisotropic batch edge on rank " << MyRank
                        << ", element " << elem << " (owner " << el.rank
                        << "), endpoints (" << el.node[ev[0]] << ", "
                        << el.node[ev[1]] << ")");
         }
      }
   }

   // make sure we can delete the send buffers
   if (!aniso_batch) { NeighborRefinementMessage::WaitAllSent(send_ref); }
}


void ParNCMesh::LimitNCLevel(int max_nc_level)
{
   MFEM_VERIFY(max_nc_level >= 1, "'max_nc_level' must be 1 or greater.");

   while (1)
   {
      Array<Refinement> refinements;
      GetLimitRefinements(refinements, max_nc_level);

      long long size = refinements.Size(), glob_size;
      MPI_Allreduce(&size, &glob_size, 1, MPI_LONG_LONG, MPI_SUM, MyComm);

      if (!glob_size) { break; }

      Refine(refinements);
   }
}

void ParNCMesh::GetFineToCoarsePartitioning(const Array<int> &derefs,
                                            Array<int> &new_ranks) const
{
   new_ranks.SetSize(leaf_elements.Size()-GetNGhostElements());
   for (int i = 0; i < leaf_elements.Size()-GetNGhostElements(); i++)
   {
      new_ranks[i] = elements[leaf_elements[i]].rank;
   }

   for (int i = 0; i < derefs.Size(); i++)
   {
      int row = derefs[i];
      MFEM_VERIFY(row >= 0 && row < derefinements.Size(),
                  "invalid derefinement number.");

      const int* fine = derefinements.GetRow(row);
      int size = derefinements.RowSize(row);

      int coarse_rank = INT_MAX;
      for (int j = 0; j < size; j++)
      {
         int fine_rank = elements[leaf_elements[fine[j]]].rank;
         coarse_rank = std::min(coarse_rank, fine_rank);
      }
      for (int j = 0; j < size; j++)
      {
         new_ranks[fine[j]] = coarse_rank;
      }
   }
}

void ParNCMesh::Derefine(const Array<int> &derefs)
{
   MFEM_VERIFY(Dim < 3 || Iso,
               "derefinement of 3D anisotropic meshes not implemented yet.");

   InitDerefTransforms();

   // store fine element ranks
   old_index_or_rank.SetSize(leaf_elements.Size());
   for (int i = 0; i < leaf_elements.Size(); i++)
   {
      old_index_or_rank[i] = elements[leaf_elements[i]].rank;
   }

   // back up the leaf_elements array
   Array<int> old_elements;
   leaf_elements.Copy(old_elements);

   // *** STEP 1: redistribute elements to avoid complex derefinements ***

   Array<int> new_ranks(leaf_elements.Size());
   for (int i = 0; i < leaf_elements.Size(); i++)
   {
      new_ranks[i] = elements[leaf_elements[i]].rank;
   }

   // make the lowest rank get all the fine elements for each derefinement
   for (int i = 0; i < derefs.Size(); i++)
   {
      int row = derefs[i];
      MFEM_VERIFY(row >= 0 && row < derefinements.Size(),
                  "invalid derefinement number.");

      const int* fine = derefinements.GetRow(row);
      int size = derefinements.RowSize(row);

      int coarse_rank = INT_MAX;
      for (int j = 0; j < size; j++)
      {
         int fine_rank = elements[leaf_elements[fine[j]]].rank;
         coarse_rank = std::min(coarse_rank, fine_rank);
      }
      for (int j = 0; j < size; j++)
      {
         new_ranks[fine[j]] = coarse_rank;
      }
   }

   int target_elements = 0;
   for (int i = 0; i < new_ranks.Size(); i++)
   {
      if (new_ranks[i] == MyRank) { target_elements++; }
   }

   // redistribute elements slightly to get rid of complex derefinements
   // straddling processor boundaries *and* update the ghost layer
   RedistributeElements(new_ranks, target_elements, false);

   // *** STEP 2: derefine now, communication similar to Refine() ***

   NeighborDerefinementMessage::Map send_deref;

   // create derefinement messages to all neighbors (NOTE: some may be empty)
   Array<int> neighbors;
   NeighborProcessors(neighbors);
   for (int i = 0; i < neighbors.Size(); i++)
   {
      send_deref[neighbors[i]].SetNCMesh(this);
   }

   // derefinements that occur next to the processor boundary need to be sent
   // to the adjoining neighbors to keep their ghost layers in sync
   Array<int> ranks;
   ranks.Reserve(64);
   for (int i = 0; i < derefs.Size(); i++)
   {
      const int* fine = derefinements.GetRow(derefs[i]);
      int parent = elements[old_elements[fine[0]]].parent;

      // send derefinement to neighbors
      ElementNeighborProcessors(parent, ranks);
      for (int j = 0; j < ranks.Size(); j++)
      {
         send_deref[ranks[j]].AddDerefinement(parent, new_ranks[fine[0]]);
      }
   }
   NeighborDerefinementMessage::IsendAll(send_deref, MyComm);

   // restore old (pre-redistribution) element indices, for SetDerefMatrixCodes
   for (int i = 0; i < leaf_elements.Size(); i++)
   {
      elements[leaf_elements[i]].index = -1;
   }
   for (int i = 0; i < old_elements.Size(); i++)
   {
      elements[old_elements[i]].index = i;
   }

   // do local derefinements
   Array<int> coarse;
   old_elements.Copy(coarse);
   for (int i = 0; i < derefs.Size(); i++)
   {
      const int* fine = derefinements.GetRow(derefs[i]);
      int parent = elements[old_elements[fine[0]]].parent;

      // record the relation of the fine elements to their parent
      SetDerefMatrixCodes(parent, coarse);

      NCMesh::DerefineElement(parent);
   }

   // receive ghost layer derefinements from all neighbors
   for (int j = 0; j < neighbors.Size(); j++)
   {
      int rank, size;
      NeighborDerefinementMessage::Probe(rank, size, MyComm);

      NeighborDerefinementMessage msg;
      msg.SetNCMesh(this);
      msg.Recv(rank, size, MyComm);

      // do the ghost derefinements
      for (int i = 0; i < msg.Size(); i++)
      {
         int elem = msg.elements[i];
         if (elements[elem].ref_type)
         {
            SetDerefMatrixCodes(elem, coarse);
            NCMesh::DerefineElement(elem);
         }
         elements[elem].rank = msg.values[i];
      }
   }

   // update leaf_elements, Element::index etc.
   Update();

   UpdateLayers();

   // link old fine elements to the new coarse elements
   for (int i = 0; i < coarse.Size(); i++)
   {
      int index = elements[coarse[i]].index;
      if (element_type[index] == 0)
      {
         // this coarse element will get pruned, encode who owns it now
         index = FlipIndexSign(elements[coarse[i]].rank);
      }
      transforms.embeddings[i].parent = index;
   }

   leaf_elements.Copy(old_elements);

   Prune();

   // renumber coarse element indices after pruning
   for (int i = 0; i < coarse.Size(); i++)
   {
      int &index = transforms.embeddings[i].parent;
      if (index >= 0)
      {
         index = elements[old_elements[index]].index;
      }
   }

   // make sure we can delete all send buffers
   NeighborDerefinementMessage::WaitAllSent(send_deref);
}


template<typename Type>
void ParNCMesh::SynchronizeDerefinementData(Array<Type> &elem_data,
                                            const Table &deref_table)
{
   const MPI_Datatype datatype = MPITypeMap<Type>::mpi_type;

   Array<MPI_Request*> requests;
   Array<int> neigh;

   requests.Reserve(64);
   neigh.Reserve(8);

   // make room for ghost values (indices beyond NumElements)
   elem_data.SetSize(leaf_elements.Size(), 0);

   for (int i = 0; i < deref_table.Size(); i++)
   {
      const int* fine = deref_table.GetRow(i);
      int size = deref_table.RowSize(i);
      MFEM_ASSERT(size <= 8, "");

      int ranks[8], min_rank = INT_MAX, max_rank = INT_MIN;
      for (int j = 0; j < size; j++)
      {
         ranks[j] = elements[leaf_elements[fine[j]]].rank;
         min_rank = std::min(min_rank, ranks[j]);
         max_rank = std::max(max_rank, ranks[j]);
      }

      // exchange values for derefinements that straddle processor boundaries
      if (min_rank != max_rank)
      {
         neigh.SetSize(0);
         for (int j = 0; j < size; j++)
         {
            if (ranks[j] != MyRank) { neigh.Append(ranks[j]); }
         }
         neigh.Sort();
         neigh.Unique();

         for (int j = 0; j < size; j++/*pass*/)
         {
            Type *data = &elem_data[fine[j]];

            int rnk = ranks[j], len = 1; /*j;
            do { j++; } while (j < size && ranks[j] == rnk);
            len = j - len;*/

            if (rnk == MyRank)
            {
               for (int k = 0; k < neigh.Size(); k++)
               {
                  MPI_Request* req = new MPI_Request;
                  MPI_Isend(data, len, datatype, neigh[k], 292, MyComm, req);
                  requests.Append(req);
               }
            }
            else
            {
               MPI_Request* req = new MPI_Request;
               MPI_Irecv(data, len, datatype, rnk, 292, MyComm, req);
               requests.Append(req);
            }
         }
      }
   }

   for (int i = 0; i < requests.Size(); i++)
   {
      MPI_Wait(requests[i], MPI_STATUS_IGNORE);
      delete requests[i];
   }
}

// instantiate SynchronizeDerefinementData for int, double, and float
template void
ParNCMesh::SynchronizeDerefinementData<int>(Array<int> &, const Table &);
template void
ParNCMesh::SynchronizeDerefinementData<double>(Array<double> &, const Table &);
template void
ParNCMesh::SynchronizeDerefinementData<float>(Array<float> &, const Table &);


void ParNCMesh::CheckDerefinementNCLevel(const Table &deref_table,
                                         Array<int> &level_ok, int max_nc_level)
{
   Array<int> leaf_ok(leaf_elements.Size());
   leaf_ok = 1;

   // check elements that we own
   for (int i = 0; i < deref_table.Size(); i++)
   {
      const int *fine = deref_table.GetRow(i),
                 size = deref_table.RowSize(i);

      int parent = elements[leaf_elements[fine[0]]].parent;
      Element &pa = elements[parent];

      for (int j = 0; j < size; j++)
      {
         int child = leaf_elements[fine[j]];
         if (elements[child].rank == MyRank)
         {
            int splits[3];
            CountSplits(child, splits);

            for (int k = 0; k < Dim; k++)
            {
               if ((pa.ref_type & (1 << k)) &&
                   splits[k] >= max_nc_level)
               {
                  leaf_ok[fine[j]] = 0; break;
               }
            }
         }
      }
   }

   SynchronizeDerefinementData(leaf_ok, deref_table);

   level_ok.SetSize(deref_table.Size());
   level_ok = 1;

   for (int i = 0; i < deref_table.Size(); i++)
   {
      const int* fine = deref_table.GetRow(i),
                 size = deref_table.RowSize(i);

      for (int j = 0; j < size; j++)
      {
         if (!leaf_ok[fine[j]])
         {
            level_ok[i] = 0; break;
         }
      }
   }
}


//// Rebalance /////////////////////////////////////////////////////////////////

void ParNCMesh::Rebalance(const Array<int> *custom_partition)
{
   send_rebalance_dofs.clear();
   recv_rebalance_dofs.clear();

   Array<int> old_elements;
   leaf_elements.GetSubArray(0, NElements, old_elements);

   if (!custom_partition) // SFC based partitioning
   {
      Array<int> new_ranks(leaf_elements.Size());
      new_ranks = -1;

      // figure out new assignments for Element::rank
      long local_elems = NElements, total_elems = 0;
      MPI_Allreduce(&local_elems, &total_elems, 1, MPI_LONG, MPI_SUM, MyComm);

      long first_elem_global = 0;
      MPI_Scan(&local_elems, &first_elem_global, 1, MPI_LONG, MPI_SUM, MyComm);
      first_elem_global -= local_elems;

      for (int i = 0, j = 0; i < leaf_elements.Size(); i++)
      {
         if (elements[leaf_elements[i]].rank == MyRank)
         {
            new_ranks[i] = Partition(first_elem_global + (j++), total_elems);
         }
      }

      int target_elements = PartitionFirstIndex(MyRank+1, total_elems)
                            - PartitionFirstIndex(MyRank, total_elems);

      // assign the new ranks and send elements (plus ghosts) to new owners
      RedistributeElements(new_ranks, target_elements, true);
   }
   else // whatever partitioning the user has passed
   {
      MFEM_VERIFY(custom_partition->Size() == NElements,
                  "Size of the partition array must match the number "
                  "of local mesh elements (ParMesh::GetNE()).");

      Array<int> new_ranks;
      custom_partition->Copy(new_ranks);
      new_ranks.SetSize(leaf_elements.Size(), -1); // make room for ghosts

      RedistributeElements(new_ranks, -1, true);
   }

   // set up the old index array
   old_index_or_rank.SetSize(NElements);
   old_index_or_rank = -1;
   for (int i = 0; i < old_elements.Size(); i++)
   {
      Element &el = elements[old_elements[i]];
      if (el.rank == MyRank) { old_index_or_rank[el.index] = i; }
   }

   // get rid of elements beyond the new ghost layer
   Prune();
}

void ParNCMesh::RedistributeElements(Array<int> &new_ranks, int target_elements,
                                     bool record_comm)
{
   bool sfc = (target_elements >= 0);

   UpdateLayers();

   // *** STEP 1: communicate new rank assignments for the ghost layer ***

   NeighborElementRankMessage::Map send_ghost_ranks, recv_ghost_ranks;

   ghost_layer.Sort([&](const int a, const int b)
   {
      return elements[a].rank < elements[b].rank;
   });

   {
      Array<int> rank_neighbors;

      // loop over neighbor ranks and their elements
      int begin = 0, end = 0;
      while (end < ghost_layer.Size())
      {
         // find range of elements belonging to one rank
         int rank = elements[ghost_layer[begin]].rank;
         while (end < ghost_layer.Size() &&
                elements[ghost_layer[end]].rank == rank) { end++; }

         Array<int> rank_elems;
         rank_elems.MakeRef(&ghost_layer[begin], end - begin);

         // find elements within boundary_layer that are neighbors to 'rank'
         rank_neighbors.SetSize(0);
         NeighborExpand(rank_elems, rank_neighbors, &boundary_layer);

         // send a message with new rank assignments within 'rank_neighbors'
         NeighborElementRankMessage& msg = send_ghost_ranks[rank];
         msg.SetNCMesh(this);

         msg.Reserve(rank_neighbors.Size());
         for (int i = 0; i < rank_neighbors.Size(); i++)
         {
            int elem = rank_neighbors[i];
            const Element &el = elements[elem];
            msg.AddElement(elem, new_ranks[el.index], el.attribute);
         }

         msg.Isend(rank, MyComm);

         // prepare to receive a message from the neighbor too, these will
         // be new the new rank assignments for our ghost layer
         recv_ghost_ranks[rank].SetNCMesh(this);

         begin = end;
      }
   }

   NeighborElementRankMessage::RecvAll(recv_ghost_ranks, MyComm);

   // read new ranks for the ghost layer from messages received
   for (auto &kv : recv_ghost_ranks)
   {
      NeighborElementRankMessage &msg = kv.second;
      for (int i = 0; i < msg.Size(); i++)
      {
         int ghost_index = elements[msg.elements[i]].index;
         MFEM_ASSERT(element_type[ghost_index] == 2, "");
         const ElementRankAndAttribute &value = msg.values[i];
         new_ranks[ghost_index] = value.rank;
         elements[msg.elements[i]].attribute = value.attribute;
      }
   }

   recv_ghost_ranks.clear();

   // *** STEP 2: send elements that no longer belong to us to new assignees ***

   /* The result thus far is just the array 'new_ranks' containing new owners
      for elements that we currently own plus new owners for the ghost layer.
      Next we keep elements that still belong to us and send ElementSets with
      the remaining elements to their new owners. Each batch of elements needs
      to be sent together with their neighbors so the receiver also gets a
      ghost layer that is up to date (this is why we needed Step 1). */

   int received_elements = 0;
   for (int i = 0; i < leaf_elements.Size(); i++)
   {
      Element &el = elements[leaf_elements[i]];
      if (el.rank == MyRank && new_ranks[i] == MyRank)
      {
         received_elements++; // initialize to number of elements we're keeping
      }
      el.rank = new_ranks[i];
   }

   int nsent = 0, nrecv = 0; // for debug check

   RebalanceMessage::Map send_elems;
   {
      // sort elements we own by the new rank
      Array<int> owned_elements;
      owned_elements.MakeRef(leaf_elements.GetData(), NElements);
      owned_elements.Sort([&](const int a, const int b)
      {
         return elements[a].rank < elements[b].rank;
      });

      Array<int> batch;
      batch.Reserve(1024);

      // send elements to new owners
      int begin = 0, end = 0;
      while (end < NElements)
      {
         // find range of elements belonging to one rank
         int rank = elements[owned_elements[begin]].rank;
         while (end < owned_elements.Size() &&
                elements[owned_elements[end]].rank == rank) { end++; }

         if (rank != MyRank)
         {
            Array<int> rank_elems;
            rank_elems.MakeRef(&owned_elements[begin], end - begin);

            // expand the 'rank_elems' set by its neighbor elements (ghosts)
            batch.SetSize(0);
            NeighborExpand(rank_elems, batch);

            // send the batch
            RebalanceMessage &msg = send_elems[rank];
            msg.SetNCMesh(this);

            msg.Reserve(batch.Size());
            for (int i = 0; i < batch.Size(); i++)
            {
               int elem = batch[i];
               Element &el = elements[elem];

               if ((element_type[el.index] & 1) || el.rank != rank)
               {
                  msg.AddElement(elem, el.rank, el.attribute);
               }
               // NOTE: we skip 'ghosts' that are of the receiver's rank because
               // they are not really ghosts and would get sent multiple times,
               // disrupting the termination mechanism in Step 4.
            }

            if (sfc)
            {
               msg.Isend(rank, MyComm);
            }
            else
            {
               // custom partitioning needs synchronous sends
               msg.Issend(rank, MyComm);
            }
            nsent++;

            // also: record what elements we sent (excluding the ghosts)
            // so that SendRebalanceDofs can later send data for them
            if (record_comm)
            {
               send_rebalance_dofs[rank].SetElements(rank_elems, this);
            }
         }

         begin = end;
      }
   }

   // *** STEP 3: receive elements from others ***

   RebalanceMessage msg;
   msg.SetNCMesh(this);

   if (sfc)
   {
      /* We don't know from whom we're going to receive, so we need to probe.
         However, for the default SFC partitioning, we do know how many elements
         we're going to own eventually, so the termination condition is easy. */

      while (received_elements < target_elements)
      {
         int rank, size;
         RebalanceMessage::Probe(rank, size, MyComm);

         // receive message; note: elements are created as the message is decoded
         msg.Recv(rank, size, MyComm);
         nrecv++;

         for (int i = 0; i < msg.Size(); i++)
         {
            const ElementRankAndAttribute &value = msg.values[i];
            Element &el = elements[msg.elements[i]];
            el.rank = value.rank;
            el.attribute = value.attribute;

            if (value.rank == MyRank) { received_elements++; }
         }

         // save the ranks we received from, for later use in RecvRebalanceDofs
         if (record_comm)
         {
            recv_rebalance_dofs[rank].SetNCMesh(this);
         }
      }

      Update();

      RebalanceMessage::WaitAllSent(send_elems);
   }
   else
   {
      /* The case (target_elements < 0) is used for custom partitioning.
         Here we need to employ the "non-blocking consensus" algorithm
         (https://scorec.rpi.edu/REPORTS/2015-9.pdf) to determine when the
         element exchange is finished. The algorithm uses a non-blocking
         barrier. */

      MPI_Request barrier = MPI_REQUEST_NULL;
      int done = 0;

      while (!done)
      {
         int rank, size;
         while (RebalanceMessage::IProbe(rank, size, MyComm))
         {
            // receive message; note: elements are created as the msg is decoded
            msg.Recv(rank, size, MyComm);
            nrecv++;

            for (int i = 0; i < msg.Size(); i++)
            {
               const ElementRankAndAttribute &value = msg.values[i];
               Element &el = elements[msg.elements[i]];
               el.rank = value.rank;
               el.attribute = value.attribute;
            }

            // save the ranks we received from, for later use in RecvRebalanceDofs
            if (record_comm)
            {
               recv_rebalance_dofs[rank].SetNCMesh(this);
            }
         }

         if (barrier != MPI_REQUEST_NULL)
         {
            MPI_Test(&barrier, &done, MPI_STATUS_IGNORE);
         }
         else
         {
            if (RebalanceMessage::TestAllSent(send_elems))
            {
               int mpi_err = MPI_Ibarrier(MyComm, &barrier);

               MFEM_VERIFY(mpi_err == MPI_SUCCESS, "");
               MFEM_VERIFY(barrier != MPI_REQUEST_NULL, "");
            }
         }
      }

      Update();
   }

   NeighborElementRankMessage::WaitAllSent(send_ghost_ranks);

#ifdef MFEM_DEBUG
   int glob_sent, glob_recv;
   MPI_Reduce(&nsent, &glob_sent, 1, MPI_INT, MPI_SUM, 0, MyComm);
   MPI_Reduce(&nrecv, &glob_recv, 1, MPI_INT, MPI_SUM, 0, MyComm);

   if (MyRank == 0)
   {
      MFEM_ASSERT(glob_sent == glob_recv,
                  "(glob_sent, glob_recv) = ("
                  << glob_sent << ", " << glob_recv << ")");
   }
#else
   MFEM_CONTRACT_VAR(nsent);
   MFEM_CONTRACT_VAR(nrecv);
#endif
}


void ParNCMesh::SendRebalanceDofs(int old_ndofs,
                                  const Table &old_element_dofs,
                                  long old_global_offset,
                                  FiniteElementSpace *space)
{
   Array<int> dofs;
   int vdim = space->GetVDim();

   // fill messages (prepared by Rebalance) with element DOFs
   RebalanceDofMessage::Map::iterator it;
   for (it = send_rebalance_dofs.begin(); it != send_rebalance_dofs.end(); ++it)
   {
      RebalanceDofMessage &msg = it->second;
      msg.dofs.clear();
      int ne = static_cast<int>(msg.elem_ids.size());
      if (ne)
      {
         msg.dofs.reserve(old_element_dofs.RowSize(msg.elem_ids[0]) * ne * vdim);
      }
      for (int i = 0; i < ne; i++)
      {
         old_element_dofs.GetRow(msg.elem_ids[i], dofs);
         space->DofsToVDofs(dofs, old_ndofs);
         msg.dofs.insert(msg.dofs.end(), dofs.begin(), dofs.end());
      }
      msg.dof_offset = old_global_offset;
   }

   // send the DOFs to element recipients from last Rebalance()
   RebalanceDofMessage::IsendAll(send_rebalance_dofs, MyComm);
}


void ParNCMesh::RecvRebalanceDofs(Array<int> &elements, Array<long> &dofs)
{
   // receive from the same ranks as in last Rebalance()
   RebalanceDofMessage::RecvAll(recv_rebalance_dofs, MyComm);

   // count the size of the result
   int ne = 0, nd = 0;
   RebalanceDofMessage::Map::iterator it;
   for (it = recv_rebalance_dofs.begin(); it != recv_rebalance_dofs.end(); ++it)
   {
      RebalanceDofMessage &msg = it->second;
      ne += static_cast<int>(msg.elem_ids.size());
      nd += static_cast<int>(msg.dofs.size());
   }

   elements.SetSize(ne);
   dofs.SetSize(nd);

   // copy element indices and their DOFs
   ne = nd = 0;
   for (it = recv_rebalance_dofs.begin(); it != recv_rebalance_dofs.end(); ++it)
   {
      RebalanceDofMessage &msg = it->second;
      for (unsigned i = 0; i < msg.elem_ids.size(); i++)
      {
         elements[ne++] = msg.elem_ids[i];
      }
      for (unsigned i = 0; i < msg.dofs.size(); i++)
      {
         dofs[nd++] = msg.dof_offset + msg.dofs[i];
      }
   }

   RebalanceDofMessage::WaitAllSent(send_rebalance_dofs);
}


//// ElementSet ////////////////////////////////////////////////////////////////

ParNCMesh::ElementSet::ElementSet(const ElementSet &other)
   : ncmesh(other.ncmesh), include_ref_types(other.include_ref_types),
     include_ref_scales(other.include_ref_scales)
{
   other.data.Copy(data);
}

void ParNCMesh::ElementSet::WriteInt(int value)
{
   // helper to put an int to the data array
   data.Append(value & 0xff);
   data.Append((value >> 8) & 0xff);
   data.Append((value >> 16) & 0xff);
   data.Append((value >> 24) & 0xff);
}

int ParNCMesh::ElementSet::GetInt(int pos) const
{
   // helper to get an int from the data array
   return (int) data[pos] +
          ((int) data[pos+1] << 8) +
          ((int) data[pos+2] << 16) +
          ((int) data[pos+3] << 24);
}

void ParNCMesh::ElementSet::FlagElements(const Array<int> &elements, char flag)
{
   for (int i = 0; i < elements.Size(); i++)
   {
      int elem = elements[i];
      while (elem >= 0)
      {
         Element &el = ncmesh->elements[elem];
         if (el.flag == flag) { break; }
         el.flag = flag;
         elem = el.parent;
      }
   }
}

/** Return the historical split scales of a refined hex, identified by its
    NCMesh tree ID. The result packs two bits per element-local axis: 0 denotes
    1/2, 1 denotes 1/3, and 2 denotes 2/3. Only axes in ref_type are meaningful;
    code 3 is unsupported. Ghost tree messages use these codes to reconstruct
    missing branches and verify the scales of existing branches.

    RefineElement normally records the codes in Element::split_scale. Imported
    hierarchies have no such stored metadata (0xff), so recover the scales from
    surviving split nodes on the original hex edges. Check that all available
    edges in each split direction agree, and cache the edge-derived result in
    the element. This recovers metadata without refining or moving the mesh.
    The method is const on ElementSet, but can update its pointed-to NCMesh.

    Midpoint-only node history permits an immediate all-zero result. Otherwise,
    require at least one committed split node for each requested axis; missing,
    inconsistent, or unsupported historical scales cause verification failure. */
unsigned char ParNCMesh::ElementSet::GetElementSplitScaleCodes(
   int elem) const
{
   const Element &el = ncmesh->elements[elem];
   MFEM_VERIFY(el.geom == Geometry::CUBE, "Expected hexahedral ghost tree");
   if (el.split_scale != 0xff)
   {
      // Recorded codes survive later edge-node reparenting. Validate only the
      // axes actually split by this element, then use the stored metadata.
      for (int d = 0; d < 3; d++)
      {
         MFEM_VERIFY(!(el.ref_type & (1 << d)) ||
                     ((el.split_scale >> (2*d)) & 3) != 3,
                     "Unsupported historical ghost split scale");
      }
      return el.split_scale;
   }
   // With exactly midpoint node scales, every historical split has code zero;
   // no original edge-node lookup is needed, and this shortcut does not cache.
   // Nearby scales instead pass through the tolerance-based recovery below.
   bool midpoint = true;
   for (const Node &node : ncmesh->nodes)
   { midpoint &= node.GetScale() == real_t(0.5); }
   if (midpoint) { return 0; }
   // A refined element stores children instead of corners. Retrieve its
   // original corner nodes through descendants before examining its edges.
   int no[8];
   for (int v = 0; v < 8; v++) { no[v] = ncmesh->RetrieveNode(el, v); }
   unsigned char code = 0;
   for (int d = 0; d < 3; d++)
   {
      if (!(el.ref_type & (1 << d))) { continue; }
      int recovered = -1;
      // Any surviving parallel edge can supply this axis's historical scale.
      // Inspect all of them to detect inconsistent assignments.
      for (int e = 0; e < 12; e++)
      {
         const int *ev = Geometry::Constants<Geometry::CUBE>::Edges[e];
         if (GetHexEdgeSplit(no, no[ev[0]], no[ev[1]]) != d) { continue; }
         int v0 = ev[0], v1 = ev[1];
         // Order the endpoints along the element-local positive axis.
         if (HexEdgeReversed(v0, d)) { std::swap(v0, v1); }
         const int mid = ncmesh->FindMidEdgeNode(no[v0], no[v1]);
         // An unsplit edge's default 0.5 is not a historical assignment.
         if (mid < 0 || !ncmesh->nodes[mid].IsScaleSet()) { continue; }
         // Node scales use canonical endpoint order; reverse when necessary
         // to recover the element-local scale. The node need not be a midpoint.
         const real_t scale = ncmesh->GetScale(ncmesh->nodes[mid].GetScale(),
                                               no[v0] > no[v1]);
         const int c = RefinementScaleCode(scale);
         MFEM_VERIFY(c >= 0, "Unsupported ghost split scale");
         MFEM_VERIFY(recovered < 0 || recovered == c,
                     "Inconsistent historical edge scales");
         recovered = c;
      }
      MFEM_VERIFY(recovered >= 0, "Missing historical split scale");
      code |= recovered << (2*d);
   }
   // Preserve the recovered codes before subsequent refinements can reparent
   // the remaining split nodes and make edge-based recovery impossible.
   ncmesh->elements[elem].split_scale = code;
   return code;
}

void ParNCMesh::ElementSet::EncodeTree(int elem)
{
   Element &el = ncmesh->elements[elem];
   if (!el.ref_type)
   {
      // we reached a leaf, mark this as zero child mask
      data.Append(0);
   }
   else
   {
      // check which subtrees contain marked elements
      int mask = 0;
      for (int i = 0; i < 8; i++)
      {
         if (el.child[i] >= 0 && ncmesh->elements[el.child[i]].flag)
         {
            mask |= 1 << i;
         }
      }

      // write the bit mask and visit the subtrees
      data.Append(mask);
      if (include_ref_types)
      {
         data.Append(el.ref_type);
         if (include_ref_scales) { data.Append(GetElementSplitScaleCodes(elem)); }
      }

      for (int i = 0; i < 8; i++)
      {
         if (mask & (1 << i))
         {
            EncodeTree(el.child[i]);
         }
      }
   }
}

void ParNCMesh::ElementSet::Encode(const Array<int> &elements)
{
   FlagElements(elements, 1);

   // Each refinement tree that contains at least one element from the set
   // is encoded as HEADER + TREE, where HEADER is the root element number and
   // TREE is the output of EncodeTree().
   for (int i = 0; i < ncmesh->root_state.Size(); i++)
   {
      if (ncmesh->elements[i].flag)
      {
         WriteInt(i);
         EncodeTree(i);
      }
   }
   WriteInt(-1); // mark end of data

   FlagElements(elements, 0);
}

#ifdef MFEM_DEBUG
std::string ParNCMesh::ElementSet::RefPath() const
{
   std::ostringstream oss;
   for (int i = 0; i < ref_path.Size(); i++)
   {
      oss << "     elem " << ref_path[i] << " (";
      const Element &el = ncmesh->elements[ref_path[i]];
      for (int j = 0; j < GI[el.Geom()].nv; j++)
      {
         if (j) { oss << ", "; }
         oss << ncmesh->RetrieveNode(el, j);
      }
      oss << ")\n";
   }
   return oss.str();
}
#endif

void ParNCMesh::ElementSet::DecodeTree(int elem, int &pos,
                                       Array<int> &elements) const
{
#ifdef MFEM_DEBUG
   ref_path.Append(elem);
#endif
   int mask = data[pos++];
   if (!mask)
   {
      elements.Append(elem);
   }
   else
   {
      Element &el = ncmesh->elements[elem];
      if (include_ref_types)
      {
         int ref_type = data[pos++];
         const unsigned char code = include_ref_scales ? data[pos++] : 0;
         if (!el.ref_type)
         {
            Refinement ref(elem, ref_type);
            for (int d = 0; d < 3; d++)
            {
               const int c = (code >> (2*d)) & 3;
               MFEM_VERIFY(c < 3, "Invalid ghost split scale code");
               if (ref_type & (1 << d))
               { ref.s[d] = c == 0 ? real_t(0.5) : real_t(c/3.0); }
            }
            ncmesh->RefineElement(ref);
         }
         else
         {
            MFEM_VERIFY(ref_type == el.ref_type, "Inconsistent ghost split type");
            MFEM_VERIFY(!include_ref_scales ||
                        code == GetElementSplitScaleCodes(elem),
                        "Inconsistent ghost split scale");
         }
      }
      else
      {
         MFEM_ASSERT(el.ref_type != 0, "Path not found:\n"
                     << RefPath() << "     mask = " << mask);
      }

      for (int i = 0; i < 8; i++)
      {
         if (mask & (1 << i))
         {
            DecodeTree(el.child[i], pos, elements);
         }
      }
   }
#ifdef MFEM_DEBUG
   ref_path.DeleteLast();
#endif
}

void ParNCMesh::ElementSet::Decode(Array<int> &elements) const
{
   int root, pos = 0;
   while ((root = GetInt(pos)) >= 0)
   {
      pos += 4;
      DecodeTree(root, pos, elements);
   }
}

void ParNCMesh::ElementSet::Dump(std::ostream &os) const
{
   write<int>(os, data.Size());
   os.write((const char*) data.GetData(), data.Size());
}

void ParNCMesh::ElementSet::Load(std::istream &is)
{
   data.SetSize(read<int>(is));
   is.read((char*) data.GetData(), data.Size());
}


//// EncodeMeshIds/DecodeMeshIds ///////////////////////////////////////////////

void ParNCMesh::AdjustMeshIds(Array<MeshId> ids[], int rank)
{
   GetSharedVertices();
   GetSharedEdges();
   GetSharedFaces();

   if (!shared_edges.masters.Size() &&
       !shared_faces.masters.Size()) { return; }

   Array<bool> contains_rank(static_cast<int>(groups.size()));
   for (unsigned i = 0; i < groups.size(); i++)
   {
      contains_rank[i] = GroupContains(i, rank);
   }

   Array<Pair<int, int> > find_v(ids[0].Size());
   for (int i = 0; i < ids[0].Size(); i++)
   {
      find_v[i].one = ids[0][i].index;
      find_v[i].two = i;
   }
   find_v.Sort();

   // find vertices of master edges shared with 'rank', and modify their
   // MeshIds so their element/local matches the element of the master edge
   for (int i = 0; i < shared_edges.masters.Size(); i++)
   {
      const MeshId &edge_id = shared_edges.masters[i];
      if (contains_rank[entity_pmat_group[1][edge_id.index]])
      {
         int v[2], pos, k;
         GetEdgeVertices(edge_id, v);
         for (int j = 0; j < 2; j++)
         {
            if ((pos = find_v.FindSorted(Pair<int, int>(v[j], 0))) != -1)
            {
               // switch to an element/local that is safe for 'rank'
               k = find_v[pos].two;
               ChangeVertexMeshIdElement(ids[0][k], edge_id.element);
               ChangeRemainingMeshIds(ids[0], pos, find_v);
            }
         }
      }
   }

   if (!shared_faces.masters.Size()) { return; }

   Array<Pair<int, int> > find_e(ids[1].Size());
   for (int i = 0; i < ids[1].Size(); i++)
   {
      find_e[i].one = ids[1][i].index;
      find_e[i].two = i;
   }
   find_e.Sort();

   // find vertices/edges of master faces shared with 'rank', and modify their
   // MeshIds so their element/local matches the element of the master face
   for (const MeshId &face_id : shared_faces.masters)
   {
      if (contains_rank[entity_pmat_group[2][face_id.index]])
      {
         int v[4], e[4], eo[4], pos, k;
         int nfv = GetFaceVerticesEdges(face_id, v, e, eo);
         for (int j = 0; j < nfv; j++)
         {
            if ((pos = find_v.FindSorted(Pair<int, int>(v[j], 0))) != -1)
            {
               k = find_v[pos].two;
               ChangeVertexMeshIdElement(ids[0][k], face_id.element);
               ChangeRemainingMeshIds(ids[0], pos, find_v);
            }
            if ((pos = find_e.FindSorted(Pair<int, int>(e[j], 0))) != -1)
            {
               k = find_e[pos].two;
               ChangeEdgeMeshIdElement(ids[1][k], face_id.element);
               ChangeRemainingMeshIds(ids[1], pos, find_e);
            }
         }
      }
   }
}

void ParNCMesh::ChangeVertexMeshIdElement(NCMesh::MeshId &id, int elem)
{
   Element &el = elements[elem];
   MFEM_ASSERT(el.ref_type == 0, "");

   GeomInfo& gi = GI[el.Geom()];
   for (int i = 0; i < gi.nv; i++)
   {
      if (nodes[el.node[i]].vert_index == id.index)
      {
         id.local = i;
         id.element = elem;
         return;
      }
   }
   MFEM_ABORT("Vertex not found.");
}

void ParNCMesh::ChangeEdgeMeshIdElement(NCMesh::MeshId &id, int elem)
{
   Element &old = elements[id.element];
   const int *old_ev = GI[old.Geom()].edges[(int) id.local];
   Node* node = nodes.Find(old.node[old_ev[0]], old.node[old_ev[1]]);
   MFEM_ASSERT(node != NULL, "Edge not found.");

   Element &el = elements[elem];
   MFEM_ASSERT(el.ref_type == 0, "");

   GeomInfo& gi = GI[el.Geom()];
   for (int i = 0; i < gi.ne; i++)
   {
      const int* ev = gi.edges[i];
      if ((el.node[ev[0]] == node->p1 && el.node[ev[1]] == node->p2) ||
          (el.node[ev[1]] == node->p1 && el.node[ev[0]] == node->p2))
      {
         id.local = i;
         id.element = elem;
         return;
      }

   }
   MFEM_ABORT("Edge not found.");
}

void ParNCMesh::ChangeRemainingMeshIds(Array<MeshId> &ids, int pos,
                                       const Array<Pair<int, int> > &find)
{
   const MeshId &first = ids[find[pos].two];
   while (++pos < find.Size() && ids[find[pos].two].index == first.index)
   {
      MeshId &other = ids[find[pos].two];
      other.element = first.element;
      other.local = first.local;
   }
}

void ParNCMesh::EncodeMeshIds(std::ostream &os, Array<MeshId> ids[])
{
   std::map<int, int> stream_id;

   // get a list of elements involved, dump them to 'os' and create the mapping
   // element_id: (Element index -> stream ID)
   {
      Array<int> elements;
      for (int type = 0; type < 3; type++)
      {
         for (int i = 0; i < ids[type].Size(); i++)
         {
            elements.Append(ids[type][i].element);
         }
      }

      ElementSet eset(this);
      eset.Encode(elements);
      eset.Dump(os);

      Array<int> decoded;
      decoded.Reserve(elements.Size());
      eset.Decode(decoded);

      for (int i = 0; i < decoded.Size(); i++)
      {
         stream_id[decoded[i]] = i;
      }
   }

   // write the IDs as element/local pairs
   for (int type = 0; type < 3; type++)
   {
      write<int>(os, ids[type].Size());
      for (int i = 0; i < ids[type].Size(); i++)
      {
         const MeshId& id = ids[type][i];
         write<int>(os, stream_id[id.element]); // TODO: variable 1-4 bytes
         write<char>(os, id.local);
      }
   }
}

void ParNCMesh::DecodeMeshIds(std::istream &is, Array<MeshId> ids[])
{
   // read the list of elements
   ElementSet eset(this);
   eset.Load(is);

   Array<int> elems;
   eset.Decode(elems);

   // read vertex/edge/face IDs
   for (int type = 0; type < 3; type++)
   {
      int ne = read<int>(is);
      ids[type].SetSize(ne);

      for (int i = 0; i < ne; i++)
      {
         int el_num = read<int>(is);
         int elem = elems[el_num];
         Element &el = elements[elem];

         MFEM_VERIFY(!el.ref_type, "not a leaf element: " << el_num);

         MeshId &id = ids[type][i];
         id.element = elem;
         id.local = read<char>(is);

         // find vertex/edge/face index
         GeomInfo &gi = GI[el.Geom()];
         switch (type)
         {
            case 0:
            {
               id.index = nodes[el.node[(int) id.local]].vert_index;
               break;
            }
            case 1:
            {
               const int* ev = gi.edges[(int) id.local];
               Node* node = nodes.Find(el.node[ev[0]], el.node[ev[1]]);
               MFEM_ASSERT(node && node->HasEdge(), "edge not found.");
               id.index = node->edge_index;
               break;
            }
            default:
            {
               const int* fv = gi.faces[(int) id.local];
               Face* face = faces.Find(el.node[fv[0]], el.node[fv[1]],
                                       el.node[fv[2]], el.node[fv[3]]);
               MFEM_ASSERT(face, "face not found.");
               id.index = face->index;
            }
         }
      }
   }
}

void ParNCMesh::EncodeGroups(std::ostream &os, const Array<GroupId> &ids)
{
   // get a list of unique GroupIds
   std::map<GroupId, GroupId> stream_id;
   for (int i = 0; i < ids.Size(); i++)
   {
      if (i && ids[i] == ids[i-1]) { continue; }
      unsigned size = stream_id.size();
      GroupId &sid = stream_id[ids[i]];
      if (size != stream_id.size()) { sid = size; }
   }

   // write the unique groups
   write<short>(os, stream_id.size());
   for (std::map<GroupId, GroupId>::iterator
        it = stream_id.begin(); it != stream_id.end(); ++it)
   {
      write<GroupId>(os, it->second);
      if (it->first >= 0)
      {
         const CommGroup &group = groups[it->first];
         write<short>(os, group.size());
         for (unsigned i = 0; i < group.size(); i++)
         {
            write<int>(os, group[i]);
         }
      }
      else
      {
         // special "invalid" group, marks forwarded rows
         write<short>(os, -1);
      }
   }

   // write the list of all GroupIds
   write<int>(os, ids.Size());
   for (int i = 0; i < ids.Size(); i++)
   {
      write<GroupId>(os, stream_id[ids[i]]);
   }
}

void ParNCMesh::DecodeGroups(std::istream &is, Array<GroupId> &ids)
{
   int ngroups = read<short>(is);
   Array<GroupId> sgroups(ngroups);

   // read stream groups, convert to our groups
   CommGroup ranks;
   ranks.reserve(128);
   for (int i = 0; i < ngroups; i++)
   {
      int id = read<GroupId>(is);
      int size = read<short>(is);
      if (size >= 0)
      {
         ranks.resize(size);
         for (int ii = 0; ii < size; ii++)
         {
            ranks[ii] = read<int>(is);
         }
         sgroups[id] = GetGroupId(ranks);
      }
      else
      {
         sgroups[id] = -1; // forwarded
      }
   }

   // read the list of IDs
   ids.SetSize(read<int>(is));
   for (int i = 0; i < ids.Size(); i++)
   {
      ids[i] = sgroups[read<GroupId>(is)];
   }
}


//// Messages //////////////////////////////////////////////////////////////////

template<class ValueType, bool RefTypes, int Tag>
void ParNCMesh::ElementValueMessage<ValueType, RefTypes, Tag>::Encode(int)
{
   std::ostringstream ostream;

   Array<int> tmp_elements;
   tmp_elements.MakeRef(elements.data(), static_cast<int>(elements.size()));

   ElementSet eset(pncmesh, RefTypes);
   eset.Encode(tmp_elements);
   eset.Dump(ostream);

   // decode the element set to obtain a local numbering of elements
   Array<int> decoded;
   decoded.Reserve(tmp_elements.Size());
   eset.Decode(decoded);

   std::map<int, int> element_index;
   for (int i = 0; i < decoded.Size(); i++)
   {
      element_index[decoded[i]] = i;
   }

   write<int>(ostream, static_cast<int>(values.size()));
   MFEM_ASSERT(elements.size() == values.size(), "");

   for (unsigned i = 0; i < values.size(); i++)
   {
      write<int>(ostream, element_index[elements[i]]); // element number
      write<ValueType>(ostream, values[i]);
   }

   ostream.str().swap(data);
}

template<class ValueType, bool RefTypes, int Tag>
void ParNCMesh::ElementValueMessage<ValueType, RefTypes, Tag>::Decode(int)
{
   std::istringstream istream(data);

   ElementSet eset(pncmesh, RefTypes);
   eset.Load(istream);

   Array<int> tmp_elements;
   eset.Decode(tmp_elements);

   int* el = tmp_elements.GetData();
   elements.assign(el, el + tmp_elements.Size());
   values.resize(elements.size());

   int count = read<int>(istream);
   for (int i = 0; i < count; i++)
   {
      int index = read<int>(istream);
      MFEM_ASSERT(index >= 0 && (size_t) index < values.size(), "");
      values[index] = read<ValueType>(istream);
   }

   // no longer need the raw data
   data.clear();
}

void ParNCMesh::RebalanceDofMessage::SetElements(const Array<int> &elems,
                                                 NCMesh *ncmesh)
{
   eset.SetNCMesh(ncmesh);
   eset.Encode(elems);

   Array<int> decoded;
   decoded.Reserve(elems.Size());
   eset.Decode(decoded);

   elem_ids.resize(decoded.Size());
   for (int i = 0; i < decoded.Size(); i++)
   {
      elem_ids[i] = eset.GetNCMesh()->elements[decoded[i]].index;
   }
}

static void write_dofs(std::ostream &os, const std::vector<int> &dofs)
{
   write<int>(os, static_cast<int>(dofs.size()));
   // TODO: we should compress the ints, mostly they are contiguous ranges
   os.write((const char*) dofs.data(), dofs.size() * sizeof(int));
}

static void read_dofs(std::istream &is, std::vector<int> &dofs)
{
   dofs.resize(read<int>(is));
   is.read((char*) dofs.data(), dofs.size() * sizeof(int));
}

void ParNCMesh::RebalanceDofMessage::Encode(int)
{
   std::ostringstream stream;

   eset.Dump(stream);
   write<long>(stream, dof_offset);
   write_dofs(stream, dofs);

   stream.str().swap(data);
}

void ParNCMesh::RebalanceDofMessage::Decode(int)
{
   std::istringstream stream(data);

   eset.Load(stream);
   dof_offset = read<long>(stream);
   read_dofs(stream, dofs);

   data.clear();

   Array<int> elems;
   eset.Decode(elems);

   elem_ids.resize(elems.Size());
   for (int i = 0; i < elems.Size(); i++)
   {
      elem_ids[i] = eset.GetNCMesh()->elements[elems[i]].index;
   }
}


//// Utility ///////////////////////////////////////////////////////////////////

void ParNCMesh::GetDebugMesh(Mesh &debug_mesh) const
{
   // create a serial NCMesh containing all our elements (ghosts and all)
   NCMesh* copy = new NCMesh(*this);

   Array<int> &cle = copy->leaf_elements;
   for (int i = 0; i < cle.Size(); i++)
   {
      Element &el = copy->elements[cle[i]];
      el.attribute = el.rank + 1;
   }

   debug_mesh.InitFromNCMesh(*copy);
   debug_mesh.SetAttributes();
   debug_mesh.ncmesh = copy;
}

void ParNCMesh::Trim()
{
   NCMesh::Trim();

   shared_vertices.Clear();
   shared_edges.Clear();
   shared_faces.Clear();

   for (int i = 0; i < 3; i++)
   {
      entity_owner[i].DeleteAll();
      entity_pmat_group[i].DeleteAll();
      entity_index_rank[i].DeleteAll();
   }

   send_rebalance_dofs.clear();
   recv_rebalance_dofs.clear();

   old_index_or_rank.DeleteAll();

   ClearAuxPM();
}

std::size_t ParNCMesh::RebalanceDofMessage::MemoryUsage() const
{
   return (elem_ids.capacity() + dofs.capacity()) * sizeof(int);
}

template<typename K, typename V>
static std::size_t map_memory_usage(const std::map<K, V> &map)
{
   std::size_t result = 0;
   for (typename std::map<K, V>::const_iterator
        it = map.begin(); it != map.end(); ++it)
   {
      result += it->second.MemoryUsage();
      result += sizeof(std::pair<K, V>) + 3*sizeof(void*) + sizeof(bool);
   }
   return result;
}

std::size_t ParNCMesh::GroupsMemoryUsage() const
{
   std::size_t groups_size = groups.capacity() * sizeof(CommGroup);
   for (unsigned i = 0; i < groups.size(); i++)
   {
      groups_size += groups[i].capacity() * sizeof(int);
   }
   const int approx_node_size =
      sizeof(std::pair<CommGroup, GroupId>) + 3*sizeof(void*) + sizeof(bool);
   return groups_size + group_id.size() * approx_node_size;
}

template<typename Type, int Size>
static std::size_t arrays_memory_usage(const Array<Type> (&arrays)[Size])
{
   std::size_t total = 0;
   for (int i = 0; i < Size; i++)
   {
      total += arrays[i].MemoryUsage();
   }
   return total;
}

std::size_t ParNCMesh::MemoryUsage(bool with_base) const
{
   return (with_base ? NCMesh::MemoryUsage() : 0) +
          GroupsMemoryUsage() +
          arrays_memory_usage(entity_owner) +
          arrays_memory_usage(entity_pmat_group) +
          arrays_memory_usage(entity_conf_group) +
          arrays_memory_usage(entity_elem_local) +
          shared_vertices.MemoryUsage() +
          shared_edges.MemoryUsage() +
          shared_faces.MemoryUsage() +
          face_orient.MemoryUsage() +
          element_type.MemoryUsage() +
          ghost_layer.MemoryUsage() +
          boundary_layer.MemoryUsage() +
          tmp_owner.MemoryUsage() +
          tmp_shared_flag.MemoryUsage() +
          arrays_memory_usage(entity_index_rank) +
          tmp_neighbors.MemoryUsage() +
          map_memory_usage(send_rebalance_dofs) +
          map_memory_usage(recv_rebalance_dofs) +
          old_index_or_rank.MemoryUsage() +
          aux_pm_store.MemoryUsage() +
          sizeof(ParNCMesh) - sizeof(NCMesh);
}

int ParNCMesh::PrintMemoryDetail(bool with_base) const
{
   if (with_base) { NCMesh::PrintMemoryDetail(); }

   mfem::out << GroupsMemoryUsage() << " groups\n"
             << arrays_memory_usage(entity_owner) << " entity_owner\n"
             << arrays_memory_usage(entity_pmat_group) << " entity_pmat_group\n"
             << arrays_memory_usage(entity_conf_group) << " entity_conf_group\n"
             << arrays_memory_usage(entity_elem_local) << " entity_elem_local\n"
             << shared_vertices.MemoryUsage() << " shared_vertices\n"
             << shared_edges.MemoryUsage() << " shared_edges\n"
             << shared_faces.MemoryUsage() << " shared_faces\n"
             << face_orient.MemoryUsage() << " face_orient\n"
             << element_type.MemoryUsage() << " element_type\n"
             << ghost_layer.MemoryUsage() << " ghost_layer\n"
             << boundary_layer.MemoryUsage() << " boundary_layer\n"
             << tmp_owner.MemoryUsage() << " tmp_owner\n"
             << tmp_shared_flag.MemoryUsage() << " tmp_shared_flag\n"
             << arrays_memory_usage(entity_index_rank) << " entity_index_rank\n"
             << tmp_neighbors.MemoryUsage() << " tmp_neighbors\n"
             << map_memory_usage(send_rebalance_dofs) << " send_rebalance_dofs\n"
             << map_memory_usage(recv_rebalance_dofs) << " recv_rebalance_dofs\n"
             << old_index_or_rank.MemoryUsage() << " old_index_or_rank\n"
             << aux_pm_store.MemoryUsage() << " aux_pm_store\n"
             << sizeof(ParNCMesh) - sizeof(NCMesh) << " ParNCMesh" << std::endl;

   return leaf_elements.Size();
}

void ParNCMesh::GetGhostElements(Array<int> & gelem)
{
   gelem.SetSize(NGhostElements);

   for (int g=0; g<NGhostElements; ++g)
   {
      // This is an index in NCMesh::elements, an array of all elements, cf.
      // NCMesh::OnMeshUpdated.
      gelem[g] = leaf_elements[NElements + g];
   }
}

// Note that this function is modeled after ParNCMesh::Refine().
void ParNCMesh::CommunicateGhostData(
   const Array<VarOrderElemInfo> & sendData, Array<VarOrderElemInfo> & recvData)
{
   recvData.SetSize(0);

   if (NRanks == 1) { return; }

   NeighborPRefinementMessage::Map send_ref;

   // create refinement messages to all neighbors (NOTE: some may be empty)
   Array<int> neighbors;
   NeighborProcessors(neighbors);
   for (int i = 0; i < neighbors.Size(); i++)
   {
      send_ref[neighbors[i]].SetNCMesh(this);
   }

   // populate messages: all refinements that occur next to the processor
   // boundary need to be sent to the adjoining neighbors so they can keep
   // their ghost layer up to date
   Array<int> ranks;
   ranks.Reserve(64);
   for (int i = 0; i < sendData.Size(); i++)
   {
      MFEM_ASSERT(sendData[i].element < (unsigned int) NElements, "");
      const int elem = leaf_elements[sendData[i].element];
      ElementNeighborProcessors(elem, ranks);
      for (int j = 0; j < ranks.Size(); j++)
      {
         send_ref[ranks[j]].AddRefinement(elem, sendData[i].order);
      }
   }

   // send the messages (overlap with local refinements)
   NeighborPRefinementMessage::IsendAll(send_ref, MyComm);

   // receive (ghost layer) refinements from all neighbors
   for (int j = 0; j < neighbors.Size(); j++)
   {
      int rank, size;
      NeighborPRefinementMessage::Probe(rank, size, MyComm);

      NeighborPRefinementMessage msg;
      msg.SetNCMesh(this);
      msg.Recv(rank, size, MyComm);

      // Get the ghost refinement data
      const int os = recvData.Size();
      recvData.SetSize(os + msg.Size());
      for (int i = 0; i < msg.Size(); i++)
      {
         recvData[os + i].element = msg.elements[i];
         recvData[os + i].order = msg.values[i];
      }
   }

   // make sure we can delete the send buffers
   NeighborPRefinementMessage::WaitAllSent(send_ref);
}

} // namespace mfem

#endif // MFEM_USE_MPI
