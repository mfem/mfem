#ifndef SEC73_SAVED_RHS_HPP
#define SEC73_SAVED_RHS_HPP

#include "sec73_pcg.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace sec73
{
namespace fs = std::filesystem;
using Word = std::uint64_t;
constexpr int draws = 4;
constexpr Word seed = 202612220073ULL;
constexpr Word fnv_offset = 14695981039346656037ULL;
using Loads = std::array<mfem::Vector, draws>;
using Fingerprints = std::array<Word, draws>;

inline void Require(bool condition, const char *message)
{
   int ok = condition;
   MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   if (!ok) { throw std::runtime_error(message); }
}

inline Word Hash(const void *data, std::size_t bytes, Word hash = fnv_offset)
{
   const auto *buffer = static_cast<const unsigned char *>(data);
   for (std::size_t index = 0; index < bytes; ++index) { hash = (hash ^ buffer[index]) * 1099511628211ULL; }
   return hash;
}

inline Word DrawId(int order, int block, int slot)
{
   return (Word{1} << 56) | (Word(order) << 48) | (Word(block) << 2) | Word(slot);
}

inline std::size_t Bytes(const mfem::Vector &load) { return load.Size() * sizeof(double); }

using Header = std::array<Word, 11>;
inline Header Layout(mfem::ParFiniteElementSpace &space, int cells, int order, int block)
{
   Word layout = fnv_offset;
   mfem::Array<int> dofs;
   mfem::Vector center(3);
   bool slab = true;
   for (int element = 0; element < space.GetNE(); ++element)
   {
      space.GetParMesh()->GetElementCenter(element, center);
      slab &= (center(0) < 0.5 ? 0 : 1) == space.GetMyRank();
      layout = Hash(center.HostRead(), Bytes(center), layout);
      space.GetElementDofs(element, dofs);
      for (int dof : dofs)
      {
         const Word global = space.GetGlobalTDofNumber(dof);
         layout = Hash(&global, sizeof(global), layout);
      }
   }
   const int side = cells * order + 1;
   Require(slab && 2 * space.GetNE() == cells*cells*cells &&
           space.GlobalTrueVSize() == side*side*side, "Unexpected partition or true-DOF space.");
   return {0x5337335248530001ULL, Word(cells), Word(order), Word(block), seed,
           Word(space.GetNRanks()), Word(space.GetMyRank()), Word(space.GlobalTrueVSize()),
           Word(space.GetMyTDofOffset()), Word(space.GetTrueVSize()), layout};
}

inline bool Read(const fs::path &path, const Header &expected, Loads &loads, Fingerprints &hashes, int order, int block)
{
   std::ifstream input(path, std::ios::binary);
   Header header{};
   input.read(reinterpret_cast<char *>(header.data()), sizeof(header));
   if (!input || header != expected) { return false; }
   for (int slot = 0; slot < draws; ++slot)
   {
      Word record[2]{};
      input.read(reinterpret_cast<char *>(record), sizeof(record));
      auto &load = loads[slot];
      load.SetSize(static_cast<int>(expected[9]));
      input.read(reinterpret_cast<char *>(load.HostWrite()), Bytes(load));
      if (!input || record[0] != DrawId(order, block, slot) || load.CheckFinite()) { return false; }
      hashes[slot] = Hash(load.HostRead(), Bytes(load));
      if (hashes[slot] != record[1]) { return false; }
   }
   return input.peek() == std::char_traits<char>::eof() && !input.bad();
}

inline const char *Status(hybrid::Sec73PCGStatus status)
{
   using Code = hybrid::Sec73PCGStatus;
   switch (status)
   {
      case Code::Converged: return "converged";
      case Code::IterationLimit: return "iteration-limit";
      case Code::Nonfinite: return "nonfinite";
      case Code::NonpositiveCurvature: return "nonpositive-curvature";
      case Code::NonpositivePreconditioner: return "nonpositive-preconditioner";
   }
   throw std::logic_error("Unknown PCG status.");
}
}

#endif
