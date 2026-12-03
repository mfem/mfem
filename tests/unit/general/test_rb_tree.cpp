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

#include "general/rb_tree.hpp"
#include "general/internal/reusable_storage.hpp"

#include <algorithm>
#include <iterator>
#include <limits>
#include <random>
#include <set>
#include <vector>

using namespace mfem;

/// test fixture for RBTree
struct RBTreeFixture : internal::RBTree<RBTreeFixture>
{
   struct Node
   {
      enum Flags
      {
         // used for red-black tree balancing, internal
         RED_COLOR = 1 << 0,
         VALID = 1 << 1,
         NONE = 0,
      };
      // 0 is null, i>0 refers to nodes[i-1]
      size_t parent = 0;
      size_t child[2] = {0, 0};
      ptrdiff_t offset;
      Flags flag = Flags::NONE;

      bool IsValid() const { return flag & VALID; }
      void SetValid() { flag = static_cast<Flags>(flag | VALID); }
      void SetInvalid() { flag = static_cast<Flags>(flag & ~VALID); }
      void SetBlack() { flag = static_cast<Flags>(flag & ~RED_COLOR); }
      void SetRed() { flag = static_cast<Flags>(flag | RED_COLOR); }
      void CopyColor(const Node &o)
      {
         flag = static_cast<Flags>((flag & ~RED_COLOR) | (o.flag & RED_COLOR));
      }

      bool IsRed() const { return flag & RED_COLOR; }
   };

   internal::ReusableStorage<Node> nodes;
   size_t root = 0;

   using internal::RBTree<RBTreeFixture>::Insert;
   using internal::RBTree<RBTreeFixture>::Erase;
   using internal::RBTree<RBTreeFixture>::First;
   using internal::RBTree<RBTreeFixture>::FindBounds;
   using internal::RBTree<RBTreeFixture>::Visit;
   using internal::RBTree<RBTreeFixture>::Next;

   Node &GetNode(size_t curr) { return nodes.Get(curr); }
   const Node &GetNode(size_t curr) const { return nodes.Get(curr); }

   auto CompareNodes(size_t a, size_t b) const
   {
      auto &na = GetNode(a);
      auto &nb = GetNode(b);
      return nb.offset - na.offset;
   }

   void InsertDuplicate(size_t a, size_t b) { nodes.Erase(b); }

   size_t AddNode(ptrdiff_t val)
   {
      auto idx = nodes.CreateNext();
      auto &n = nodes.Get(idx);
      n.offset = val;
      return Insert(root, idx);
   }

   void EraseNode(size_t idx)
   {
      Erase(root, idx);
      nodes.Erase(idx);
   }

   // for debugging, prints out a graphviz dot file
   void PrintTree(std::ostream& os = std::cout) const
   {
      os << "strict digraph {" << std::endl;
      Visit(root, [](size_t) { return true; }, [](size_t) { return true; },
      [&](size_t idx)
      {
         REQUIRE(idx != 0);
         auto &node = GetNode(idx);
         if (node.IsRed())
         {
            os << node.offset << " [color=\"red\"];" << std::endl;
         }
         else
         {
            os << node.offset << " [color=\"black\"];" << std::endl;
         }
         for (int i = 0; i < 2; ++i)
         {
            if (node.child[i])
            {
               auto &child = GetNode(node.child[i]);
               os << node.offset << " -> ";
               os << child.offset << ";" << std::endl;
               os << child.offset << " -> " << node.offset << " [color=\"blue\"];" <<
                  std::endl;
            }
            else
            {
               os << "NULL_" << node.offset << "_" << i << " [shape=point];"
                  << std::endl;
               os << node.offset << " -> ";
               os << "NULL_" << node.offset << "_" << i << ";" << std::endl;
            }
         }
         return false;
      });
      os << "}" << std::endl;
   }

   void ValidateSubtree(
      size_t parent, size_t idx, size_t num_black,
      ptrdiff_t min_value = std::numeric_limits<ptrdiff_t>::min(),
      ptrdiff_t max_value = std::numeric_limits<ptrdiff_t>::max()) const
   {
      if (!idx)
      {
         REQUIRE(num_black == 0);
         return;
      }
      auto& n = GetNode(idx);
      REQUIRE(n.parent == parent);
      if (n.IsRed())
      {
         // red nodes cannot have red children
         if (n.child[0])
         {
            auto& child = GetNode(n.child[0]);
            REQUIRE(!child.IsRed());
         }
         if (n.child[1])
         {
            auto& child = GetNode(n.child[1]);
            REQUIRE(!child.IsRed());
         }
      }
      else
      {
         --num_black;
      }
      // make sure tree is a BSP
      REQUIRE(n.offset >= min_value);
      REQUIRE(n.offset <= max_value);
      ValidateSubtree(idx, n.child[0], num_black, min_value, n.offset - 1);
      ValidateSubtree(idx, n.child[1], num_black, n.offset + 1, max_value);
   }

   void ValidateTree() const
   {
      if (root)
      {
         size_t num_black = 0;
         // traverse down all left paths, count number of black nodes we passed
         // through
         Visit(root, [](size_t) { return true; }, [](size_t) { return false; },
         [&](size_t idx)
         {
            REQUIRE(idx != 0);
            auto &n = GetNode(idx);
            if (!n.IsRed())
            {
               ++num_black;
            }
            return false;
         });
         // now do a full tree traversal and validate all invariants
         ValidateSubtree(0, root, num_black);
      }
   }

   size_t Find(ptrdiff_t value) const
   {
      const auto bounds = FindBounds(root, [value](const Node &node)
      {
         return value < node.offset;
      });
      return bounds.first && GetNode(bounds.first).offset == value ?
             bounds.first : 0;
   }

};

TEST_CASE("RB Tree Next", "[RB Tree]")
{
   constexpr size_t num = 100;
   std::vector<size_t> vals(num);
   for (size_t i = 0; i < num; ++i)
   {
      vals[i] = i;
   }
   std::minstd_rand engine(12345);
   std::shuffle(vals.begin(), vals.end(), engine);

   RBTreeFixture tree;
   for (size_t i = 0; i < num; ++i)
   {
      REQUIRE(tree.AddNode(vals[i]) == i + 1);
   }
   tree.ValidateTree();
   for (size_t i = 0; i < num; ++i)
   {
      auto next = tree.Next(i + 1);
      if (vals[i] + 1 == num)
      {
         // largest value has no successor
         REQUIRE(next == 0);
      }
      else
      {
         REQUIRE(tree.GetNode(next).offset == static_cast<ptrdiff_t>(vals[i] + 1));
      }
   }
}

TEST_CASE("RB Tree Erase", "[RB Tree]")
{
   // special configurations of Erase to test
   SECTION("Erase black two children")
   {
      RBTreeFixture tree;
      for (int i = 0; i < 10; i += 2)
      {
         tree.AddNode(i);
      }
      for (int i = 1; i < 10; i += 2)
      {
         tree.AddNode(i);
      }
      tree.ValidateTree();
      auto idx = tree.Find(4);
      REQUIRE(idx != 0);
      tree.EraseNode(idx);
      for (int i = 0; i < 10; ++i)
      {
         idx = tree.Find(i);
         if (i == 4)
         {
            REQUIRE(idx == 0);
         }
         else
         {
            REQUIRE(idx != 0);
         }
      }
   }
   SECTION("Erase single child right")
   {
      RBTreeFixture tree;
      for (int i = 0; i < 10; i += 2)
      {
         tree.AddNode(i);
      }
      for (int i = 1; i < 10; i += 2)
      {
         tree.AddNode(i);
      }
      tree.ValidateTree();
      auto idx = tree.Find(0);
      REQUIRE(idx != 0);
      tree.EraseNode(idx);
      for (int i = 0; i < 10; ++i)
      {
         idx = tree.Find(i);
         if (i == 0)
         {
            REQUIRE(idx == 0);
         }
         else
         {
            REQUIRE(idx != 0);
         }
      }
   }
   SECTION("Erase single child left")
   {
      RBTreeFixture tree;
      for (int i = 0; i < 10; i += 2)
      {
         tree.AddNode(2 * i);
      }
      for (int i = 1; i < 10; i += 2)
      {
         tree.AddNode(2 * i);
      }
      tree.AddNode(17);
      tree.ValidateTree();
      auto idx = tree.Find(17);
      REQUIRE(idx != 0);
      tree.EraseNode(idx);
      for (int i = 0; i < 10; ++i)
      {
         idx = tree.Find(2 * i);
         REQUIRE(idx != 0);
      }
      idx = tree.Find(17);
      REQUIRE(idx == 0);
   }
}

TEST_CASE("RB Tree", "[RB Tree]")
{
   RBTreeFixture tree;
   std::set<ptrdiff_t> values;

   std::minstd_rand engine(12345);
   std::uniform_int_distribution<int> operation(0, 2);
   std::uniform_int_distribution<ptrdiff_t> value_distr(0, 2000);
   for (int i = 0; i < 1000; ++i)
   {
      int op = 0;
      if (values.size())
      {
         op = operation(engine);
      }
      if (op < 2)
      {
         // random insert, possibly a duplicate value
         ptrdiff_t v = value_distr(engine);
         tree.AddNode(v);
         values.emplace(v);
         tree.ValidateTree();
         // ensure v is in tree
         REQUIRE(tree.Find(v) != 0);
      }
      else
      {
         // random erase, not uniformly distributed
         ptrdiff_t v = value_distr(engine);
         auto iter = values.upper_bound(v);
         if (iter != values.begin())
         {
            --iter;
         }
         // iter points to first value < v (if any), otherwise values.begin()
         v = *iter;
         values.erase(iter);
         auto node = tree.Find(v);
         REQUIRE(node != 0);
         tree.EraseNode(node);
         tree.ValidateTree();
         // ensure v is not in tree
         REQUIRE(tree.Find(v) == 0);
      }
   }
   for (int i = 0; i < 1000; ++i)
   {
      int op = 0;
      if (values.size())
      {
         op = operation(engine);
      }
      if (op < 1)
      {
         // random insert, possibly a duplicate value
         ptrdiff_t v = value_distr(engine);
         tree.AddNode(v);
         values.emplace(v);
         tree.ValidateTree();
         // ensure v is in tree
         REQUIRE(tree.Find(v) != 0);
      }
      else
      {
         // random erase, not uniformly distributed
         ptrdiff_t v = value_distr(engine);
         auto iter = values.upper_bound(v);
         if (iter != values.begin())
         {
            --iter;
         }
         // iter points to first value < v (if any), otherwise values.begin()
         v = *iter;
         values.erase(iter);
         auto node = tree.Find(v);
         REQUIRE(node != 0);
         tree.EraseNode(node);
         tree.ValidateTree();
         // ensure v is not in tree
         REQUIRE(tree.Find(v) == 0);
      }
   }
   // now erase everything
   for (auto &v : values)
   {
      auto node = tree.Find(v);
      REQUIRE(node != 0);
      tree.EraseNode(node);
      tree.ValidateTree();
      // ensure v is not in tree
      REQUIRE(tree.Find(v) == 0);
   }
}

TEST_CASE("RB Tree partition bounds", "[RB Tree]")
{
   RBTreeFixture tree;
   std::vector<ptrdiff_t> values{-5, 0, 3, 20, 101};
   for (auto value : {20, -5, 101, 3, 0}) { tree.AddNode(value); }
   const RBTreeFixture &const_tree = tree;
   for (ptrdiff_t value : {-100, -5, -4, 0, 1, 3, 4, 19, 20, 21, 101, 102})
   {
      for (bool inclusive : {false, true})
      {
         auto bounds = const_tree.FindBounds(
                          tree.root, [&](const RBTreeFixture::Node &node)
         {
            auto key = node.offset;
            return inclusive ? value < key : value <= key;
         });
         auto after = inclusive ?
                      std::upper_bound(values.begin(), values.end(), value) :
                      std::lower_bound(values.begin(), values.end(), value);
         if (after == values.begin()) { REQUIRE(bounds.first == 0); }
         else
         {
            REQUIRE(bounds.first != 0);
            REQUIRE(const_tree.GetNode(bounds.first).offset ==
                    *std::prev(after));
         }
         if (after == values.end()) { REQUIRE(bounds.second == 0); }
         else
         {
            REQUIRE(bounds.second != 0);
            REQUIRE(const_tree.GetNode(bounds.second).offset == *after);
         }
      }
   }
   auto empty = const_tree.FindBounds(0, [](const RBTreeFixture::Node &)
   {
      FAIL("Empty trees must not invoke the predicate");
      return false;
   });
   REQUIRE(empty.first == 0);
   REQUIRE(empty.second == 0);

   // Searching a subtree must not return bounds from its ancestors.
   auto root = tree.GetNode(tree.root).child[0];
   std::vector<ptrdiff_t> subtree;
   tree.Visit(root, [](size_t) { return true; }, [](size_t) { return true; },
   [&](size_t idx)
   {
      subtree.push_back(tree.GetNode(idx).offset);
      return false;
   });
   REQUIRE_FALSE(subtree.empty());
   auto bounds = const_tree.FindBounds(root,
                                       [](const RBTreeFixture::Node &)
   {
      return false;
   });
   REQUIRE(bounds.second == 0);
   REQUIRE(const_tree.GetNode(bounds.first).offset ==
           *std::max_element(subtree.begin(), subtree.end()));
}
