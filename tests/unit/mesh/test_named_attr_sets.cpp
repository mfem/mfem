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
#include <utility>

namespace mfem
{

Mesh CreateMesh()
{
   // Create simple cartesian mesh with two domains
   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   mesh.GetElement(2)->SetAttribute(2);
   mesh.GetElement(7)->SetAttribute(2);
   mesh.GetElement(8)->SetAttribute(2);
   mesh.GetElement(13)->SetAttribute(2);

   return mesh;
}

void CreateNCMesh(Mesh &mesh)
{
   Array<int> ref(4);
   ref[0] = 2; ref[1] = 7; ref[2] = 8; ref[3] = 13;

   mesh.EnsureNCMesh();
   mesh.GeneralRefinement(ref);
}

Mesh CreateNCMesh()
{
   Mesh mesh = CreateMesh();
   CreateNCMesh(mesh);
   return mesh;
}

void CreateNamedSets(Mesh &mesh)
{
   AttributeSets &attr_sets = mesh.attribute_sets;
   AttributeSets &bdr_attr_sets = mesh.bdr_attribute_sets;

   // Assign named attribute sets
   attr_sets.CreateAttributeSet("Frame");
   attr_sets.AddToAttributeSet("Frame", 1);
   attr_sets.CreateAttributeSet("Core");
   attr_sets.AddToAttributeSet("Core", 2);

   // Assign named boundary attribute sets
   bdr_attr_sets.CreateAttributeSet("Bottom");
   bdr_attr_sets.AddToAttributeSet("Bottom", 1);
   bdr_attr_sets.CreateAttributeSet("Top");
   bdr_attr_sets.AddToAttributeSet("Top", 3);
   bdr_attr_sets.CreateAttributeSet("Left");
   bdr_attr_sets.AddToAttributeSet("Left", 4);
   bdr_attr_sets.CreateAttributeSet("Right");
   bdr_attr_sets.AddToAttributeSet("Right", 2);
}

TEST_CASE("Named Attribute Sets in Mesh",
          "[Mesh]"
          "[NCMesh]")
{
   Mesh mesh = CreateMesh();

   // Define named attribute sets
   CreateNamedSets(mesh);

   AttributeSets &attr_sets = mesh.attribute_sets;
   AttributeSets &bdr_attr_sets = mesh.bdr_attribute_sets;

   // Copy the mesh and confirm that the sets copied correctly
   Mesh mesh_copy(mesh);

   REQUIRE(attr_sets.attr_sets == mesh_copy.attribute_sets.attr_sets);
   REQUIRE(bdr_attr_sets.attr_sets == mesh_copy.bdr_attribute_sets.attr_sets);

   // Save/Load the mesh and confirm the sets copied correctly
   std::ostringstream oss;
   mesh.Print(oss);

   std::istringstream iss(oss.str());
   Mesh mesh_load(iss);

   REQUIRE(attr_sets.attr_sets == mesh_load.attribute_sets.attr_sets);
   REQUIRE(bdr_attr_sets.attr_sets ==
           mesh_load.bdr_attribute_sets.attr_sets);

   // Create a non-conforming mesh and confirm that the sets are still there
   CreateNCMesh(mesh_copy);

   REQUIRE(attr_sets.attr_sets == mesh_copy.attribute_sets.attr_sets);
   REQUIRE(bdr_attr_sets.attr_sets == mesh_copy.bdr_attribute_sets.attr_sets);

   // Copy the non-conforming mesh and confirm the sets copied correctly
   Mesh ncmesh_copy(mesh_copy);

   REQUIRE(attr_sets.attr_sets == ncmesh_copy.attribute_sets.attr_sets);
   REQUIRE(bdr_attr_sets.attr_sets == ncmesh_copy.bdr_attribute_sets.attr_sets);
}

TEST_CASE("Deleted NC named sets stay deleted after refinement", "[NCMesh]")
{
   Mesh source = CreateNCMesh();
   source.attribute_sets.CreateAttributeSet("TemporaryDomain");
   source.attribute_sets.AddToAttributeSet("TemporaryDomain", 1);
   source.bdr_attribute_sets.CreateAttributeSet("TemporaryBoundary");
   source.bdr_attribute_sets.AddToAttributeSet("TemporaryBoundary", 1);

   std::ostringstream output;
   source.Print(output);
   std::istringstream input(output.str());
   Mesh loaded(input);
   loaded.attribute_sets.DeleteAttributeSet("TemporaryDomain");
   loaded.bdr_attribute_sets.DeleteAttributeSet("TemporaryBoundary");

   Array<int> refinements(1);
   refinements[0] = 0;
   loaded.GeneralRefinement(refinements);

   REQUIRE_FALSE(loaded.attribute_sets.SetsExist());
   REQUIRE_FALSE(loaded.bdr_attribute_sets.SetsExist());
   std::ostringstream refined_output;
   loaded.Print(refined_output);
   REQUIRE(refined_output.str().find("MFEM NC mesh v1.0") == 0);
}

TEST_CASE("NC submesh prints its named sets", "[NCMesh][SubMesh]")
{
   Mesh parent = CreateNCMesh();
   Array<int> selected(1);
   selected[0] = 1;
   SubMesh submesh = SubMesh::CreateFromDomain(parent, selected);
   submesh.attribute_sets.CreateAttributeSet("Subdomain");
   submesh.attribute_sets.AddToAttributeSet("Subdomain", 1);

   std::ostringstream output;
   submesh.Print(output);
   REQUIRE(output.str().find("MFEM NC mesh v1.2") == 0);
   REQUIRE(output.str().find("Subdomain") != std::string::npos);
}

#ifdef MFEM_USE_MPI

TEST_CASE("Named Attribute Sets in ParMesh",
          "[Parallel]""[ParMesh]"
          "[ParNCMesh]")
{
   Mesh mesh = CreateMesh();

   // Define named sets in serial (or parallel)
   bool def_ser = GENERATE(false, true);

   if (def_ser)
   {
      // Define named attribute sets
      CreateNamedSets(mesh);
   }

   ParMesh pmesh(MPI_COMM_WORLD, mesh);
   mesh.Clear();

   if (!def_ser)
   {
      // Define named attribute sets
      CreateNamedSets(pmesh);
   }

   AttributeSets &attr_sets = pmesh.attribute_sets;
   AttributeSets &bdr_attr_sets = pmesh.bdr_attribute_sets;

   // Copy the mesh and confirm that the sets copied correctly
   ParMesh pmesh_copy(pmesh);

   REQUIRE(attr_sets.attr_sets == pmesh_copy.attribute_sets.attr_sets);
   REQUIRE(bdr_attr_sets.attr_sets == pmesh_copy.bdr_attribute_sets.attr_sets);

   // Save/Load the mesh and confirm the sets copied correctly
   std::ostringstream oss;
   pmesh.ParPrint(oss);
   REQUIRE(oss.str().find("MFEM mesh v1.3") == 0);
   REQUIRE(oss.str().find("\nattribute_sets\n") != std::string::npos);
   REQUIRE(oss.str().find("\nbdr_attribute_sets\n") !=
           std::string::npos);
   REQUIRE(oss.str().find("\"Frame\"\n1\n") != std::string::npos);

   std::istringstream iss(oss.str());
   ParMesh pmesh_load(MPI_COMM_WORLD, iss);

   REQUIRE(attr_sets.attr_sets == pmesh_load.attribute_sets.attr_sets);
   REQUIRE(bdr_attr_sets.attr_sets ==
           pmesh_load.bdr_attribute_sets.attr_sets);
}

#endif // MFEM_USE_MPI

TEST_CASE("Named Attribute Sets in NCMesh",
          "[NCMesh]")
{
   Mesh ncmesh = CreateNCMesh();

   // Define named attribute sets
   CreateNamedSets(ncmesh);

   AttributeSets &attr_sets = ncmesh.attribute_sets;
   AttributeSets &bdr_attr_sets = ncmesh.bdr_attribute_sets;

   // Copy the ncmesh and confirm that the sets copied correctly
   Mesh ncmesh_copy(ncmesh);

   REQUIRE(attr_sets.attr_sets == ncmesh_copy.attribute_sets.attr_sets);
   REQUIRE(bdr_attr_sets.attr_sets == ncmesh_copy.bdr_attribute_sets.attr_sets);

   // Save/Load the ncmesh and confirm the sets copied correctly
   std::ostringstream oss;
   ncmesh.Print(oss);
   REQUIRE(oss.str().find("MFEM NC mesh v1.2") == 0);
   REQUIRE(oss.str().find("\nattribute_sets\n") != std::string::npos);
   REQUIRE(oss.str().find("\nbdr_attribute_sets\n") !=
           std::string::npos);

   std::istringstream iss(oss.str());
   Mesh ncmesh_load(iss);

   REQUIRE(attr_sets.attr_sets == ncmesh_load.attribute_sets.attr_sets);
   REQUIRE(bdr_attr_sets.attr_sets ==
           ncmesh_load.bdr_attribute_sets.attr_sets);

   // Printing the loaded NC mesh must retain the named sets.
   std::ostringstream oss_reloaded;
   ncmesh_load.Print(oss_reloaded);
   REQUIRE(oss_reloaded.str().find("MFEM NC mesh v1.2") == 0);
   REQUIRE(oss_reloaded.str().find("\nattribute_sets\n") !=
           std::string::npos);
   REQUIRE(oss_reloaded.str().find("\nbdr_attribute_sets\n") !=
           std::string::npos);
   std::istringstream iss_reloaded(oss_reloaded.str());
   Mesh ncmesh_reloaded(iss_reloaded);
   REQUIRE(attr_sets.attr_sets == ncmesh_reloaded.attribute_sets.attr_sets);
   REQUIRE(bdr_attr_sets.attr_sets ==
           ncmesh_reloaded.bdr_attribute_sets.attr_sets);
}

TEST_CASE("NC named attribute sets survive copy and move", "[NCMesh]")
{
   Mesh source = CreateNCMesh();
   CreateNamedSets(source);
   Mesh copy(source);
   copy.attribute_sets.CreateAttributeSet("CopyOnly");
   copy.attribute_sets.AddToAttributeSet("CopyOnly", 2);
   source.Clear();

   // A copy must print its own sets, even after the source is cleared.
   std::ostringstream oss_copy;
   copy.Print(oss_copy);
   REQUIRE(oss_copy.str().find("CopyOnly") != std::string::npos);
   std::istringstream iss_copy(oss_copy.str());
   Mesh copy_reloaded(iss_copy);
   REQUIRE(copy_reloaded.attribute_sets.attr_sets ==
           copy.attribute_sets.attr_sets);
   REQUIRE(copy_reloaded.bdr_attribute_sets.attr_sets ==
           copy.bdr_attribute_sets.attr_sets);

   Mesh moved(std::move(copy));
   std::ostringstream oss_moved;
   moved.Print(oss_moved);
   REQUIRE(oss_moved.str().find("CopyOnly") != std::string::npos);

   Mesh assigned;
   assigned = std::move(moved);
   std::ostringstream oss_assigned;
   assigned.Print(oss_assigned);
   REQUIRE(oss_assigned.str().find("CopyOnly") != std::string::npos);
}

TEST_CASE("NC named attribute sets survive file round trip", "[NCMesh]")
{
   Mesh loaded("../../data/compass_nc.mesh");
   REQUIRE(loaded.attribute_sets.GetAttributeSetNames().size() == 9);
   REQUIRE(loaded.bdr_attribute_sets.GetAttributeSetNames().size() == 8);

   std::ostringstream oss;
   loaded.Print(oss);
   REQUIRE(oss.str().find("MFEM NC mesh v1.2") == 0);
   REQUIRE(oss.str().find("\nattribute_sets\n") != std::string::npos);
   REQUIRE(oss.str().find("\nbdr_attribute_sets\n") != std::string::npos);

   std::istringstream iss(oss.str());
   Mesh reloaded(iss);
   REQUIRE(loaded.attribute_sets.attr_sets == reloaded.attribute_sets.attr_sets);
   REQUIRE(loaded.bdr_attribute_sets.attr_sets ==
           reloaded.bdr_attribute_sets.attr_sets);
}

#ifdef MFEM_USE_MPI

class DebugParMesh : public ParMesh
{
public:
   using ParMesh::ParMesh;
   const ParNCMesh &GetParNCMesh() const { return *pncmesh; }
};

TEST_CASE("Parallel NC debug mesh discards named sets", "[Parallel][ParNCMesh]")
{
   Mesh source = CreateNCMesh();
   DebugParMesh parallel(MPI_COMM_WORLD, source);
   parallel.attribute_sets.CreateAttributeSet("OutOfRange");
   parallel.attribute_sets.AddToAttributeSet("OutOfRange", 9);

   Mesh debug;
   parallel.GetParNCMesh().GetDebugMesh(debug);
   REQUIRE_FALSE(debug.attribute_sets.SetsExist());
   REQUIRE_FALSE(debug.bdr_attribute_sets.SetsExist());
   std::ostringstream output;
   debug.Print(output);
   REQUIRE(output.str().find("MFEM NC mesh v1.0") == 0);
}

TEST_CASE("Parallel NC submesh prints its named sets", "[Parallel][SubMesh]")
{
   Mesh source = CreateNCMesh();
   ParMesh parallel(MPI_COMM_WORLD, source);
   Array<int> selected(1);
   selected[0] = 1;
   ParSubMesh submesh = ParSubMesh::CreateFromDomain(parallel, selected);
   submesh.attribute_sets.CreateAttributeSet("ParallelSubdomain");
   submesh.attribute_sets.AddToAttributeSet("ParallelSubdomain", 1);
   std::ostringstream submesh_output;
   submesh.ParPrint(submesh_output);
   REQUIRE(submesh_output.str().find("MFEM NC mesh v1.2") == 0);
   REQUIRE(submesh_output.str().find("ParallelSubdomain") !=
           std::string::npos);
}

TEST_CASE("Named Attribute Sets in ParNCMesh",
          "[Parallel]"
          "[ParNCMesh]")
{
   Mesh ncmesh = CreateNCMesh();

   // Define named sets in serial (or parallel)
   bool def_ser = GENERATE(false, true);

   if (def_ser)
   {
      // Define named attribute sets
      CreateNamedSets(ncmesh);
   }

   ParMesh pncmesh(MPI_COMM_WORLD, ncmesh);
   ncmesh.Clear();

   if (!def_ser)
   {
      // Define named attribute sets
      CreateNamedSets(pncmesh);
   }

   AttributeSets &attr_sets = pncmesh.attribute_sets;
   AttributeSets &bdr_attr_sets = pncmesh.bdr_attribute_sets;

   // Copy the ncmesh and confirm that the sets copied correctly
   ParMesh pncmesh_copy(pncmesh);

   REQUIRE(attr_sets.attr_sets == pncmesh_copy.attribute_sets.attr_sets);
   REQUIRE(bdr_attr_sets.attr_sets ==
           pncmesh_copy.bdr_attribute_sets.attr_sets);

   // Save/Load the ncmesh and confirm the sets copied correctly
   std::ostringstream oss;
   pncmesh.ParPrint(oss);
   REQUIRE(oss.str().find("MFEM NC mesh v1.2") == 0);
   REQUIRE(oss.str().find("\nattribute_sets\n") != std::string::npos);
   REQUIRE(oss.str().find("\nbdr_attribute_sets\n") !=
           std::string::npos);

   std::istringstream iss(oss.str());
   ParMesh pncmesh_load(MPI_COMM_WORLD, iss);

   REQUIRE(attr_sets.attr_sets == pncmesh_load.attribute_sets.attr_sets);
   REQUIRE(bdr_attr_sets.attr_sets ==
           pncmesh_load.bdr_attribute_sets.attr_sets);

   // Loading and printing again must keep the NC format and named sets.
   std::ostringstream oss_reloaded;
   pncmesh_load.ParPrint(oss_reloaded);
   REQUIRE(oss_reloaded.str().find("MFEM NC mesh v1.2") == 0);
   std::istringstream iss_reloaded(oss_reloaded.str());
   ParMesh pncmesh_reloaded(MPI_COMM_WORLD, iss_reloaded);
   REQUIRE(attr_sets.attr_sets ==
           pncmesh_reloaded.attribute_sets.attr_sets);
   REQUIRE(bdr_attr_sets.attr_sets ==
           pncmesh_reloaded.bdr_attribute_sets.attr_sets);
}

#endif // MFEM_USE_MPI

} // namespace mfem
