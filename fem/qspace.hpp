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

#ifndef MFEM_QSPACE
#define MFEM_QSPACE

#include "../config/config.hpp"
#include "fespace.hpp"
#include <unordered_map>

namespace mfem
{

enum class QSpaceOffsetStorage
{
   FULL,
   COMPRESSED
};

/// Abstract base class for QuadratureSpace and FaceQuadratureSpace.
/** This class represents the storage layout for QuadratureFunction%s, that may
    be defined either on mesh elements or mesh faces.

    This class represents the layout for a single scalar value at each
    quadrature point. Use class VectorQuadratureSpace to represent a space with
    multiple (vector) values at each quadrature point. */
class QuadratureSpaceBase
{
protected:
   friend class QuadratureFunction; // Uses the offsets.

   Mesh &mesh; ///< The underlying mesh.
   int order; ///< The order of integration rule.
   int size; ///< Total number of quadrature points.
   int ne; ///< Number of entities
   mutable Vector weights; ///< Integration weights.
   mutable long nodes_sequence = 0; ///< Nodes counter for cache invalidation.

   /// @brief Entity quadrature point offset array.
   ///
   /// Supports a constant compression scheme for meshes which have a single
   /// geometry type. When compressed, will have a single value. The true offset
   /// can be computed as i * offsets[0], where i is the entity index. Otherwise
   /// has size num_entities + 1.
   ///
   /// In the non-compressed case, the quadrature point values for entity i are
   /// stored in the indices between offsets[i] and offsets[i+1].
   Array<int> offsets;

   /// @brief Cached version of the "full" offsets, returned by Offsets() when
   /// QSpaceOffsetStorage::FULL is provided.
   ///
   /// The quadrature point values for entity i are stored in the indices
   /// between offsets[i] and offsets[i+1].
   mutable Array<int> full_offset_cache;

   /// The quadrature rules used for each geometry type.
   const IntegrationRule *int_rule[Geometry::NumGeom] = {};

   /// Protected constructor. Used by derived classes.
   QuadratureSpaceBase(Mesh &mesh_, int order_ = 0)
      : mesh(mesh_), order(order_) { }

   /// Protected constructor. Used by derived classes.
   QuadratureSpaceBase(Mesh &mesh_, Geometry::Type geom,
                       const IntegrationRule &ir);

   /// Fill the @ref int_rule array for each geometry type using @ref order.
   void ConstructIntRules(int dim);

   /// Compute det(J) (volume or faces, depending on type) in @a geom_weights.
   virtual void GetGeometricFactorWeights(Vector &geom_weights) const = 0;

   /// Compute the integration weights.
   void ConstructWeights() const;

public:
   /// @brief Gets the offset for a given entity @a idx.
   ///
   /// The quadrature point values for entity i are stored in the indices
   /// between Offset(i) and Offset(i+1)
   int Offset(int idx) const
   {
      return (offsets.Size() == 1) ? (idx * offsets[0]) : offsets[idx];
   }

   /// @brief Entity quadrature point offset array.
   ///
   /// If @a storage is QSpaceOffsetStorage::COMPRESSED, then the returned array
   /// supports a constant compression scheme for meshes which have a single
   /// geometry type. When compressed, will have a single value. The true offset
   /// can be computed as i * offsets[0], where i is the entity index. Otherwise
   /// has size num_entities + 1.
   ///
   /// If @a storage is QSpaceOffsetStorage::FULL, then the array will never be
   /// compressed.
   ///
   /// In the non-compressed case, the quadrature point values for entity i are
   /// stored in the indices between offsets[i] and offsets[i+1].
   const Array<int> &Offsets(QSpaceOffsetStorage storage) const;

   /// Return the total number of quadrature points.
   int GetSize() const { return size; }

   /// Return the order of the quadrature rule(s) used by all elements.
   int GetOrder() const { return order; }

   /// Return the number of entities.
   int GetNE() const { return ne; }

   /// Returns the mesh.
   inline Mesh *GetMesh() const { return &mesh; }

   /// Return whether samples are stored on the same entities and ordered points.
   bool HasSameSampling(const QuadratureSpaceBase &other) const;

   /// Return the rule for @a geom, or nullptr if no rule is defined for it.
   const IntegrationRule *GetGeometryIntRule(Geometry::Type geom) const
   { return int_rule[geom]; }

   /// Get the (element or face) transformation of entity @a idx.
   virtual ElementTransformation *GetTransformation(int idx) = 0;

   /// Return the geometry type of entity (element or face) @a idx.
   virtual Geometry::Type GetGeometry(int idx) const = 0;

   /// Return the IntegrationRule associated with entity @a idx.
   const IntegrationRule &GetIntRule(int idx) const
   { return *int_rule[GetGeometry(idx)]; }

   /// @brief Returns the permuted index of the @a iq quadrature point in entity
   /// @a idx.
   ///
   /// For tensor-product faces, returns the lexicographic index of the
   /// quadrature point, oriented relative to "element 1". For QuadratureSpace%s
   /// defined on elements (not faces), the permutation is trivial, and this
   /// returns @a iq.
   virtual int GetPermutedIndex(int idx, int iq) const = 0;

   /// @brief Returns the index in the quadrature space of the entity associated
   /// with the transformation @a T.
   ///
   /// For a QuadratureSpace defined on elements, this just returns the element
   /// index. For FaceQuadratureSpace, the returned index depends on the chosen
   /// FaceType. If the entity is not found (for example, if @a T represents an
   /// interior face, and the space has FaceType::Boundary) then -1 is returned.
   virtual int GetEntityIndex(const ElementTransformation &T) const = 0;

   /// Write the QuadratureSpace to the stream @a out.
   virtual void Save(std::ostream &out) const = 0;

   /// Return the integration weights (including geometric factors).
   const Vector &GetWeights() const;

   /// Return the integral of the scalar Coefficient @a coeff.
   real_t Integrate(Coefficient &coeff) const;

   /// Return the integral of the VectorCoefficient @a coeff in @a integrals.
   void Integrate(VectorCoefficient &coeff, Vector &integrals) const;

   virtual ~QuadratureSpaceBase() { }
};

/// Vector version of the scalar class QuadratureSpaceBase.
class VectorQuadratureSpace
{
protected:
   /// Points to an external object provided during construction. Not owned.
   QuadratureSpaceBase *qspace;
   /// Vector dimension.
   int vdim;

public:
   /** @brief Construct a VectorQuadratureSpace on the given
       QuadratureSpaceBase, @a qspace_, with the given vector dimension,
       @a vdim_.

       The VectorQuadratureSpace does not assume ownership of the
       QuadratureSpaceBase, @a qspace_. */
   VectorQuadratureSpace(QuadratureSpaceBase &qspace_, int vdim_)
      : qspace(&qspace_),
        vdim(vdim_)
   { }

   /// Copy constructor: default.
   VectorQuadratureSpace(const VectorQuadratureSpace &) = default;

   /// Copy assignment: default.
   VectorQuadratureSpace &operator=(const VectorQuadratureSpace &) = default;

   /// Move construction is not allowed.
   VectorQuadratureSpace(VectorQuadratureSpace &&) = delete;

   /// Move assignment is not allowed.
   VectorQuadratureSpace &operator=(VectorQuadratureSpace &&) = delete;

   /// Destructor: default.
   ~VectorQuadratureSpace() = default;

   /// Get the associated scalar QuadratureSpaceBase object.
   QuadratureSpaceBase *GetSpace() { return qspace; }

   /// Get the associated scalar QuadratureSpaceBase object (const version).
   const QuadratureSpaceBase *GetSpace() const { return qspace; }

   /// Get the vector dimension.
   int GetVDim() const { return vdim; }

   /** @brief Get the total size (on this MPI-rank in parallel) of the
       VectorQuadratureSpace. */
   int GetVSize() const { return qspace->GetSize() * vdim; }
};

/// Class representing the storage layout of a QuadratureFunction.
/** Multiple QuadratureFunction%s can share the same QuadratureSpace.

    This class represents the layout for a single scalar value at each
    quadrature point. Use class VectorQuadratureSpace to represent a space with
    multiple (vector) values at each quadrature point. */
class QuadratureSpace : public QuadratureSpaceBase
{
protected:
   void GetGeometricFactorWeights(Vector &geom_weights) const override;
   void ConstructOffsets();
   void Construct();
public:
   /// Create a QuadratureSpace based on the global rules from #IntRules.
   QuadratureSpace(Mesh *mesh_, int order_)
      : QuadratureSpaceBase(*mesh_, order_) { Construct(); }

   /// @brief Create a QuadratureSpace with an IntegrationRule, valid only when
   /// the mesh has one element type.
   QuadratureSpace(Mesh &mesh_, const IntegrationRule &ir);

   /// Read a QuadratureSpace from the stream @a in.
   QuadratureSpace(Mesh *mesh_, std::istream &in);

   /// Returns number of elements in the mesh.
   inline int GetNE() const { return mesh.GetNE(); }

   /// Returns the element transformation of element @a idx.
   ElementTransformation *GetTransformation(int idx) override
   { return mesh.GetElementTransformation(idx); }

   /// Returns the geometry type of element @a idx.
   Geometry::Type GetGeometry(int idx) const override
   { return mesh.GetElementGeometry(idx); }

   /// Get the IntegrationRule associated with mesh element @a idx.
   const IntegrationRule &GetElementIntRule(int idx) const
   { return *int_rule[mesh.GetElementBaseGeometry(idx)]; }

   /// @brief Returns the permuted index of the @a iq quadrature point in entity
   /// @a idx.
   ///
   /// The member function QuadratureSpace::GetPermutedIndex always returns @a
   /// iq, the permutation is only nontrivial for FaceQuadratureSpace.
   int GetPermutedIndex(int idx, int iq) const override { return iq; }

   /// Returns the element index of @a T.
   int GetEntityIndex(const ElementTransformation &T) const override { return T.ElementNo; }

   /// Write the QuadratureSpace to the stream @a out.
   void Save(std::ostream &out) const override;
};

/// Class representing the storage layout of a FaceQuadratureFunction.
/** FaceQuadratureSpace is defined on either the interior or boundary faces
    of a mesh, depending on the provided FaceType.

    This class represents the layout for a single scalar value at each
    quadrature point. Use class VectorQuadratureSpace to represent a space with
    multiple (vector) values at each quadrature point. */
class FaceQuadratureSpace : public QuadratureSpaceBase
{
   FaceType face_type; ///< Is the space defined on interior or boundary faces?

   /// Map from boundary or interior face indices to mesh face indices.
   const Array<int> &face_indices;

   /// Inverse of the map @a face_indices.
   const std::unordered_map<int,int> &face_indices_inv;

   void GetGeometricFactorWeights(Vector &geom_weights) const override;
   void ConstructOffsets();
   void Construct();

public:
   /// Create a FaceQuadratureSpace based on the global rules from #IntRules.
   FaceQuadratureSpace(Mesh &mesh_, int order_, FaceType face_type_);

   /// @brief Create a FaceQuadratureSpace with an IntegrationRule, valid only
   /// when the mesh has one type of face geometry.
   FaceQuadratureSpace(Mesh &mesh_, const IntegrationRule &ir,
                       FaceType face_type_);

   /// Returns number of faces in the mesh.
   inline int GetNumFaces() const { return face_indices.Size(); }

   /// Returns the face type (boundary or interior).
   FaceType GetFaceType() const { return face_type; }

   /// Returns the face transformation of face @a idx.
   ElementTransformation *GetTransformation(int idx) override;

   /// Returns the geometry type of face @a idx.
   Geometry::Type GetGeometry(int idx) const override
   { return mesh.GetFaceGeometry(face_indices[idx]); }

   /// Get the IntegrationRule associated with mesh element @a idx.
   const IntegrationRule &GetFaceIntRule(int idx) const
   { return *int_rule[GetGeometry(idx)]; }

   /// @brief Returns the permuted index of the @a iq quadrature point in entity
   /// @a idx.
   ///
   /// For tensor-product faces, returns the lexicographic index of the
   /// quadrature point, oriented relative to "element 1".
   int GetPermutedIndex(int idx, int iq) const override;

   /// @brief Get the face index (in the standard Mesh numbering) associated
   /// with face @a idx in the FaceQuadratureSpace.
   int GetMeshFaceIndex(int idx) const { return face_indices[idx]; }

   /// @brief Returns the index associated with the face described by @a T.
   ///
   /// The index may differ from the mesh face or boundary element index
   /// depending on the FaceType used to construct the FaceQuadratureSpace.
   int GetEntityIndex(const ElementTransformation &T) const override;

   /// Write the FaceQuadratureSpace to the stream @a out.
   void Save(std::ostream &out) const override;
};

}

#endif
