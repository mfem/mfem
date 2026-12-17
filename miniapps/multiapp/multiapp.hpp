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


#ifndef MFEM_MULTIAPP_HPP
#define MFEM_MULTIAPP_HPP

#include "mfem.hpp"

namespace mfem
{

#define PRINT_MESSAGE(msg) \
   { if (Mpi::Root()) { std::cout << msg << std::endl; } }

/// Forward declarations needed below
class Field;
class GraphOperator;
class DAGraph;
class DualGraph;
struct GraphOperation;


/// Block matrix-matrix multiplication for Array2D of SparseMatrix and HypreParMatrix objects
/// TODO: Check whether block is identity and handles it accordingly during multiplication
void Mult(const Array2D<SparseMatrix*> &A, const Array2D<SparseMatrix*> &B, Array2D<SparseMatrix*> &C);
void Mult(const Array2D<HypreParMatrix*> &A, const Array2D<HypreParMatrix*> &B, Array2D<HypreParMatrix*> &C);

HypreParMatrix* VectorToHypreParMatrix(const Vector &v, ParFiniteElementSpace *pfes);

template<typename T, typename = std::enable_if_t<std::is_base_of_v<Operator, T>>>
void BlockOperatorToArray2D(BlockOperator &B, Array2D<T*> &A);

template<typename T, typename = std::enable_if_t<std::is_base_of_v<Operator, T>>>
BlockOperator* Array2DToBlockOperator(const Array2D<T*> &A);


// TODO: Should move these to a util namespace or a util file. 
template <typename T, std::size_t... I>
auto ArrayToTuple_impl( const Array<T>& v, std::index_sequence<I...>)
{
    return std::make_tuple(v[I]...);
}

template <int N, typename T>
auto ArrayToTuple(const Array<T>& v)
{
    return ArrayToTuple_impl(v,std::make_index_sequence<N>{});
}

// Pack an iterable item into a MultiVector using template
// Check if type is iterable has begin and end methods
// Also take in a get function that fetches the vector from item
template <typename R, typename T,
          typename = decltype(std::begin(std::declval<T>())),
          typename = decltype(std::end(std::declval<T>()))>
void IterableToMultiVector(const T &items, MultiVector &mv,
                           std::function<R(typename T::value_type)> get)
{
    int i = 0, nblocks = std::distance(std::begin(items), std::end(items));
    mv.SetNumBlocks(nblocks);
    for (auto &item : items) { mv.MakeRef(i++, get(item)); }
}

template <typename MV, typename I, typename Set>
void MultiVectorToIterable( MV& mv, I& items, Set&& set)
{
    int i = 0;
    for (auto& item : items) { set(item, mv[i++]); }
}

void BlockVectorToMultiVector(BlockVector &bv, MultiVector &mv);

int GetValidID(int id, int& current, int lb=0, int ub = std::numeric_limits<int>::max());

/// @brief Abstract base class for recording operations
class AbstractTape
{
protected:
    bool is_recording = false; ///< Flag to indicate if recording is active

public:

    virtual void Watch(std::initializer_list<Field*> fields_list)
    {
        MFEM_ABORT("This method is not overridden for this class!");
    }

    bool IsRecording() const { return is_recording; }
    virtual void StartRecording() { is_recording = true; }
    virtual void PauseRecording() { is_recording = false; }

    virtual void StopRecording(std::initializer_list<Field*> outputs_list)
    {
        MFEM_ABORT("This method is not overridden for this class!");
    }

    virtual void RegisterOperation(GraphOperation *operation)
    {
        MFEM_ABORT("This method is not overridden for this class!");
    };

    virtual void ClearTape() 
    {
        MFEM_ABORT("This method is not overridden for this class!");
    };

    virtual ~AbstractTape() = default;
};

/// @brief Base class for allocating memory, copying data and distinguishing between
/// fields variables
class Field
{
public:
    using StateType = Vector;
    friend class GraphOperator;

private:
    // TODO: Use hash map to store states with unique IDs
    inline static int next_id = 0;
    int id = -1; // Initialized to invalid id
    AbstractTape *tape = nullptr; // Tape tracking this field (not owned)
protected:
    std::string name; // Optional name for the field
public:

    ///@brief Constructor for a Field of type Type with optional ID
    Field(int id_ = -1) : id(GetValidID(id_,next_id)),
                          name("Field_" + std::to_string(id)) { }

    virtual void SetTape(AbstractTape *t)
    {
        auto current_tape = GetTape();
        if((current_tape && t) && (current_tape != t))
        {
            MFEM_ABORT("Tape is already set for this Field.");
        }
        tape = t;
    }

    virtual AbstractTape* GetTape() const { return tape; }

    std::string Name() const { return name; }

    void SetName(const std::string &n) { name = n; }

    int ID() const { return id; }

    void SetID(int i)
    {
        MFEM_ASSERT(i >= 0, "ID must be non-negative.");
        id = i;
    }

    /// Make make a copy of the state
    virtual void MakeCopy(const StateType* original, StateType* copy) const
    { MFEM_ABORT("MakeCopy is not implemented in base class."); }

    /// Allocate a new state with the same type as this state and transfer ownership.
    virtual StateType* MakeNew() const
    { MFEM_ABORT("MakeNew is not implemented in base class."); }

    virtual void GetIdentity(SparseMatrix* &op)
    { MFEM_ABORT("GetIdentity is not implemented in base class."); }

    virtual void GetIdentity(HypreParMatrix* &op)
    { MFEM_ABORT("GetIdentity is not implemented in base class."); }

    virtual ~Field() = default;
};

/// @brief Base class for allocating memory, copying Vector data and distinguishing
/// fields variables
class VectorField : public Field
{
public:
    using StateType = Field::StateType;
protected:
    int size = 0; // size of the underlying Vector
    MemoryType mt = MemoryType::HOST; // Memory type of the underlying Vector
    SparseMatrix *I = nullptr; // Optional SparseMatrix (not owned)
public:

    ///@brief Constructor for a Field of type Type with optional ID
    VectorField(const Vector &v, int id_ = -1) : Field(id_),
                 size(v.Size()), mt(v.GetMemory().GetMemoryType())
                 { MakeIdentity(); }

    VectorField(int s, MemoryType mtype, int id_ = -1) : Field(id_),
                size(s), mt(mtype) { MakeIdentity(); }
    
    VectorField(int s, int id_ = -1) : VectorField(s, MemoryType::HOST, id_) { }

    /// Make a copy of the state
    void MakeCopy(const Vector* original, Vector* copy) const override
    {
        MFEM_ASSERT((original != nullptr) && (copy != nullptr),
                    "Original and copy must not be null.");
        *copy = *original;
    }

    /// Allocate a new state with the same type as this state and transfer ownership.
    Vector* MakeNew() const override { return new Vector(size, mt); }

    void GetIdentity(SparseMatrix* &op) override
    {
        op = new SparseMatrix(*I);
    }

    ~VectorField() override { delete I; }

protected:
    void MakeIdentity()
    {
        I = new SparseMatrix(size);
        for (int i = 0; i < size; i++) { I->Add(i, i, 1.0); }
        I->Finalize();
    }
};

class ParVectorField : public VectorField
{
protected:
    ParFiniteElementSpace *fes = nullptr; // Optional parallel finite element space (not owned)
    HypreParMatrix *I = nullptr; // Optional HypreParMatrix (not owned)
public:
    ParVectorField(const Vector &v, ParFiniteElementSpace *fes,
                   int id_ = -1) : VectorField(v, id_), fes(fes)
                   { MakeIdentity(); }

    ParVectorField(int s, MemoryType mtype, ParFiniteElementSpace *fes,
                  int id_ = -1) : VectorField(s, mtype, id_), fes(fes)
                  { MakeIdentity(); }

    using VectorField::GetIdentity;
    void GetIdentity(HypreParMatrix* &op) override
    {
        op = new HypreParMatrix(*I);
    }

    ~ParVectorField() override { delete I; }

protected:
    void MakeIdentity()
    {
        MFEM_ASSERT(fes != nullptr, "Finite element space is not set.");
        Vector ones(fes->GetTrueVSize());
        ones = 1.0; 
        I = VectorToHypreParMatrix(ones, fes);
    }
};

/// @brief Base class representing a graph operation in the computational graph.
struct GraphOperation
{
    // using InputType = std::initializer_list<Field*>;
    using InputType = Array<Field*>;
    using OutputType = InputType;
    using ExecuteFunc = std::function<void(const MultiVector&, MultiVector&)>;
    using GradFunc = std::function<void(const MultiVector&, const MultiVector&, MultiVector&)>;

protected:
    Operator *op; // Optional forward operator (not owned)

public:
    Array<Field*> inputs, outputs;
    ExecuteFunc execute; // forward operation
    GradFunc grad, grad_transpose; // Jacobian application functions

    GraphOperation(Operator &oper, InputType in, OutputType out,
                   ExecuteFunc exec = nullptr, GradFunc grad = nullptr,
                   GradFunc grad_transpose = nullptr) :
                   op(&oper), inputs(in), outputs(out),
                   execute(exec), grad(grad), grad_transpose(grad_transpose)
    {
        if(!exec)
        {
            execute = [this](const MultiVector &x, MultiVector &y)
                            { op->MultMV(x, y); };
        }
    }

    GraphOperation(ExecuteFunc exec, InputType in, OutputType out,
                   GradFunc grad = nullptr, GradFunc grad_transpose = nullptr) :
                   op(nullptr), inputs(in), outputs(out), execute(exec),
                   grad(grad), grad_transpose(grad_transpose) { }

    std::tuple<int, int> Sizes() const { return std::make_tuple(inputs.Size(), outputs.Size()); }

    virtual void SetPrimal(MultiVector &x)
    { MFEM_ABORT("Function not implemented."); }

    virtual void Execute(const MultiVector &x, MultiVector &y, bool reverse = false) const
    {
        MFEM_ASSERT(!reverse, "Reverse execution not supported.");
        execute(x, y);
    }

    virtual void Execute(const Array2D<SparseMatrix*> &x, Array2D<SparseMatrix*> &y, bool reverse = false) const
    { MFEM_ABORT("Array2D<SparseMatrix*> execution not implemented."); }

    virtual void Execute(const Array2D<HypreParMatrix*> &x, Array2D<HypreParMatrix*> &y, bool reverse = false) const
    { MFEM_ABORT("Array2D<HypreParMatrix*> execution not implemented."); }

    virtual GraphOperation *GetGradient() const;

    virtual GraphOperation *GetDerivative(int y, int x) const;

    Operator &GetOperator() const { return *op; }

    virtual ~GraphOperation() // Do NOT delete op, inputs or outputs - they are not owned;
    { }
};


/// @brief A GraphOperation that represents the gradient of another GraphOperation.
/// Applies the Jacobian and its transpose to the input vectors.
struct GraphOperationGradient : GraphOperation
{
    GraphOperation *primal_op = nullptr;
    ExecuteFunc execute_transpose;
    InputType primal_input;
    mutable MultiVector primal; // Reference to memory in DAG

    GraphOperationGradient(GraphOperation &primal_op, InputType primal_in, InputType in, OutputType out,
                           GradFunc grad = nullptr, GradFunc grad_transpose = nullptr);

    void Execute(const MultiVector &x, MultiVector &y, bool reverse = false) const override;

    // Compute y = J * x or y = J^T * x depending on the reverse flag
    // where x and y are now block matrices (Array2D of SparseMatrix* or HypreParMatrix*)
    void Execute(const Array2D<SparseMatrix*> &x, Array2D<SparseMatrix*> &y,
                 bool reverse = false) const override;
    // { MFEM_ABORT("Array2D<SparseMatrix*> execution not implemented."); }

    void Execute(const Array2D<HypreParMatrix*> &x, Array2D<HypreParMatrix*> &y,
                 bool reverse = false) const override;
    // { MFEM_ABORT("Array2D<HypreParMatrix*> execution not implemented."); }

    void SetPrimal(MultiVector &x) override;

    ~GraphOperationGradient() { }
};




// @brief A GraphOperation that stores the internal state of the operator
// and allows for state-dependent execution. Can be registered with the DAG
template<typename OpType, typename AuxType>
struct AbstractGraphOperation : GraphOperation
{
    using ExecuteFunc = std::function<void(AuxType &aux_data,
                                           const MultiVector&, MultiVector&)>;
    using GradFunc = std::function<void(AuxType &aux_data,
                                        const MultiVector&, const MultiVector&, MultiVector&)>;

    mutable AuxType *aux_data; // State to be stored (not owned)
    ExecuteFunc execute;
    GradFunc grad, grad_transpose;

    // Only use if OpType extended from mfem::Operator
    template<typename = std::enable_if_t<std::is_base_of<Operator, OpType>::value>>
    AbstractGraphOperation(OpType &oper, InputType in, OutputType out, AuxType &aux_data,
                           ExecuteFunc exec, GradFunc grad = nullptr,
                           GradFunc grad_transpose = nullptr) :
                           GraphOperation(oper, in, out, nullptr, nullptr, nullptr),
                           aux_data(&aux_data), execute(exec), grad(grad), grad_transpose(grad_transpose)
                           { }

    AbstractGraphOperation(ExecuteFunc exec, InputType in, OutputType out, AuxType &aux_data,
                           GradFunc grad = nullptr, GradFunc grad_transpose = nullptr) :
                           GraphOperation(nullptr, in, out, nullptr, nullptr),
                           aux_data(&aux_data), execute(exec), grad(grad), grad_transpose(grad_transpose)
                           { }

    void Execute(const MultiVector &x, MultiVector &y, bool reverse = false) const override
    {
        MFEM_ASSERT(!reverse, "Reverse execution is not supported for this operation.");
        if(execute) { execute(*aux_data, x, y); }
    }
};

class GraphOperator : public Operator
{
private:
    inline static int next_id = 0;

protected:
    int id = -1;
    std::string name; ///< Optional name for the node
    Array<int> input_offsets;  ///< Offsets for input fields
    Array<int> output_offsets; ///< Offsets for output fields

public:

    GraphOperator(int h, int w) : Operator(h,w), id(GetValidID(-1,next_id)),
                              name("GraphOperator_" + std::to_string(id))
                              { }

    GraphOperator(int s = 0) : GraphOperator(s, s) { }

    void SetID(int id_) { id = id_; }
    int ID() const { return id; }

    void SetName(const std::string &n) { name = n; }
    std::string Name() const { return name; }


    virtual void SetOffsets(const Array<int> &inoff, const Array<int> &outoff)
    {
        input_offsets = inoff;
        output_offsets = outoff;
    }

    auto GetOffsets() const
    {
        return std::make_tuple(std::cref(input_offsets), std::cref(output_offsets));
    }

    virtual void RegisterFields(std::initializer_list<Field*> inputs,
                                std::initializer_list<Field*> outputs);

    virtual void RegisterFields(std::initializer_list<Field*> inputs,
                                std::initializer_list<Field*> outputs,
                                GraphOperation::ExecuteFunc execute,
                                GraphOperation::GradFunc grad = nullptr,
                                GraphOperation::GradFunc grad_transpose = nullptr);

    // Register fields with that takes additional, auxiliary information
    template<typename AuxType,
             typename GraphOpType = AbstractGraphOperation<GraphOperator, AuxType>,
             typename ExecuteFunc = typename GraphOpType::ExecuteFunc,
             typename GradFunc =typename GraphOpType::GradFunc,
            // Disable to avoid conflict with other RegisterFields method when AuxType is a lambda
             std::enable_if_t<!std::is_same_v<AuxType, GraphOpType::ExecuteFunc>, bool> = true
            >
    void RegisterFields(std::initializer_list<Field*> inputs,
                        std::initializer_list<Field*> outputs,
                        AuxType &auxiliary_data,
                        ExecuteFunc execute = nullptr,
                        GradFunc grad = nullptr,
                        GradFunc grad_transpose = nullptr)
    {
        // Tape operations
        // Check if all input fields have the same, non-null tape; if so, register this node with that tape
        bool has_same_tape = std::empty(inputs) || std::equal(inputs.begin(), inputs.end(), inputs.begin(),
                            [](const Field *a, const Field *b)
                            { return (a->GetTape() && (a->GetTape() == b->GetTape())); });

        auto in = inputs.begin();
        auto tape = (*in)->GetTape();
        if(!has_same_tape && tape)
        {
            MFEM_ABORT("Input fields are being recorded on different tapes. Cannot register operation.");
        }
        else if(tape->IsRecording()) // All tapes are the same and recording is active
        {
            // Default functions if not provided
            auto def_exec = execute ? execute : [this](AuxType &s, const MultiVector &x, MultiVector &y) { this->MultMV(x, y); };
            auto def_grad = grad ? grad : nullptr;
                                        // [this](AuxType &s, const MultiVector &x, const MultiVector &dx, MultiVector &dy)
                                        //       { this->GradientMultMV(x, dx, dy); };
            auto def_grad_transpose = grad_transpose ? grad_transpose : nullptr;
                                    //  [this](AuxType &s, const MultiVector &x, const MultiVector &dx, MultiVector &dy)
                                    //        { this->GradientMultTransposeMV(x, dx, dy); };

            // Register the operation on the tape
            auto *op = new AbstractGraphOperation<GraphOperator, AuxType>(*this, inputs, outputs, auxiliary_data,
                                                                          def_exec, def_grad, def_grad_transpose);
            tape->RegisterOperation(op);
        }
        else
        {   // Same tape but not recording, or no tape at all
            // Should we abort or do nothing?
            MFEM_ABORT("Input fields are not being recorded on a tape. Cannot register operation.");
        }
    }

    virtual ~GraphOperator()
    { }
};


/**
   @brief A class to store and coupled multiple operators together.
 */
class DAGraph : public GraphOperator, public AbstractTape
{
public:
    inline static int max_ops = 1000;
    inline static int max_fields = 1000;
    inline static int max_derivatives = 1;

    using IndexMap = GenericFieldMap<int, int>;
    using StateType = Field::StateType;

    // -- TEMPORARY:
    enum class GradientMode
    {
        FINITE_DIFFERENCE = 0,
        ALGORITHMIC_DIFFERENTIATION = 1, // MATRIX-FREE
        ASSEMBLE = 2 // ASSEMBLE JACOBIAN MATRIX
    };
    GradientMode gradient_mode = GradientMode::ALGORITHMIC_DIFFERENTIATION;
    void SetGradientMode(GradientMode mode) { gradient_mode = mode; }
    // --
protected:
    Array<GraphOperation*> operations; ///< List of operations in the graph
    Array<bool> op_owned; ///< Ownership of operations (unused for now)
    Array<int> op_depth;  ///< Depth of each operation in the graph
    IndexMap id_to_op_index; ///< Map from field ID to operation index

    Array<Field*> fields;  ///< List of all fields used in operations (not owned)
    IndexMap id_to_field_index; ///< Map from field ID to index in fields array
    Array<int> field_usage; ///< Usage count or flags for each field

    mutable std::vector<Array<StateType*>> state_memory; ///< Owned: use id->field_index to index into this array
                                                         /// nfields x ngrad (to store primal and daul)
private:
    int gradient_order = 0; ///< Order of the gradient (0 for primal, 1 for first-order, etc.)
protected:

    int max_depth = 0; ///< Maximum depth of the graph
    bool is_sorted = false; ///< Is the graph topologically sorted?
    bool is_assembled = false; ///< Is the graph assembled?

    GraphOperation* dag_op = nullptr; ///< Pointer to the operation representing the entire DAG
    mutable DualGraph *grad_dag = nullptr; ///< Gradient dag operator
    mutable Operator *fdj_op = nullptr; ///< Finite difference jacobian operator (TODO: Remove this)
    mutable BlockOperator *jacobian = nullptr; ///< BlockOperator for the Jacobian (TODO: Remove this)

    friend class DualGraph; ///< Allow DualGraph to access protected members
public:
    /**
       @brief Construct a new DAG with a total number of expected operators.
       @param nop (Optional) Total number of expected operators
     */
    DAGraph(int nops = 0, int nfields = 0);

protected:
    // Force tape use for now
    void AddOperation(GraphOperation *op);
public:

    /// @brief Get the number of coupled operators
    int Size() const {return operations.Size();}

    /// @brief Get the operator at index @a i
    GraphOperation &GetOperation(const int i)
    {
        int nop = operations.Size();
        MFEM_ASSERT(i >= 0 && i < nop,
                    "index [" << i << "] is out of range [0," << nop << ")");
        return *operations[i];
    }

    virtual void Assemble();
    bool IsAssembled() const { return is_assembled; }

    virtual void Sort();
    bool IsSorted() const { return is_sorted; }

    void ComputeDepth(bool reverse = false);

    /// Allocate memory for the DAG's intermediate states and I/O fields
    /// I/O to dag comes from the x/y in Mult(x,y), hence often don't need
    /// to be allocated
    void AllocateMemory(bool allocate_IO = true);
    void ClearMemory();

    virtual void SetGradientOrder(int order) { gradient_order = order; }
    int GetGradientOrder() const { return gradient_order; }

protected:
    // This changes intermediate state; restrict user call
    virtual void UpdateState(const MultiVector &x)
    {
        MFEM_ABORT("Function not overridden for this class.")
    }

    inline int FieldIndex(const Field &field) const
    {
        const bool has_field = id_to_field_index.Has(field.ID());
        MFEM_ASSERT(has_field, "Field with ID " << field.ID()
                    << " is not registered in the DAG.");
        return id_to_field_index.Get(field.ID());
    }

    inline bool HasField(const Field &field) const
    {
        return id_to_field_index.Has(field.ID());
    }

    // Get state memory to copy and store primal in dual graph
    // Get up to the @a igrad-th gradient of the state for a given field
    virtual void GetState(Field &field, MultiVector &state, int igrad = 0) const
    {
        MFEM_ASSERT(igrad >= 0, "The ith gradient must be non-negative.");

        state.SetNumBlocks(igrad + 1);
        // MFEM_ASSERT(state.NumBlocks() > igrad, "State size " << state.NumBlocks()
        //             << " is less than the requested gradient indices " << igrad);

        const int idx = FieldIndex(field);

        // For now enforce the two are the same fields, instead of just matching IDs
        MFEM_ASSERT(&field == fields[idx], "Field with ID " << field.ID()
                    << " does not match the registered field in the DAG.");

        // Get all the gradients for this field upto igrad (0 for primal, 1 for primal & dual, etc.)
        for(int i = 0; i <= igrad; ++i)
        {
            // Force storage as const to avoid accidental modification of the state memory
            state.MakeRef(i, std::as_const(*state_memory[idx][i]));
        }
    }

public:
    void SetOffsets(const Array<int> &inoff, const Array<int> &outoff) override
    {
        GraphOperator::SetOffsets(inoff, outoff);
        width = inoff.Last();
        height = outoff.Last();
    }

protected:
    /// Users should use Mult instead of calling Execute directly.
    virtual void Execute(const Array<bool> &op_mask, bool reverse = false) const;
public:
    void Mult(const Vector &x, Vector &y) const override;
    void MultMV(const MultiVector &x, MultiVector &y) const override;

    void MultTranspose(const Vector &x, Vector &y) const override;
    void MultTransposeMV(const MultiVector &x, MultiVector &y) const override;

    Operator& GetGradient(const Vector &x) const override;
    Operator& GetGradientMV(const MultiVector &x) const override;

    // Taping operations
    void Watch(std::initializer_list<Field*> fields_list) override;
    void StopRecording(std::initializer_list<Field*> outputs_list) override;
    void ClearTape() override;
protected: // This should be protected; TODO: can be made public to manually add operations
    void RegisterOperation(GraphOperation *op) override;
public:

    virtual void Reset();
    ~DAGraph();
};

// Represents the linear action of an operator, J(x0), parameterized by x0 (i.e., y = J(x0) * x)
class DualGraph : public DAGraph
{
protected:
    mutable const DAGraph *primal_dag = nullptr; ///< Pointer to the primal dag operator

    mutable Operator *grad_op = nullptr; ///< DAG Jacobian; references blocks owned by J_ops
    mutable Array2D<Operator*> J_ops; ///< Per-field Jacobian w.r.t. DAG inputs, owned
public:
    DualGraph(const DAGraph &primal_dag);
    ~DualGraph();
    void Assemble() override;
    void UpdateState(const MultiVector &x) override;

    template<typename T>
    void Assemble(Array2D<T*> &dfdx, bool clear_memory = false);

protected:
    void ClearMemory(bool clear_primal = false);

    template <typename T>
    void Execute(const Array<bool> &op_mask, bool reverse = false);
public:

};

} //mfem namespace

#endif
