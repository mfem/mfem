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

#include "multiapp.hpp"

namespace mfem
{

// #define PRINT_MESSAGE(msg) \
//    { if (Mpi::Root()) { std::cout << msg << std::endl; } }

int GetValidID(int id, int& current, int lb, int ub)
{
    return (id >= lb && id <= ub) ? id : current++;
}

void BlockVectorToMultiVector(BlockVector &bv, MultiVector &mv)
{
    int nblocks = bv.NumBlocks();
    mv.SetNumBlocks(nblocks);
    for (int i = 0; i < nblocks; i++) { mv.MakeRef(i, bv.GetBlock(i)); }
}

 HypreParMatrix* VectorToHypreParMatrix(const Vector &v, ParFiniteElementSpace *fes)
{
    int local_size = fes->GetTrueVSize();
    MFEM_ASSERT(v.Size() == local_size,
                "Vector size does not match local size of ParFiniteElementSpace.");
    SparseMatrix *local_matrix = new SparseMatrix(local_size, local_size);
    for (int i = 0; i < local_size; i++) { local_matrix->Set(i, i, v[i]); }
    local_matrix->Finalize();
    HypreParMatrix *H = new HypreParMatrix(fes->GetComm(), fes->GlobalTrueVSize(),
                                           fes->GetTrueDofOffsets(), local_matrix);
    H->SetOwnerFlags(1, 1, 1);
    return H;
}

template<typename T, typename>
void BlockOperatorToArray2D(BlockOperator &B, Array2D<T*> &A)
{
    int nrow = B.NumRowBlocks();
    int ncol = B.NumColBlocks();
    A.SetSize(nrow, ncol);
    for (int i = 0; i < nrow; i++)
    {
        for (int j = 0; j < ncol; j++)
        {
            A(i, j) = static_cast<T*>(&B.GetBlock(i, j));
        }
    }
}

template<typename T, typename>
BlockOperator* Array2DToBlockOperator(const Array2D<T*> &A)
{
    int nrow = A.NumRows();
    int ncol = A.NumCols();

    Array<int> row_offsets(nrow + 1);
    row_offsets[0] = 0;
    for (int i = 0; i < nrow; i++)
    {
        int height = A(i, 0) ? A(i, 0)->Height() : 0;
        row_offsets[i + 1] = row_offsets[i] + height;
    }

    Array<int> col_offsets(ncol + 1);
    col_offsets[0] = 0;
    for (int j = 0; j < ncol; j++)
    {
        int width = A(0, j) ? A(0, j)->Width() : 0;
        col_offsets[j + 1] = col_offsets[j] + width;
    }

    BlockOperator *B = new BlockOperator(row_offsets, col_offsets);
    for (int i = 0; i < nrow; i++)
    {
        for (int j = 0; j < ncol; j++)
        {
            B->SetBlock(i, j, A(i, j));
        }
    }
    return B;
}

template BlockOperator* Array2DToBlockOperator(const Array2D<SparseMatrix*> &A);
template BlockOperator* Array2DToBlockOperator(const Array2D<HypreParMatrix*> &A);
template void BlockOperatorToArray2D(BlockOperator &B, Array2D<SparseMatrix*> &A);
template void BlockOperatorToArray2D(BlockOperator &B, Array2D<HypreParMatrix*> &A);

void Mult(const Array2D<const SparseMatrix*> &A, const Array2D<const SparseMatrix*> &B, Array2D<SparseMatrix*> &C)
{
    int nrow = A.NumRows();
    int ncol = B.NumCols();
    int k = A.NumCols();

    MFEM_ASSERT(A.NumCols() == B.NumRows(), "Incompatible block matrix dimensions.");
    C.SetSize(nrow, ncol);
    for (int i = 0; i < nrow; i++)
    {
        for (int j = 0; j < ncol; j++)
        {
            SparseMatrix *sum = nullptr;
            for (int l = 0; l < k; l++)
            {
                if (A(i, l) && B(l, j))
                {
                    SparseMatrix *prod = Mult(*A(i, l), *B(l, j));
                    if (sum)
                    {
                        SparseMatrix *tmp = Add(*sum, *prod);
                        delete sum;
                        delete prod;
                        sum = tmp;
                    }
                    else
                    {
                        sum = prod;
                    }
                }
            }
            C(i, j) = sum;
        }
    }
}

void Mult(const Array2D<const HypreParMatrix*> &A, const Array2D<const HypreParMatrix*> &B, Array2D<HypreParMatrix*> &C)
{
    int nrow = A.NumRows();
    int ncol = B.NumCols();
    int k = A.NumCols();
    MFEM_ASSERT(A.NumCols() == B.NumRows(), "Incompatible block matrix dimensions.");
    C.SetSize(nrow, ncol);
    for (int i = 0; i < nrow; i++)
    {
        for (int j = 0; j < ncol; j++)
        {
            HypreParMatrix *sum = nullptr;
            for (int l = 0; l < k; l++)
            {
                if (A(i, l) && B(l, j))
                {
                    HypreParMatrix *prod = ParMult(A(i, l), B(l, j), true);
                    if (sum)
                    {
                        HypreParMatrix *tmp = ParAdd(sum, prod);
                        tmp->CopyRowStarts();
                        tmp->CopyColStarts();
                        delete sum;
                        delete prod;
                        sum = tmp;
                    }
                    else
                    {
                        sum = prod;
                    }
                }
            }
            C(i, j) = sum;
        }
    }
}

void GraphOperation::Execute(const Array<const StateType*> &x, Array<StateType*> &y, bool reverse) const
{
    MFEM_ASSERT(!reverse, "Reverse execution not supported.");
    MultiVector xmv, ymv;
    IterableToMultiVector<const Vector&>(x, xmv,
                          [](const StateType *v) -> const Vector& { return *v; });
    IterableToMultiVector<Vector&>(y, ymv,
                          [](StateType *v) -> Vector& { return *v; });
    execute(xmv, ymv);
}

GraphOperation *GraphOperation::GetGradient() const
{
    return new GraphOperationGradient(const_cast<GraphOperation&>(*this), inputs, inputs, outputs,
                                      grad, grad_transpose);
}

GraphOperation *GraphOperation::GetDerivative(int y, int x) const
{
    auto fy = outputs[y];
    auto fx = inputs[x];
    return new GraphOperationGradient(const_cast<GraphOperation&>(*this), inputs,
                                      Array<Field*>({fx}), Array<Field*>({fy}),
                                      grad, grad_transpose);
}

GraphOperationGradient::GraphOperationGradient(GraphOperation &primal_op, InputType primal_in,
                                               InputType in, OutputType out,
                                               GradFunc grad, GradFunc grad_transpose) :
                                               GraphOperation(nullptr, in, out, nullptr, nullptr),
                                               primal_op(&primal_op), primal_input(primal_in)
{
    if(grad)
    {
        execute = [func = grad, &x0 = primal](const MultiVector &x, MultiVector &y)
                  { func(x0, x, y); };
    }
    else
    {
        execute = [&J = op](const MultiVector &x, MultiVector &y)
                  { J->MultMV(x, y); };
    }
    if(grad_transpose)
    {
        execute_transpose = [func = grad_transpose, &x0 = primal](const MultiVector &x, MultiVector &y)
                            { func(x0, x, y); };
    }
    else
    {
        execute_transpose = [&J = op](const MultiVector &x, MultiVector &y)
                              { J->MultTransposeMV(x, y); };
    }
}

void GraphOperationGradient::SetPrimal(const Array<const StateType*> &x)
{
    int n = x.Size();
    int nprimal = primal_input.Size();
    MFEM_VERIFY(n == nprimal, "Mismatch in number of blocks and primal input size.");

    primal.SetNumBlocks(n);
    for(int i = 0; i < n; i++)
    {
        primal.MakeRef(i, std::as_const(*x[i]));
    }
    if(!grad) // Gradient closure was not provided; build and store the Jacobian
    {
        op = &primal_op->GetOperator().GetGradientMV(primal);
    }
}

void GraphOperationGradient::Execute(const Array<const StateType*> &x, Array<StateType*> &y, bool reverse) const
{
    MultiVector xmv, ymv;
    IterableToMultiVector<const Vector&>(x, xmv,
                          [](const StateType *v) -> const Vector& { return *v; });
    IterableToMultiVector<Vector&>(y, ymv,
                          [](StateType *v) -> Vector& { return *v; });
    return (reverse) ? execute_transpose(xmv, ymv): execute(xmv, ymv);
}

void GraphOperationGradient::Execute(const Array2D<const SparseMatrix*> &x, Array2D<SparseMatrix*> &y,
                                     bool reverse) const
{
    MFEM_ABORT("Array2D<SparseMatrix*> execution not implemented.");
}

void GraphOperationGradient::Execute(const Array2D<const HypreParMatrix*> &x, Array2D<HypreParMatrix*> &y,
                                     bool reverse) const
{
    Array2D<const HypreParMatrix*> grad_op;
    BlockOperator *block_op = dynamic_cast<BlockOperator*>(op);
    MFEM_VERIFY(block_op != nullptr, "Operator is not a BlockOperator.");
    BlockOperatorToArray2D(*block_op, grad_op);
    Mult(grad_op, x, y);
}

void GraphOperator::RegisterFields(std::initializer_list<Field*> inputs,
                               std::initializer_list<Field*> outputs,
                               GraphOperation::ExecuteFunc execute,
                               GraphOperation::GradFunc grad,
                               GraphOperation::GradFunc grad_transpose)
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
        // Register the operation on the tape
        // auto op = new GraphOperation(*this, inputs, outputs, execute, grad, grad_transpose); // TODO: Possibly remove
        auto op = new GraphOperation(*this, Array<Field*>(inputs), Array<Field*>(outputs), execute, grad, grad_transpose);
        tape->RegisterOperation(op);
    }
    else
    {   // Same tape but not recording, or no tape at all
        // Should we abort or do nothing?
        MFEM_ABORT("Input fields are not being recorded on a tape. Cannot register operation.");
    }
}

void GraphOperator::RegisterFields(std::initializer_list<Field*> inputs,
                               std::initializer_list<Field*> outputs)
{
    auto execute = [this](const MultiVector &x, MultiVector &y) { this->MultMV(x, y); };
    auto grad_mult = nullptr;
    auto grad_mult_transpose = nullptr;
    RegisterFields(inputs, outputs, execute, grad_mult, grad_mult_transpose);
}

DAGraph::DAGraph(const int nops, const int nfields) : GraphOperator()
{
    int reserve_ops = (nops > 0) ? nops : max_ops;
    operations.Reserve(reserve_ops);
    op_owned.Reserve(reserve_ops);

    int reserve_fields = (nfields > 0) ? nfields : max_fields;
    fields.Reserve(reserve_fields);
    state_memory.reserve(reserve_fields);
}

DAGraph::~DAGraph()
{
    Reset();
}

void DAGraph::Reset()
{
    for(auto op : operations)
    {
        if(op) { delete op; op = nullptr; }
    }

    if(dag_op) { delete dag_op; dag_op = nullptr; }
    if(grad_dag) { delete grad_dag; grad_dag = nullptr; }

    fields.DeleteAll();
    operations.DeleteAll();
    op_depth.DeleteAll();
    op_owned.DeleteAll();
    id_to_op_index.clear();
    id_to_field_index.clear();

    is_sorted = false;
    is_assembled = false;

    ClearMemory();
    if(fdj_op) { delete fdj_op; fdj_op = nullptr; }
}

void DAGraph::AllocateMemory(bool allocate_IO)
{
    bool memory_allocated = state_memory.size() > 0;
    MFEM_ASSERT(!memory_allocated, "Memory has already been allocated."
                << "Call ClearMemory() before allocating again.");

    if(!dag_op) { MFEM_ABORT("DAG not constructed."); }

    auto inputs = dag_op->inputs;
    auto outputs = dag_op->outputs;

    // Allocate memory for state memory for each field
    // Current done as part of AddOperation
    const int grad_order = GetGradientOrder() + 1;
    const int nfields = fields.Size();
    state_memory.resize(nfields);
    for (auto f : fields)
    {
        const int idx = f->ID();
        MFEM_ASSERT(idx < nfields, "Field index out of bounds.");

        // Check if ID matches the inputs or output fields
        bool found = false;
        if(!allocate_IO)
        {
            for (auto & inout : {inputs, outputs})
            {
                for (auto & fio : inout)
                {
                    if(fio->ID() == idx) { found = true; break; }
                }
            }
        }
        if(found) { continue; }
        
        state_memory[idx] = Array<StateType*>(grad_order);
        auto &fmem = state_memory[idx];
        for (int i = 0; i < grad_order; i++)
        {
            if(!fmem[i]) { fmem[i] = f->MakeNew(); }
        }
    }
}

void DAGraph::ClearMemory()
{
    const int n = state_memory.size();
    for(int i = 0; i < n; i++)
    {
        const int ngrad = state_memory[i].Size();
        auto stmem = state_memory[i];
        for(int j = 0; j < ngrad; j++)
        {
            if(stmem[j]) { delete stmem[j]; stmem[j] = nullptr; }
        }
        stmem.DeleteAll();
    }
    state_memory.clear();
}

void DAGraph::Assemble()
{
    // Sort graph nodes topologically to ensure correct execution order
    // Ordering is not unique, hence, id->op_index maps are needed
    Sort();

    // Compute depth of the graph nodes in reverse order
    const bool reverse = true;
    ComputeDepth(reverse);

    // Delete any existing gradient operator as node ordering may have changed
    if (grad_dag) { delete grad_dag; grad_dag = nullptr; }

    // Check if memory was allocated for all fields
    const int igrad = GetGradientOrder();
    for (auto &f : fields)
    {
        const int idx = FieldIndex(*f);
        auto &fmem = state_memory[idx];
        MFEM_ASSERT(!fmem.IsEmpty(), "State memory not allocated for field with ID " << f->ID());
        MFEM_ASSERT(fmem.Size() > igrad, "Field " << f->Name() << " (ID: " << f->ID()
                        << ") does not have enough memory allocated. Expected at least "
                        << igrad + 1 << ", but got " << fmem.Size() << ".")
    }

    is_assembled = true;
}

void DAGraph::Sort()
{
    int nop = operations.Size();
    Array<int> sorted_indices;
    sorted_indices.Reserve(nop);

    Array<bool> visited(nop);
    visited = false; // Initialize all nodes as unvisited

    // Perform a depth-first search to sort the nodes topologically
    std::function<void(int)> DepthFirstSearch = [&](int op_index)
    {
        if(visited[op_index]) return;
        visited[op_index] = true;
        auto iop = operations[op_index];
        for(auto input_field : iop->inputs) // Visit all dependencies
        {
            const int in_id = input_field->ID();
            for(int j=0; j < nop; j++)
            {
                auto jop = operations[j];
                if(jop == iop) continue;
                for(auto output_field : jop->outputs)
                {
                    if(in_id == output_field->ID()) // Compare by unique ID
                    {
                        DepthFirstSearch(j);
                    }
                }
            }
        }
        sorted_indices.push_back(op_index);
    };

    for(int i=0; i < nop; i++) { DepthFirstSearch(i); }

    // check if already sorted
    bool already_sorted = true;
    for(int i=0; i < nop; i++)
    {
        if(sorted_indices[i] != i)
        {
            already_sorted = false;
            break;
        }
    }

    if(!already_sorted)
    {
        operations.Permute(sorted_indices);
        op_owned.Permute(sorted_indices); // Ownership not used
    }

    field_usage.SetSize(fields.Size());
    field_usage = 0;
    for(int i=0; i < nop; i++)
    {
        auto op = operations[i];
        // Count usage for input fields
        for(auto *f : op->inputs)
        {
            int idx = FieldIndex(*f);
            field_usage[idx]++;
        }
        for(auto *f : op->outputs)
        {
            id_to_op_index.Register(f->ID(), i);
        }
    }
    is_sorted = true;
}

void DAGraph::ComputeDepth(bool reverse)
{
    // Compute depth of ordered nodes
    int nop = operations.Size();
    op_depth.SetSize(nop);
    op_depth = 0;

    auto get_index = [nop, reverse](int i) { return reverse ? nop - 1 - i : i; };
    for(int i=0; i < nop; i++)
    {
        int maxdepth = 0;
        int idx = get_index(i);
        auto iop = operations[idx];
        auto ifields = (reverse) ? iop->outputs : iop->inputs;
        for(auto input_field : ifields)
        {
            const int in_id = input_field->ID();
            for(int j=0; j < i; j++)
            {
                int jdx = get_index(j);
                auto jop = operations[jdx];
                if(jop == iop) continue;
                auto jfields = (reverse) ? jop->inputs : jop->outputs;
                for(auto output_field : jfields)
                {
                    if(in_id == output_field->ID()) // Compare by unique ID
                    {
                        maxdepth = std::max(maxdepth, op_depth[jdx] + 1);
                    }
                }
            }
        }
        op_depth[idx] = maxdepth;
        max_depth = std::max(max_depth, maxdepth);
    }
}

void DAGraph::Watch(std::initializer_list<Field*> fields_list)
{
    // Clear the operation for the new recording
    Reset();

    // dag_op = new GraphOperation(*this, fields_list, {}); // TODO: Possibly remove
    Array<Field*> empty;
    dag_op = new GraphOperation(*this, Array<Field*>(fields_list), empty);

    // Set the tape for each watched field
    for(auto &f : dag_op->inputs) { f->SetTape(this); }
}

void DAGraph::AddOperation(GraphOperation *op)
{
    operations.push_back(op);
    // Register input fields and id->index mapping
    const int grad_order = GetGradientOrder() + 1; // Instead of grad_order of dag,
                                                  // we can use grad_order of operation
                                                  // For finitely differetiable operators

    for (auto & inout : {op->inputs, op->outputs})
    {
        for (auto & f : inout)
        {
            if(!HasField(*f))
            {
                fields.push_back(f);
                id_to_field_index.Register(f->ID(), fields.Size() - 1);

                // Reserve state memory for each field
                // TODO: Maybe include a flag to not allocate memory while taping
                state_memory.push_back(Array<StateType*>());
                auto &fmem = state_memory.back();
                fmem.Reserve(grad_order);
                for(int i = 0; i < grad_order; i++)
                {
                    fmem.push_back(f->MakeNew()); // Allocate new memory (owned by dag)
                }
            }
        }
    }

    op_owned.push_back(true); // For now, we own the operations
    is_sorted = false;
    is_assembled = false;
}

void DAGraph::RegisterOperation(GraphOperation *op)
{
    if(is_recording)
    {
        for(auto &f : op->inputs)
        {   // Check if this is the tape for input fields
            if(f->GetTape() != this)
            {
                MFEM_ABORT("Input field " << f->Name() << " (ID: " << f->ID()
                        << ") is not being recorded on this tape.");
            }
        }
        for(auto &f : op->outputs)
        {   // Check if output is already registered in the DAG
            const bool has_output = HasField(*f);
            if(has_output)
            {
                MFEM_ABORT("Output field " << f->Name() << " (ID: " << f->ID()
                        << ") is already registered in the DAG.");
            }
        }
    }

    AddOperation(op);

    if(is_recording)
    {   // Set this as tape for all outputs to be watched
        for(auto &f : op->outputs) { f->SetTape(this); }
    }
}

void DAGraph::StopRecording(std::initializer_list<Field*> outputs_list)
{
    int ninputs = dag_op->inputs.Size();
    int noutputs = outputs_list.size();

    MFEM_ASSERT((ninputs > 0) && (noutputs > 0),
                "Must have at least one input and one output field. Total inputs: "
                << ninputs << ", total outputs: " << noutputs);

    // Check if all output of DAG are output of operations in the DAG
    // by checking if the fields are registered
    for(auto &f : outputs_list)
    {
        if(!HasField(*f))
        {
            MFEM_ABORT("Output field " << f->Name() << " (ID: " << f->ID()
                        << ") is not registered in the DAG.");
        }
    }

    dag_op->outputs = Array<Field*>(outputs_list);

    // Clear the recorded fields after stopping recording and
    // nullifying the tape association for each tracked field
    is_recording = false;
    ClearTape();
}

void DAGraph::ClearTape()
{
    for (auto op : operations)
    {
        for (auto &f : op->inputs) { f->SetTape(nullptr); }
        for (auto &f : op->outputs) { f->SetTape(nullptr); }
    }
}

void DAGraph::Mult(const Vector &x, Vector &y) const
{
    MFEM_ASSERT(width == x.Size(), "Input vector size (" << x.Size()
                << ") must match matrix width (" << width << ")");

    MFEM_ASSERT(height == y.Size(), "Output vector size (" << y.Size()
                << ") must match matrix height (" << height << ")");

    auto [inoffsets, outoffsets] = GetOffsets();
    BlockVector xb(x.GetData(), inoffsets);
    BlockVector yb(y.GetData(), outoffsets);
    MultiVector xmv, ymv;

    BlockVectorToMultiVector(xb, xmv);
    BlockVectorToMultiVector(yb, ymv);

    MultMV(xmv, ymv);
}

void DAGraph::MultMV(const MultiVector &x, MultiVector &y) const
{
    MFEM_ASSERT(is_sorted, "Graph is not sorted. Please call Sort().");

    auto inputs = dag_op->inputs;
    auto outputs = dag_op->outputs;

    MFEM_ASSERT(inputs.Size() == x.NumBlocks(), "Number of input blocks (" << x.NumBlocks()
                << ") must match number of input fields (" << inputs.Size() << ")");

    MFEM_ASSERT(outputs.Size() == y.NumBlocks(), "Number of output blocks (" << y.NumBlocks()
                << ") must match number of output fields (" << outputs.Size() << ")");

    // The memory for input and output does not need to be allocated
    // It comes as arguments to this function loop over inputs and outputs.
    int iin = 0, iout = 0;
    const int igrad = GetGradientOrder();
    for (auto &f : inputs)
    {
        const int idx = FieldIndex(*f);
        auto &fmem = state_memory[idx];
        if(fmem[igrad] != nullptr) { delete fmem[igrad]; } // Delete existing memory if any
        fmem[igrad] = const_cast<StateType*>(&x[iin++]); // Point dag's memory to inputs
    }
    for (auto &f : outputs)
    {
        const int idx = FieldIndex(*f);
        auto &fmem = state_memory[idx];
        if(fmem[igrad] != nullptr) { delete fmem[igrad]; } // Delete existing memory if any
        fmem[igrad] = &y[iout++]; // Point dag's memory to outputs
    }

    const bool reverse = false;
    Array<bool> empty_mask;
    Execute(empty_mask, reverse); // Execute the DAG with the current state memory

    // Resetting the state memory for the current
    // gradient order to nullptr after execution
    for (auto & inout : {inputs, outputs})
    {
        for (auto & f : inout)
        {
            const int idx = FieldIndex(*f);
            state_memory[idx][igrad] = nullptr; // Reset to nullptr after deletion
        }
    }
}

void DAGraph::MultTranspose(const Vector &x, Vector &y) const
{
    MFEM_ASSERT(height == x.Size(), "Input vector size (" << x.Size()
                << ") must match matrix height (" << height << ")");

    MFEM_ASSERT(width == y.Size(), "Output vector size (" << y.Size()
                << ") must match matrix width (" << width << ")");

    auto [inoffsets, outoffsets] = GetOffsets();
    BlockVector xb(x.GetData(), outoffsets);
    BlockVector yb(y.GetData(), inoffsets);
    MultiVector xmv, ymv;

    BlockVectorToMultiVector(xb, xmv);
    BlockVectorToMultiVector(yb, ymv);

    MultTransposeMV(xmv, ymv);
}

void DAGraph::MultTransposeMV(const MultiVector &x, MultiVector &y) const
{
    MFEM_ASSERT(is_sorted, "Graph is not sorted. Please call Sort().");

    auto inputs = dag_op->inputs;
    auto outputs = dag_op->outputs;

    MFEM_ASSERT(outputs.Size() == x.NumBlocks(), "Number of input blocks (" << x.NumBlocks()
                << ") must match number of outputs fields (" << outputs.Size() << ")");

    MFEM_ASSERT(inputs.Size() == y.NumBlocks(), "Number of output blocks (" << y.NumBlocks()
                << ") must match number of inputs fields (" << inputs.Size() << ")");

    // The memory for input and output does not need to be allocated
    // It comes as arguments to this function loop over inputs and outputs.
    int iin = 0, iout = 0;
    const int igrad = GetGradientOrder();
    for (auto &f : inputs) // TODO: Should this be 'outputs' for reverse-mode?
    {
        const int idx = FieldIndex(*f);
        auto &fmem = state_memory[idx];
        if(fmem[igrad] != nullptr) { delete fmem[igrad]; } // Delete existing memory if any
        fmem[igrad] = const_cast<StateType*>(&x[iin++]); // Point dag's memory to inputs
    }
    for (auto &f : outputs) // TODO: Should this be 'inputs' for reverse-mode?
    {
        const int idx = FieldIndex(*f);
        auto &fmem = state_memory[idx];
        if(fmem[igrad] != nullptr) { delete fmem[igrad]; } // Delete existing memory if any
        fmem[igrad] = &y[iout++]; // Point dag's memory to outputs
    }

    const bool reverse = true;
    Array<bool> empty_mask;
    Execute(empty_mask, reverse); // Call the reverse execution for the DAG

    // Resetting the state memory for the current
    // gradient order to nullptr after execution
    for (auto & inout : {inputs, outputs})
    {
        for (auto & f : inout)
        {
            const int idx = FieldIndex(*f);
            state_memory[idx][igrad] = nullptr; // Reset to nullptr after deletion
        }
    }
}

void DAGraph::Execute(const Array<bool> &op_mask, bool reverse) const
{
    MFEM_ASSERT(is_sorted, "Graph is not sorted. Please call Sort().");

    Array<const StateType*> xarr;
    Array<StateType*> yarr;
    const int igrad = GetGradientOrder();

    // Determine the iteration order for the operations based on the reverse flag.
    auto [istart, iend, istep] = reverse ? std::make_tuple(operations.Size() - 1, -1, -1) :
                                           std::make_tuple(0, operations.Size(), 1);

    // Determine the order of input and output fields based on the reverse flag.
    auto fetch_io = reverse ? [](GraphOperation *op){ return std::make_tuple(op->outputs, op->inputs); }:
                              [](GraphOperation *op){ return std::make_tuple(op->inputs, op->outputs); };

    bool use_op_mask = op_mask.Size() == operations.Size();
    for(int iop = istart; iop != iend; iop += istep)
    {
        if(use_op_mask && !op_mask[iop]) { continue; } // Skip operation if masked

        auto op = operations[iop];
        auto [inputs, outputs] = fetch_io(op);
        xarr.SetSize(inputs.Size());
        yarr.SetSize(outputs.Size());
        int iin = 0, iout = 0;
        for (auto &f : inputs)
        {
            const int idx = FieldIndex(*f);
            xarr[iin++] = state_memory[idx][igrad]; 
        }

        for (auto &f : outputs)
        {
            const int idx = FieldIndex(*f);
            yarr[iout++] = state_memory[idx][igrad]; 
        }

        op->Execute(xarr, yarr, reverse);
    }
}

Operator& DAGraph::GetGradient(const Vector &x) const
{
    auto [inoffsets, outoffsets] = GetOffsets();
    BlockVector xb(x.GetData(), inoffsets);
    MultiVector xmv;
    BlockVectorToMultiVector(xb, xmv);

    // TODO: remove the finite difference jacobian option
    if(gradient_mode == GradientMode::ALGORITHMIC_DIFFERENTIATION ||
       gradient_mode == GradientMode::ASSEMBLE)
    {
        return GetGradientMV(xmv);
    }
    else
    {
        if(!fdj_op)
        {
            fdj_op = new future::FDJacobian(*this, x);
        }
        else
        {
            auto fd_op = dynamic_cast<future::FDJacobian*>(fdj_op);
            fd_op->GetGradient(x);
        }
        return *fdj_op;
    }
}

Operator &DAGraph::GetGradientMV(const MultiVector &x) const
{
    if(!grad_dag)
    {
        grad_dag = new DualGraph(*this);
        grad_dag->Assemble();

        Array<const StateType*> xarr(x.NumBlocks());
        MultiVectorToIterable(x, xarr,
                              [](const StateType *&v, const Vector &mv) { v = &mv; });
        grad_dag->UpdateState(xarr);
    }
    else
    {
        Array<const StateType*> xarr(x.NumBlocks());
        MultiVectorToIterable(x, xarr,
                             [](const StateType *&v, const Vector &mv) { v = &mv; });
        grad_dag->UpdateState(xarr);
    }

    if(gradient_mode == GradientMode::ASSEMBLE)
    {
        Array2D<HypreParMatrix*> J;
        const bool clear_memory = false;
        grad_dag->Assemble(J,clear_memory);

        if(jacobian) { delete jacobian; jacobian = nullptr; }
        jacobian = Array2DToBlockOperator(J);
        jacobian->owns_blocks = 1;

        return *jacobian;
    }
    return *grad_dag;
}

DualGraph::DualGraph(const DAGraph &primal) : DAGraph(primal.Size()),
                                            primal_dag(&primal)
{
    SetGradientOrder(primal.GetGradientOrder() + 1);
    auto [inoffsets, outoffsets] = primal_dag->GetOffsets();
    SetOffsets(inoffsets, outoffsets);

    auto pdag_op = primal_dag->dag_op;
    auto inputs  = pdag_op->inputs;
    auto outputs = pdag_op->outputs;

    dag_op = new GraphOperation(*this, {}, {});
    dag_op->inputs = inputs;
    dag_op->outputs = outputs;
}

DualGraph::~DualGraph()
{
    ClearMemory();
}

void DualGraph::Assemble()
{
    // For now, insert operations as gradients of the primal operations
    for (auto pop : primal_dag->operations)
    {
        auto dual_op = pop->GetGradient(); // Allocates new operation
        AddOperation(dual_op); // Transfer ownership
    }

    DAGraph::Assemble();
    const int nin = dag_op->inputs.Size(), nout = dag_op->outputs.Size();
    const bool reverse = (nout > nin) ? false : true; // Forward vs. Reverse-Mode
    ComputeDepth(reverse);
}

void DualGraph::UpdateState(const Array<const StateType*> &x)
{
    auto inputs = dag_op->inputs;
    MFEM_ASSERT(inputs.Size() == x.Size(), "Number of input blocks (" << x.Size()
                << ") must match number of input fields (" << inputs.Size() << ")");

    int nop = primal_dag->operations.Size();
    const int ipgrad = primal_dag->GetGradientOrder();

    // Copy input into the memory for input field (outputs are done below)
    // Fetch grads from primal from igrad = 0 to igrad = ipgrad - 1
    Array<const StateType*> primal_state;
    if(ipgrad > 0) { primal_state.SetSize(ipgrad); }
    int iin = 0, iout = 0;
    for (auto &f : inputs)
    {
        const int idx = FieldIndex(*f);
        f->MakeCopy(x[iin++], state_memory[idx][ipgrad]);
        if(ipgrad > 0)
        {   // Get up to ipgrad-1 gradient of the state for input field
            primal_dag->GetState(*f, primal_state, ipgrad-1);
            for (int ig = 0; ig < ipgrad; ig++) // Copy the state to dag's memory
            {
                f->MakeCopy(primal_state[ig], state_memory[idx][ig]);
            }
        }
    }

    Array<const StateType*> xarr;
    Array<StateType*> yarr;
    for (int iop = 0; iop < nop; iop++)
    {
        auto pop = primal_dag->operations[iop];
        auto [isz, osz] = pop->Sizes();
        xarr.SetSize(isz);
        yarr.SetSize(osz);

        iin = 0; iout = 0;
        for (auto &f : pop->inputs)
        {
            const int idx = FieldIndex(*f);
            xarr[iin++] = state_memory[idx][ipgrad];
        }

        for (auto &f : pop->outputs)
        {
            const int idx = FieldIndex(*f);
            yarr[iout++] = state_memory[idx][ipgrad];

            if(ipgrad > 0) //Also store the intermediate and final outputs
            {
                primal_dag->GetState(*f, primal_state, ipgrad-1);
                for (int ig = 0; ig < ipgrad; ig++)
                {
                    f->MakeCopy(primal_state[ig], state_memory[idx][ig]);
                }
            }
        }

        if(primal_dag->op_depth[iop] > 0) // Only execute nodes that are not leaves
        {
            pop->Execute(xarr, yarr);
        }
        operations[iop]->SetPrimal(xarr);
    }
}

template <typename T>
void DualGraph::Execute(const Array<bool> &op_mask, bool reverse)
{
    // Determine the iteration order for the operations based on the reverse flag.
    auto [istart, iend, istep] = reverse ? std::make_tuple(operations.Size() - 1, -1, -1) :
                                           std::make_tuple(0, operations.Size(), 1);

    // Determine the order of input and output fields based on the reverse flag.
    auto fetch_io = reverse ? [](GraphOperation *op){ return std::make_tuple(op->outputs, op->inputs); }:
                              [](GraphOperation *op){ return std::make_tuple(op->inputs, op->outputs); };

    Array2D<const T*> xb;
    Array2D<T*> yb;
    const int ncol = J_ops.NumCols(); // input or outputs depending on the reverse flag
    bool use_op_mask = (op_mask.Size() == operations.Size());

    for(int iop = istart; iop != iend; iop += istep)
    {
        if(use_op_mask && !op_mask[iop]) { continue; }

        auto op = operations[iop];
        auto [inputs, outputs] = fetch_io(op);
        const int isz = inputs.Size();
        const int osz = outputs.Size();
        xb.SetSize(isz, ncol);
        yb.SetSize(osz, ncol);
        xb = nullptr;
        yb = nullptr;

        int iin = 0, iout = 0;
        for (auto &f : inputs)
        {
            const int idx = FieldIndex(*f);
            for (int icol = 0; icol < ncol; icol++)
            {
                if(J_ops(idx,icol))
                {
                    xb(iin, icol) = static_cast<T*>(J_ops(idx,icol));
                }
            }
            iin++;
        }

        op->Execute(xb, yb, reverse); // J * xb = yb

        for (auto &f : outputs)
        {
            const int idx = FieldIndex(*f);
            for (int icol = 0; icol < ncol; icol++)
            {
                if(J_ops(idx,icol)) { delete J_ops(idx,icol); }
                J_ops(idx,icol) = yb(iout,icol) ? yb(iout,icol) : nullptr;
            }
            iout++;
        }
    }
}

template<typename T>
void DualGraph::Assemble(Array2D<T*> &dfdx, bool clear_memory)
{
    auto inputs = dag_op->inputs;
    auto outputs = dag_op->outputs;
    const int nin = inputs.Size(), nout = outputs.Size();
    const bool reverse = (nout >= nin) ? false : true; // Forward vs. Reverse-Mode

    dfdx.SetSize(nout, nin);
    dfdx = nullptr;

    if(reverse)
    {
        MFEM_ABORT("Reverse mode not implemented yet.");
    }
    else
    {
        J_ops.SetSize(fields.Size(), nin);
        J_ops = nullptr;

        // Seed for JMP (Jacobian Matrix Product)
        int i = 0;
        for (auto &f : inputs)
        {
            const int idx = FieldIndex(*f);
            T* identity = nullptr;
            f->GetIdentity(identity);
            MFEM_VERIFY(identity != nullptr, "Failed to get identity matrix.");
            J_ops(idx,i++) = identity;
        }

        // Propagate through the adjoint DAG to compute the Jacobian blocks
        Array<bool> empty_mask;
        DualGraph::Execute<T>(empty_mask, reverse);

        // Extract the Jacobian blocks into dfdx
        i = 0;
        for(auto &f : outputs)
        {
            const int idx = FieldIndex(*f);
            for(int j = 0; j < nin; j++)
            {
                MFEM_VERIFY(J_ops(idx,j) != nullptr, "Jacobian block is null.");
                dfdx(i, j) = static_cast<T*>(J_ops(idx,j));
                J_ops(idx,j) = nullptr; // Clear the reference since ownership is transferred to dfdx
            }
            i++;
        }
    }

    DualGraph::ClearMemory(clear_memory);
}

template void DualGraph::Execute<SparseMatrix>(const Array<bool> &op_mask, bool reverse);
template void DualGraph::Execute<HypreParMatrix>(const Array<bool> &op_mask, bool reverse);
template void DualGraph::Assemble<SparseMatrix>(Array2D<SparseMatrix*> &dfdx, bool clear_memory);
template void DualGraph::Assemble<HypreParMatrix>(Array2D<HypreParMatrix*> &dfdx, bool clear_memory);


void DualGraph::ClearMemory(bool clear_primal)
{
    for(int i = 0; i < J_ops.NumRows(); i++)
    {
        for(int j = 0; j < J_ops.NumCols(); j++)
        {
            if(J_ops(i,j))
            {
                delete J_ops(i,j);
                J_ops(i,j) = nullptr;
            }
        }
    }
    J_ops.DeleteAll();
    if(clear_primal) { DAGraph::ClearMemory(); }
}

} // namespace mfem
