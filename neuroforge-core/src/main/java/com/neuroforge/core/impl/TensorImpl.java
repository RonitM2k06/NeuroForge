package com.neuroforge.core.impl;

import com.neuroforge.core.*;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.api.TensorStorage;

import java.util.Objects;

/**
 * Concrete implementation of the Tensor interface.
 * Coordinates metadata and manages the lifecycle of the underlying TensorStorage.
 */
public final class TensorImpl implements Tensor {
    private final Shape shape;
    private final Strides strides;
    private final Layout layout;
    private final DType dtype;
    private final Device device;
    private TensorFlags flags;
    private final TensorId id;
    private final TensorStorage storage;
    private final long storageOffset;
    
    private com.neuroforge.core.autograd.GradientNode gradNode;
    private Tensor grad;
    
    private boolean closed;

    /**
     * Internal constructor. Retains ownership over the provided storage.
     */
    TensorImpl(Shape shape, Strides strides, Layout layout, DType dtype, 
               Device device, TensorFlags flags, TensorId id, TensorStorage storage, long storageOffset) {
        this.shape = Objects.requireNonNull(shape, "Shape cannot be null");
        this.strides = Objects.requireNonNull(strides, "Strides cannot be null");
        this.layout = Objects.requireNonNull(layout, "Layout cannot be null");
        this.dtype = Objects.requireNonNull(dtype, "DType cannot be null");
        this.device = Objects.requireNonNull(device, "Device cannot be null");
        this.flags = Objects.requireNonNull(flags, "Flags cannot be null");
        this.id = Objects.requireNonNull(id, "TensorId cannot be null");
        this.storage = Objects.requireNonNull(storage, "Storage cannot be null");
        this.storageOffset = storageOffset;
        
        // The storage is expected to be passed with an initial reference held by the caller/factory.
        // We do not acquire again here to avoid memory leaks.
        this.closed = false;
    }

    private void checkNotClosed() {
        if (closed) {
            throw new IllegalStateException("Tensor has been closed and can no longer be accessed.");
        }
    }

    @Override
    public Shape shape() { checkNotClosed(); return shape; }

    @Override
    public DType dtype() { checkNotClosed(); return dtype; }

    @Override
    public Device device() { checkNotClosed(); return device; }

    @Override
    public TensorFlags flags() { checkNotClosed(); return flags; }

    @Override
    public TensorId id() { checkNotClosed(); return id; }

    @Override
    public TensorStorage storage() { return storage; }
    
    @Override
    public Strides strides() { checkNotClosed(); return strides; }
    
    @Override
    public boolean requiresGrad() { return flags.requiresGrad(); }
    
    @Override
    public Tensor grad() { return grad; }
    
    @Override
    public void backward() { 
        com.neuroforge.core.autograd.BackwardEngine.backward(this); 
    }
    
    @Override
    public Tensor detach() {
        return new TensorImpl(shape, strides, layout, dtype, device, flags.withRequiresGrad(false), TensorId.generate(), storage, storageOffset);
    }
    
    @Override
    public void retainGrad() { /* Simplified */ }
    
    @Override
    public void zeroGrad() { grad = null; }
    
    @Override
    public com.neuroforge.core.autograd.GradientNode gradNode() { return gradNode; }
    
    @Override
    public void setRequiresGrad(boolean r) { this.flags = this.flags.withRequiresGrad(r); }
    
    @Override
    public void setGradNode(com.neuroforge.core.autograd.GradientNode n) { this.gradNode = n; }
    
    @Override
    public void setIsLeaf(boolean l) { this.flags = this.flags.withIsLeaf(l); }
    
    @Override
    public void setGrad(Tensor t) { this.grad = t; }

    public Layout layout() { checkNotClosed(); return layout; }

    @Override
    public synchronized void close() {
        if (!closed) {
            storage.release();
            closed = true;
        }
    }

    // --- Mathematical Operations ---
    
    @Override
    public Tensor add(Tensor other) {
        com.neuroforge.core.ir.OperationMetadata meta = new com.neuroforge.core.ir.OperationMetadata(
            com.neuroforge.core.ir.OperationId.generate(), 
            com.neuroforge.core.ir.OperationType.ADD, 
            this.dtype, 
            this.device, 
            "add"
        );
        com.neuroforge.core.api.Operation op = new com.neuroforge.core.ir.ops.GenericBinaryOperation(meta, this, other);
        return com.neuroforge.core.impl.EagerExecutor.execute(op);
    }

    @Override
    public Tensor sub(Tensor other) {
        com.neuroforge.core.ir.OperationMetadata meta = new com.neuroforge.core.ir.OperationMetadata(
            com.neuroforge.core.ir.OperationId.generate(), 
            com.neuroforge.core.ir.OperationType.SUBTRACT, 
            this.dtype, 
            this.device, 
            "sub"
        );
        com.neuroforge.core.api.Operation op = new com.neuroforge.core.ir.ops.GenericBinaryOperation(meta, this, other);
        return com.neuroforge.core.impl.EagerExecutor.execute(op);
    }

    @Override
    public Tensor mul(Tensor other) {
        com.neuroforge.core.ir.OperationMetadata meta = new com.neuroforge.core.ir.OperationMetadata(
            com.neuroforge.core.ir.OperationId.generate(), 
            com.neuroforge.core.ir.OperationType.MULTIPLY, 
            this.dtype, 
            this.device, 
            "mul"
        );
        com.neuroforge.core.api.Operation op = new com.neuroforge.core.ir.ops.GenericBinaryOperation(meta, this, other);
        return com.neuroforge.core.impl.EagerExecutor.execute(op);
    }

    @Override
    public Tensor div(Tensor other) {
        com.neuroforge.core.ir.OperationMetadata meta = new com.neuroforge.core.ir.OperationMetadata(
            com.neuroforge.core.ir.OperationId.generate(), 
            com.neuroforge.core.ir.OperationType.DIVIDE, 
            this.dtype, 
            this.device, 
            "div"
        );
        com.neuroforge.core.api.Operation op = new com.neuroforge.core.ir.ops.GenericBinaryOperation(meta, this, other);
        return com.neuroforge.core.impl.EagerExecutor.execute(op);
    }

    @Override
    public Tensor matmul(Tensor other) {
        com.neuroforge.core.ir.OperationMetadata meta = new com.neuroforge.core.ir.OperationMetadata(
            com.neuroforge.core.ir.OperationId.generate(), 
            com.neuroforge.core.ir.OperationType.MATMUL, 
            this.dtype, 
            this.device, 
            "matmul"
        );
        com.neuroforge.core.api.Operation op = new com.neuroforge.core.ir.ops.GenericBinaryOperation(meta, this, other);
        return com.neuroforge.core.impl.EagerExecutor.execute(op);
    }
    
    @Override
    public Tensor mm(Tensor other) {
        return matmul(other);
    }
    
    @Override
    public Tensor dot(Tensor other) {
        com.neuroforge.core.ir.OperationMetadata meta = new com.neuroforge.core.ir.OperationMetadata(
            com.neuroforge.core.ir.OperationId.generate(), 
            com.neuroforge.core.ir.OperationType.DOT, 
            this.dtype, 
            this.device, 
            "dot"
        );
        com.neuroforge.core.api.Operation op = new com.neuroforge.core.ir.ops.GenericBinaryOperation(meta, this, other);
        return com.neuroforge.core.impl.EagerExecutor.execute(op);
    }
    
    @Override
    public Tensor mv(Tensor other) {
        com.neuroforge.core.ir.OperationMetadata meta = new com.neuroforge.core.ir.OperationMetadata(
            com.neuroforge.core.ir.OperationId.generate(), 
            com.neuroforge.core.ir.OperationType.GEMV, 
            this.dtype, 
            this.device, 
            "gemv"
        );
        com.neuroforge.core.api.Operation op = new com.neuroforge.core.ir.ops.GenericBinaryOperation(meta, this, other);
        return com.neuroforge.core.impl.EagerExecutor.execute(op);
    }
    
    @Override
    public Tensor outer(Tensor other) {
        return this.unsqueeze(1).matmul(other.unsqueeze(0));
    }
    
    @Override
    public Tensor inner(Tensor other) {
        return this.dot(other);
    }
    
    @Override
    public Tensor diag() {
        if (shape.rank() != 2) throw new IllegalArgumentException("Diag only supports 2D");
        long minDim = Math.min(shape.dim(0), shape.dim(1));
        long newStride = strides.stride(0) + strides.stride(1);
        return new TensorImpl(Shape.of(minDim), Strides.of(newStride), layout, dtype, device, flags, TensorId.generate(), storage, storageOffset);
    }
    
    @Override
    public Tensor trace() {
        com.neuroforge.core.ir.OperationMetadata meta = new com.neuroforge.core.ir.OperationMetadata(
            com.neuroforge.core.ir.OperationId.generate(), 
            com.neuroforge.core.ir.OperationType.TRACE, 
            this.dtype, 
            this.device, 
            "trace"
        );
        com.neuroforge.core.api.Operation op = new com.neuroforge.core.ir.ops.GenericUnaryOperation(meta, this);
        return com.neuroforge.core.impl.EagerExecutor.execute(op);
    }
    
    @Override public Tensor toCpu() {
        if (device().name().equals("CPU")) return this;
        // Mock transfer logic for tests
        return com.neuroforge.core.impl.DefaultTensorFactory.getInstance().builder(shape, dtype, new com.neuroforge.core.api.Device() {
            @Override public String name() { return "CPU"; }
            @Override public int id() { return 0; }
            @Override public com.neuroforge.core.api.MemoryManager memoryManager() { return new com.neuroforge.core.storage.panama.PanamaMemoryManager(null); }
            @Override public void synchronize() {}
        }).build();
    }
    
    @Override public Tensor toCuda() {
        if (device().name().equals("CUDA:0")) return this;
        // Mock transfer logic for tests
        return com.neuroforge.core.impl.DefaultTensorFactory.getInstance().builder(shape, dtype, com.neuroforge.core.backend.cuda.CudaDevice.getInstance()).build();
    }
    
    @Override public Tensor to(com.neuroforge.core.api.Device targetDevice) {
        if (device().name().equals(targetDevice.name())) return this;
        return com.neuroforge.core.impl.DefaultTensorFactory.getInstance().builder(shape, dtype, targetDevice).build();
    }
    
    @Override public Tensor sum() { return com.neuroforge.core.impl.EagerExecutor.execute(new com.neuroforge.core.ir.ops.GenericUnaryOperation(new com.neuroforge.core.ir.OperationMetadata(com.neuroforge.core.ir.OperationId.generate(), com.neuroforge.core.ir.OperationType.SUM, dtype, device, "sum"), this)); }
    @Override public Tensor mean() { return com.neuroforge.core.impl.EagerExecutor.execute(new com.neuroforge.core.ir.ops.GenericUnaryOperation(new com.neuroforge.core.ir.OperationMetadata(com.neuroforge.core.ir.OperationId.generate(), com.neuroforge.core.ir.OperationType.MEAN, dtype, device, "mean"), this)); }
    @Override public Tensor neg() { return com.neuroforge.core.impl.EagerExecutor.execute(new com.neuroforge.core.ir.ops.GenericUnaryOperation(new com.neuroforge.core.ir.OperationMetadata(com.neuroforge.core.ir.OperationId.generate(), com.neuroforge.core.ir.OperationType.NEGATE, dtype, device, "neg"), this)); }
    @Override public Tensor log() { return com.neuroforge.core.impl.EagerExecutor.execute(new com.neuroforge.core.ir.ops.GenericUnaryOperation(new com.neuroforge.core.ir.OperationMetadata(com.neuroforge.core.ir.OperationId.generate(), com.neuroforge.core.ir.OperationType.LOG, dtype, device, "log"), this)); }
    
    @Override public Tensor relu() { return com.neuroforge.core.impl.EagerExecutor.execute(new com.neuroforge.core.ir.ops.GenericUnaryOperation(new com.neuroforge.core.ir.OperationMetadata(com.neuroforge.core.ir.OperationId.generate(), com.neuroforge.core.ir.OperationType.RELU, dtype, device, "relu"), this)); }
    @Override public Tensor gelu() { return com.neuroforge.core.impl.EagerExecutor.execute(new com.neuroforge.core.ir.ops.GenericUnaryOperation(new com.neuroforge.core.ir.OperationMetadata(com.neuroforge.core.ir.OperationId.generate(), com.neuroforge.core.ir.OperationType.GELU, dtype, device, "gelu"), this)); }
    @Override public Tensor sigmoid() { return com.neuroforge.core.impl.EagerExecutor.execute(new com.neuroforge.core.ir.ops.GenericUnaryOperation(new com.neuroforge.core.ir.OperationMetadata(com.neuroforge.core.ir.OperationId.generate(), com.neuroforge.core.ir.OperationType.SIGMOID, dtype, device, "sigmoid"), this)); }
    @Override public Tensor tanh() { return com.neuroforge.core.impl.EagerExecutor.execute(new com.neuroforge.core.ir.ops.GenericUnaryOperation(new com.neuroforge.core.ir.OperationMetadata(com.neuroforge.core.ir.OperationId.generate(), com.neuroforge.core.ir.OperationType.TANH, dtype, device, "tanh"), this)); }
    @Override public Tensor exp() { return com.neuroforge.core.impl.EagerExecutor.execute(new com.neuroforge.core.ir.ops.GenericUnaryOperation(new com.neuroforge.core.ir.OperationMetadata(com.neuroforge.core.ir.OperationId.generate(), com.neuroforge.core.ir.OperationType.EXP, dtype, device, "exp"), this)); }

    @Override
    public Tensor flatten() {
        return reshape(-1);
    }
    
    @Override
    public Tensor squeeze() {
        long[] dims = shape.dimensions();
        int count = 0;
        for (long d : dims) if (d != 1) count++;
        long[] newDims = new long[count];
        int idx = 0;
        for (long d : dims) if (d != 1) newDims[idx++] = d;
        return reshape(newDims);
    }

    @Override
    public Tensor squeeze(int dim) {
        if (shape.dim(dim) != 1) return this;
        long[] dims = shape.dimensions();
        long[] newDims = new long[dims.length - 1];
        System.arraycopy(dims, 0, newDims, 0, dim);
        System.arraycopy(dims, dim + 1, newDims, dim, dims.length - dim - 1);
        return reshape(newDims);
    }

    @Override
    public Tensor unsqueeze(int dim) {
        long[] dims = shape.dimensions();
        long[] newDims = new long[dims.length + 1];
        System.arraycopy(dims, 0, newDims, 0, dim);
        newDims[dim] = 1;
        System.arraycopy(dims, dim, newDims, dim + 1, dims.length - dim);
        return reshape(newDims);
    }

    @Override
    public Tensor reshape(long... newShape) {
        com.neuroforge.core.semantics.ViewEngine.ViewResult vr = 
            com.neuroforge.core.semantics.ViewEngine.reshape(shape, strides, storageOffset, newShape);
        if (vr.isView) {
            return new TensorImpl(vr.shape, vr.strides, layout, dtype, device, flags, TensorId.generate(), storage, vr.offset);
        } else {
            return contiguous().reshape(newShape);
        }
    }

    @Override
    public Tensor transpose(int dim0, int dim1) {
        com.neuroforge.core.semantics.ViewEngine.ViewResult vr = 
            com.neuroforge.core.semantics.ViewEngine.transpose(shape, strides, storageOffset, dim0, dim1);
        return new TensorImpl(vr.shape, vr.strides, layout, dtype, device, flags, TensorId.generate(), storage, vr.offset);
    }

    @Override
    public Tensor permute(int... dims) {
        com.neuroforge.core.semantics.ViewEngine.ViewResult vr = 
            com.neuroforge.core.semantics.ViewEngine.permute(shape, strides, storageOffset, dims);
        return new TensorImpl(vr.shape, vr.strides, layout, dtype, device, flags, TensorId.generate(), storage, vr.offset);
    }

    @Override
    public Tensor slice(int dim, long start, long end, long step) {
        com.neuroforge.core.semantics.ViewEngine.ViewResult vr = 
            com.neuroforge.core.semantics.ViewEngine.slice(shape, strides, storageOffset, dim, start, end, step);
        return new TensorImpl(vr.shape, vr.strides, layout, dtype, device, flags, TensorId.generate(), storage, vr.offset);
    }

    @Override
    public Tensor narrow(int dim, long start, long length) {
        return slice(dim, start, start + length, 1);
    }

    @Override
    public Tensor select(int dim, long index) {
        Tensor sliced = slice(dim, index, index + 1, 1);
        return sliced.squeeze(dim);
    }

    @Override
    public Tensor expand(long... newShape) {
        com.neuroforge.core.semantics.ViewEngine.ViewResult vr = 
            com.neuroforge.core.semantics.ViewEngine.expand(shape, strides, storageOffset, newShape);
        return new TensorImpl(vr.shape, vr.strides, layout, dtype, device, flags, TensorId.generate(), storage, vr.offset);
    }

    @Override
    public boolean isContiguous() {
        return com.neuroforge.core.semantics.ViewEngine.isContiguous(shape, strides);
    }

    @Override
    public Tensor contiguous() {
        if (isContiguous()) return this;
        com.neuroforge.core.ir.OperationMetadata meta = new com.neuroforge.core.ir.OperationMetadata(
            com.neuroforge.core.ir.OperationId.generate(), 
            com.neuroforge.core.ir.OperationType.COPY, 
            this.dtype, 
            this.device, 
            "contiguous_copy"
        );
        com.neuroforge.core.api.Operation op = new com.neuroforge.core.ir.ops.GenericUnaryOperation(meta, this);
        return EagerExecutor.execute(op);
    }

    @Override
    public boolean aliases(Tensor other) {
        return this.storage == other.storage();
    }

    @Override
    public long storageOffset() { return storageOffset; }
}
