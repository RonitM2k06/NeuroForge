package com.neuroforge.core.impl;

import com.neuroforge.core.*;
import com.neuroforge.core.api.*;
import com.neuroforge.core.storage.impl.RefCountingTensorStorage;

import java.util.Objects;

/**
 * Standard factory for Tensor allocation and initialization.
 */
public final class DefaultTensorFactory implements TensorFactory {
    private static final DefaultTensorFactory INSTANCE = new DefaultTensorFactory();

    private DefaultTensorFactory() {}

    public static DefaultTensorFactory getInstance() {
        return INSTANCE;
    }

    /**
     * Internal allocator logic.
     */
    Tensor createEmpty(Shape shape, DType dtype, Device device, boolean requiresGrad) {
        Objects.requireNonNull(shape, "Shape cannot be null");
        Objects.requireNonNull(dtype, "DType cannot be null");
        Objects.requireNonNull(device, "Device cannot be null");

        Strides strides = Strides.contiguous(shape);
        long byteSize = shape.size() * dtype.bytes();
        
        MemoryManager manager = device.memoryManager();
        Allocation allocation = manager.allocate(byteSize);
        TensorStorage storage = new RefCountingTensorStorage(allocation, manager);

        TensorFlags flags = TensorFlags.standard().withRequiresGrad(requiresGrad);
        TensorId id = TensorId.generate();

        return new TensorImpl(shape, strides, Layout.STRIDED, dtype, device, flags, id, storage, 0L);
    }

    @Override
    public Tensor zeros(Shape shape, DType dtype, Device device) {
        Tensor tensor = createEmpty(shape, dtype, device, false);
        // Note: Memory should be zeroed via Kernel dispatch. 
        // For Phase 03, we only focus on object construction, not memory initialization algorithms.
        return tensor;
    }

    @Override
    public Tensor ones(Shape shape, DType dtype, Device device) {
        Tensor tensor = createEmpty(shape, dtype, device, false);
        return tensor;
    }

    @Override
    public Tensor randn(Shape shape, DType dtype, Device device) {
        Tensor tensor = createEmpty(shape, dtype, device, false);
        return tensor;
    }
    
    public Tensor eye(long n, DType dtype, Device device) {
        Tensor t = createEmpty(Shape.of(n, n), dtype, device, false);
        com.neuroforge.core.ir.OperationMetadata meta = new com.neuroforge.core.ir.OperationMetadata(
            com.neuroforge.core.ir.OperationId.generate(), 
            com.neuroforge.core.ir.OperationType.EYE, 
            dtype, 
            device, 
            "eye"
        );
        com.neuroforge.core.api.Operation op = new com.neuroforge.core.ir.ops.GenericUnaryOperation(meta, t);
        EagerExecutor.execute(op);
        return t;
    }
    
    public TensorBuilder builder(Shape shape, DType dtype, Device device) {
        return new DefaultTensorBuilder(shape, dtype, device);
    }
}
