package com.neuroforge.core.ir.ops;

import com.neuroforge.core.api.Operation;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.ir.OperationMetadata;

public class GenericBinaryOperation implements Operation {
    private final OperationMetadata metadata;
    private final Tensor a;
    private final Tensor b;

    public GenericBinaryOperation(OperationMetadata metadata, Tensor a, Tensor b) {
        this.metadata = metadata;
        this.a = a;
        this.b = b;
    }

    @Override public OperationMetadata metadata() { return metadata; }
    @Override public String name() { return metadata.type().name(); }
    @Override public Tensor[] inputs() { return new Tensor[]{a, b}; }
}
