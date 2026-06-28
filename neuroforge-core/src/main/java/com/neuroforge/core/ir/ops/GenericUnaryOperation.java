package com.neuroforge.core.ir.ops;

import com.neuroforge.core.api.Operation;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.ir.OperationMetadata;

public class GenericUnaryOperation implements Operation {
    private final OperationMetadata metadata;
    private final Tensor a;

    public GenericUnaryOperation(OperationMetadata metadata, Tensor a) {
        this.metadata = metadata;
        this.a = a;
    }

    @Override public OperationMetadata metadata() { return metadata; }
    @Override public String name() { return metadata.type().name(); }
    @Override public Tensor[] inputs() { return new Tensor[]{a}; }
}
