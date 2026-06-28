package com.neuroforge.core.ir.ops;

import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.ir.OperationMetadata;

public final class AddOperation extends BinaryOperation {
    public AddOperation(OperationMetadata metadata, Tensor lhs, Tensor rhs) {
        super(metadata, lhs, rhs);
    }
}
