package com.neuroforge.core.ir.ops;

import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.ir.OperationMetadata;

public abstract class UnaryOperation extends AbstractOperation {
    protected UnaryOperation(OperationMetadata metadata, Tensor input) {
        super(metadata, input);
    }

    @Override
    protected void validate() {
        validateSameDevice();
        Tensor input = inputs()[0];
        if (input.dtype() != metadata().dtype()) {
            throw new IllegalArgumentException(String.format(
                "DType mismatch in %s: input %s != metadata %s", 
                name(), input.dtype(), metadata().dtype()
            ));
        }
    }
}
