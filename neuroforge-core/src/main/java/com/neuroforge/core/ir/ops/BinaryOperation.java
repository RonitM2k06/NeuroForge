package com.neuroforge.core.ir.ops;

import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.ir.OperationMetadata;

public abstract class BinaryOperation extends AbstractOperation {
    protected BinaryOperation(OperationMetadata metadata, Tensor lhs, Tensor rhs) {
        super(metadata, lhs, rhs);
    }

    @Override
    protected void validate() {
        validateSameDevice();
        Tensor lhs = inputs()[0];
        Tensor rhs = inputs()[1];
        
        if (lhs.dtype() != rhs.dtype()) {
            throw new IllegalArgumentException(String.format(
                "DType mismatch in %s: %s != %s", name(), lhs.dtype(), rhs.dtype()
            ));
        }
        
        if (!lhs.shape().equals(rhs.shape())) {
            // We enforce strict shape parity for now. 
            // Broadcasting validation will be introduced in the Tensor Views phase.
            throw new IllegalArgumentException("Shape mismatch in BinaryOperation (broadcasting not yet implemented).");
        }
    }
}
