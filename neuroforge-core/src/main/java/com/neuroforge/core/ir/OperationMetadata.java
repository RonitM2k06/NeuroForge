package com.neuroforge.core.ir;

import com.neuroforge.core.DType;
import com.neuroforge.core.api.Device;

/**
 * Immutable metadata characterizing a mathematical operation.
 */
public record OperationMetadata(
    OperationId id, 
    OperationType type, 
    DType dtype, 
    Device device, 
    String debugName
) {}
