package com.neuroforge.core.kernel;

import com.neuroforge.core.DType;
import com.neuroforge.core.Layout;
import com.neuroforge.core.ir.OperationType;

/**
 * Metadata signature used to index and resolve the correct Kernel.
 */
public record KernelMetadata(
    OperationType operationType,
    DType dtype,
    Layout layout,
    String deviceName,
    KernelCapabilities capabilities
) {}
