package com.neuroforge.core.backend.vector;

import com.neuroforge.core.kernel.KernelRegistry;

public class VectorKernelRegistry {
    public static void register(KernelRegistry registry) {
        registry.register(new com.neuroforge.core.kernel.KernelDescriptor(
            new com.neuroforge.core.kernel.KernelMetadata(
                com.neuroforge.core.ir.OperationType.ADD,
                com.neuroforge.core.DType.FLOAT32,
                com.neuroforge.core.Layout.STRIDED,
                "CPU",
                com.neuroforge.core.kernel.KernelCapabilities.empty()
            ),
            com.neuroforge.core.kernel.KernelPriority.HIGH,
            new com.neuroforge.core.backend.vector.ops.VectorAddKernel()
        ));
    }
}
