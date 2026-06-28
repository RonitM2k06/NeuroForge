package com.neuroforge.core.backend.cuda;

import com.neuroforge.core.kernel.KernelRegistry;

public class CudaKernelRegistry {
    public static void register(KernelRegistry registry) {
        registry.register(new com.neuroforge.core.kernel.KernelDescriptor(
            new com.neuroforge.core.kernel.KernelMetadata(
                com.neuroforge.core.ir.OperationType.MATMUL,
                null,
                com.neuroforge.core.Layout.STRIDED,
                "CUDA:0",
                com.neuroforge.core.kernel.KernelCapabilities.empty()
            ),
            com.neuroforge.core.kernel.KernelPriority.HIGH,
            new com.neuroforge.core.api.Kernel() {
                @Override public String name() { return "mock_cuda_matmul"; }
                @Override public com.neuroforge.core.api.Tensor execute(com.neuroforge.core.runtime.ExecutionContext context) {
                    com.neuroforge.core.api.Tensor[] inputs = context.step().node().operation().inputs();
                    return com.neuroforge.core.impl.DefaultTensorFactory.getInstance().builder(
                        com.neuroforge.core.Shape.of(128, 128),
                        inputs[0].dtype(),
                        inputs[0].device()
                    ).build();
                }
            }
        ));
    }
}
