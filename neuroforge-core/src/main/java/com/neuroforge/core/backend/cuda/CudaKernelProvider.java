package com.neuroforge.core.backend.cuda;
import com.neuroforge.core.kernel.KernelProvider;
import com.neuroforge.core.kernel.KernelRegistry;

public class CudaKernelProvider implements KernelProvider {
    @Override public String name() { return "cuda"; }
    @Override public int priority() { return 200; }
    
    @Override public void registerKernels(KernelRegistry registry) {
        CudaKernelRegistry.register(registry);
    }

    @Override public com.neuroforge.core.kernel.BackendDescriptor backendDescriptor() { return null; }

    @Override public java.util.List<com.neuroforge.core.kernel.KernelDescriptor> provideKernels() { return java.util.Collections.emptyList(); }
}
