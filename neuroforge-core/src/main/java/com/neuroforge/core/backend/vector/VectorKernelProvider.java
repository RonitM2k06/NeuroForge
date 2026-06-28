package com.neuroforge.core.backend.vector;
import com.neuroforge.core.kernel.KernelProvider;
import com.neuroforge.core.kernel.KernelRegistry;
import com.neuroforge.core.kernel.KernelDescriptor;
import com.neuroforge.core.kernel.BackendDescriptor;
import java.util.List;
import java.util.Collections;

public class VectorKernelProvider implements KernelProvider {
    @Override public String name() { return "vector"; }
    @Override public int priority() { return 100; }
    @Override public void registerKernels(KernelRegistry registry) {
        VectorKernelRegistry.register(registry);
    }
    @Override public List<KernelDescriptor> provideKernels() { return Collections.emptyList(); }
    @Override public BackendDescriptor backendDescriptor() { return null; }
}
