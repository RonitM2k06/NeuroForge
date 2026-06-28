package com.neuroforge.core.kernel;

import java.util.List;

/**
 * Service Provider Interface (SPI) for registering new Execution Backends.
 * Implementation classes must be registered in META-INF/services/com.neuroforge.core.kernel.KernelProvider
 */
public interface KernelProvider {
    /**
     * @return Hardware/Software metadata describing this backend provider.
     */
    BackendDescriptor backendDescriptor();

    /**
     * @return The list of kernels this provider contributes to the registry.
     */
    List<KernelDescriptor> provideKernels();

    String name();
    int priority();
    void registerKernels(KernelRegistry registry);
}
