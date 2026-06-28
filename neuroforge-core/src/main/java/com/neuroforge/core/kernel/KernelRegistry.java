package com.neuroforge.core.kernel;

import java.util.List;

/**
 * Global repository for computational kernels.
 */
public interface KernelRegistry {
    /**
     * Triggers SPI discovery and reloads all available KernelProviders.
     */
    void reload();

    /**
     * Queries the registry for all kernels satisfying the metadata signature.
     * @param searchCriteria the filtering requirements.
     * @return a list of matching descriptors.
     */
    List<KernelDescriptor> lookup(KernelMetadata searchCriteria);

    void register(KernelDescriptor desc);
}
