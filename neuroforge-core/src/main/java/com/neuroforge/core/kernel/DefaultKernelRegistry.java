package com.neuroforge.core.kernel;

import java.util.List;
import java.util.ServiceLoader;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.stream.Collectors;

/**
 * Thread-safe implementation of KernelRegistry utilizing Java SPI.
 */
public final class DefaultKernelRegistry implements KernelRegistry {
    private final List<KernelProvider> providers = new CopyOnWriteArrayList<>();
    private final List<KernelDescriptor> kernels = new CopyOnWriteArrayList<>();

    public DefaultKernelRegistry() {
        reload();
    }

    @Override
    public synchronized void reload() {
        providers.clear();
        kernels.clear();
        
        ServiceLoader<KernelProvider> loader = ServiceLoader.load(KernelProvider.class);
        for (KernelProvider provider : loader) {
            providers.add(provider);
            kernels.addAll(provider.provideKernels());
        }
    }

    @Override
    public List<KernelDescriptor> lookup(KernelMetadata criteria) {
        // Fast linear scan filtering. For a production system with millions of kernels,
        // this would be replaced with a Multi-Key Hash Map or Trie for O(1) lookups.
        return kernels.stream()
            .filter(k -> matches(k.metadata(), criteria))
            .collect(Collectors.toList());
    }

    private boolean matches(KernelMetadata registered, KernelMetadata criteria) {
        if (criteria.operationType() != null && registered.operationType() != null && registered.operationType() != criteria.operationType()) return false;
        if (criteria.dtype() != null && registered.dtype() != null && registered.dtype() != criteria.dtype()) return false;
        if (criteria.layout() != null && registered.layout() != null && registered.layout() != criteria.layout()) return false;
        if (criteria.deviceName() != null && registered.deviceName() != null && !registered.deviceName().equals(criteria.deviceName())) return false;
        return true;
    }
    
    /**
     * Allows manual registration bypassing SPI (useful for testing and dynamic compilation).
     */
    public synchronized void registerManual(KernelProvider provider) {
        providers.add(provider);
        kernels.addAll(provider.provideKernels());
        provider.registerKernels(this);
    }

    @Override public void register(com.neuroforge.core.kernel.KernelDescriptor desc) {
        kernels.add(desc);
    }
}
