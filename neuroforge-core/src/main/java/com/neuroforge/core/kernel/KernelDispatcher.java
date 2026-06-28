package com.neuroforge.core.kernel;

import com.neuroforge.core.api.Kernel;

/**
 * The primary facade for resolving mathematical intent into physical implementations.
 */
public final class KernelDispatcher {
    private final KernelRegistry registry;
    private final KernelResolver resolver;

    public KernelDispatcher(KernelRegistry registry, KernelResolver resolver) {
        this.registry = registry;
        this.resolver = resolver;
    }

    /**
     * Resolves the optimal kernel for the given metadata constraint.
     * @throws IllegalStateException if no kernel supports the given constraints.
     */
    public Kernel dispatch(KernelMetadata criteria) {
        var candidates = registry.lookup(criteria);
        return resolver.resolve(candidates, KernelSelectionPolicy.HIGHEST_PRIORITY)
            .map(KernelDescriptor::kernelInstance)
            .orElseThrow(() -> new UnsupportedOperationException("No kernel found satisfying criteria: " + criteria));
    }
}
