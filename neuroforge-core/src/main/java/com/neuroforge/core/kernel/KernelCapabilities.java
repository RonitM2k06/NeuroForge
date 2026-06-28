package com.neuroforge.core.kernel;

import java.util.Collections;
import java.util.Set;

/**
 * Represents operation-specific capability flags (e.g., FMA_FUSED, QUANTIZED_INT8).
 */
public record KernelCapabilities(Set<String> flags) {
    public KernelCapabilities {
        flags = flags == null ? Collections.emptySet() : Collections.unmodifiableSet(flags);
    }
    
    public static KernelCapabilities empty() {
        return new KernelCapabilities(Collections.emptySet());
    }
}
