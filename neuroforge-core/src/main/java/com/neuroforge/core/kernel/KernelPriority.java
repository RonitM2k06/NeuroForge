package com.neuroforge.core.kernel;

/**
 * Defines resolution precedence when multiple kernels match the same signature.
 */
public enum KernelPriority {
    FALLBACK, // Pure Java reference implementation
    LOW,
    NORMAL,
    HIGH,     // Hardware-accelerated specific implementations
    MAXIMUM   // Proprietary/vendor-locked optimized paths
}
