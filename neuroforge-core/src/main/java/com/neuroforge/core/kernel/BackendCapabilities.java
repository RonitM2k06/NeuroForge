package com.neuroforge.core.kernel;

/**
 * Flags indicating specialized hardware capabilities required or supported.
 */
public record BackendCapabilities(
    boolean supportsSimd,
    boolean supportsFp16,
    boolean supportsBf16,
    boolean supportsTensorCores,
    boolean supportsSparse
) {
    public static BackendCapabilities standardCpu() {
        return new BackendCapabilities(true, false, false, false, false);
    }
}
