package com.neuroforge.core.kernel;

/**
 * Immutable metadata describing an underlying compute backend (e.g. CPU, CUDA, Metal).
 */
public record BackendDescriptor(
    String name,
    String version,
    String supportedIsa,
    int vectorWidth,
    int alignmentRequirement,
    BackendCapabilities capabilities
) {}
