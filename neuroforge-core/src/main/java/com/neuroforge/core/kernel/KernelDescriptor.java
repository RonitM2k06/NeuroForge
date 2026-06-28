package com.neuroforge.core.kernel;

import com.neuroforge.core.api.Kernel;

/**
 * Container linking a kernel implementation with its metadata and priority.
 */
public record KernelDescriptor(
    KernelMetadata metadata,
    KernelPriority priority,
    Kernel kernelInstance
) {}
