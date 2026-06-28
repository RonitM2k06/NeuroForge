package com.neuroforge.core.runtime;

import com.neuroforge.core.api.Tensor;

/**
 * Wraps the outcome of an execution step or the entire graph.
 */
public record ExecutionResult(
    ExecutionState state, 
    Tensor output, 
    Throwable error
) {}
