package com.neuroforge.core.runtime;

import com.neuroforge.core.graph.ExecutionPlan;

/**
 * The physical runtime orchestrator. 
 * Consumes an ExecutionPlan and manages Kernel Dispatch.
 */
public interface ExecutionEngine {
    ExecutionResult execute(ExecutionPlan plan);
    void registerListener(ExecutionListener listener);
}
