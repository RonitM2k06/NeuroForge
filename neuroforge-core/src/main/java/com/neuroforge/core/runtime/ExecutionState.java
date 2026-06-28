package com.neuroforge.core.runtime;

/**
 * Valid states of execution for a graph, stage, or step.
 */
public enum ExecutionState {
    PENDING,
    RUNNING,
    COMPLETED,
    FAILED,
    CANCELLED
}
