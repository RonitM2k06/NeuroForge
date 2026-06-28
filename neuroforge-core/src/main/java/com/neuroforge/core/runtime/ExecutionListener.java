package com.neuroforge.core.runtime;

import com.neuroforge.core.plan.ExecutionStage;
import com.neuroforge.core.plan.ExecutionStep;

/**
 * Callback interface for tracing execution states without blocking computation.
 */
public interface ExecutionListener {
    void onExecutionStarted(RuntimeContext context);
    void onStageStarted(RuntimeContext context, ExecutionStage stage);
    void onStageCompleted(RuntimeContext context, ExecutionStage stage, long durationNs);
    void onOperationStarted(RuntimeContext context, ExecutionStep step);
    void onOperationCompleted(RuntimeContext context, ExecutionStep step, ExecutionResult result, long durationNs);
    void onExecutionCompleted(RuntimeContext context, long durationNs);
    void onExecutionFailed(RuntimeContext context, Throwable cause);
}
