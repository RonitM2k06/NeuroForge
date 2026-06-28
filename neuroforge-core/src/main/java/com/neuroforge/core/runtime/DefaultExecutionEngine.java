package com.neuroforge.core.runtime;
import com.neuroforge.core.api.Tensor;

import com.neuroforge.core.Layout;
import com.neuroforge.core.api.Kernel;
import com.neuroforge.core.graph.ExecutionPlan;
import com.neuroforge.core.ir.OperationMetadata;
import com.neuroforge.core.kernel.KernelCapabilities;
import com.neuroforge.core.kernel.KernelDispatcher;
import com.neuroforge.core.kernel.KernelMetadata;
import com.neuroforge.core.plan.ExecutionStage;
import com.neuroforge.core.plan.ExecutionStep;

import java.util.HashMap;
import java.util.UUID;

/**
 * The default sequential runtime execution pipeline.
 */
public class DefaultExecutionEngine implements ExecutionEngine {
    private final KernelDispatcher dispatcher;
    private final ExecutionHooks hooks = new ExecutionHooks();
    private final RuntimeStatistics statistics = new RuntimeStatistics();
    private final RuntimeProfiler profiler = new RuntimeProfiler();

    public DefaultExecutionEngine(KernelDispatcher dispatcher) {
        this.dispatcher = dispatcher;
    }

    @Override
    public void registerListener(ExecutionListener listener) {
        hooks.addListener(listener);
    }

    public RuntimeStatistics getStatistics() {
        return statistics;
    }

    @Override
    public ExecutionResult execute(ExecutionPlan plan) {
        RuntimeContext context = new RuntimeContext(
            UUID.randomUUID(), 
            plan.graph().metadata().id(), 
            System.currentTimeMillis(), 
            "EAGER_SEQUENTIAL", 
            false
        );
        
        Tensor lastResult = null;
        
        long totalStart = profiler.start();
        hooks.getListeners().forEach(l -> l.onExecutionStarted(context));

        try {
            // Sequential Stage Execution
            for (ExecutionStage stage : plan.stages()) {
                hooks.getListeners().forEach(l -> l.onStageStarted(context, stage));
                long stageStart = profiler.start();
                
                // Sequential Step Execution (Future: Parallel Streams / Virtual Threads here)
                for (ExecutionStep step : stage.steps()) {
                    hooks.getListeners().forEach(l -> l.onOperationStarted(context, step));
                    long opStart = profiler.start();
                    
                    try {
                        statistics.dispatcherInvocations.incrementAndGet();
                        
                        // Bridge Phase 04 Metadata to Phase 07A Kernel Metadata
                        OperationMetadata opMeta = step.node().operation().metadata();
                        KernelMetadata kMeta = new KernelMetadata(
                            opMeta.type(), 
                            opMeta.dtype(), 
                            Layout.STRIDED, // Defaulting layout, should be dynamic in future
                            opMeta.device().name(), 
                            KernelCapabilities.empty()
                        );
                        
                        // 1. Dispatcher Resolution
                        Kernel kernel = dispatcher.dispatch(kMeta);
                        statistics.operationCount.incrementAndGet();
                        
                        // 2. Kernel Execution
                        ExecutionContext execCtx = new ExecutionContext(context, step, new HashMap<>());
                        Tensor result = kernel.execute(execCtx); // Phase 08 implementation
                        lastResult = result;
                        
                        statistics.successfulOperations.incrementAndGet();
                        ExecutionResult successResult = new ExecutionResult(ExecutionState.COMPLETED, result, null);
                        hooks.getListeners().forEach(l -> l.onOperationCompleted(context, step, successResult, profiler.stop(opStart)));
                        
                    } catch (Exception e) {
                        statistics.failedOperations.incrementAndGet();
                        ExecutionException ex = new ExecutionException(
                            "Operation execution failed", 
                            step.node().operation().name(), 
                            stage.stageId(), 
                            plan.graph().metadata().id(), 
                            e
                        );
                        ExecutionResult failResult = new ExecutionResult(ExecutionState.FAILED, null, ex);
                        hooks.getListeners().forEach(l -> l.onOperationCompleted(context, step, failResult, profiler.stop(opStart)));
                        throw ex; // Fail-fast pipeline abortion
                    }
                }
                
                hooks.getListeners().forEach(l -> l.onStageCompleted(context, stage, profiler.stop(stageStart)));
            }
            
            long totalTime = profiler.stop(totalStart);
            statistics.executionTimeMs.set(totalTime / 1_000_000);
            hooks.getListeners().forEach(l -> l.onExecutionCompleted(context, totalTime));
            
            return new ExecutionResult(ExecutionState.COMPLETED, lastResult, null);
        } catch (Throwable t) {
            hooks.getListeners().forEach(l -> l.onExecutionFailed(context, t));
            return new ExecutionResult(ExecutionState.FAILED, null, t);
        }
    }
}
