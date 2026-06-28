package com.neuroforge.core.impl;

import com.neuroforge.core.api.Operation;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.graph.ExecutionPlan;
import com.neuroforge.core.graph.GraphBuilder;
import com.neuroforge.core.graph.OperationGraph;
import com.neuroforge.core.kernel.DefaultKernelRegistry;
import com.neuroforge.core.kernel.KernelDispatcher;
import com.neuroforge.core.kernel.KernelResolver;
import com.neuroforge.core.plan.ExecutionPlanner;
import com.neuroforge.core.runtime.DefaultExecutionEngine;
import com.neuroforge.core.runtime.ExecutionResult;
import com.neuroforge.core.runtime.ExecutionState;

/**
 * Eager mode execution orchestrator. 
 * Creates a single-node graph for immediate execution.
 */
public final class EagerExecutor {
    private static final KernelDispatcher dispatcher;
    private static final DefaultExecutionEngine engine;

    static {
        DefaultKernelRegistry registry = new DefaultKernelRegistry();
        // Since we are not full SPI yet in tests, manual register to ensure the CpuProvider is loaded
        // For SPI, we should also create META-INF
        registry.registerManual(new com.neuroforge.core.backend.cpu.CpuKernelProvider());
        registry.registerManual(new com.neuroforge.core.backend.vector.VectorKernelProvider());
        registry.registerManual(new com.neuroforge.core.backend.cuda.CudaKernelProvider());
        
        dispatcher = new KernelDispatcher(registry, new com.neuroforge.core.kernel.KernelResolver());
        engine = new DefaultExecutionEngine(dispatcher);
    }

    private EagerExecutor() {}

    public static Tensor execute(Operation op) {
        GraphBuilder builder = new GraphBuilder("Eager_" + op.name());
        builder.addNode(op);
        OperationGraph graph = builder.build();
        
        ExecutionPlan plan = ExecutionPlanner.plan(graph);
        ExecutionResult result = engine.execute(plan);
        
        if (result.state() == ExecutionState.FAILED) {
            throw new RuntimeException("Eager execution failed for operation: " + op.name(), result.error());
        }
        
        Tensor out = result.output();
        
        com.neuroforge.core.autograd.GradientNode node = com.neuroforge.core.autograd.AutogradTape.record(op, op.inputs(), out);
        if (node != null) {
            out.setGradNode(node);
            out.setRequiresGrad(true);
            out.setIsLeaf(false);
        }
        
        return out;
    }
}
