package com.neuroforge.core.runtime.optimization;
import com.neuroforge.core.graph.OperationGraph;
public class FusionPlanner {
    private final KernelFusionEngine engine = new KernelFusionEngine();
    public OperationGraph plan(OperationGraph graph) {
        return engine.fuse(graph);
    }
}
