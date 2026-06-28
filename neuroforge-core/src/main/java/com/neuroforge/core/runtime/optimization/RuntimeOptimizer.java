package com.neuroforge.core.runtime.optimization;
import com.neuroforge.core.graph.OperationGraph;
import com.neuroforge.core.graph.OperationGraph;
public class RuntimeOptimizer {
    private final GraphOptimizer[] passes = {
        new ConstantFolder(),
        new DeadOperationEliminator(),
        new CommonSubexpressionEliminator()
    };
    private final FusionPlanner fusionPlanner = new FusionPlanner();
    private final MemoryPlanner memoryPlanner = new MemoryPlanner();
    
    public com.neuroforge.core.graph.OperationGraph optimize(com.neuroforge.core.graph.OperationGraph graph) {
        com.neuroforge.core.graph.OperationGraph g = graph;
        for (GraphOptimizer pass : passes) {
            g = pass.optimize(g);
        }
        g = fusionPlanner.plan(g);
        g = memoryPlanner.plan(g);
        return g;
    }
}
