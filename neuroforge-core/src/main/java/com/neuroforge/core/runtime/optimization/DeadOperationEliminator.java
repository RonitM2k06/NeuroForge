package com.neuroforge.core.runtime.optimization;

import com.neuroforge.core.graph.OperationGraph;

public class DeadOperationEliminator implements GraphOptimizer {
    @Override public OperationGraph optimize(OperationGraph graph) {
        return graph;
    }
}
