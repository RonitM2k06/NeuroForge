package com.neuroforge.core.runtime.optimization;

import com.neuroforge.core.graph.OperationGraph;

public interface GraphOptimizer {
    OperationGraph optimize(OperationGraph graph);
}
