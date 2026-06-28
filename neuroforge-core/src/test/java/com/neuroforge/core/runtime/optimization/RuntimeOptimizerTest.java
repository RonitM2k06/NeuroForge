package com.neuroforge.core.runtime.optimization;

import com.neuroforge.core.graph.OperationGraph;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertNotNull;

class RuntimeOptimizerTest {

    @Test
    void testOptimizationPipeline() {
        RuntimeOptimizer optimizer = new RuntimeOptimizer();
        OperationGraph mockGraph = new OperationGraph() {
            @Override public com.neuroforge.core.graph.GraphMetadata metadata() { return null; }
            @Override public java.util.List<com.neuroforge.core.graph.GraphNode> nodes() { return java.util.Collections.emptyList(); }
            @Override public java.util.List<com.neuroforge.core.graph.GraphEdge> edges() { return java.util.Collections.emptyList(); }
            @Override public java.util.List<com.neuroforge.core.graph.GraphNode> roots() { return java.util.Collections.emptyList(); }
            @Override public java.util.List<com.neuroforge.core.graph.GraphNode> leaves() { return java.util.Collections.emptyList(); }
        };
        
        OperationGraph optimized = optimizer.optimize(mockGraph);
        assertNotNull(optimized);
    }
}
