package com.neuroforge.core.plan;

import com.neuroforge.core.graph.OperationGraph;
import java.util.Collections;
import java.util.List;

/**
 * Prepares the OperationGraph for multi-device environments.
 */
public final class GraphPartitioner {
    private GraphPartitioner() {}

    /**
     * Currently returns a single partition as NeuroForge phase 06 operates
     * on a monolithic graph abstraction.
     * Future distributed implementations will shard the graph here.
     */
    public static List<OperationGraph> partition(OperationGraph graph) {
        return Collections.singletonList(graph);
    }
}
