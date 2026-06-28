package com.neuroforge.core.graph;

import java.util.List;

/**
 * Interface defining the computational DAG.
 */
public interface OperationGraph {
    GraphMetadata metadata();
    List<GraphNode> nodes();
    List<GraphEdge> edges();
    
    /**
     * @return Nodes with no incoming dependencies (start of computation).
     */
    List<GraphNode> roots();
    
    /**
     * @return Nodes with no outgoing dependencies (end of computation).
     */
    List<GraphNode> leaves();
}
