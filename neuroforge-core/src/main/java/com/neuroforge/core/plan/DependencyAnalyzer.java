package com.neuroforge.core.plan;

import com.neuroforge.core.graph.GraphEdge;
import com.neuroforge.core.graph.GraphNode;
import com.neuroforge.core.graph.OperationGraph;

import java.util.HashMap;
import java.util.Map;

/**
 * Computes topological depth and critical paths.
 */
public final class DependencyAnalyzer {
    private DependencyAnalyzer() {}

    /**
     * Determines the maximum distance from any root for every node.
     * Nodes with the same depth have no transitive dependencies on each other.
     */
    public static Map<GraphNode, Integer> computeNodeDepths(OperationGraph graph) {
        Map<GraphNode, Integer> depths = new HashMap<>();
        // Initialize all nodes to depth 0
        for (GraphNode node : graph.nodes()) {
            depths.put(node, 0);
        }
        
        for (GraphNode root : graph.roots()) {
            dfsDepth(root, 0, depths);
        }
        return depths;
    }

    private static void dfsDepth(GraphNode node, int currentDepth, Map<GraphNode, Integer> depths) {
        depths.merge(node, currentDepth, Math::max);
        for (GraphEdge edge : node.outgoingEdges()) {
            dfsDepth(edge.target(), depths.get(node) + 1, depths);
        }
    }
    
    /**
     * @return the maximum length of any dependency chain in the graph.
     */
    public static int calculateCriticalPathLength(OperationGraph graph) {
        if (graph.nodes().isEmpty()) return 0;
        return computeNodeDepths(graph).values().stream().mapToInt(Integer::intValue).max().orElse(0) + 1;
    }
}
