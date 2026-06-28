package com.neuroforge.core.graph;

import java.util.HashSet;
import java.util.Set;

/**
 * Validates the structural integrity of an OperationGraph.
 */
public final class GraphValidator {
    
    private GraphValidator() {}

    /**
     * Enforces that the graph is a valid Directed Acyclic Graph (DAG) with no orphan edges.
     * Fails fast via IllegalStateException.
     */
    public static void validate(OperationGraph graph) {
        if (graph.nodes().isEmpty()) {
            return;
        }

        // 1. Detect cycles using DFS
        Set<GraphNode> visited = new HashSet<>();
        Set<GraphNode> recursionStack = new HashSet<>();

        for (GraphNode node : graph.nodes()) {
            if (hasCycle(node, visited, recursionStack)) {
                throw new IllegalStateException("Computational graph contains a cycle. Operations must form a DAG.");
            }
        }
        
        // 2. Orphan detection
        Set<GraphNode> nodeSet = new HashSet<>(graph.nodes());
        for (GraphEdge edge : graph.edges()) {
            if (!nodeSet.contains(edge.source()) || !nodeSet.contains(edge.target())) {
                throw new IllegalStateException("Graph contains edges connected to missing nodes.");
            }
        }
    }

    private static boolean hasCycle(GraphNode node, Set<GraphNode> visited, Set<GraphNode> recursionStack) {
        if (recursionStack.contains(node)) return true;
        if (visited.contains(node)) return false;

        visited.add(node);
        recursionStack.add(node);

        for (GraphEdge edge : node.outgoingEdges()) {
            if (hasCycle(edge.target(), visited, recursionStack)) {
                return true;
            }
        }
        
        recursionStack.remove(node);
        return false;
    }
}
