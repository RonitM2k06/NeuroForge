package com.neuroforge.core.graph;

import java.util.*;

/**
 * Provides stateless traversal algorithms over an OperationGraph.
 * Ensures Operations are ordered correctly for execution or differentiation.
 */
public final class GraphTraversal {
    private GraphTraversal() {}

    /**
     * Computes a linear execution order where dependencies are guaranteed 
     * to appear before the operations that depend on them.
     */
    public static List<GraphNode> topologicalSort(OperationGraph graph) {
        List<GraphNode> sorted = new ArrayList<>();
        Set<GraphNode> visited = new HashSet<>();
        
        for (GraphNode root : graph.roots()) {
            dfs(root, visited, sorted);
        }
        
        // DFS post-order naturally builds reverse-topological order.
        Collections.reverse(sorted);
        return sorted;
    }

    private static void dfs(GraphNode node, Set<GraphNode> visited, List<GraphNode> sorted) {
        if (visited.contains(node)) return;
        visited.add(node);
        for (GraphEdge edge : node.outgoingEdges()) {
            dfs(edge.target(), visited, sorted);
        }
        sorted.add(node);
    }
}
