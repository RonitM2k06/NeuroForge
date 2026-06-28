package com.neuroforge.core.graph;

/**
 * Aggregates diagnostic metadata about a computational graph.
 */
public record GraphStatistics(
    int nodeCount, 
    int edgeCount, 
    int maxDepth, 
    int rootCount, 
    int leafCount
) {
    public static GraphStatistics compute(OperationGraph graph) {
        int maxDepth = graph.roots().stream()
            .mapToInt(root -> computeDepth(root, 1))
            .max().orElse(0);

        return new GraphStatistics(
            graph.nodes().size(),
            graph.edges().size(),
            maxDepth,
            graph.roots().size(),
            graph.leaves().size()
        );
    }

    private static int computeDepth(GraphNode node, int currentDepth) {
        if (node.outgoingEdges().isEmpty()) {
            return currentDepth;
        }
        int max = currentDepth;
        for (GraphEdge edge : node.outgoingEdges()) {
            max = Math.max(max, computeDepth(edge.target(), currentDepth + 1));
        }
        return max;
    }
}
