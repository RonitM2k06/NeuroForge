package com.neuroforge.core.graph;

/**
 * Framework-independent serialization generator for OperationGraphs.
 * Outputs a strict JSON representation suitable for visualization (e.g. Netron) or debugging.
 */
public final class GraphSerializer {
    private GraphSerializer() {}

    /**
     * Returns a lightweight JSON representation without requiring external libraries (e.g. Jackson).
     */
    public static String toJson(OperationGraph graph) {
        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append("  \"id\": \"").append(graph.metadata().id().value()).append("\",\n");
        sb.append("  \"name\": \"").append(graph.metadata().name()).append("\",\n");
        
        sb.append("  \"nodes\": [\n");
        for (int i = 0; i < graph.nodes().size(); i++) {
            GraphNode node = graph.nodes().get(i);
            sb.append("    { \"id\": ").append(node.id())
              .append(", \"type\": \"").append(node.operation().name()).append("\" }");
            if (i < graph.nodes().size() - 1) sb.append(",");
            sb.append("\n");
        }
        sb.append("  ],\n");

        sb.append("  \"edges\": [\n");
        for (int i = 0; i < graph.edges().size(); i++) {
            GraphEdge edge = graph.edges().get(i);
            sb.append("    { \"source\": ").append(edge.source().id())
              .append(", \"target\": ").append(edge.target().id()).append(" }");
            if (i < graph.edges().size() - 1) sb.append(",");
            sb.append("\n");
        }
        sb.append("  ]\n");
        
        sb.append("}");
        return sb.toString();
    }
}
