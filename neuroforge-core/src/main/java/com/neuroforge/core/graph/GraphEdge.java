package com.neuroforge.core.graph;

import java.util.Objects;

/**
 * Immutable representation of a directed dependency between two graph nodes.
 */
public record GraphEdge(GraphNode source, GraphNode target, String metadata) {
    public GraphEdge {
        Objects.requireNonNull(source, "Source node cannot be null");
        Objects.requireNonNull(target, "Target node cannot be null");
    }
}
