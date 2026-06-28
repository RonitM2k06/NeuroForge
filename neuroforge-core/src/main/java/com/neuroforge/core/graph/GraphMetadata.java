package com.neuroforge.core.graph;

/**
 * Immutable metadata associated with a computational graph.
 */
public record GraphMetadata(GraphId id, String name, long creationTimestamp) {
    public static GraphMetadata create(String name) {
        return new GraphMetadata(GraphId.generate(), name, System.currentTimeMillis());
    }
}
