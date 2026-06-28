package com.neuroforge.core.graph;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.stream.Collectors;

/**
 * Default immutable implementation of a fully constructed OperationGraph.
 */
final class DefaultOperationGraph implements OperationGraph {
    private final GraphMetadata metadata;
    private final List<GraphNode> nodes;
    private final List<GraphEdge> edges;

    DefaultOperationGraph(GraphMetadata metadata, List<GraphNode> nodes, List<GraphEdge> edges) {
        this.metadata = metadata;
        this.nodes = Collections.unmodifiableList(new ArrayList<>(nodes));
        this.edges = Collections.unmodifiableList(new ArrayList<>(edges));
    }

    @Override
    public GraphMetadata metadata() { return metadata; }

    @Override
    public List<GraphNode> nodes() { return nodes; }

    @Override
    public List<GraphEdge> edges() { return edges; }

    @Override
    public List<GraphNode> roots() {
        return nodes.stream()
            .filter(n -> n.incomingEdges().isEmpty())
            .collect(Collectors.toUnmodifiableList());
    }

    @Override
    public List<GraphNode> leaves() {
        return nodes.stream()
            .filter(n -> n.outgoingEdges().isEmpty())
            .collect(Collectors.toUnmodifiableList());
    }
}
