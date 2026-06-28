package com.neuroforge.core.graph;

import com.neuroforge.core.api.Operation;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Fluent builder for constructing computational DAGs.
 */
public final class GraphBuilder {
    private final GraphMetadata metadata;
    private final List<GraphNode> nodes = new ArrayList<>();
    private final List<GraphEdge> edges = new ArrayList<>();
    private final AtomicLong nodeCounter = new AtomicLong(1);

    public GraphBuilder(String name) {
        this.metadata = GraphMetadata.create(name);
    }

    /**
     * Appends an independent operation to the graph.
     */
    public GraphNode addNode(Operation operation) {
        GraphNode node = new GraphNode(operation, nodeCounter.getAndIncrement());
        nodes.add(node);
        return node;
    }

    /**
     * Connects two nodes, enforcing that target depends on source.
     */
    public GraphBuilder addEdge(GraphNode source, GraphNode target, String edgeMetadata) {
        GraphEdge edge = new GraphEdge(source, target, edgeMetadata);
        source.addOutgoingEdge(edge);
        target.addIncomingEdge(edge);
        edges.add(edge);
        return this;
    }

    /**
     * Validates and returns the immutable graph.
     */
    public OperationGraph build() {
        OperationGraph graph = new DefaultOperationGraph(metadata, nodes, edges);
        GraphValidator.validate(graph);
        return graph;
    }
}
