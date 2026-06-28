package com.neuroforge.core.graph;

import com.neuroforge.core.api.Operation;

import java.util.Collections;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Represents a single execution step (Operation) within a computational graph.
 * Manages directed edges (dependencies) to construct a DAG.
 */
public final class GraphNode {
    private final Operation operation;
    private final long id;
    private final long creationTimestamp;
    
    // Concurrent sets to support multi-threaded graph construction
    private final Set<GraphEdge> incomingEdges;
    private final Set<GraphEdge> outgoingEdges;

    public GraphNode(Operation operation, long id) {
        this.operation = Objects.requireNonNull(operation, "Operation cannot be null");
        this.id = id;
        this.creationTimestamp = System.currentTimeMillis();
        this.incomingEdges = ConcurrentHashMap.newKeySet();
        this.outgoingEdges = ConcurrentHashMap.newKeySet();
    }

    public Operation operation() { return operation; }
    public long id() { return id; }
    public long creationTimestamp() { return creationTimestamp; }

    public Set<GraphEdge> incomingEdges() { 
        return Collections.unmodifiableSet(incomingEdges); 
    }
    
    public Set<GraphEdge> outgoingEdges() { 
        return Collections.unmodifiableSet(outgoingEdges); 
    }

    public int dependencyCount() {
        return incomingEdges.size();
    }

    void addIncomingEdge(GraphEdge edge) {
        incomingEdges.add(edge);
    }

    void addOutgoingEdge(GraphEdge edge) {
        outgoingEdges.add(edge);
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (o == null || getClass() != o.getClass()) return false;
        GraphNode graphNode = (GraphNode) o;
        return id == graphNode.id;
    }

    @Override
    public int hashCode() {
        return Long.hashCode(id);
    }
}
