package com.neuroforge.core.plan;

import com.neuroforge.core.graph.GraphNode;
import java.util.Objects;

/**
 * Represents a single atomic work unit mapped to an Operation.
 */
public record ExecutionStep(GraphNode node, ExecutionHints hints) {
    public ExecutionStep {
        Objects.requireNonNull(node, "Node cannot be null");
        Objects.requireNonNull(hints, "Hints cannot be null");
    }
}
