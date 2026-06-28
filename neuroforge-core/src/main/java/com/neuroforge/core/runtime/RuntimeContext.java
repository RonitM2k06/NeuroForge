package com.neuroforge.core.runtime;

import com.neuroforge.core.graph.GraphId;
import java.util.UUID;

/**
 * Immutable metadata characterizing a single execution run.
 */
public record RuntimeContext(
    UUID executionId,
    GraphId graphId,
    long startTimeMs,
    String executionMode,
    boolean debugFlags
) {}
