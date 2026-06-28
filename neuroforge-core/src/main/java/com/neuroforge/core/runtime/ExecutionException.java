package com.neuroforge.core.runtime;

import com.neuroforge.core.graph.GraphId;

/**
 * Encapsulates runtime failures with detailed diagnostic context.
 */
public class ExecutionException extends RuntimeException {
    private final String operationName;
    private final int stageId;
    private final GraphId graphId;

    public ExecutionException(String message, String operationName, int stageId, GraphId graphId, Throwable cause) {
        super(message, cause);
        this.operationName = operationName;
        this.stageId = stageId;
        this.graphId = graphId;
    }

    public String getOperationName() { return operationName; }
    public int getStageId() { return stageId; }
    public GraphId getGraphId() { return graphId; }
}
