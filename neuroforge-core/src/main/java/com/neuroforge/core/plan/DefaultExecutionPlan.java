package com.neuroforge.core.plan;

import com.neuroforge.core.graph.ExecutionPlan;
import com.neuroforge.core.graph.OperationGraph;
import java.util.Collections;
import java.util.List;

/**
 * Concrete implementation of the ExecutionPlan interface.
 */
public record DefaultExecutionPlan(
    OperationGraph graph, 
    List<ExecutionStage> stages, 
    ExecutionStatistics statistics
) implements ExecutionPlan {
    public DefaultExecutionPlan {
        stages = Collections.unmodifiableList(stages);
    }
}
