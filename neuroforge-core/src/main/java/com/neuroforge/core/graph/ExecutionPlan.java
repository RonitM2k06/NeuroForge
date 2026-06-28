package com.neuroforge.core.graph;

/**
 * Represents a validated, flattened instruction set ready for physical runtime dispatch.
 * Forms the bridge between the lazy OperationGraph and the active ExecutionEngine.
 */
import com.neuroforge.core.plan.ExecutionStage;
import java.util.List;

public interface ExecutionPlan {
    OperationGraph graph();
    List<ExecutionStage> stages();
    
    // Future expansion:
    // List<KernelTask> scheduledTasks();
}
