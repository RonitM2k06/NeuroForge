package com.neuroforge.core.plan;

import com.neuroforge.core.graph.ExecutionPlan;
import com.neuroforge.core.graph.OperationGraph;

import java.util.List;

/**
 * The central orchestrator that transforms intent (OperationGraph) 
 * into instructions (ExecutionPlan).
 */
public final class ExecutionPlanner {
    private ExecutionPlanner() {}

    /**
     * Generates a fully validated ExecutionPlan.
     * Resolves parallel opportunities, stages, and execution metadata.
     */
    public static ExecutionPlan plan(OperationGraph graph) {
        // 1. Partition the graph (future GPU/CPU split)
        List<OperationGraph> partitions = GraphPartitioner.partition(graph);
        
        // 2. Schedule the primary partition
        List<ExecutionStage> stages = ExecutionScheduler.scheduleDependencyFirst(partitions.get(0));
        
        // 3. Compute statistics for runtime scaling
        int maxParallelism = stages.stream()
            .mapToInt(stage -> stage.steps().size())
            .max().orElse(0);
            
        int criticalPathLength = DependencyAnalyzer.calculateCriticalPathLength(graph);
        long estimatedCost = graph.nodes().size(); // Placeholder heuristic
        
        ExecutionStatistics stats = new ExecutionStatistics(
            stages.size(), maxParallelism, criticalPathLength, estimatedCost
        );
        
        // 4. Return the immutable plan ready for Runtime injection
        return new DefaultExecutionPlan(graph, stages, stats);
    }
}
