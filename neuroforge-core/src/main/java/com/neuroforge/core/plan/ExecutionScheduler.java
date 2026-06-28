package com.neuroforge.core.plan;

import com.neuroforge.core.graph.GraphNode;
import com.neuroforge.core.graph.OperationGraph;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

/**
 * Transforms the topological graph into distinct execution stages.
 */
public final class ExecutionScheduler {
    private ExecutionScheduler() {}

    /**
     * Schedules the graph such that nodes are grouped by depth.
     * All operations within a single ExecutionStage can execute concurrently.
     */
    public static List<ExecutionStage> scheduleDependencyFirst(OperationGraph graph) {
        if (graph.nodes().isEmpty()) {
            return new ArrayList<>();
        }

        Map<GraphNode, Integer> depths = DependencyAnalyzer.computeNodeDepths(graph);
        int maxDepth = depths.values().stream().mapToInt(Integer::intValue).max().orElse(0);

        List<ExecutionStage> stages = new ArrayList<>();
        
        for (int i = 0; i <= maxDepth; i++) {
            final int currentDepth = i;
            List<ExecutionStep> steps = depths.entrySet().stream()
                .filter(entry -> entry.getValue() == currentDepth)
                .map(entry -> new ExecutionStep(entry.getKey(), ExecutionHints.standard()))
                .collect(Collectors.toList());
                
            stages.add(new ExecutionStage(i, steps));
        }
        
        return stages;
    }
}
