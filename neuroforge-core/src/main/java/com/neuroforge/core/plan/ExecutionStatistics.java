package com.neuroforge.core.plan;

/**
 * Diagnostic metrics describing the complexity and parallelism profile of an ExecutionPlan.
 */
public record ExecutionStatistics(
    int stageCount, 
    int maxParallelism, 
    int criticalPathLength, 
    long estimatedCost
) {}
