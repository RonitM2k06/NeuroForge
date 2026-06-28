package com.neuroforge.core.plan;

import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Groups ExecutionSteps that have no inter-dependencies.
 * All steps in a single ExecutionStage can safely execute in parallel.
 */
public record ExecutionStage(int stageId, List<ExecutionStep> steps) {
    public ExecutionStage {
        Objects.requireNonNull(steps, "Steps list cannot be null");
        steps = Collections.unmodifiableList(steps);
    }
}
