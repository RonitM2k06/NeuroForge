package com.neuroforge.core.runtime;

import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.plan.ExecutionStep;

import java.util.Map;

/**
 * Localized state passed into the Kernel for physical evaluation.
 */
public record ExecutionContext(
    RuntimeContext runtimeContext,
    ExecutionStep step,
    Map<String, Tensor> intermediateTensors
) {}
