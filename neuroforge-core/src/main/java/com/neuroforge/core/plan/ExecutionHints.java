package com.neuroforge.core.plan;

import com.neuroforge.core.api.Device;
import java.util.Map;

/**
 * Metadata tags used by future optimizers and runtimes.
 */
public record ExecutionHints(
    Device preferredDevice,
    boolean vectorized,
    boolean fusionCandidate,
    Map<String, String> extraMetadata
) {
    public static ExecutionHints standard() {
        return new ExecutionHints(null, false, false, Map.of());
    }
}
