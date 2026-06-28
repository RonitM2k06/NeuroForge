package com.neuroforge.core.kernel;

import java.util.List;
import java.util.Optional;
import java.util.Comparator;

public class KernelResolver {
    public Optional<KernelDescriptor> resolve(List<KernelDescriptor> candidates, KernelSelectionPolicy policy) {
        if (candidates == null || candidates.isEmpty()) {
            return Optional.empty();
        }
        if (policy == KernelSelectionPolicy.HIGHEST_PRIORITY) {
            return candidates.stream()
                .max(Comparator.comparing(d -> d.priority().ordinal()));
        }
        return Optional.of(candidates.get(0));
    }
}
