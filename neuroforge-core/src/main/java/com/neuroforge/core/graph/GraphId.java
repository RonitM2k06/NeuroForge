package com.neuroforge.core.graph;

import java.util.concurrent.atomic.AtomicLong;

/**
 * Unique identifier for an OperationGraph instance.
 */
public record GraphId(long value) {
    private static final AtomicLong GENERATOR = new AtomicLong(1);
    
    public static GraphId generate() {
        return new GraphId(GENERATOR.getAndIncrement());
    }
}
