package com.neuroforge.core.ir;

import java.util.concurrent.atomic.AtomicLong;

/**
 * Unique identifier for an Operation node in the computational graph.
 */
public record OperationId(long value) {
    private static final AtomicLong GENERATOR = new AtomicLong(1);
    
    public static OperationId generate() {
        return new OperationId(GENERATOR.getAndIncrement());
    }
}
