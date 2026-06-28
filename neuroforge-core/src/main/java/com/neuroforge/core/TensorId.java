package com.neuroforge.core;

import java.util.concurrent.atomic.AtomicLong;

/**
 * Unique identifier for a Tensor, essential for Autograd tape recording
 * and Operation Graph compilation tracking.
 */
public final class TensorId {
    private static final AtomicLong GENERATOR = new AtomicLong(1);
    
    private final long id;
    
    private TensorId(long id) {
        this.id = id;
    }
    
    public static TensorId generate() {
        return new TensorId(GENERATOR.getAndIncrement());
    }
    
    public long value() {
        return id;
    }
    
    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (o == null || getClass() != o.getClass()) return false;
        TensorId tensorId = (TensorId) o;
        return id == tensorId.id;
    }
    
    @Override
    public int hashCode() {
        return Long.hashCode(id);
    }
    
    @Override
    public String toString() {
        return "TensorId(" + id + ")";
    }
}
