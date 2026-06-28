package com.neuroforge.core.storage.impl;

import com.neuroforge.core.api.Allocation;
import com.neuroforge.core.api.MemoryHandle;
import java.util.Objects;

/**
 * A generic implementation of {@link Allocation}.
 * Represents a contiguous slice of a {@link MemoryHandle}.
 */
public record DefaultAllocation(MemoryHandle handle, long offset, long size) implements Allocation {
    public DefaultAllocation {
        Objects.requireNonNull(handle, "MemoryHandle cannot be null");
        if (offset < 0) {
            throw new IllegalArgumentException("Offset cannot be negative.");
        }
        if (size < 0) {
            throw new IllegalArgumentException("Size cannot be negative.");
        }
        if (offset + size > handle.size()) {
            throw new IllegalArgumentException("Allocation exceeds MemoryHandle bounds.");
        }
    }
}
