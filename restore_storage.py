import os

path = 'neuroforge-core/src/main/java/com/neuroforge/core/storage/impl/RefCountingTensorStorage.java'
os.makedirs(os.path.dirname(path), exist_ok=True)
content = '''package com.neuroforge.core.storage.impl;

import com.neuroforge.core.api.Allocation;
import com.neuroforge.core.api.MemoryManager;
import com.neuroforge.core.api.TensorStorage;

import java.util.Objects;
import java.util.concurrent.atomic.AtomicInteger;

public final class RefCountingTensorStorage implements TensorStorage {
    private final Allocation allocation;
    private final MemoryManager memoryManager;
    private final AtomicInteger refCount;

    public RefCountingTensorStorage(Allocation allocation, MemoryManager memoryManager) {
        this.allocation = Objects.requireNonNull(allocation, "Allocation cannot be null");
        this.memoryManager = Objects.requireNonNull(memoryManager, "MemoryManager cannot be null");
        this.refCount = new AtomicInteger(1);
    }

    @Override
    public Allocation allocation() {
        checkNotReleased();
        return allocation;
    }

    @Override
    public void acquire() {
        int current;
        do {
            current = refCount.get();
            if (current == 0) {
                throw new IllegalStateException("Cannot acquire a released TensorStorage.");
            }
        } while (!refCount.compareAndSet(current, current + 1));
    }

    @Override
    public void release() {
        int count = refCount.decrementAndGet();
        if (count < 0) {
            throw new IllegalStateException("TensorStorage reference count dropped below zero.");
        }
        if (count == 0) {
            memoryManager.free(allocation);
        }
    }

    @Override
    public boolean isReleased() {
        return refCount.get() == 0;
    }
    
    private void checkNotReleased() {
        if (isReleased()) {
            throw new IllegalStateException("Attempted to access a released TensorStorage.");
        }
    }

    @Override public com.neuroforge.core.api.MemoryHandle handle() { return allocation.handle(); }
}
'''

with open(path, 'w', encoding='utf-8') as f:
    f.write(content)