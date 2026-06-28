package com.neuroforge.core.storage.pool;
public interface MemoryPool {
    java.lang.foreign.MemorySegment allocate(long bytes);
    void free(java.lang.foreign.MemorySegment segment);
    PoolStats stats();
}
