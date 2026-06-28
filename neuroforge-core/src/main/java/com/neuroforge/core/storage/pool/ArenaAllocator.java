package com.neuroforge.core.storage.pool;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
public class ArenaAllocator implements MemoryPool {
    private final Arena arena = Arena.ofShared();
    private final PoolStats stats = new PoolStats();
    @Override public MemorySegment allocate(long bytes) {
        stats.allocations++;
        stats.totalBytes += bytes;
        return arena.allocate(bytes);
    }
    @Override public void free(MemorySegment segment) {
    }
    @Override public PoolStats stats() { return stats; }
    public void close() { arena.close(); }
}
