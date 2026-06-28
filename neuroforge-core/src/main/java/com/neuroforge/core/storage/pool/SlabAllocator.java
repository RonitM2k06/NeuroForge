package com.neuroforge.core.storage.pool;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;

public class SlabAllocator implements MemoryPool {
    private final ConcurrentHashMap<Long, ConcurrentLinkedQueue<MemorySegment>> slabs = new ConcurrentHashMap<>();
    private final ArenaAllocator fallback = new ArenaAllocator();
    private final PoolStats stats = new PoolStats();

    @Override public MemorySegment allocate(long bytes) {
        var queue = slabs.get(bytes);
        if (queue != null) {
            MemorySegment seg = queue.poll();
            if (seg != null) {
                stats.reuses++;
                return seg;
            }
        }
        stats.allocations++;
        return fallback.allocate(bytes);
    }

    @Override public void free(MemorySegment segment) {
        slabs.computeIfAbsent(segment.byteSize(), k -> new ConcurrentLinkedQueue<>()).add(segment);
    }

    @Override public PoolStats stats() { return stats; }
}
