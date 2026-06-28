package com.neuroforge.core.storage.panama;

import com.neuroforge.core.api.MemoryHandle;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;

/**
 * A concrete implementation of {@link MemoryHandle} backed by Project Panama.
 * 
 * This class encapsulates a {@link MemorySegment} and its owning {@link Arena}.
 * When {@link #close()} is called, the underlying arena is deterministically freed,
 * bypassing the JVM Garbage Collector.
 */
@SuppressWarnings("preview")
public final class PanamaMemoryHandle implements MemoryHandle {
    private final Arena arena;
    private final MemorySegment segment;
    private boolean isClosed;

    /**
     * Constructs a new PanamaMemoryHandle.
     * 
     * @param bytes the number of bytes to allocate off-heap.
     */
    public PanamaMemoryHandle(long bytes) {
        if (bytes < 0) {
            throw new IllegalArgumentException("Allocation size must be non-negative.");
        }
        // Utilizing a shared arena to allow cross-thread tensor operations.
        this.arena = Arena.ofShared();
        // 64-byte alignment is ideal for AVX-512 SIMD processing.
        this.segment = this.arena.allocate(bytes, 64);
        this.isClosed = false;
    }

    public long address() {
        checkNotClosed();
        return segment.address();
    }

    public long size() {
        checkNotClosed();
        return segment.byteSize();
    }

    /**
     * Exposes the underlying Panama MemorySegment for FFI or internal use.
     *
     * @return the raw MemorySegment.
     */
    public MemorySegment segment() {
        checkNotClosed();
        return segment;
    }

    @Override
    public synchronized void close() {
        if (!isClosed) {
            arena.close();
            isClosed = true;
        }
    }

    private void checkNotClosed() {
        if (isClosed) {
            throw new IllegalStateException("Attempted to access a closed PanamaMemoryHandle.");
        }
    }
}
