package com.neuroforge.core.backend.cuda;
import java.lang.foreign.Arena;
import java.util.concurrent.atomic.AtomicLong;

@SuppressWarnings("preview")
public class CudaAllocator {
    private static final Arena arena = Arena.ofShared();
    private static final AtomicLong allocated = new AtomicLong();
    
    public long allocate(long bytes) {
        allocated.addAndGet(bytes);
        return arena.allocate(bytes).address();
    }
    
    public void free(long ptr) {
    }
}
