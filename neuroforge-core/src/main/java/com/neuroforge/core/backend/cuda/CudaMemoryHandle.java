package com.neuroforge.core.backend.cuda;
import com.neuroforge.core.api.MemoryHandle;
import java.lang.foreign.MemorySegment;

@SuppressWarnings("preview")
public class CudaMemoryHandle implements MemoryHandle {
    private final long ptr;
    private final long size;
    private final MemorySegment segment;
    
    public CudaMemoryHandle(long ptr, long size) {
        this.ptr = ptr;
        this.size = size;
        this.segment = MemorySegment.ofAddress(ptr).reinterpret(size);
    }
    
    public long getNativePointer() { return ptr; }
    public java.lang.foreign.MemorySegment segment() { return segment; }
    
    @Override
    public long size() {
        return size;
    }
    
    @Override
    public void close() {
        // CUDA memory cleanup would be handled by CudaAllocator
    }
}
