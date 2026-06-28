package com.neuroforge.core.backend.cuda;
import com.neuroforge.core.api.MemoryManager;
import com.neuroforge.core.api.MemoryHandle;
import com.neuroforge.core.DType;

public class CudaMemoryManager implements MemoryManager {
    private final CudaAllocator allocator = new CudaAllocator();
    
    @Override public MemoryHandle allocate(long elements, DType dtype) {
        long bytes = elements * (dtype == DType.FLOAT32 ? 4 : 8);
        return new CudaMemoryHandle(allocator.allocate(bytes), bytes);
    }
    
    @Override public void free(com.neuroforge.core.api.MemoryHandle handle) {
        if (handle instanceof CudaMemoryHandle ch) {
            allocator.free(ch.getNativePointer());
        }
    }

    @Override public com.neuroforge.core.api.Allocation allocate(long bytes) {
        com.neuroforge.core.api.MemoryHandle handle = new CudaMemoryHandle(allocator.allocate(bytes), bytes);
        return new com.neuroforge.core.storage.impl.DefaultAllocation(handle, 0, bytes);
    }

    @Override public void free(com.neuroforge.core.api.Allocation allocation) {
        free(allocation.handle());
    }

    @Override public com.neuroforge.core.api.Device device() { return CudaDevice.getInstance(); }
}
